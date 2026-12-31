"""Serial model and precision changes on a single DeepEP work stream."""

from ascend_deepep._runtime import integer
from . import api
from .validation import collective_check


_MMA = {"a8w4": "fp8xfp4", "a4w4": "fp4xfp4", "a8w8": "fp8xfp8"}


def _modes(names):
    if (
        not isinstance(names, (list, tuple))
        or not names
        or not all(isinstance(name, str) and name in _MMA for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("modes must contain unique names from a8w4, a4w4, a8w8")
    return tuple(name for name in _MMA if name in names)


class _View(api.SymmBuffer):
    _mixed_view = True

    def __init__(self, *args, draft, **kwargs):
        # Backend selection happens in the buffer constructor, before allocation.
        self._is_draft = draft
        super().__init__(*args, **kwargs)

    def destroy(self):
        raise RuntimeError("Destroy the mixed_model owner, not an individual layer")


class _DualView(_View):
    # Only dual sessions may partition an oversized 32-core MTE window.
    _dual_view = True


class _Views:
    """Prepare a single model or the complete session as one transaction."""

    def prepare(self, bs, *, reuse_ll=False):
        """Collectively prewarm these views and publish their plans together.

        Prepare collectively when a variable batch changes on any rank.
        An unequal prepare disables fixed-count views in this scope until an
        equal prepare succeeds. Use reuse_ll only with unchanged inputs,
        layouts and epilogues.
        """
        first = self._layers[0]
        with first._lock:
            if first._stream_is_capturing():
                raise RuntimeError("Call prepare collectively before graph capture")
            runtime = first._runtime
            group = first.group
            error = None
            try:
                runtime.ensure_alive()
                integer("BS", bs, 1, min(v.num_max_tokens_per_rank for v in self._layers))
                if type(reuse_ll) is not bool:
                    raise TypeError("reuse_ll must be bool")
            except Exception as failure:
                error = str(failure)
            prepared = None
            keep_ll = False
            # The main model may select only A8W8 while the draft uses W4.
            variable = next((view for view in self._layers if view.variable_token_counts), None)
            if variable is not None:
                ready = reuse_ll is True and all(v._agreed_ll is True for v in self._layers if v.uses_ll)
                prepared, keep_ll = variable._negotiate_protocol(error, bs, ready, scope=self._scope)
            else:
                collective_check(group, "mixed prepare", error, (self._scope, bs))

            candidates = {}
            protocols = {}
            try:
                npu = api.npu_api()
                runtime.stream.wait_stream(npu.current_stream(runtime.device))
                with npu.stream(runtime.stream):
                    staged_workspace = None
                    for view in self._layers:
                        # Some legacy A8W4 widths, like A8W8, require equal counts.
                        if not view.variable_token_counts and prepared is not None and not prepared.all_equal:
                            continue
                        state = None
                        if view.variable_token_counts:
                            state = api._protocol_for(view, bs, prepared.max_bs, prepared.all_equal, prepared.mean_bs)
                        protocols[view] = state
                        candidate = view._prepare(
                            bs, collective=True, prepared=state, staged_workspace=staged_workspace
                        )
                        candidates[view] = candidate
                        if view._workspace_peers and candidate is not None:
                            scratch = getattr(candidate[0], "workspace_tensor", None)
                            if candidate[2] not in view._retained_plan_keys and view._grows_workspace(scratch):
                                staged_workspace = scratch
                    # A later view may have grown the shared allocation. Rebuild
                    # earlier borrowers before voting, never after publication.
                    if staged_workspace is not None:
                        for view, candidate in candidates.items():
                            if candidate is None or candidate[0].workspace_tensor is not staged_workspace:
                                candidates[view] = view._prepare(
                                    bs, collective=True, prepared=protocols[view], staged_workspace=staged_workspace
                                )
            except Exception as failure:
                error = str(failure)
            collective_check(group, "mixed prepare complete", error)
            for view in self._layers:
                state = protocols.get(view, prepared)
                view._commit_prepared(candidates.get(view), state, keep_ll)
        return self


class _Model(_Views):
    """Non-owning group of the precision views of a single model."""

    def __init__(self, group, shape, modes, scope, *, variable_token_counts, route_weight_before_quant, **common):
        self._scope = scope
        self.a8w4 = self.a4w4 = self.a8w8 = None
        shared = shape["num_shared_experts"]
        view_type = _DualView if scope is not None else _View
        for name in modes:
            w4 = name != "a8w8"
            view = view_type(
                group,
                **dict(shape, num_shared_experts=shared if w4 else 0),
                **common,
                draft=scope == "draft",
                mma_type=_MMA[name],
                variable_token_counts=variable_token_counts if w4 else False,
                route_weight_before_quant=route_weight_before_quant if w4 else False,
            )
            setattr(self, name, view)
        self._layers = tuple(getattr(self, name) for name in modes)


def _layout_views(views, dual, budget):
    """Keep private LL prefixes contiguous, followed by one physical result pair.

    Ordinary Wave windows are outside the registered region. Account for the
    savings before deciding whether those windows need segmented execution.
    """
    ll = [v for v in views if v.uses_ll]
    shared = len(ll) > 1
    saved = 0
    if shared:
        control = api._extension()._ll_control_bytes
        pairs = [v._mte_symm_bytes - control for v in ll]
        if any(size <= 0 or size % (2 << 20) for size in pairs):
            raise ValueError("Invalid LL result pair size")
        stride = max(pairs) // 2
        saved = sum(pairs) - 2 * stride
    windows = tuple((v._mte_symm_bytes, v._wave_rows) for v in views)
    if dual:
        # The partitioner counts a result pair per LL view. Only one pair is
        # physical, so credit the saved bytes for both candidate layouts.
        available = budget + saved
        partition = api._partition_windows(views, available)
        if partition != windows and views[0]._use_28_core:
            # Keep the main model's full windows when the draft's existing
            # split suffices. Never add extra draft passes to achieve this.
            keep_main = tuple(
                small if v._is_draft else original for v, original, small in zip(views, windows, partition)
            )
            if sum(size for size, _ in keep_main) <= available:
                partition = keep_main
        windows = partition
    total = 0
    if shared:
        results = len(ll) * control
        for index, view in enumerate(ll):
            view._ll_heap_offset = index * control
            view._ll_results_offset = results - view._ll_heap_offset
            view._ll_bank_stride = stride
        total = results + 2 * stride
    for view, window in zip(views, windows):
        length = window[0]
        if length <= 0 or length % (2 << 20):
            raise ValueError(f"Invalid symmetric size {length}")
        if shared and view.uses_ll:
            continue
        view._ll_heap_offset = total
        total += length
        if length != view._mte_symm_bytes:
            view._set_window(window)
            view._workspace_size = view._workspace_bound()
    if total > budget:
        raise ValueError(f"Combined views need {total} bytes, exceeding 1 GiB. Select fewer modes per model.")
    return total, windows


class Mixed_model(_Views):
    """Own one runtime, with independent inputs, epochs and plans per model and precision."""

    def __init__(
        self,
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_shared_experts=1,
        *,
        ranks_per_node=None,
        timeout=120,
        variable_token_counts: bool | None = None,
        route_weight_before_quant: bool = True,
        modes: tuple[str, ...] = ("a8w4", "a4w4", "a8w8"),
        draft: dict | None = None,
    ):
        if ranks_per_node is None:
            ranks_per_node = min(group.size(), 8)
        shape = dict(
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            hidden=hidden,
            num_experts=num_experts,
            num_topk=num_topk,
            intermediate_hidden=intermediate_hidden,
            num_shared_experts=num_shared_experts,
        )
        error = None
        selected = draft_modes = None
        try:
            selected = _modes(modes)
            if type(route_weight_before_quant) is not bool or (
                variable_token_counts is not None and type(variable_token_counts) is not bool
            ):
                raise TypeError("Expected bool route_weight_before_quant and bool or None variable_token_counts")
            if draft is not None:
                if not isinstance(draft, dict):
                    raise TypeError("draft must be a dict of model overrides")
                overrides = draft.copy()
                draft_modes = _modes(overrides.pop("modes", selected))
                unknown = overrides.keys() - shape.keys()
                if unknown:
                    raise ValueError(f"Unknown draft fields: {unknown}")
                draft_shape = {**shape, **overrides}
        except (ValueError, TypeError) as failure:
            error = str(failure)
        # Validate the complete construction order before any per-view collectives.
        # SymmBuffer checks each model's actual dimensions before allocating it.
        collective_check(group, "mixed modes", error, (selected, draft_modes))

        common = dict(
            ranks_per_node=ranks_per_node,
            timeout=timeout,
            variable_token_counts=variable_token_counts,
            route_weight_before_quant=route_weight_before_quant,
        )
        self._scope = "both" if draft is not None else None
        self.main = _Model(group, shape, selected, "main" if draft is not None else None, **common)
        self.draft = None
        self._layers = self.main._layers
        if draft is not None:
            self.draft = _Model(group, draft_shape, draft_modes, "draft", **common)
            self._layers += self.draft._layers
        # Existing callers continue to address the main model through owner.a8w4 etc.
        self.a8w4, self.a4w4, self.a8w8 = self.main.a8w4, self.main.a4w4, self.main.a8w8
        self._lock = self._layers[0]._lock
        dual = draft is not None
        backend = "mte"
        error = windows = None
        try:
            # Keep the entire MTE/LL prefix within the device's 1 GiB limit.
            # Only main A8W4 can own URMA. Its queue metadata follows all views,
            # including the shared LL result banks and the main MTE fallback.
            total, windows = _layout_views(self._layers, dual, 1 << 30)
            urma = self.main.a8w4
            if urma is not None and urma._urma_capable:
                backend = "urma"
                urma._urma_heap_offset = total
                total += urma._urma_symm_bytes
                windows = (*windows, ("urma", urma._urma_heap_offset, urma._urma_symm_bytes))
        except Exception as failure:
            error = str(failure)
        collective_check(group, "mixed partition", error, windows)
        # Defer allocation until every view has reported its maximum. Allocating
        # independent workspaces first would still incur their combined peak.
        try:
            import torch

            for views in (self._layers,) if dual else ((v,) for v in self._layers):
                capacity_bytes = max(v._workspace_size for v in views)
                workspace = None
                if capacity_bytes:
                    workspace = torch.empty((capacity_bytes,), dtype=torch.uint8, device=views[0]._device)
                if dual:
                    api._share_workspace(views, workspace)
                else:
                    views[0]._shared_workspace = workspace
        except Exception as failure:
            error = str(failure)
        collective_check(group, "mixed workspace", error)
        self._runtime = api._MegaRuntime(group, total, timeout, backend=backend)
        bound = []
        try:
            for view in self._layers:
                view._runtime = self._runtime
                view._lock = self._lock
                if view.uses_ll:
                    view._bind_window(bound=bound)
                    bound.append(view)
        except BaseException:
            for view in reversed(bound):
                view._unbind_window(unused=True)
            self._runtime.close()
            raise

    @property
    def symmetric_buffer_bytes(self):
        return self._runtime.native.capacity

    def destroy(self):
        with self._lock:
            if not self._runtime.closed:
                for view in reversed(self._layers):
                    view._clear_layer_resources()
                self._runtime.close()
