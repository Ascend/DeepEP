"""Serial model and precision changes on a single DeepEP work stream."""

from deep_ep._runtime import integer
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
    _ll_view = True

    def destroy(self):
        raise RuntimeError("Destroy the mixed_ll owner, not an individual layer")


class _Views:
    """Prepare a single model or the complete session as one transaction."""

    def prepare(self, bs, *, reuse_ll=False):
        """Collectively prewarm these views and publish their plans together.

        Warmed variable W4 LL views take the new local BS directly from y.
        An unequal prepare disables fixed-count views in this scope until an
        equal prepare succeeds. Use reuse_ll only with unchanged inputs,
        layouts and epilogues.
        """
        first = self._layers[0]
        with first._lock:
            runtime = first._runtime
            group = first.group
            error = None
            try:
                runtime.ensure_alive()
                integer("BS", bs, 1, first.num_max_tokens_per_rank)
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
            try:
                npu = api.npu_api()
                runtime.stream.wait_stream(npu.current_stream(runtime.device))
                with npu.stream(runtime.stream):
                    for view in self._layers:
                        # Some legacy A8W4 widths, like A8W8, require equal counts.
                        if not view.variable_token_counts and prepared is not None and not prepared.all_equal:
                            continue
                        candidates[view] = view._prepare(
                            bs, collective=True, prepared=prepared if view.variable_token_counts else None
                        )
            except Exception as failure:
                error = str(failure)
            collective_check(group, "mixed prepare complete", error)
            for view in self._layers:
                state = prepared if view.variable_token_counts or view not in candidates else None
                view._commit_prepared(candidates.get(view), state, keep_ll)
        return self


class _Model(_Views):
    """Non-owning group of the precision views of a single model."""

    def __init__(self, group, shape, modes, scope, *, variable_token_counts, route_weight_before_quant, **common):
        self._scope = scope
        self.a8w4 = self.a4w4 = self.a8w8 = None
        shared = shape["num_shared_experts"]
        for name in modes:
            w4 = name != "a8w8"
            view = _View(
                group,
                **dict(shape, num_shared_experts=shared if w4 else 0),
                **common,
                mma_type=_MMA[name],
                variable_token_counts=variable_token_counts if w4 else False,
                route_weight_before_quant=route_weight_before_quant if w4 else False,
            )
            view._ll_draft = scope == "draft"
            setattr(self, name, view)
        self._layers = tuple(getattr(self, name) for name in modes)


class MixedLL(_Views):
    """Own one runtime, with independent inputs, epochs and plans per model and precision."""

    def __init__(
        self,
        group,
        experts,
        capacity,
        topk,
        hidden,
        intermediate,
        shared,
        ranks_per_node,
        timeout,
        variable_token_counts,
        route_weight_before_quant,
        modes,
        *,
        draft=None,
    ):
        shape = dict(
            hidden=hidden,
            num_experts=experts,
            num_topk=topk,
            intermediate_hidden=intermediate,
            num_shared_experts=shared,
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
            num_max_tokens_per_rank=capacity,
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
        sizes = tuple(view._mte_symm_bytes for view in self._layers)
        total = sum(sizes)
        error = None
        if not all(n > 0 and n % (2 << 20) == 0 for n in sizes):
            error = f"Invalid symmetric sizes {sizes}"
        elif total > 1 << 30:
            error = f"Combined views need {total} bytes, exceeding 1 GiB. Select fewer modes per model."
        collective_check(group, "mixed partition", error, sizes)
        self._runtime = api._MegaRuntime(group, total, timeout)
        offset = 0
        bound = []
        try:
            for view, length in zip(self._layers, sizes):
                view._runtime = self._runtime
                view._lock = self._lock
                view._ll_heap_offset = offset
                if view.uses_ll:
                    view._bind_window(bound=bound)
                    bound.append(view)
                offset += length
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
