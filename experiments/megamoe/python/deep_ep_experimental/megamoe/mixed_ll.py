"""Serial precision changes on a single DeepEP work stream."""

from deep_ep._runtime import integer
from . import api
from .validation import collective_check


class _View(api.SymmBuffer):
    _ll_view = True

    def prepare(self, bs, *, reuse_ll=False):
        if self._prepared_protocol is not None and not self._prepared_protocol.all_equal:
            raise ValueError("Use owner.prepare on all ranks to change a variable-size mixed session")
        return super().prepare(bs, reuse_ll=reuse_ll)

    def destroy(self):
        raise RuntimeError("Destroy the mixed_ll owner, not an individual layer")


class MixedLL:
    """Share queue ownership, but keep disjoint inputs, completion epochs and workspaces."""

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
    ):
        supported = {"a8w4": "fp8xfp4", "a4w4": "fp4xfp4", "a8w8": "fp8xfp8"}
        error = None
        selected = ()
        if (
            not isinstance(modes, (list, tuple))
            or not modes
            or not all(isinstance(name, str) and name in supported for name in modes)
            or len(set(modes)) != len(modes)
        ):
            error = "modes must contain unique names from a8w4, a4w4, a8w8"
        elif type(route_weight_before_quant) is not bool or (
            variable_token_counts is not None and type(variable_token_counts) is not bool
        ):
            error = "Expected bool route_weight_before_quant and bool or None variable_token_counts"
        else:
            selected = tuple(name for name in supported if name in modes)
        # A different subset would change the sequence of construction collectives.
        collective_check(group, "mixed modes", error, selected)

        def layer(name):
            if name not in selected:
                return None
            mma = supported[name]
            peer = mma != "fp8xfp8"
            return _View(
                group,
                experts,
                capacity,
                topk,
                hidden,
                intermediate,
                shared if peer else 0,
                mma,
                ranks_per_node=ranks_per_node,
                timeout=timeout,
                variable_token_counts=variable_token_counts if peer else False,
                route_weight_before_quant=route_weight_before_quant if peer else False,
            )

        self.a8w4 = layer("a8w4")
        self.a4w4 = layer("a4w4")
        self.a8w8 = layer("a8w8")
        self._layers = tuple(getattr(self, name) for name in selected)
        self._lock = self._layers[0]._lock
        sizes = tuple(view._mte_symm_bytes for view in self._layers)
        total = sum(sizes)
        valid = all(n > 0 and n % (2 << 20) == 0 for n in sizes) and total <= 1 << 30
        collective_check(group, "mixed partition", None if valid else f"Invalid symmetric sizes {sizes}", sizes)
        self._runtime = api._MegaRuntime(group, total, timeout)
        offset = 0
        bound = []
        try:
            for view, length in zip(self._layers, sizes):
                view._runtime = self._runtime
                view._lock = self._lock
                view._ll_heap_offset = offset
                if view.uses_ll:
                    view._bind_window(other=bound[0]._registered if bound else None)
                    bound.append(view)
                offset += length
        except BaseException:
            # The failed view closed its local partial registration. Only
            # committed views are common to every rank; no forward has run.
            for view in reversed(bound):
                view._unbind_window(unused=True)
            self._runtime.close()
            raise

    @property
    def symmetric_buffer_bytes(self):
        return self._runtime.native.capacity

    def prepare(self, bs, *, reuse_ll=False):
        """Collectively prewarm the selected views and publish their plans together.

        Warmed variable W4 LL views take the new local BS directly from y.
        An unequal prepare disables A8W8 until an equal prepare succeeds.
        Set reuse_ll only when all LL views keep their input storage, weight
        layout and epilogue. Every rank must have warmed up these views.
        """
        with self._lock:
            runtime = self._runtime
            first = self._layers[0]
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
            if first.variable_token_counts:
                ready = reuse_ll is True and all(v._agreed_ll is True for v in self._layers if v.uses_ll)
                prepared, keep_ll = first._negotiate_protocol(error, bs, ready)
            else:
                collective_check(group, "mixed prepare", error, bs)

            # A8W8 has no variable-count protocol. Block its old plan until
            # an equal-size prepare, without constructing a ragged A8W8 plan.
            candidates = {}
            try:
                npu = api.npu_api()
                runtime.stream.wait_stream(npu.current_stream(runtime.device))
                with npu.stream(runtime.stream):
                    for view in self._layers:
                        if view is self.a8w8 and prepared is not None and not prepared.all_equal:
                            continue
                        candidates[view] = view._prepare(
                            bs, collective=True, prepared=None if view is self.a8w8 else prepared
                        )
            except Exception as failure:
                error = str(failure)
            collective_check(group, "mixed prepare complete", error)
            for view in self._layers:
                # Only an unequal W4 batch blocks the fixed-count A8W8 view.
                state = None if view is self.a8w8 and view in candidates else prepared
                view._commit_prepared(candidates.get(view), state, keep_ll)
        return self

    def destroy(self):
        with self._lock:
            if not self._runtime.closed:
                for view in reversed(self._layers):
                    view._clear_layer_resources()
                self._runtime.close()
