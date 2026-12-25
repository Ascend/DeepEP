"""Serial precision changes on a single DeepEP work stream."""

from .api import SymmBuffer, _MegaRuntime
from .validation import collective_check


class _View(SymmBuffer):
    _ll_view = True

    def destroy(self):
        raise RuntimeError("Destroy the mixed_ll owner, not an individual layer")


class MixedLL:
    """Share queue ownership, but keep disjoint inputs, completion epochs and workspaces."""

    def __init__(self, group, experts, capacity, topk, hidden, intermediate, shared, ranks_per_node, timeout):
        def layer(mma):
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
                route_weight_before_quant=peer,
            )

        self.a8w4 = layer("fp8xfp4")
        self.a4w4 = layer("fp4xfp4")
        self.a8w8 = layer("fp8xfp8")
        self._layers = (self.a8w4, self.a4w4, self.a8w8)
        self._lock = self.a8w4._lock
        sizes = tuple(view._mte_symm_bytes for view in self._layers)
        total = sum(sizes)
        valid = all(n > 0 and n % (2 << 20) == 0 for n in sizes) and total <= 1 << 30
        collective_check(group, "mixed partition", None if valid else f"Invalid symmetric sizes {sizes}", sizes)
        self._runtime = _MegaRuntime(group, total, timeout)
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

    def prepare(self, bs):
        for view in self._layers:
            view.prepare(bs)
        return self

    def destroy(self):
        with self._lock:
            if not self._runtime.closed:
                for view in reversed(self._layers):
                    view._clear_layer_resources()
                self._runtime.close()
