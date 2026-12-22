# Copyright (c) 2026, Lu Lu
"""Serial A8W4, A4W4 and A8W8 layers on one EP64 process group.

Adapted from lueelu/DeepEP #135, with this branch's Wave A8W4 backend.
"""

import threading

from deep_ep._runtime import warn_unclosed
from . import api
from .native_a4 import NativeA4Runtime
from .validation import collective_check


class _LayerBuffer(api.SymmBuffer):
    _mixed_view = True

    @property
    def routed_mode(self):
        return {"fp8xfp4": "a8w4", "fp4xfp4": "a4w4", "fp8xfp8": "a8w8"}[self.mma_type]

    @property
    def _a4_runtime(self):
        return self._registered

    def destroy(self):
        raise RuntimeError("Call destroy() on the mixed_ll owner, not on a single layer")

    def __del__(self):
        # Only the owner is responsible for collective teardown.
        pass


class MixedLL:
    """Keep independent input views, routing counters and plan caches for each precision."""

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
        a8w4_route_weight_before_quant,
    ):
        shape = group, experts, capacity, topk, hidden, intermediate
        options = dict(ranks_per_node=ranks_per_node, timeout=timeout)
        # SymmBuffer checks the fixed Flash shape, HCCL group and extension
        # capabilities collectively before any device resource registration.
        self.a4w4 = _LayerBuffer(*shape, shared, "fp4xfp4", route_weight_before_quant=True, **options)
        self.a8w4 = _LayerBuffer(
            *shape, shared, "fp8xfp4", route_weight_before_quant=a8w4_route_weight_before_quant, **options
        )
        self.a8w8 = _LayerBuffer(*shape, 0, "fp8xfp8", **options)
        self._layers = self.a8w4, self.a4w4, self.a8w8
        # A4W4 owns a separate registered HCCL window. Only the two FP8
        # activation paths partition the SHMEM heap, each starting at epoch zero.
        sizes = self.a8w4._mte_symm_bytes, self.a8w8._mte_symm_bytes
        total = sum(sizes)
        error = None
        if any(layer._urma_capable for layer in self._layers):
            error = "Mixed EP64 requires MTE execution plans for FP8 activations"
        elif any(n <= 0 or n % (2 << 20) for n in sizes) or total > 1 << 30:
            error = f"Invalid mixed EP64 SHMEM partitions {sizes}"
        collective_check(group, "mixed EP64 partitions", error, sizes)
        self.a8w8._heap_offset = sizes[0]
        self._lock = threading.RLock()
        # The A8W4 plan can additionally use UDMA for Combine. Match the
        # standalone resource policy while keeping A8W8 on its MTE plan.
        backend = "urma" if self.a8w4._flash_peer_combine else "mte"
        self._runtime = api._MegaRuntime(group, total, timeout, backend=backend)
        try:
            for layer in self._layers:
                layer._runtime = self._runtime
                layer._lock = self._lock
            self.a4w4._registered = NativeA4Runtime(self.a4w4, api._extension(), stream=self._runtime.stream)
        except BaseException:
            self._runtime.close()
            raise

    @property
    def symmetric_buffer_bytes(self):
        """Total symmetric memory, counting each SHMEM partition and the HCCL window once."""
        return self._runtime.native.capacity + self.a4w4.symmetric_buffer_bytes

    def prepare(self, bs):
        """Collectively cache one batch size for all three layer views."""
        with self._lock:
            self._runtime.ensure_alive()
            for layer in self._layers:
                layer.prepare(bs)
        return self

    def destroy(self):
        """Drain the shared stream before releasing the window, plans and session."""
        with self._lock:
            if self._runtime.closed:
                return
            self._runtime.ensure_alive()
            self.a4w4._registered.close()
            for layer in self._layers:
                layer._release_plans()
            self._runtime.close()
            for layer in self._layers:
                layer._clear_inputs()

    def __del__(self):
        warn_unclosed(self)
