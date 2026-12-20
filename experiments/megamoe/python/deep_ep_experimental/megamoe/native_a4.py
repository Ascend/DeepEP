# Copyright (c) 2026, Lu Lu
"""EP64 FP4 routed projections and independent FP8 shared projections.

Adapted from lueelu/DeepEP #135 (ad4ef59d), ll_a8.py and ht_a4.py.
The registered HCCL window and CTP channels belong to this buffer.
"""

from __future__ import annotations

from deep_ep._native import npu_api
from .validation import collective_check


# Checked by the C++ static assertions in mega_moe_ht/mega_moe.hpp.
# The two activation views reserve 1024 rows, including when the public capacity is smaller.
# E448 has an extra local expert and a larger routing metadata table.
LL_LAYOUTS = {
    384: dict(
        capacity=478150656,
        combine=67257344,
        combine_bytes=2 * 1024 * 6 * 5120 * 2,
        x=229298176,
        x_sf=234541056,
        topk_idx=234704896,
        topk_weights=234754048,
        x_fp4=473931776,
        x_fp4_sf=476553216,
    ),
    448: dict(
        capacity=482344960,
        combine=67257344,
        combine_bytes=2 * 1024 * 6 * 5120 * 2,
        x=234019328,
        x_sf=239262208,
        topk_idx=239426048,
        topk_weights=239475200,
        x_fp4=478654976,
        x_fp4_sf=481276416,
    ),
}


def _pack(weight, scales, gate_up):
    """Build NZ with 32-byte K strips and [N-block, K/64, 256] scale pairs."""
    import torch

    experts, n, width = weight.shape
    w = weight.view(torch.uint8)
    sf = scales.view(torch.int16).reshape(experts, n, -1)
    if gate_up:
        # Each 256-column issue consumes its own 128 gate and 128 up channels.
        w = w.reshape(experts, 2, n // 256, 128, width).transpose(1, 2).contiguous()
        sf = sf.reshape(experts, 2, n // 256, 128, -1).transpose(1, 2).contiguous()
    w = w.reshape(experts, n // 256, 256, width // 32, 32).transpose(2, 3).contiguous()
    # Native FP4 consumes unmodified E8M0 exponents.
    sf = sf.reshape(experts, n // 256, 256, -1).transpose(2, 3).contiguous()
    return w, sf


class NativeProjection(tuple):
    """A pair of kernel-ready weight and scale tensors packed together."""


def prepare_projection(pair, shared, gate_up):
    import torch
    import torch_npu

    weight, scale = pair
    dtype = torch.float8_e4m3fn if shared else torch.uint8
    if weight.ndim != 3 or weight.dtype != dtype or scale.dtype != torch.float8_e8m0fnu:
        raise TypeError("Expected packed FP4 routed or FP8 shared weights with E8M0 scales")
    if weight.device.type != "npu" or scale.device != weight.device:
        raise ValueError("Move both projection tensors to the same NPU before preparing")
    # A contiguous [E,N,K/64,2] upload can have an NCHW label on torch_npu.
    if scale.ndim == 4 and scale.is_contiguous() and torch_npu.get_npu_format(scale) == 0:
        scale = torch_npu.npu_format_cast(scale.view(torch.uint8), 2).view(torch.float8_e8m0fnu)
    if any(not t.is_contiguous() or torch_npu.get_npu_format(t) != 2 for t in (weight, scale)):
        raise ValueError("A4W4 projections require contiguous ND tensors")
    e, n, width = weight.shape
    k = width if shared else 2 * width
    if e not in ((1,) if shared else (6, 7)) or (n, k) != ((4608, 5120) if gate_up else (5120, 2304)):
        raise ValueError("Expected EP64 Flash projections with H=5120, I=2304, E=384/448 and one shared expert")
    if tuple(scale.shape) not in ((e, n, k // 32), (e, n, k // 64, 2)):
        raise ValueError("A4W4 scales must have one E8M0 value per 32 logical channels")
    return NativeProjection(_pack(weight, scale, gate_up))


def _group_and_hosts(owner):
    import torch.distributed as dist

    from deep_ep._runtime import _host_boot_id
    from deep_ep._store import StoreGroup

    if not dist.is_initialized():
        raise RuntimeError("Initialize an EP64 HCCL ProcessGroup before constructing an LL buffer")
    store = isinstance(owner.group, StoreGroup)
    group = dist.group.WORLD if store else owner.group
    # StoreGroup and HCCL can have different rank orderings. Exchange the
    # mapping before any rank enters native window registration.
    local = (dist.get_rank(group), _host_boot_id(), str(dist.get_backend(group)), dist.get_world_size(group))
    if store:
        peers = owner.group.all_gather(local, "LL HCCL rank and host mapping")
    else:
        peers = [None] * owner.group.size()
        dist.all_gather_object(peers, local, group=group)
    if len(peers) != 64 or any(
        rank != i or not host or backend != "hccl" or size != 64 for i, (rank, host, backend, size) in enumerate(peers)
    ):
        raise ValueError("Native A4W4 requires matching EP64 HCCL ranks and a valid boot ID on every host")
    hosts = {}
    rank_hosts = [hosts.setdefault(host, len(hosts)) for _, host, _, _ in peers]
    return group, rank_hosts


class NativeA4Runtime:
    """Use a dedicated stream and a registered window, without an extra SHMEM heap."""

    def __init__(self, owner, ext, *, stream=None):
        import torch
        import torch.distributed as dist

        group, hosts = _group_and_hosts(owner)
        self.device = npu_api().current_device()
        self.rank = dist.get_rank(group)
        self.group = group
        self.stream = stream if stream is not None else npu_api().Stream(device=self.device)
        self.closed = False
        self.last_launched_backend = ""
        self.ext = ext
        layout = LL_LAYOUTS[owner.num_experts]
        self.capacity = layout["capacity"]
        comm = group._get_backend(owner._device).get_hccl_comm_name(self.rank)
        self.transport = ext.LlTransport(comm, self.rank, self.capacity, hosts)
        error = None
        try:
            buffer = self.transport.buffer
            # Both banks use a non-finite BF16 sentinel before the first peer writes.
            buffer.narrow(0, layout["combine"], layout["combine_bytes"]).fill_(255)
            self.counts = torch.empty(owner.num_experts // 64, dtype=torch.int32, device=owner._device)

            def view(key, dtype, width):
                rows = owner.num_max_tokens_per_rank
                return buffer.narrow(0, layout[key], rows * width * dtype.itemsize).view(dtype).reshape(rows, width)

            owner.x = view("x", torch.float8_e4m3fn, 5120)
            owner.x_sf = view("x_sf", torch.float8_e8m0fnu, 160)
            owner.x_fp4 = view("x_fp4", torch.uint8, 2560)
            owner.x_fp4_sf = view("x_fp4_sf", torch.float8_e8m0fnu, 160)
            owner.topk_idx = view("topk_idx", torch.int32, 6)
            owner.topk_weights = view("topk_weights", torch.float32, 6)
            self.views = {}
            for name in ("x", "x_sf", "x_fp4", "x_fp4_sf", "topk_idx", "topk_weights"):
                view = getattr(owner, name)
                self.views[name] = (view, view.data_ptr(), tuple(view.shape), view.dtype)
            npu_api().synchronize(self.device)
        except Exception as failure:
            error = str(failure) or type(failure).__name__
        collective_check(owner.group, "initialize EP64 A4W4 window", error)
        dist.barrier(group=group)

    def ensure_alive(self):
        if self.closed:
            raise RuntimeError("A4W4 buffer has been destroyed")
        if npu_api().current_device() != self.device:
            raise RuntimeError("Use the buffer on its creating NPU device")

    def validate_views(self, owner):
        self.ensure_alive()
        for name, (view, ptr, shape, dtype) in self.views.items():
            if (
                getattr(owner, name) is not view
                or view.data_ptr() != ptr
                or tuple(view.shape) != shape
                or view.dtype != dtype
                or not view.is_contiguous()
            ):
                raise ValueError(f"Populate the registered {name} view in place")

    def launch(self, owner, projections, out, stats, clamp):
        import torch

        self.validate_views(owner)
        if any(not isinstance(pair, NativeProjection) for pair in projections):
            raise ValueError("Prepare routed and shared A4W4 weights with layout='a4w4_nd'")
        weights = [item for pair in projections for item in pair]
        if any(w.device != owner._device for w in weights):
            raise ValueError("A4W4 weights must be on the buffer device")
        if (
            out.device != owner._device
            or out.dtype != torch.bfloat16
            or not out.is_contiguous()
            or out.ndim != 2
            or out.shape[1] != 5120
            or not 1 <= out.shape[0] <= owner.num_max_tokens_per_rank
        ):
            raise ValueError("Expected contiguous BF16 output [BS,5120] on the buffer device within capacity")
        if stats is not None and (
            stats.dtype != torch.int32
            or stats.device != owner._device
            or stats.shape != self.counts.shape
            or not stats.is_contiguous()
        ):
            raise ValueError("Expected contiguous local-expert int32 counts on the buffer device")
        if owner._stream_is_capturing():
            raise RuntimeError("Native A4W4 requires eager execution")
        inputs = {t.untyped_storage().data_ptr() for t in (*weights, self.transport.buffer)}
        if out.untyped_storage().data_ptr() in inputs or (
            stats is not None and stats.untyped_storage().data_ptr() in inputs | {out.untyped_storage().data_ptr()}
        ):
            raise ValueError("A4W4 output and cumulative counts must not alias inputs or each other")
        caller = npu_api().current_stream(self.device)
        self.stream.wait_stream(caller)
        with npu_api().stream(self.stream):
            self.ext.ll_a4_forward(self.transport, out.shape[0], weights, out, self.counts, None, clamp)
            self.last_launched_backend = "ll_a4w4"
            if stats is not None:
                stats.add_(self.counts)
                stats.record_stream(self.stream)
        caller.wait_stream(self.stream)

    def close(self):
        if self.closed:
            return
        import torch.distributed as dist

        self.ensure_alive()
        self.stream.synchronize()
        dist.barrier(group=self.group)
        self.views = self.transport = self.counts = self.group = None
        self.closed = True
