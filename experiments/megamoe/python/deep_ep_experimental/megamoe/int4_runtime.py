"""Eager integer bring-up. The process group owns transport, the buffer owns input storage.

Host split lists and dynamic exchanges make this a diagnostic path outside ACLGraph.
"""

# This module also owns the public integer forward dispatcher. ``eager`` and
# ``grouped`` keep a simple host-visible implementation for diagnosis, while
# ``urma`` and ``static`` use the symmetric-memory plan in int4_urma.py.

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .int4_compute import expert_forward, quantize_rows, reduce_slots
from .int4_weights import Int4Weights, IntWeightSpec
from .int4_native import TRACE_DETAIL
from .validation import collective_check
from .int4_reference import check_integer_routing

if TYPE_CHECKING:
    from torch import Tensor


SHAPES = {"case3": (3840, 1280, 24), "case4": (4096, 1536, 40)}
SMALL_BATCHES = range(1, 11)
LARGE_BATCHES = range(448, 513)
# One replay, 12 stages, 28 Cube + 56 vector lanes. See liquid_trace.hpp.
TRACE_SHAPE = (24 if TRACE_DETAIL else 12, 84, 192)


# 检查请求的 token 数是否符合缓冲区容量和当前调度模式。
def check_batch(bs, capacity, *, schedule=None):
    if type(bs) is not int or not 1 <= bs <= min(capacity, 512):
        raise ValueError(f"Expected integer BS in [1, 512] within capacity {capacity}, got {bs}")
    # Static URMA supports partial tiles between the short and large batch ranges.
    if schedule != "static" and bs not in SMALL_BATCHES and bs not in LARGE_BATCHES:
        raise ValueError(f"Expected integer BS in [1, 10] or [448, 512] within capacity {capacity}, got {bs}")


# 在建立通信资源前核对 EP 规模、专家布局、TopK、矩阵形状和量化约定。
def check_config(group, experts, capacity, topk, hidden, intermediate, spec, schedule):
    import torch.distributed as dist

    if not isinstance(group, dist.ProcessGroup) or dist.get_backend(group) != "hccl":
        raise ValueError("int8xint4 requires an HCCL ProcessGroup")
    if group.size() != 16 or topk != 8 or not 1 <= capacity <= LARGE_BATCHES.stop - 1:
        raise ValueError(f"Expected EP16, TopK=8, capacity in [1, 512], got {group.size()}, {topk}, {capacity}")
    if experts % 16 or (hidden, intermediate, experts // 16) not in SHAPES.values():
        raise ValueError(f"Expected case3 or case4, got H={hidden}, I={intermediate}, E={experts}")
    if not isinstance(spec, tuple) or len(spec) != 2 or not all(isinstance(s, IntWeightSpec) for s in spec):
        raise TypeError("quant_spec must be the prepared integer weights.spec")
    if schedule not in ("eager", "grouped", "urma", "static"):
        raise ValueError(f"Expected integer schedule 'eager', 'grouped', 'urma' or 'static', got {schedule!r}")
    if schedule != "eager" and (not all(s.is_liquid for s in spec) or spec[0].group_k != spec[1].group_k):
        raise ValueError(f"The {schedule} schedule requires two LiquidQuant projections of the same group size")


class EagerRuntime:
    """Serialize submissions on the creating stream. Process group lifetime is caller-owned."""

    # 为当前流和分组规格建立即时执行上下文，保存后续计算共用的资源。
    def __init__(self, stream, schedule, group_k):
        self.kernels = None
        if schedule == "grouped":
            from .int4_native import LiquidKernels

            self.kernels = LiquidKernels(group_k=group_k)
        self.stream = stream
        self.closed = False

    # 拦截已关闭上下文上的调用，避免访问释放后的设备资源。
    def ensure_alive(self):
        if self.closed:
            raise RuntimeError("Integer SymmBuffer has been destroyed")

    # 结束即时执行上下文的生命周期，阻止后续任务继续使用该上下文。
    def close(self):
        if not self.closed:
            self.stream.synchronize()
            self.closed = True


@dataclass(frozen=True)
class Routes:
    slots: Tensor
    counts: Tensor

    # 根据 TopK 编号确定去往各卡和专家的行顺序，同时保存还原槽位顺序的索引。
    @classmethod
    def build(cls, ids, world, local):
        import torch

        flat = ids.flatten().long()
        valid = torch.where(flat >= 0)[0]
        experts = flat[valid]
        slots = valid[torch.argsort(experts, stable=True)]
        counts = torch.bincount(experts, minlength=world * local).reshape(world, local)
        return cls(slots, counts)


@dataclass(frozen=True)
class Exchange:
    send: list[int]
    receive: list[int]
    order: Tensor
    inverse: Tensor
    counts: list[int]

    # 交换各卡的发送行数，计算双向传输需要的分段长度。
    @classmethod
    def build(cls, outgoing, group, device):
        import torch
        import torch.distributed as dist

        remote = torch.empty_like(outgoing, device=device, dtype=torch.int32)
        dist.all_to_all_single(remote, outgoing.to(device=device, dtype=torch.int32), group=group)
        incoming = remote.cpu().long()
        local = incoming.shape[1]
        # Received rows are source-major, then expert-major within one source.
        experts = torch.arange(local).repeat(group.size()).repeat_interleave(incoming.flatten())
        order = torch.argsort(experts, stable=True)
        return cls(
            outgoing.sum(1).tolist(),
            incoming.sum(1).tolist(),
            order.to(device),
            torch.argsort(order).to(device),
            incoming.sum(0).tolist(),
        )

    # 按分段长度执行跨卡数据交换，回传时对调收发方向。
    def transfer(self, data, group, *, returning=False):
        import torch.distributed as dist

        send, recv = (self.receive, self.send) if returning else (self.send, self.receive)
        if returning:
            data = data.index_select(0, self.inverse)
        out = data.new_empty((sum(recv), *data.shape[1:]))
        dist.all_to_all_single(out, data.contiguous(), recv, send, group=group)
        return out if returning else out.index_select(0, self.order)


# 核对一个张量的设备、数据类型和形状，提前报告不匹配的输入。
def _tensor(value, name, device, dtype, shape):
    import torch

    if not isinstance(value, torch.Tensor) or value.device != device or not value.is_contiguous():
        raise ValueError(f"{name} must be a contiguous tensor on {device}")
    if value.dtype not in dtype or tuple(value.shape) != shape:
        raise ValueError(f"{name} expected {dtype} {shape}, got {value.dtype} {tuple(value.shape)}")


# 区分调用者提供的 BF16 输入与缓冲区内的 INT8 输入及行比例。
def _inputs(buf, bs, x):
    import torch

    capacity, hidden = buf.num_max_tokens_per_rank, buf.hidden
    check_batch(bs, capacity, schedule=buf.schedule)
    device = buf._device
    _tensor(buf.topk_idx, "topk_idx", device, (torch.int32, torch.int64), (capacity, 8))
    _tensor(buf.topk_weights, "topk_weights", device, (torch.float32,), (capacity, 8))
    if x is None:
        _tensor(buf.x, "x", device, (torch.int8,), (capacity, hidden))
        _tensor(buf.x_sf, "x_sf", device, (torch.float32,), (capacity,))
        if (buf.x[:bs] == -128).any().item() or not (torch.isfinite(buf.x_sf[:bs]) & (buf.x_sf[:bs] > 0)).all().item():
            raise ValueError("Expected INT8 [-127,127] with finite positive FP32 scales")
    else:
        _tensor(x, "x", device, (torch.bfloat16,), (bs, hidden))
        if not torch.isfinite(x).all().item():
            raise ValueError("x must be finite")
    ids = buf.topk_idx[:bs].cpu()
    check_integer_routing(ids.tolist(), buf.topk_weights[:bs].cpu().tolist(), buf.num_experts, 8)
    return ids


# 在前向启动前检查输入、输出和打点区，并校验图捕获期间所需资源。
def preflight(buf, bs, x, *, outputs=None, timer=None, capturing=False):
    import torch

    error = None
    smooth_signature = None
    try:
        buf._runtime.ensure_alive()
        if buf._session_backend != "urma" and torch.npu.current_stream(buf._device) != buf._runtime.stream:
            raise RuntimeError("Use the integer buffer on its creating stream")
        if capturing:
            if bs is None:
                raise ValueError("Prepare URMA before capture")
            ids = None
        else:
            ids = _inputs(buf, bs, x)
        if outputs is not None:
            y, weights, stats = outputs
            if buf._plan_bs != bs:
                raise ValueError(f"Call prepare({bs}) before integer execution")
            _tensor(y, "y", buf._device, (torch.bfloat16,), (bs, buf.hidden))
            local = buf.num_experts // buf.group.size()
            if not isinstance(weights, Int4Weights) or weights.spec != buf.quant_spec:
                raise ValueError("Expected prepared INT4 weights matching buffer.quant_spec")
            inputs = [buf.x, buf.x_sf, buf.topk_idx, buf.topk_weights]
            if x is not None:
                inputs.append(x)
            for layer, n, k, gate in (
                (weights.w1, 2 * buf.intermediate_hidden, buf.hidden, True),
                (weights.w2, buf.hidden, buf.intermediate_hidden, False),
            ):
                shape = (local, n // 256, k // 256)
                layout = (4, 256, 32) if layer.spec.group_k == 64 else (8, 16, 16, 16)
                _tensor(layer.tiles, "tiles", buf._device, (torch.uint8,), (*shape, *layout))
                if layer.gate_up != gate or (layer.zeros is None) != (layer.spec.zero_mode == "none"):
                    raise ValueError("INT4 projection layout or zero mode mismatch")
                if layer.spec.is_liquid:
                    _tensor(layer.scales, "channel_scale", buf._device, (torch.float32,), (*shape[:2], 256))
                    meta_shape = (*shape[:2], k // layer.spec.group_k, 256, 2)
                    _tensor(layer.params, "step/offset", buf._device, (torch.uint8,), meta_shape)
                    _tensor(layer.smooth, "smooth", buf._device, (torch.float32,), (k,))
                    if not layer.smooth_hash:
                        raise ValueError("Expected a prepared Smooth identity")
                else:
                    _tensor(layer.scales, "scales", buf._device, (torch.float32,), (*shape, 256))
                    if layer.params is not None or layer.smooth is not None:
                        raise ValueError("Unexpected LiquidQuant metadata")
                if layer.zeros is not None:
                    dtype = torch.int8 if layer.spec.encoding == "signed_group" else torch.uint8
                    _tensor(layer.zeros, "zeros", buf._device, (dtype,), (*shape, 256))
                inputs.extend(layer.tensors())
            smooth_signature = (weights.w1.smooth_hash, weights.w2.smooth_hash)
            if stats is not None:
                _tensor(stats, "stats", buf._device, (torch.int32,), (local,))
            if timer is not None:
                if not buf.timer_enabled:
                    raise ValueError("INT8xINT4 tracing requires schedule='static'")
                _tensor(timer, "timer", buf._device, (torch.int64,), TRACE_SHAPE)
            storage = {t.untyped_storage().data_ptr() for t in inputs}
            for dest in (y, stats, timer):
                if dest is not None:
                    address = dest.untyped_storage().data_ptr()
                    if address in storage:
                        raise ValueError("Integer output, stats or timer overlap input or other output")
                    storage.add(address)
            # Report JIT failures to all peers before launching any communication.
            if timer is not None and buf._runtime.trace_kernels is None:
                if capturing:
                    raise RuntimeError("Warm up with a timer before capturing the traced graph")
                from .int4_urma import UrmaKernels

                buf._runtime.trace_kernels = UrmaKernels(fused=True, trace=True, group_k=buf.quant_spec[0].group_k)
    except Exception as failure:
        if capturing:
            raise
        error = str(failure)
    if capturing:
        return
    collective_check(buf.group, "integer preflight", error, (bs, x is None, outputs is not None, smooth_signature))
    return ids


# 按每个专家的接收计数切分本卡激活，依次计算并拼接专家输出。
def _experts(q, sx, counts, weights):
    import torch

    result = torch.empty_like(q)
    scales = torch.empty_like(sx)
    start = 0
    for expert, count in enumerate(counts):
        end = start + count
        # Bound temporary activations even under extreme skew.
        for row in range(start, end, 256):
            span = slice(row, min(row + 256, end))
            result[span], scales[span] = expert_forward(q[span], sx[span], weights, expert)
        start = end
    return result, scales


# 执行 W4A8 对外前向入口，校验输入后按运行时选择 URMA 或分步执行，并将结果写入 y。
def int8_int4_mega_moe(y, weights, sym_buffer, *, x=None, cumulative_local_expert_recv_stats=None, timer=None):
    """EP16 forward. BF16 output is overwritten, stats accumulate once per call.

    For the static schedule, pass sym_buffer.allocate_timer() during warm-up and
    capture. Synchronize before reading the latest replay, and zero the timer
    before switching shapes or input modes. Omit it for the regular kernels.
    """
    import torch
    from .int4 import SymmBuffer

    buf = sym_buffer
    if not isinstance(buf, SymmBuffer) or buf.mma_type != "int8xint4":
        raise TypeError("Use SymmBuffer(mma_type='int8xint4') for integer MegaMoE")
    if buf._session_backend == "urma":
        from .int4_urma import forward

        with buf._lock, torch.no_grad():
            return forward(buf, y, weights, x, cumulative_local_expert_recv_stats, timer=timer)
    if buf._stream_is_capturing():
        raise RuntimeError("Integer eager execution requires host split lists and cannot run in ACLGraph")
    stats = cumulative_local_expert_recv_stats
    with buf._lock, torch.no_grad():
        bs = buf._plan_bs
        ids = preflight(buf, bs, x, outputs=(y, weights, stats), timer=timer)
        group, device = buf.group, buf._device
        routes = Routes.build(ids, group.size(), buf.num_experts // group.size())
        exchange = Exchange.build(routes.counts, group, device)
        kernels = buf._runtime.kernels
        quantize = kernels.quantize if kernels else quantize_rows
        q, sx = quantize(x, weights.w1.smooth) if x is not None else (buf.x[:bs], buf.x_sf[:bs])
        tokens = (routes.slots // buf.num_topk).to(device)
        rx_q = exchange.transfer(q.index_select(0, tokens), group)
        rx_s = exchange.transfer(sx.index_select(0, tokens), group)
        if kernels:
            ret_q, ret_s = kernels.experts(rx_q, rx_s, exchange.counts, weights, small=bs in SMALL_BATCHES)
        else:
            ret_q, ret_s = _experts(rx_q, rx_s, exchange.counts, weights)
        returned = exchange.transfer(ret_q, group, returning=True)
        scales = exchange.transfer(ret_s, group, returning=True)

        slots = routes.slots.to(device)
        rows = bs * buf.num_topk
        ordered = returned.new_zeros((rows, buf.hidden))
        ordered_scales = scales.new_zeros(rows)
        if slots.numel():
            ordered.index_copy_(0, slots, returned)
            ordered_scales.index_copy_(0, slots, scales)
        if kernels:
            kernels.reduce(ordered, ordered_scales, buf.topk_weights[:bs], y)
        else:
            output = reduce_slots(
                ordered.view(bs, buf.num_topk, buf.hidden),
                ordered_scales.view(bs, buf.num_topk),
                buf.topk_weights[:bs],
                round_bf16=weights.w2.params is not None,
            )
            y.copy_(output)
        if stats is not None:
            stats.add_(torch.tensor(exchange.counts, dtype=torch.int32, device=device))
        buf._last_integer_backend = f"hccl_{buf.schedule}"
