"""EP16 静态执行计划的配置检查、输入校验和前向入口。"""

from .int4_weights import Int4Weights, IntWeightSpec
from .int4_native import TRACE_DETAIL
from .validation import collective_check
from .int4_reference import check_integer_routing


SHAPES = {"case3": (3840, 1280, 24), "case4": (4096, 1536, 40)}
# One replay, 12 stages, 28 Cube + 56 vector lanes. See liquid_trace.hpp.
TRACE_SHAPE = (24 if TRACE_DETAIL else 12, 84, 192)


# 检查请求的 token 数是否符合缓冲区容量和设备支持的范围。
def check_batch(bs, capacity):
    if type(bs) is not int or not 1 <= bs <= min(capacity, 512):
        raise ValueError(f"Expected integer BS in [1, 512] within capacity {capacity}, got {bs}")


# 在建立通信资源前核对 EP 规模、专家布局、TopK、矩阵形状和量化约定。
def check_config(group, experts, capacity, topk, hidden, intermediate, spec, schedule):
    import torch.distributed as dist

    if not isinstance(group, dist.ProcessGroup) or dist.get_backend(group) != "hccl":
        raise ValueError("int8xint4 requires an HCCL ProcessGroup")
    if group.size() != 16 or topk != 8 or not 1 <= capacity <= 512:
        raise ValueError(f"Expected EP16, TopK=8, capacity in [1, 512], got {group.size()}, {topk}, {capacity}")
    if experts % 16 or (hidden, intermediate, experts // 16) not in SHAPES.values():
        raise ValueError(f"Expected case3 or case4, got H={hidden}, I={intermediate}, E={experts}")
    if not isinstance(spec, tuple) or len(spec) != 2 or not all(isinstance(s, IntWeightSpec) for s in spec):
        raise TypeError("quant_spec must be the prepared integer weights.spec")
    if schedule != "static":
        raise ValueError(f"INT8xINT4 only supports schedule='static', got {schedule!r}")
    if not all(s.is_liquid for s in spec) or spec[0].group_k != spec[1].group_k:
        raise ValueError("INT8xINT4 requires two LiquidQuant projections of the same group size")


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
    check_batch(bs, capacity)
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


# 在前向启动前检查输入、输出和打点区，并校验图捕获期间所需资源。
def preflight(buf, bs, x, *, outputs=None, timer=None, capturing=False):
    import torch

    error = None
    smooth_signature = None
    try:
        buf._runtime.ensure_alive()
        if capturing:
            if bs is None:
                raise ValueError("Prepare URMA before capture")
        else:
            _inputs(buf, bs, x)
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
                if layer.gate_up != gate or layer.zeros is not None:
                    raise ValueError("INT4 projection layout or zero mode mismatch")
                _tensor(layer.scales, "channel_scale", buf._device, (torch.float32,), (*shape[:2], 256))
                meta_shape = (*shape[:2], k // layer.spec.group_k, 256, 2)
                _tensor(layer.params, "step/offset", buf._device, (torch.uint8,), meta_shape)
                _tensor(layer.smooth, "smooth", buf._device, (torch.float32,), (k,))
                if not layer.smooth_hash:
                    raise ValueError("Expected a prepared Smooth identity")
                inputs.extend(layer.tensors())
            smooth_signature = (weights.w1.smooth_hash, weights.w2.smooth_hash)
            if stats is not None:
                _tensor(stats, "stats", buf._device, (torch.int32,), (local,))
            if timer is not None:
                _tensor(timer, "timer", buf._device, (torch.int64,), TRACE_SHAPE)
            storage = {t.untyped_storage().data_ptr() for t in inputs}
            for dest in (y, stats, timer):
                if dest is not None:
                    address = dest.untyped_storage().data_ptr()
                    if address in storage:
                        raise ValueError("Integer output, stats or timer overlap input or other output")
                    storage.add(address)
            # Report JIT failures to all peers before launching any communication.
            if x is None and buf._plan.fixpipe != "0":
                if not capturing:
                    buf._plan.prepare_fixpipe(weights, trace=timer is not None)
            elif timer is not None and buf._runtime.trace_kernels is None:
                if capturing:
                    raise RuntimeError("Warm up with a timer before capturing the traced graph")
                from .int4_urma import UrmaKernels

                buf._runtime.trace_kernels = UrmaKernels(trace=True, group_k=buf.quant_spec[0].group_k)
    except Exception as failure:
        if capturing:
            raise
        error = str(failure)
    if capturing:
        return
    collective_check(buf.group, "integer preflight", error, (bs, x is None, outputs is not None, smooth_signature))


# 普通调用和图捕获都交给同一份静态执行计划。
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
    from .int4_urma import forward

    with buf._lock, torch.no_grad():
        return forward(buf, y, weights, x, cumulative_local_expert_recv_stats, timer=timer)
