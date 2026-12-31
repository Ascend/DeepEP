# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Explicit host-side preflight, never a hidden scan in the kernel hot path."""

import math
import os
from deep_ep._store import StoreGroup


def check_routing(indices, weights, num_experts, num_topk, *, allow_mask=False, zero_mask=False):
    """Validate CPU lists obtained from the actual input tensors."""
    if len(indices) != len(weights):
        raise ValueError("Routing IDs and weights have different BS")
    for token, (ids, probs) in enumerate(zip(indices, weights)):
        if len(ids) != num_topk or len(probs) != num_topk:
            raise ValueError(f"token={token}: routing width must equal top-k={num_topk}")
        if allow_mask:
            if zero_mask and any(i == -1 and v != 0 for i, v in zip(ids, probs)):
                raise ValueError(f"token={token}: invalid routes require zero weight")
            probs = [v for i, v in zip(ids, probs) if i != -1]
            ids = [i for i in ids if type(i) is not int or i != -1]
        if any(type(expert) is not int or not 0 <= expert < num_experts for expert in ids):
            raise ValueError(f"token={token}: expert IDs must be in [0,{num_experts}); -1 masking is unsupported")
        if len(set(ids)) != len(ids):
            raise ValueError(f"token={token}: duplicate expert IDs are unsupported")
        if any(not math.isfinite(value) for value in probs):
            raise ValueError(f"token={token}: route weights must be finite")


def collective_check(group, stage, error, signature=None):
    if isinstance(group, StoreGroup):
        peers = group.all_gather((error, signature), f"check:{stage}")
    else:
        import torch.distributed as dist

        peers = [None] * dist.get_world_size(group)
        dist.all_gather_object(peers, (error, signature), group=group)
    failures = [f"rank={rank}: {value[0]}" for rank, value in enumerate(peers) if value[0]]
    if failures:
        raise ValueError(f"MegaMoE {stage} failed: " + "; ".join(failures))
    if any(value[1] != peers[0][1] for value in peers):
        raise ValueError(
            f"MegaMoE {stage}: ranks disagree: "
            + "; ".join(f"rank={rank}: {value[1]}" for rank, value in enumerate(peers))
        )


# 打点缓冲区按阶段、物理核、记录数排布。详细模式额外记录搬运和等待。
INT4_SHAPES = {"case3": (3840, 1280, 24), "case4": (4096, 1536, 40)}


def int4_trace_shape():
    """按创建打点张量时的选项决定记录数量，后续使用张量自身的形状。"""
    return (24 if os.getenv("DEEPEP_LIQUID_TRACE_DETAIL") == "1" else 12, 84, 192)


# 检查请求的 token 数是否符合缓冲区容量和设备支持的范围。
def check_int4_batch(bs, capacity):
    if type(bs) is not int or not 1 <= bs <= min(capacity, 512):
        raise ValueError(f"Expected integer BS in [1, 512] within capacity {capacity}, got {bs}")


# 在建立通信资源前核对 EP 规模、专家布局、TopK和矩阵形状。
def check_int4_config(group, experts, capacity, topk, hidden, intermediate):
    import torch.distributed as dist

    if not isinstance(group, dist.ProcessGroup) or dist.get_backend(group) != "hccl":
        raise ValueError("int8xint4 requires an HCCL ProcessGroup")
    if group.size() != 16 or topk != 8 or not 1 <= capacity <= 512:
        raise ValueError(f"Expected EP16, TopK=8, capacity in [1, 512], got {group.size()}, {topk}, {capacity}")
    if experts % 16 or (hidden, intermediate, experts // 16) not in INT4_SHAPES.values():
        raise ValueError(f"Expected case3 or case4, got H={hidden}, I={intermediate}, E={experts}")


# 核对一个张量的设备、数据类型和形状，提前报告不匹配的输入。
def _tensor(value, name, device, dtype, shape):
    import torch

    if not isinstance(value, torch.Tensor) or value.device != device or not value.is_contiguous():
        raise ValueError(f"{name} must be a contiguous tensor on {device}")
    if value.dtype not in dtype or tuple(value.shape) != shape:
        raise ValueError(f"{name} expected {dtype} {shape}, got {value.dtype} {tuple(value.shape)}")


def check_int4_forward(buf, data, scales, ids, probs, w1, w2, out, stats, timer, preflight):
    """校验当前输入行数和张量布局。捕获时只读主机元数据，避免设备同步。"""
    import torch
    from .weights import Int4Projection

    bs = data.size(0)
    check_int4_batch(bs, buf.num_max_tokens_per_rank)
    device = buf._device
    _tensor(ids, "topk_idx", device, (torch.int32, torch.int64), (bs, 8))
    _tensor(probs, "topk_weights", device, (torch.float32,), (bs, 8))
    _tensor(out, "out", device, (torch.bfloat16,), (bs, buf.hidden))
    _tensor(data, "x", device, (torch.bfloat16,) if scales is None else (torch.int8,), (bs, buf.hidden))
    inputs = [ids, probs, data]
    if scales is not None:
        _tensor(scales, "x_sf", device, (torch.float32,), (bs,))
        inputs.append(scales)
    if preflight:
        if scales is None:
            if not torch.isfinite(data).all().item():
                raise ValueError("x must be finite")
        elif (data == -128).any().item() or not (torch.isfinite(scales) & (scales > 0)).all().item():
            raise ValueError("Expected INT8 [-127,127] with finite positive FP32 scales")
        check_routing(ids.cpu().tolist(), probs.cpu().tolist(), buf.num_experts, 8, allow_mask=True, zero_mask=True)

    if not isinstance(w1, Int4Projection) or not isinstance(w2, Int4Projection):
        raise ValueError("Expected two G64 projections from transform_weights_for_mega_moe")
    local = buf.num_experts // 16
    for layer, n, k, gate in (
        (w1, 2 * buf.intermediate_hidden, buf.hidden, True),
        (w2, buf.hidden, buf.intermediate_hidden, False),
    ):
        shape = (local, n // 256, k // 256)
        _tensor(layer.tiles, "tiles", buf._device, (torch.uint8,), (*shape, 4, 256, 32))
        if layer.gate_up != gate:
            raise ValueError("INT4 gate/up layout mismatch")
        _tensor(layer.scales, "channel_scale", buf._device, (torch.float32,), (*shape[:2], 256))
        meta_shape = (*shape[:2], k // 64, 256, 2)
        _tensor(layer.params, "step/offset", buf._device, (torch.uint8,), meta_shape)
        _tensor(layer.smooth, "smooth", buf._device, (torch.float32,), (k,))
        if not layer.smooth_hash:
            raise ValueError("Expected a prepared Smooth identity")
        inputs.extend(layer.tensors())
    if stats is not None:
        _tensor(stats, "stats", buf._device, (torch.int32,), (local,))
    if timer is not None:
        if timer.ndim != 3 or timer.size(0) not in (12, 24):
            raise ValueError("Expected 12 or 24 timer stages")
        _tensor(timer, "timer", buf._device, (torch.int64,), (timer.size(0), 84, 192))
    if any(t.requires_grad for t in (*inputs, out)):
        raise ValueError("INT8xINT4 is inference-only")
    storage = {t.untyped_storage().data_ptr() for t in inputs}
    for dest in (out, stats, timer):
        if dest is not None:
            address = dest.untyped_storage().data_ptr()
            if address in storage:
                raise ValueError("Integer output, stats or timer overlap input or other output")
            storage.add(address)
    return bs
