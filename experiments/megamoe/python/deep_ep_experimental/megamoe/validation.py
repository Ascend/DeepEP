# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Explicit host-side preflight, never a hidden scan in the kernel hot path."""

import math
from deep_ep._store import StoreGroup


def check_routing(indices, weights, num_experts, num_topk, *, allow_mask=False):
    """Validate CPU lists obtained from the actual input tensors."""
    if len(indices) != len(weights):
        raise ValueError("Routing IDs and weights have different BS")
    for token, (ids, probs) in enumerate(zip(indices, weights)):
        if len(ids) != num_topk or len(probs) != num_topk:
            raise ValueError(f"token={token}: routing width must equal top-k={num_topk}")
        if allow_mask:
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


def _validate_liquid_inputs(buf, bs: int, x=None, *, x_scale=None, check_values=True) -> None:
    from deep_ep._runtime import integer
    import torch

    capacity = buf.num_max_tokens_per_rank
    integer("BS", bs, 1, capacity)
    if x is not None and x_scale is None:
        raise ValueError("x override requires matching x_scale")
    scale = buf.x_sf if x_scale is None else x_scale
    for name, tensor, width, dtypes, max_rows in (
        ("topk_idx", buf.topk_idx, buf.num_topk, (torch.int32, torch.int64), capacity),
        ("topk_weights", buf.topk_weights, buf.num_topk, (torch.float32,), capacity),
        ("x", buf.x if x is None else x, buf.hidden, (torch.int8,), capacity if x is None else bs),
        ("x_scale", scale, 1, (torch.float32,), capacity),
    ):
        if (not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or tensor.shape[1] != width
                or not bs <= tensor.shape[0] <= max_rows or tensor.device != buf._device
                or tensor.dtype not in dtypes or not tensor.is_contiguous()):
            raise ValueError(f"{name} must be contiguous [{bs}..{max_rows},{width}] with dtype {dtypes} on {buf._device}")
    if not check_values:
        return
    if not torch.isfinite(scale[:bs]).all() or (scale[:bs] < 0).any():
        raise ValueError("x_scale must be finite and nonnegative")
    ids = buf.topk_idx[:bs].cpu().tolist()
    probs = buf.topk_weights[:bs].cpu().tolist()
    check_routing(ids, probs, buf.num_experts, buf.num_topk, allow_mask=True)
    for token, (row, weights) in enumerate(zip(ids, probs)):
        if any(expert == -1 and weight != 0 for expert, weight in zip(row, weights)):
            raise ValueError(f"token={token}: invalid routes require zero weight")


def _validate_weights_for_buffer(weights, buf, local_experts: int):
    from .weights import _PACKING_VERSION

    if weights.packing_version != _PACKING_VERSION:
        raise ValueError("Unsupported Liquid packing_version; regenerate weights with G64 nibble pairing")
    fields = weights.numpy_fields()
    if fields["w1_q"].shape[0] != local_experts or fields["w2_q4"].shape[0] != local_experts:
        raise ValueError("Weight local expert count differs from EP configuration")
    if fields["w1_q"].shape[1] != 2 * buf.intermediate_hidden or fields["w1_q"].shape[2] != buf.hidden // 2:
        raise ValueError("W1 shape differs from buffer H/I configuration")
    if fields["w2_q4"].shape[1:] != (buf.hidden, buf.intermediate_hidden // 2):
        raise ValueError("W2 shape differs from buffer H/I configuration")
    if weights.group_k != 64 or weights.mx_block != 32:
        raise ValueError("Only LQQ group_k=64 and MXFP4 block=32 are supported")
    if weights.w1_rotate_block not in (32, 64, 128, 256) or buf.hidden % weights.w1_rotate_block:
        raise ValueError("Invalid rotate_block for buffer hidden dimension")
    if getattr(buf, "rotate_block", None) is not None and buf.rotate_block != weights.w1_rotate_block:
        raise ValueError(
            f"Buffer rotate_block={buf.rotate_block} differs from weights rotate_block={weights.w1_rotate_block}"
        )
    if len(fields["smooth2"]) != buf.intermediate_hidden:
        raise ValueError("smooth2 length differs from intermediate_hidden")
