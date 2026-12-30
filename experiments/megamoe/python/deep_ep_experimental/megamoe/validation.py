# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Explicit host-side preflight, never a hidden scan in the kernel hot path."""

from ctypes import c_float
import math
import numbers

from ascend_deepep._store import StoreGroup


def training_clamp(value):
    """Use one FP32 limit in forward, callbacks, saved-state sizing and backward."""
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not 0 <= value <= 3.4028234663852886e38:
        raise ValueError("activation_clamp must be None or a finite nonnegative FP32 value")
    limit = c_float(value).value
    if value and not limit:
        raise ValueError("positive activation_clamp underflows FP32")
    return limit


def check_routing(indices, weights, num_experts, num_topk, *, allow_invalid=False):
    """Validate CPU lists obtained from the actual input tensors."""
    if len(indices) != len(weights):
        raise ValueError("Routing IDs and weights have different BS")
    for token, (ids, probs) in enumerate(zip(indices, weights)):
        if len(ids) != num_topk or len(probs) != num_topk:
            raise ValueError(f"token={token}: routing width must equal top-k={num_topk}")
        low = -1 if allow_invalid else 0
        if any(type(expert) is not int or not low <= expert < num_experts for expert in ids):
            raise ValueError(f"token={token}: expert IDs must be in [{low},{num_experts})")
        valid = [expert for expert in ids if expert >= 0]
        if len(set(valid)) != len(valid):
            raise ValueError(f"token={token}: duplicate expert IDs are unsupported")
        if any(not math.isfinite(value) for value in probs):
            raise ValueError(f"token={token}: route weights must be finite")
        if allow_invalid and any(expert == -1 and value != 0 for expert, value in zip(ids, probs)):
            raise ValueError(f"token={token}: invalid routes require zero weight")


def collective_check(group, stage, error, signature=None):
    return _collective_check(group, stage, error, signature, StoreGroup)


def _collective_check(group, stage, error, signature, store_type):
    if isinstance(group, store_type):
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


def resolve_weight_grad_dtype(weight_grad_dtype, weight_grad_out):
    import torch

    if weight_grad_dtype is None:
        bf16_destination = (
            isinstance(weight_grad_out, (tuple, list))
            and bool(weight_grad_out)
            and isinstance(weight_grad_out[0], torch.Tensor)
            and weight_grad_out[0].dtype == torch.bfloat16
        )
        weight_grad_dtype = torch.bfloat16 if bf16_destination else torch.float32
    if weight_grad_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("weight_grad_dtype must be torch.float32 or torch.bfloat16")
    return weight_grad_dtype


def validate_flexbal_outputs(inputs, y, stats, *, collect_ranges):
    """Check storage identity for y/stats and optionally retain spans for this call's dW check."""
    ranges = []

    def base(value):
        storage = value.untyped_storage()
        start = storage.data_ptr()
        if collect_ranges:
            ranges.append((start, start + storage.nbytes()))
        return start

    sources = {base(t) for t in inputs}
    output = base(y)
    if y.requires_grad or output in sources:
        raise ValueError("y must be separate storage without an existing autograd history")
    if stats is not None:
        addr = base(stats)
        if addr == output or addr in sources:
            raise ValueError("Cumulative stats must not alias inputs or output")
    return ranges


def _storage_range(value):
    storage = value.untyped_storage()
    start = storage.data_ptr()
    return start, start + storage.nbytes()


def validate_weight_grad_out(destinations, dtype, weights, inputs, allow_shared, *, input_ranges=()):
    import torch

    if destinations is None:
        return ()
    if not isinstance(destinations, (tuple, list)) or (
        len(destinations) != 2 and not (allow_shared and len(destinations) == 4)
    ):
        raise ValueError(
            "weight_grad_out must contain the routed dW pair, optionally followed by the fused shared dW pair"
        )
    # Inputs occupy their entire storage. Disjoint dW views may share a slab.
    ranges = list(input_ranges)
    for value in inputs:
        ranges.append(_storage_range(value))
    for grad, weight in zip(destinations, weights):
        if (
            not isinstance(grad, torch.Tensor)
            or grad.shape != weight.shape
            or grad.device != weight.device
            or grad.dtype != dtype
            or not grad.is_contiguous()
            or grad.requires_grad
        ):
            raise ValueError("Each weight_grad_out tensor must match the weight shape, device and requested dW dtype")
        start = grad.data_ptr()
        end = start + grad.numel() * grad.element_size()
        if any(start < other_end and other_start < end for other_start, other_end in ranges):
            raise ValueError("weight_grad_out tensors must not overlap inputs, y or each other")
        ranges.append((start, end))
    return tuple(destinations)
