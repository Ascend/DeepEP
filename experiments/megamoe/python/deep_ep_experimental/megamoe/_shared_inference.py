# Copyright (c) 2026, DeepEP contributors
"""Pack local experts for the fused W8A8 inference entry."""

from .api import _pair, _routed_weight_layout


def _scale(t, shape, device):
    import torch

    if (
        not isinstance(t, torch.Tensor)
        or t.dtype not in (torch.float8_e8m0fnu, torch.uint8)
        or t.device != device
        or t.requires_grad
        or not t.is_contiguous()
        or t.shape not in (shape, (*shape[:-1], shape[-1] // 2, 2))
    ):
        raise ValueError(f"Expected contiguous shared E8M0 scales with shape {shape} or paired last axis")
    return t.view(torch.uint8).view(shape)


def prepare(buffer, data, scales, first, second, shared_x, shared_out, other):
    """Return one canonical FFN, optional MX planes and optional separate I/O."""
    import torch

    mx = buffer.shared_precision == "mxfp8"
    packed = isinstance(first, tuple) or isinstance(second, tuple)
    if packed:
        if not mx:
            raise ValueError("Prequantized shared weights require shared_precision='mxfp8'")
        first, s1 = _pair(first, "shared_l1_weights")
        second, s2 = _pair(second, "shared_l2_weights")
    if not isinstance(first, torch.Tensor) or not isinstance(second, torch.Tensor):
        raise TypeError("Expected two shared weight tensors or two MXFP8 pairs")
    legacy, layout = _routed_weight_layout(first, second)
    count, h, f = layout
    if count != buffer.num_shared_experts or not 1 <= count <= 8 or not h or not f or h % 64 or f % 64:
        raise ValueError("Expected 1..8 shared experts matching the buffer and H, F aligned to 64")
    # Match SharedBF16Launch before packing weights or allocating Gate/Up.
    m, width = data.shape[0], count * f
    if max(2 * m * width, 2 * h * width, m * h) >= 1 << 32:
        raise ValueError("Shared projection exceeds the 32-bit element range")
    dtype = torch.float8_e4m3fn if packed else torch.bfloat16
    for w in (first, second):
        if w.device != data.device or w.dtype != dtype or w.requires_grad:
            raise ValueError("Shared weights must match the input device and inference precision")

    separate = shared_x is not None or shared_out is not None
    x, sf = data, scales
    if shared_x is not None:
        x, sf = _pair(shared_x, "shared_x") if isinstance(shared_x, tuple) else (shared_x, None)
    if sf is not None and not mx:
        raise ValueError("Pass original BF16 shared_x for the BF16 shared expert")
    shape = (data.shape[0], h)
    if (
        not isinstance(x, torch.Tensor)
        or x.shape != shape
        or x.device != data.device
        or x.dtype != (torch.bfloat16 if sf is None else torch.float8_e4m3fn)
        or not x.is_contiguous()
        or x.requires_grad
    ):
        raise ValueError("Supply contiguous shared_x [M,H_shared] on the routed device")
    if separate and shared_out is None:
        shared_out = torch.empty_like(x, dtype=torch.bfloat16)
    if separate and (
        not isinstance(shared_out, torch.Tensor)
        or shared_out.shape != shape
        or shared_out.device != data.device
        or shared_out.dtype != torch.bfloat16
        or shared_out.requires_grad
        or not shared_out.is_contiguous()
    ):
        raise ValueError("Expected writable BF16 shared_out [M,H_shared] on the routed device")

    sx = () if sf is None else (x, _scale(sf, (shape[0], h // 32), data.device))
    if packed:
        s1 = _scale(s1, (count, 2 * f, h // 32), data.device)
        s2 = _scale(s2, (count, h, f // 32), data.device)
    # Validate against the original storage, before folding can hide aliases.
    out, stats, *inputs = other
    inputs.extend((x, sf, first, second))
    if packed:
        inputs.extend((s1, s2))
    for dst in (out, stats, shared_out):
        if dst is not None:
            addr = dst.untyped_storage().data_ptr()
            if any(t is not None and t.untyped_storage().data_ptr() == addr for t in inputs):
                raise ValueError("Shared outputs must not overlap inputs or each other")
            inputs.append(dst)

    if legacy or count > 1:
        from ._shared_training import fold

        # Legacy data is transposed, scales always use logical [N,K/32].
        if packed:
            first, second = fold(first.view(torch.uint8), second.view(torch.uint8), (*layout, legacy))
            first, second = first.view(dtype), second.view(dtype)
        else:
            first, second = fold(first, second, (*layout, legacy))
    planes = ()
    if packed:
        s1 = s1.view(count, 2, f, h // 32).transpose(0, 1).reshape(2 * count * f, h // 32)
        s2 = s2.transpose(0, 1).reshape(h, count * f // 32)
        planes = (first[0], s1, second[0], s2)
    return (first, second, None, None), planes, sx, (x, shared_out) if separate else ()
