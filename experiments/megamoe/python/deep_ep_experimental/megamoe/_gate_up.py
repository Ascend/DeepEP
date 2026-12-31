# Copyright (c) 2026, Lu Lu

"""Shared training state. Native paths encode and decode in the fused kernel."""

import inspect

import torch


def shared_buffer(x, width, mode, limit):
    if mode == "mxfp8":
        size = x.shape[0] * width
        # Flat byte planes: Gate, Up, E8M0 scales, optional Gate high / Up low / Up high.
        return x.new_empty(2 * size + 2 * (size // 32) + (3 * (size // 8) if limit else 0), dtype=torch.uint8)
    # Even with "none", forward uses a temporary BF16 pair. Autograd drops it.
    return x.new_empty((2, x.shape[0], width))


def call_shared_forward(provider, x, w1, w2, save, limit):
    """External forward returns the original BF16 projections when saving."""
    args = (x, w1, w2, save)
    target = provider.forward if isinstance(provider, torch.nn.Module) else provider
    try:
        signature = inspect.signature(target)
    except (ValueError, TypeError):
        return provider(*args, limit) if limit else provider(*args)
    clamp_names = {"limit", "bound", "activation_clamp", "clamp", "swiglu_limit"}
    params = tuple(signature.parameters.values())
    for param in params:
        if param.kind == inspect.Parameter.KEYWORD_ONLY and param.name in clamp_names:
            return provider(*args, **{param.name: limit})
    try:
        signature.bind(*args)
    except TypeError:
        pass
    else:
        fifth = params[4] if len(params) > 4 else None
        if fifth is None or fifth.name not in clamp_names or fifth.kind == inspect.Parameter.VAR_KEYWORD:
            if not limit:
                return provider(*args)
            if not any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params[:5]):
                raise TypeError("shared_forward must accept a fifth clamp limit when activation_clamp is enabled")
    return provider(*args, limit)


def start_shared_forward(provider, x, w1, w2, save, limit):
    """Launch the framework branch before the routed kernel on the caller stream."""
    finish = call_shared_forward(provider, x, w1, w2, save, limit)
    if not callable(finish):
        raise TypeError("shared_forward must return a callable accepting no arguments")
    return finish


def finish_shared_forward(finish, out, width, mode, limit):
    """Join the framework result once. Only the backward state may be compressed."""
    sy, raw = finish()
    if (
        not isinstance(sy, torch.Tensor)
        or sy.device != out.device
        or sy.shape != out.shape
        or sy.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("shared_forward must return a BF16 or FP32 output [M, H] on the input device")
    saved = None
    if mode != "none":
        if (
            not isinstance(raw, torch.Tensor)
            or raw.dtype != torch.bfloat16
            or raw.device != out.device
            or raw.shape != (2, out.shape[0], width)
        ):
            raise ValueError("shared_forward must return pre-clamp BF16 Gate/Up [2, M, F] when saving")
        saved = pack_external(raw, limit) if mode == "mxfp8" else raw.contiguous()
    out.copy_((out.float() + sy.float()).to(out.dtype))
    return saved


def pack_external(raw, limit):
    """Bridge a framework forward to the same native byte layout."""
    from ._w8a8_autograd import _quantize

    q, scale = _quantize(raw)
    planes = [q.view(torch.uint8).reshape(-1), scale.view(torch.uint8).reshape(-1)]
    if limit:
        gate, up = raw.float().unbind()
        masks = torch.stack((gate > limit, up < -limit, up > limit))
        bits = torch.arange(8, dtype=torch.int32, device=raw.device)
        planes.append((masks.reshape(-1, 8).int() << bits).sum(-1, dtype=torch.int32).byte())
    return torch.cat(planes)


def callback_gate_up(saved, rows, limit):
    """Adapt compressed state for a framework backward using inclusive clamp."""
    if saved is None or saved.dtype != torch.uint8:
        return saved
    groups = saved.numel() // (78 if limit else 66)
    data = saved[: 64 * groups].view(torch.float8_e4m3fn).view(-1, 32)
    code = saved[64 * groups : 66 * groups].int()
    bits = torch.where(code == 0, 0x00400000, code * (1 << 23))
    scale = torch.where(code == 255, 0x7FC00000, bits).contiguous().view(torch.float32)
    z = (data.float() * scale[:, None]).bfloat16().view(2, rows, -1)
    if not limit:
        return z
    bits = torch.arange(8, dtype=torch.int32, device=saved.device)
    packed = saved[66 * groups :].int()[:, None].expand(-1, 8)
    masks = (packed >> bits) & 1
    high, low, upper = masks.bool().view(3, rows, -1).unbind()
    gate, up = z.float().unbind()
    gate = gate.clamp_max(limit).masked_fill(high, float("inf"))
    up = up.clamp(-limit, limit).masked_fill(low, -float("inf")).masked_fill(upper, float("inf"))
    return torch.stack((gate, up))
