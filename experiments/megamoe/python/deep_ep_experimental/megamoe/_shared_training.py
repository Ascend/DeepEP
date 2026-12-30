# Copyright (c) 2026, DeepEP contributors
"""Training-only shared expert layouts. The kernel sees one concatenated FFN."""

import torch


def geometry(w1, w2):
    if not all(isinstance(w, torch.Tensor) and w.ndim == 3 for w in (w1, w2)):
        raise ValueError("Supply both rank-three shared weights")
    s, h, f = w2.shape
    legacy = w1.shape != (s, 2 * f, h)
    if legacy:
        h, f = f, h
        if w1.shape != (s, h, 2 * f):
            raise ValueError("Inconsistent shared Gate/Up and Down layouts")
    if not (1 <= s <= 8 and h > 0 and h % 64 == 0 and f > 0 and s * f % 64 == 0):
        raise ValueError("Require 1..8 shared experts and positive H and S*F aligned to 64")
    return s, h, f, legacy


def fold(w1, w2, layout=None):
    s, h, f, legacy = layout or geometry(w1, w2)
    if legacy:
        w1, w2 = w1.transpose(1, 2), w2.transpose(1, 2)
    if s == 1:
        return w1.contiguous(), w2.contiguous()
    return (
        w1.reshape(s, 2, f, h).transpose(0, 1).reshape(1, 2 * s * f, h).contiguous(),
        w2.transpose(0, 1).reshape(1, h, s * f).contiguous(),
    )


def unfold(dw1, dw2, layout):
    s, h, f, legacy = layout
    a = dw1.reshape(2, s, f, h).transpose(0, 1).reshape(s, 2 * f, h)
    b = dw2.reshape(h, s, f).transpose(0, 1)
    return (a.transpose(1, 2), b.transpose(1, 2)) if legacy else (a, b)


class _MasterViews(torch.autograd.Function):
    """Prepared operands hold the data. Only shape and autograd edges are needed here."""

    @staticmethod
    def forward(ctx, w1, w2, layout):
        ctx.layout = layout
        s, h, f, _ = layout
        return w1.view(1, 2 * s * f, h), w2.view(1, h, s * f)

    @staticmethod
    def backward(ctx, dw1, dw2):
        return *unfold(dw1, dw2, ctx.layout), None


def prepare(count, x, y, w1, w2, shared_x, shared_out, destinations, *, prepared=False, other=(), native_single=False):
    layout = geometry(w1, w2)
    s, h, f, legacy = layout
    if s != count:
        raise ValueError("Shared expert count must match num_shared_experts")
    separate = shared_x is not None or shared_out is not None
    sx = x if shared_x is None else shared_x
    if (
        not isinstance(sx, torch.Tensor)
        or sx.shape != (y.shape[0], h)
        or sx.dtype != torch.bfloat16
        or not sx.is_contiguous()
        or sx.device != y.device
    ):
        raise ValueError("Expected contiguous BF16 shared_x [M,H_shared] on the routed device")
    if separate and shared_out is None:
        shared_out = torch.empty_like(sx)
    if separate and (
        not isinstance(shared_out, torch.Tensor)
        or shared_out.shape != sx.shape
        or shared_out.dtype != sx.dtype
        or shared_out.device != sx.device
        or not shared_out.is_contiguous()
        or shared_out.requires_grad
    ):
        raise ValueError("Expected writable contiguous BF16 shared_out matching shared_x")
    targets = tuple(destinations) if isinstance(destinations, (list, tuple)) else ()
    used = [t for t in (x, sx, w1, w2, *other) if isinstance(t, torch.Tensor)]
    for t in (y, shared_out, *targets):
        if isinstance(t, torch.Tensor):
            if any(t.data_ptr() < u.data_ptr() + u.nbytes and u.data_ptr() < t.data_ptr() + t.nbytes for u in used):
                raise ValueError("Shared and routed outputs must not overlap inputs or each other")
            used.append(t)
    restore = None
    if s > 1 or (legacy and not native_single):
        if targets and len(targets) == 4:
            for t, w in zip(targets[2:], (w1, w2)):
                if (
                    not isinstance(t, torch.Tensor)
                    or t.shape != w.shape
                    or t.device != w.device
                    or t.requires_grad
                    or not t.is_contiguous()
                ):
                    raise ValueError("Expected shared gradient outputs in the original weight layout")
            restore = (targets[2:], layout)
            destinations = (*targets[:2], targets[2].new_empty((1, 2 * s * f, h)), targets[3].new_empty((1, h, s * f)))
        if prepared and w1.is_contiguous() and w2.is_contiguous():
            w1, w2 = _MasterViews.apply(w1, w2, layout)
        else:
            w1, w2 = fold(w1, w2, layout)
    extra = (sx if separate else None, shared_out, restore) if separate or restore else ()
    return w1, w2, destinations, extra


def restore_grads(restore, weights):
    if restore is not None:
        targets, layout = restore
        for dst, grad in zip(targets, unfold(*weights, layout)):
            dst.copy_(grad)


def fold_pairs(weights):
    """Reorder MX bytes and scales identically without requantizing."""
    a, b = weights
    pair = b.forward_pair if b.forward_pair is not None else b.dgrad_pair
    if pair is None or pair[0].ndim != 3 or pair[0].shape[0] == 1:
        return weights
    s = pair[0].shape[0]
    if not 1 <= s <= 8 or a.forward_row_major or b.forward_row_major:
        raise ValueError("Expected 1..8 canonical shared MX weight pairs")
    stream = torch.npu.current_stream(pair[0].device)

    def convert(w, first):
        if w.stream != stream:
            stream.wait_event(w.ready)

        def pack(src, transpose):
            if src is None:
                return None
            result = []
            for t in src:
                t.record_stream(stream)
                rows, cols = t.shape[1:3]
                tail = t.shape[3:]
                z = t.view(torch.uint8)
                if first and not transpose:
                    z = z.view(s, 2, rows // 2, cols, *tail).transpose(0, 1)
                    shape = (1, s * rows, cols, *tail)
                elif first:
                    z = z.view(s, rows, 2, cols // 2, *tail).transpose(0, 1).transpose(1, 2)
                    shape = (1, rows, s * cols, *tail)
                elif transpose:
                    shape = (1, s * rows, cols, *tail)
                else:
                    z = z.transpose(0, 1)
                    shape = (1, rows, s * cols, *tail)
                result.append(z.reshape(shape).contiguous().view(t.dtype))
            return tuple(result)

        return w._replace(
            forward_pair=pack(w.forward_pair, False),
            dgrad_pair=pack(w.dgrad_pair, True),
            stream=stream,
            ready=stream.record_event(),
        )

    return convert(a, True), convert(b, False)
