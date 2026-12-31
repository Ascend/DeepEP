# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026

"""Autograd and per-call state for the W8A8 training path."""

from __future__ import annotations

from typing import NamedTuple

import torch

from .api import _routed_weight_layout


class PreparedW8A8Weight(NamedTuple):
    # A framework providing weights per phase can omit the unused direction.
    forward_pair: tuple[torch.Tensor, torch.Tensor] | None
    dgrad_pair: tuple[torch.Tensor, torch.Tensor] | None
    stream: torch.Stream
    ready: torch.Event
    # Raw routed [E,K,N] with [E,K/64,N,2] scales. Its shape alone looks like dgrad.
    forward_row_major: bool = False

    @classmethod
    @torch.no_grad()
    def from_block_mx(cls, data, scale):
        """Pack one contiguous 32x32 block-quantized matrix on the producer stream.

        The supplied pair can be in either storage order. Build its other
        direction once, without requantizing. Never use this for 1D scales.
        """
        if data.ndim != 3:
            raise ValueError("Expected [E,N,K] block-quantized values")
        e, n, k = data.shape
        if (
            min(e, n, k) <= 0
            or n % 64
            or k % 64
            or scale.shape != (e, n, k // 64, 2)
            or data.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.float8_e8m0fnu
            or scale.device != data.device
            or not data.is_contiguous()
            or not scale.is_contiguous()
        ):
            raise ValueError("Expected contiguous E4M3 values and 32x32 E8M0 block scales [E,N,K/64,2]")
        stream = torch.npu.current_stream(data.device)
        # The same scale is repeated for all 32 rows of a block. Transpose
        # the block grid, then expand along the new row dimension.
        grid = scale.view(torch.uint8).view(e, n // 32, 32, k // 32)[:, :, 0, :]
        expanded = grid.transpose(1, 2).unsqueeze(2).expand(-1, -1, 32, -1)
        scale_t = expanded.contiguous().view(e, k, n // 64, 2).view(scale.dtype)
        data_t = data.view(torch.uint8).transpose(1, 2).contiguous().view(data.dtype)
        return cls((data, scale), (data_t, scale_t), stream, stream.record_event())


class PreparedSharedW8A8Weights(NamedTuple):
    forward: tuple[torch.Tensor, ...]
    dgrad: tuple[torch.Tensor, ...]
    stream: torch.Stream
    ready: torch.Event


def _ordered_pairs(weights):
    """Accept either physical order of the two K-last MXFP8 matrices.

    Each scale belongs to its values, including for independent 1D quantization.
    Infer the order jointly: W1 alone is ambiguous when H == 2F. With a
    phase-specific provider either slot can be omitted.
    """
    w1, w2 = weights
    if w1.forward_row_major or w2.forward_row_major:
        # Recompute supplies a forward pair only for W1. Dgrad pairs stay K-last.
        if any(w.forward_row_major != (w.forward_pair is not None) for w in weights):
            raise ValueError("All supplied routed forward pairs must use the same layout")
        return weights
    if w2.forward_pair is not None and w1.forward_pair is not None:
        reverse, _ = _routed_weight_layout(w1.forward_pair[0], w2.forward_pair[0])
    elif w2.dgrad_pair is not None and w1.dgrad_pair is not None:
        dgrad_first, _ = _routed_weight_layout(w1.dgrad_pair[0], w2.dgrad_pair[0])
        reverse = not dgrad_first
    else:
        raise ValueError("Expected both W1 and W2 in at least one prepared direction")
    if not reverse:
        return weights
    return tuple(w._replace(forward_pair=w.dgrad_pair, dgrad_pair=w.forward_pair) for w in weights)


@torch.no_grad()
def prepare_shared_weights(w1, w2):
    if not all(isinstance(weight, PreparedW8A8Weight) for weight in (w1, w2)):
        raise TypeError("Expected two prepared W8A8 weights for the shared expert")
    from ._shared_training import fold_pairs

    w1, w2 = fold_pairs(_ordered_pairs((w1, w2)))
    if (w1.dgrad_pair is None) != (w2.dgrad_pair is None):
        raise ValueError("Provide both shared dgrad pairs or neither")
    if w2.forward_pair is not None:
        if w1.forward_pair is None:
            raise ValueError("Shared W2 forward requires W1 forward")
        w2_value = w2.forward_pair[0]
    elif w2.dgrad_pair is not None:
        # Backward only needs a forward W1 when recomputing Gate/Up.
        w2_value = w2.dgrad_pair[0]
    else:
        raise ValueError("Missing shared W2 operands")
    if w2_value.ndim != 3:
        raise ValueError("Expected a 3D shared W2 operand")
    _, h, f = w2_value.shape
    if w2.forward_pair is None or w2.forward_row_major:
        h, f = f, h
    if h == 0 or f == 0 or h % 64 or f % 64:
        raise ValueError("Shared H and F_shared must be positive multiples of 64")
    device = w2_value.device

    def validate_pair(pair, rows, width):
        value, scale = pair
        if (
            value.shape != (1, rows, width)
            or scale.shape != (1, rows, width // 64, 2)
            or value.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.float8_e8m0fnu
            or value.device != device
            or scale.device != device
            or not value.is_contiguous()
            or not scale.is_contiguous()
        ):
            raise ValueError("Invalid prepared shared MXFP8 values or scales")

    for weight, rows, width in ((w1, 2 * f, h), (w2, h, f)):
        if weight.forward_pair is None:
            continue
        if weight.forward_row_major:
            q, scale = weight.forward_pair
            if (
                q.shape != (1, width, rows)
                or scale.shape != (1, width // 64, rows, 2)
                or q.dtype != torch.float8_e4m3fn
                or scale.dtype != torch.float8_e8m0fnu
                or q.device != device
                or scale.device != device
                or not q.is_contiguous()
                or not scale.is_contiguous()
            ):
                raise ValueError("Invalid row-major shared MXFP8 pair")
        else:
            validate_pair(weight.forward_pair, rows, width)
    if w1.dgrad_pair is not None:
        validate_pair(w1.dgrad_pair, h, 2 * f)
        validate_pair(w2.dgrad_pair, f, h)
    stream = torch.npu.current_stream(device)
    for weight in (w1, w2):
        if stream != weight.stream:
            stream.wait_event(weight.ready)

    def native_pair(pair):
        value, scale = pair
        return value[0], scale[0].view(torch.uint8).flatten(1)

    def forward_planes(weight):
        q, scale = weight.forward_pair
        if weight.forward_row_major:
            return q[0], scale[0].view(torch.uint8)
        return native_pair(weight.forward_pair)

    forward = tuple(t for w in (w1, w2) if w.forward_pair is not None for t in forward_planes(w))
    if w1.dgrad_pair is None:
        return PreparedSharedW8A8Weights(forward, (), stream, stream.record_event())
    dgrad = (*native_pair(w1.dgrad_pair), *native_pair(w2.dgrad_pair))
    return PreparedSharedW8A8Weights(forward, dgrad, stream, stream.record_event())
