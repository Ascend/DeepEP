# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026

"""Unified W8A8 training hooks, weight preparation, and Native autograd path."""

from __future__ import annotations

import sys

from ._prepared_w8a8 import (
    PreparedSharedW8A8Weights,
    PreparedW8A8Weight,
    _ordered_pairs as _ordered_pairs,
    prepare_shared_weights as prepare_shared_weights,
)

import torch
from torch.autograd.function import once_differentiable

from .api import _extension as _extension, _routed_weight_layout
from ._gate_up import (
    callback_gate_up as callback_gate_up,
    finish_shared_forward as finish_shared_forward,
    shared_buffer as shared_buffer,
    start_shared_forward as start_shared_forward,
)
from .validation import (
    resolve_weight_grad_dtype as resolve_weight_grad_dtype,
    training_clamp as training_clamp,
    validate_flexbal_outputs,
    validate_weight_grad_out as _validate_weight_grad_out,
)
from ._w8a8_training import (
    TrainingOps,
    _check_routed_forward_pair,
    _shared_backward_pairs as _shared_backward_pairs,
)

_training = TrainingOps(sys.modules[__name__], native=True)
_quantize = _training._quantize
_block_quant = _training._block_quant
_shared_matmul = _training._shared_matmul
_saved_gate_up_planes = _training._saved_gate_up_planes
_validate_rebuilt_dispatch = _training._validate_rebuilt_dispatch
validate_inputs = _training.validate_inputs
_weight_directions = _training._weight_directions
_shared_operand = _training._shared_operand
_canonical_shared_weights = _training._canonical_shared_weights
_shared_weight_operand = _training._shared_weight_operand
_shared_w1_transposed = _training._shared_w1_transposed
shared_expert_backward = _training.shared_expert_backward
enqueue_shared_backward = _training.enqueue_shared_backward
enqueue_shared_forward = _training.enqueue_shared_forward
_provided_weights = _training._provided_weights
_shared_forward_inputs = _training._shared_forward_inputs
validate_shared = _training.validate_shared


class _RegisteredW8A8Weight(PreparedW8A8Weight):
    """PreparedW8A8Weight tagged with its registered SymmBuffer slot and epoch."""

    def __new__(
        cls, forward_pair, dgrad_pair, stream, ready, forward_row_major=False, *, sym_slot: int, sym_epoch: int
    ):
        instance = super().__new__(cls, forward_pair, dgrad_pair, stream, ready, forward_row_major)
        instance._sym_slot = sym_slot
        instance._sym_epoch = sym_epoch
        return instance

    def _replace(self, **kwargs):
        updated = super()._replace(**kwargs)
        return _RegisteredW8A8Weight(*updated, sym_slot=self._sym_slot, sym_epoch=self._sym_epoch)


def _copy_registered_blocks(weight, group_size, original, transposed):
    """Quantize consecutive, 64-aligned experts without merging their matrix axes on write."""
    experts, rows, cols = weight.shape
    for start in range(0, experts, group_size):
        end = min(start + group_size, experts)
        count = end - start
        q, scale, scale_t = _block_quant(weight[start:end].view(count * rows, cols))
        values = q.view(torch.uint8).view(count, rows, cols)
        if original is not None:
            original[0][start:end].view(torch.uint8).copy_(values)
            original[1][start:end].view(torch.uint8).copy_(scale.view(torch.uint8).view(count, rows, cols // 64, 2))
        if transposed is not None:
            transposed[0][start:end].view(torch.uint8).copy_(values.transpose(1, 2))
            transposed[1][start:end].view(torch.uint8).copy_(
                scale_t.view(torch.uint8).view(count, rows // 64, cols, 2).transpose(1, 2)
            )
        del values, q, scale, scale_t


@torch.no_grad()
def _prepare_local_weight(weight, stream, weight_quant, legacy, *, allocate=None, need_forward, need_dgrad):
    return _training._prepare_local_weight(
        weight,
        stream,
        weight_quant,
        legacy,
        allocate=allocate,
        need_forward=need_forward,
        need_dgrad=need_dgrad,
    )


def prepare_weights(w1, w2, weight_quant, *, allocate=None, phase="both"):
    if allocate is None:
        return _training.prepare_weights(w1, w2, weight_quant, phase=phase)
    # Use _prepare_local_weight directly with the symmetric slot allocator.
    if weight_quant not in ("2d", "1d"):
        raise ValueError("weight_quant must be '2d' or '1d'")
    if phase not in ("both", "forward", "backward", "backward_recompute"):
        raise ValueError("phase must be 'both', 'forward', 'backward' or 'backward_recompute'")
    if w1.device != w2.device or any(
        w.ndim != 3
        or not w.shape[0]
        or w.dtype not in (torch.bfloat16, torch.float32)
        or any(size == 0 or size % 64 for size in w.shape[-2:])
        for w in (w1, w2)
    ):
        raise ValueError("Expected local BF16 or FP32 expert weights with 64-aligned matrix dimensions")
    legacy, _ = _routed_weight_layout(w1, w2)
    stream = torch.npu.current_stream(w1.device)
    return tuple(
        _prepare_local_weight(
            w,
            stream,
            weight_quant,
            legacy,
            allocate=allocate,
            need_forward=phase in ("both", "forward") or (phase == "backward_recompute" and index == 0),
            need_dgrad=phase != "forward",
        )
        for index, w in enumerate((w1, w2))
    )


def _pack_shared_dgrad(q1, st1, q2, st2):
    rows, hidden = q1.shape
    w1 = q1.view(torch.uint8).view(2, rows // 2, hidden).transpose(1, 2).contiguous()
    s1 = st1.view(torch.uint8).reshape(2, -1, hidden, 2).transpose(1, 2).contiguous()
    return (
        w1.view(2 * hidden, rows // 2).view(q1.dtype),
        s1.view(2 * hidden, -1),
        q2.view(torch.uint8).T.contiguous().view(q2.dtype),
        st2.view(torch.uint8).transpose(0, 1).contiguous().flatten(1),
    )


def _quantized_pair(pair, name):
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        raise TypeError(f"{name} requires a (data, scale) pair")
    data, scale = pair
    if not isinstance(data, torch.Tensor) or not isinstance(scale, torch.Tensor):
        raise TypeError(f"{name} requires two tensors")
    if data.dtype != torch.float8_e4m3fn or scale.dtype != torch.float8_e8m0fnu:
        raise TypeError(f"{name} requires E4M3 data and E8M0 scales")
    if data.ndim != 3 or not data.is_contiguous() or not scale.is_contiguous():
        raise ValueError(f"{name} requires contiguous [E,R,C] data and contiguous scales")
    return data, scale


@torch.no_grad()
def prepare_quantized_weights(w1, w2, expert_kind, phase, forward_w1):
    if expert_kind not in ("routed", "shared"):
        raise ValueError("expert_kind must be 'routed' or 'shared'")
    if phase not in ("forward", "backward", "backward_recompute"):
        raise ValueError("phase must be 'forward', 'backward' or 'backward_recompute'")
    if (forward_w1 is not None) != (phase == "backward_recompute"):
        raise ValueError("forward_w1 is required exactly for backward_recompute")

    routed = expert_kind == "routed"
    forward = phase == "forward"
    w1 = _quantized_pair(w1, "W1")
    w2 = _quantized_pair(w2, "W2")
    device = w2[0].device
    experts, rows, cols = w2[0].shape
    hidden, ffn = (cols, rows) if routed else (rows, cols)
    if min(experts, hidden, ffn) <= 0 or hidden % 64 or ffn % 64 or (not routed and experts != 1):
        raise ValueError("Expected positive 64-aligned H and F and one expert for shared weights")
    first_shape = (experts, hidden, 2 * ffn) if routed else (1, 2 * ffn, hidden)

    def check(pair, name, shape, column):
        value, scale = pair
        e, r, c = shape
        scales = (e, r // 64, c, 2) if column else (e, r, c // 64, 2)
        if value.device != device or scale.device != device:
            raise ValueError(f"{name} and both weight pairs must be on {device}")
        if value.shape != shape or scale.shape != scales:
            raise ValueError(f"{name} expects data {tuple(shape)} and scale {scales}")

    check(w1, "W1", first_shape, routed == forward)
    check(w2, "W2", w2[0].shape, routed == forward)
    if forward_w1 is not None:
        forward_w1 = _quantized_pair(forward_w1, "forward_w1")
        check(forward_w1, "forward_w1", first_shape, routed)

    stream = torch.npu.current_stream(device)
    if routed:
        ready = stream.record_event()
        first = w1 if forward else forward_w1
        return (
            PreparedW8A8Weight(first, None if forward else w1, stream, ready, forward_row_major=first is not None),
            PreparedW8A8Weight(
                w2 if forward else None, None if forward else w2, stream, ready, forward_row_major=forward
            ),
        )

    def planes(pair):
        value, scale = pair
        return value[0], scale[0].view(torch.uint8).flatten(1)

    if forward:
        shared_forward = (*planes(w1), *planes(w2))
        dgrad = ()
    else:
        shared_forward = planes(forward_w1) if forward_w1 is not None else ()
        (q1, st1), (q2, st2) = w1, w2
        dgrad = _pack_shared_dgrad(q1[0], st1[0], q2[0], st2[0])
    return PreparedSharedW8A8Weights(shared_forward, dgrad, stream, stream.record_event())


def quantize_dispatched_x(x, expert_counts, recompute):
    """Pack expert-local X for wgrad. Each expert starts a new 32-row scale group."""
    import torch.nn.functional as F

    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("Expected contiguous canonical BF16 X [rows, hidden]")
    if sum(expert_counts) != x.shape[0] or any(n < 0 for n in expert_counts):
        raise ValueError("Expert counts must partition the dispatched rows")
    width = x.shape[1]
    data, scales = [], []
    for part in x.split(expert_counts):
        if part.shape[0]:
            padded = F.pad(part.T.contiguous(), (0, -part.shape[0] % 64))
            q, scale = _quantize(padded)
            data.append(q.reshape(-1).view(torch.uint8))
            scales.append(scale.reshape(-1).view(torch.uint8))
    token = (torch.cat(data) if data else x.new_empty(0, dtype=torch.uint8)).view(torch.float8_e4m3fn)
    token_scale = (torch.cat(scales) if scales else x.new_empty(0, dtype=torch.uint8)).view(torch.float8_e8m0fnu)
    h, hs = None, None
    if recompute:
        if x.numel():
            h, hs = _quantize(x)
            hs = hs.reshape(-1, width // 32)
        else:
            h = x.new_empty((0, width), dtype=torch.float8_e4m3fn)
            hs = x.new_empty((0, width // 32), dtype=torch.float8_e8m0fnu)
    return h, hs, token, token_scale


def _token_operand(x):
    from torch.nn.functional import pad

    return _shared_operand(pad(x.T.contiguous(), (0, -x.shape[0] % 64)))


def _separate_forward(state, output):
    if len(state) == 8:
        state = (*state[:4], *_shared_operand(state[0]), *state[4:])
    return (*state, output)


def _launch_forward(
    owner, x, ids, p, w1, w2, out, limit, save_gate_up, save_dispatch, capture, shared, prepared=None, legacy=None
):
    return _training._launch_forward(
        owner,
        x,
        ids,
        p,
        w1,
        w2,
        out,
        limit,
        save_gate_up,
        save_dispatch,
        capture,
        shared,
        prepared,
        legacy,
    )


def _prepare_backward(ctx, dy, caller):
    owner = ctx.owner
    plan = owner._prepare_w8a8_backward(dy)
    contiguous_dy = dy.contiguous()
    if contiguous_dy is not dy:
        dy.record_stream(caller)
        ctx.allocations.remember((contiguous_dy,))
    return plan, contiguous_dy


class W8A8Function(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        owner,
        limit,
        x,
        ids,
        p,
        w1,
        w2,
        out,
        sw1,
        sw2,
        prepared,
        weight_grad_dtype,
        weight_grad_out,
        prepared_shared,
        backward_weights_provider=None,
        legacy_weights=None,
        *extra,
    ):
        return _training.forward(
            ctx,
            owner,
            limit,
            x,
            ids,
            p,
            w1,
            w2,
            out,
            sw1,
            sw2,
            prepared,
            weight_grad_dtype,
            weight_grad_out,
            prepared_shared,
            backward_weights_provider,
            legacy_weights,
            extra,
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _counts=None, shared_dy=None):
        return _training.backward(ctx, dy, _counts, shared_dy)


def _check_prepared(prepared, forward_shapes, device):
    for operand, shape in zip(prepared, forward_shapes):
        if operand.forward_row_major:
            _check_routed_forward_pair(operand, *shape, "Routed weight")
        elif operand.forward_pair is None or tuple(operand.forward_pair[0].shape) != shape:
            raise ValueError("Prepared routed weights must match the local layer shape and device")
        if operand.forward_pair[0].device != device:
            raise ValueError("Prepared routed weights must match the local layer shape and device")


def _check_outputs(match, inputs, y, stats, e, weight_grad_out):
    if stats is not None:
        match(stats, (e,), (torch.int32,), "cumulative_local_expert_recv_stats")
    return validate_flexbal_outputs(inputs, y, stats, collect_ranges=weight_grad_out is not None)


def _gradient_outputs(
    weight_grad_out, weight_grad_dtype, weights, prepared, allow_shared, inputs, y, stats, input_ranges
):
    routed = (t for w in (prepared or ()) for t in (*w.forward_pair, *(w.dgrad_pair or ())))
    return _validate_weight_grad_out(
        weight_grad_out,
        weight_grad_dtype,
        weights,
        routed,
        allow_shared,
        input_ranges=input_ranges,
    )


def run(
    y,
    x,
    ids,
    p,
    w1,
    w2,
    buffer,
    stats,
    activation_clamp,
    sw1=None,
    sw2=None,
    prepared=None,
    *,
    weight_grad_dtype=None,
    weight_grad_out=None,
    prepared_shared=None,
    backward_weights_provider=None,
    shared_x=None,
    shared_out=None,
):
    return _training.run(
        y,
        x,
        ids,
        p,
        w1,
        w2,
        buffer,
        stats,
        activation_clamp,
        sw1,
        sw2,
        prepared,
        weight_grad_dtype=weight_grad_dtype,
        weight_grad_out=weight_grad_out,
        prepared_shared=prepared_shared,
        backward_weights_provider=backward_weights_provider,
        shared_x=shared_x,
        shared_out=shared_out,
    )
