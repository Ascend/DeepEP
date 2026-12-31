# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026
# Modified by guofanfeng 2026

"""Unified W8A8 weight preparation and autograd execution (Native + FlexBal)."""

from __future__ import annotations

import math
from typing import NamedTuple
from weakref import ref

import torch
from torch.autograd.function import once_differentiable

from .api import _extension, _routed_weight_layout
from ._gate_up import callback_gate_up, finish_shared_forward, shared_buffer, start_shared_forward
from ._w8a8 import _flexbal_direct_home
from .validation import (
    resolve_weight_grad_dtype,
    training_clamp,
    validate_flexbal_outputs,
    validate_weight_grad_out as _validate_weight_grad_out,
)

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


def _check_routed_forward_pair(operand, experts, n, k, name):
    pair = operand.forward_pair
    if pair is None or len(pair) != 2:
        raise ValueError(f"{name} requires a (data, scale) forward pair")
    data, scale = pair
    groups = (k + 63) // 64
    expected_data = (experts, k, n) if operand.forward_row_major else (experts, n, k)
    expected_scale = (experts, groups, n, 2) if operand.forward_row_major else (experts, n, groups, 2)
    if tuple(data.shape) != expected_data or tuple(scale.shape) != expected_scale:
        layout = "row-major" if operand.forward_row_major else "canonical"
        raise ValueError(
            f"{name} declared forward_row_major={operand.forward_row_major} ({layout}): "
            f"expected data {expected_data} and scale {expected_scale}, "
            f"got data {tuple(data.shape)} and scale {tuple(scale.shape)}"
        )


def _shared_backward_pairs(prepared, recompute):
    return (*prepared.forward[:2], *prepared.dgrad) if recompute else prepared.dgrad



def _quantize(value):
    import torch_npu

    width = value.shape[-1]
    data, scale = torch_npu.npu_dynamic_mx_quant(
        value.contiguous().view(-1, width), axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn, scale_alg=1
    )
    return data.reshape(value.shape), scale.view(torch.float8_e8m0fnu).reshape(*value.shape[:-1], width // 64, 2)

def _block_quant(weight):
    import torch_npu

    q, scale, scale_t = torch_npu.npu_dynamic_block_mx_quant(
        weight.contiguous(), dst_type=torch.float8_e4m3fn, round_mode="rint"
    )
    return q, scale.view(torch.float8_e8m0fnu), scale_t.view(torch.float8_e8m0fnu)

def _shared_matmul(left, right):
    import torch_npu

    a, sa = left
    w, sw = right
    return torch_npu.npu_quant_matmul(
        a,
        w.T,
        sw.view(w.shape[0], -1, 2).transpose(0, 1),
        pertoken_scale=sa.view(a.shape[0], -1, 2),
        output_dtype=torch.bfloat16,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )

def _saved_gate_up_planes(raw, rows, ffn, limit):
    
    # Planes are capacity-strided; autograd keeps their active row prefix.
    if raw.dtype == torch.bfloat16:
        return raw[0, :rows], raw[1, :rows]
    capacity = raw.shape[0]
    widths = (ffn, ffn, ffn // 32, ffn // 32) + ((ffn // 8,) * 3 if limit else ())
    pieces = raw.view(-1).split([capacity * width for width in widths])
    gate, up, gs, us, *masks = [plane.view(capacity, width)[:rows] for plane, width in zip(pieces, widths)]
    return (
        gate.view(torch.float8_e4m3fn),
        gs.view(torch.float8_e8m0fnu),
        up.view(torch.float8_e4m3fn),
        us.view(torch.float8_e8m0fnu),
        *masks,
    )

def _validate_rebuilt_dispatch(result, owner, rows, padded_rows, p_dtype, recompute):
    
    # Framework callbacks may provide raw rows, H-axis packets, or prepared GEMM operands.
    if not isinstance(result, (tuple, list)) or len(result) not in (2, 3, 5):
        raise ValueError("Expected canonical (BF16 X, p) or two MXFP8 directions and p")

    def check(value, name, shape, dtype):
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
            or value.dtype != dtype
            or value.device != owner._device
            or not value.is_contiguous()
        ):
            raise ValueError(f"Rebuilt W8A8 {name} must be contiguous {dtype} {shape} on the buffer's NPU")

    hidden = owner.hidden
    p = result[-1]
    check(p, "topk_weight", (rows,), p_dtype)
    if len(result) == 2:
        check(result[0], "BF16 X", (rows, hidden), torch.bfloat16)
        return result[0], None, (), p
    x, scale = result[:2]
    if len(result) == 3 or recompute or x is not None or scale is not None:
        check(x, "H-axis X", (rows, hidden), torch.float8_e4m3fn)
        check(scale, "H-axis scale", (rows, hidden // 32), torch.float8_e8m0fnu)
    if len(result) == 3:
        return x, scale, (), p
    token, ts = result[2:4]
    check(token, "token-axis X", (padded_rows * hidden,), torch.float8_e4m3fn)
    check(ts, "token-axis scale", (padded_rows * hidden // 32,), torch.float8_e8m0fnu)
    return x if x is not None else token, scale, (token, ts), p

def validate_inputs(buffer, bs, x, ids, p):
    
    def match(value, shape, dtype, name, *, contiguous=True):
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
            or value.dtype not in dtype
            or value.device != buffer._device
            or (contiguous and not value.is_contiguous())
        ):
            layout = "contiguous " if contiguous else ""
            raise ValueError(f"{name} must be a {layout}{dtype} tensor with shape {shape} on the buffer's NPU")

    if not 0 < bs <= buffer.num_max_tokens_per_rank:
        raise ValueError("BS is outside the W8A8 buffer capacity")
    match(x, (bs, buffer.hidden), (torch.bfloat16,), "x")
    match(ids, (bs, buffer.num_topk), (torch.int32,), "topk_idx")
    match(p, (bs, buffer.num_topk), (torch.bfloat16, torch.float32), "topk_weights")
    return match

def _weight_directions(source, weight_quant, original, transposed):
    
    if weight_quant == "1d":
        if original is not None:
            yield original, _quantize(source)
        if transposed is not None:
            yield transposed, _quantize(source.T)
        return
    q, scale, scale_t = _block_quant(source)
    # The same block scale applies to W and W.T. The NPU returns the latter's
    # expanded scales with the two matrix axes in source order.
    if original is not None:
        yield original, (q, scale)
    if transposed is not None:
        yield transposed, (q.T, scale_t.transpose(-3, -2))

@torch.no_grad()
def _prepare_local_weight(weight, stream, weight_quant, legacy, *, allocate=None, need_forward, need_dgrad):
    
    experts, rows, cols = weight.shape

    def allocate_pair(n, k):
        # Activation offload recognizes frozen weight operands through Parameter.
        value_shape, scale_shape = (experts, n, k), (experts, n, k // 64, 2)
        if allocate is None:
            values = weight.new_empty(value_shape, dtype=torch.float8_e4m3fn)
            scales = weight.new_empty(scale_shape, dtype=torch.float8_e8m0fnu)
        else:
            values = allocate(weight, value_shape, torch.float8_e4m3fn)
            scales = allocate(weight, scale_shape, torch.float8_e8m0fnu)
        return torch.nn.Parameter(values, requires_grad=False), torch.nn.Parameter(scales, requires_grad=False)

    # Megatron stores the dgrad orientation in the original matrix.
    need_original, need_transposed = (need_dgrad, need_forward) if legacy else (need_forward, need_dgrad)
    original = allocate_pair(rows, cols) if need_original else None
    transposed = allocate_pair(cols, rows) if need_transposed else None
    weight.record_stream(stream)
    # Cap the temporary quantized payload at 32 MiB. Keep the one-expert
    # path for casts, strided inputs, and matrices that already fill the budget.
    group_size = min(4, experts, (32 << 20) // (rows * cols)) if allocate is not None else 1
    if group_size > 1 and weight_quant == "2d" and weight.dtype == torch.bfloat16 and weight.is_contiguous():
        _copy_registered_blocks(weight, group_size, original, transposed)
    else:
        for index in range(experts):
            source = weight[index].to(torch.bfloat16)
            for dest, (values, scales) in _weight_directions(source, weight_quant, original, transposed):
                dest[0][index].view(torch.uint8).copy_(values.view(torch.uint8))
                dest[1][index].view(torch.uint8).copy_(scales.view(torch.uint8))
                del values, scales
            del source
    forward, dgrad = (transposed, original) if legacy else (original, transposed)
    return PreparedW8A8Weight(forward, dgrad, stream, stream.record_event())

@torch.no_grad()
def prepare_weights(w1, w2, weight_quant, *, allocate=None, phase="both"):
    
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

def _shared_operand(value):
    
    q, s = _quantize(value.reshape(-1, value.shape[-1]))
    return q, s.view(torch.uint8).flatten(1)

def _canonical_shared_weights(w1, w2):
    # Resolve both together: W1 alone is square when H == 2F. Preserve the
    # masters in autograd and only expose canonical views to quantization.
    
    legacy, _ = _routed_weight_layout(w1, w2)
    return (w1.transpose(-1, -2), w2.transpose(-1, -2)) if legacy else (w1, w2)

def _shared_weight_operand(weight):
    matrix = weight.reshape(-1, weight.shape[-1])
    values, scales, _ = _block_quant(matrix)
    return values, scales.view(torch.uint8).flatten(1)


def shared_expert_backward(x, w1, w2, gate_up, dy, activation):
    """Framework-side MXFP8 adjoint. The caller supplies its SwiGLU and clip gradient."""
    
    gate_weight, up_weight = w1[0].chunk(2)
    if gate_up is None:
        qx = _shared_operand(x)
        gate, up = (_shared_matmul(qx, _shared_weight_operand(w)) for w in (gate_weight, up_weight))
    else:
        gate, up = gate_up.unbind()
    dh = _shared_matmul(_shared_operand(dy), _shared_weight_operand(w2[0].T))
    with torch.enable_grad():
        gate = gate.detach().requires_grad_()
        up = up.detach().requires_grad_()
        hp = activation(gate.float(), up.float()).bfloat16()
        dg, du = torch.autograd.grad(hp, (gate, up), dh)
        # A compressed callback state with a non-BF16 clamp uses FP32 boundary values.
        dg, du = dg.bfloat16(), du.bfloat16()
    dw2 = _shared_matmul(_token_operand(dy), _token_operand(hp.detach()))
    xt = _token_operand(x)
    dw1 = torch.cat([_shared_matmul(_token_operand(dz), xt) for dz in (dg, du)])
    dxg = _shared_matmul(_shared_operand(dg), _shared_weight_operand(gate_weight.T))
    dxu = _shared_matmul(_shared_operand(du), _shared_weight_operand(up_weight.T))
    return dxg + dxu, dw1.unsqueeze(0), dw2.unsqueeze(0)

def enqueue_shared_backward(stream, activation, x, w1, w2, gate_up, dy):
    
    caller = torch.npu.current_stream(x.device)
    stream.wait_stream(caller)
    with torch.npu.stream(stream):
        for value in (x, w1, w2, gate_up, dy):
            if value is not None:
                value.record_stream(stream)
        grads = shared_expert_backward(x, w1, w2, gate_up, dy, activation)
        done = stream.record_event()

    def finish():
        caller.wait_event(done)
        for grad in grads:
            grad.record_stream(caller)
        return grads

    return finish

def enqueue_shared_forward(stream, activation, x, w1, w2, save):
    """Run external shared projections, optionally handing Gate/Up to native backward."""
    
    caller = torch.npu.current_stream(x.device)
    stream.wait_stream(caller)
    with torch.npu.stream(stream):
        for value in (x, w1, w2):
            value.record_stream(stream)
        qx = _shared_operand(x)
        gate, up = (_shared_matmul(qx, _shared_weight_operand(w)) for w in w1[0].chunk(2))
        hp = activation(gate.float(), up.float()).bfloat16()
        y = _shared_matmul(_shared_operand(hp), _shared_weight_operand(w2[0]))
        z = torch.stack((gate, up)) if save else None
        done = stream.record_event()

    def finish():
        caller.wait_event(done)
        y.record_stream(caller)
        if z is not None:
            z.record_stream(caller)
        return y, z

    return finish


def validate_shared(buffer, sw1, sw2, match, prepared_shared, shared_hidden=None):
    
    if buffer.num_shared_experts == 0:
        if sw1 is not None or sw2 is not None or prepared_shared is not None:
            raise ValueError("Configure num_shared_experts=1 to supply shared weights")
        return ()
    h = shared_hidden or buffer.hidden
    legacy, (_, _, f) = _routed_weight_layout(sw1, sw2)
    if f <= 0 or f % 64:
        raise ValueError("Shared F_shared must be a positive multiple of 64")
    if legacy and (
        buffer.shared_precision != "mxfp8"
        or buffer.shared_forward is not None
        or buffer.shared_backward is not None
    ):
        raise ValueError("Megatron shared weights require fused MXFP8 shared forward and backward")
    if prepared_shared is not None:
        if not isinstance(prepared_shared, PreparedSharedW8A8Weights):
            raise TypeError("prepared_shared_weights must be built by prepare_shared_w8a8_weights")
        if (
            buffer.shared_precision != "mxfp8"
            or buffer.shared_forward is not None
            or buffer.shared_backward is not None
        ):
            raise ValueError("prepared_shared_weights requires fused MXFP8 shared forward and backward")
        if len(prepared_shared.forward) != 4:
            raise ValueError("prepared_shared_weights requires both forward pairs")
        q1, scale, q2, _ = prepared_shared.forward
        shapes = ((h, 2 * f), (f, h)) if scale.ndim == 3 else ((2 * f, h), (h, f))
        if (q1.shape, q2.shape) != shapes or q1.device != buffer._device:
            raise ValueError("Prepared shared weights must match the local layer shape and device")
    types = (torch.bfloat16,) if prepared_shared is None else (torch.bfloat16, torch.float32)
    match(
        sw1,
        (1, h, 2 * f) if legacy else (1, 2 * f, h),
        types,
        "shared_l1_weights",
        contiguous=prepared_shared is None,
    )
    match(sw2, (1, f, h) if legacy else (1, h, f), types, "shared_l2_weights", contiguous=prepared_shared is None)
    return sw1, sw2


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



def _shared_block_operand(value):
    q, scale, _ = _block_quant(value.reshape(-1, value.shape[-1]))
    return q, scale.view(torch.uint8).flatten(1)


def _shared_dgrad_from_blocks(first, second):
    if len(first) == 2:
        # Megatron already stores the two dgrad matrices in consumer order.
        return tuple(t for q, scale in (first, second) for t in (q, scale.view(torch.uint8).view(q.shape[0], -1)))
    q1, _, st1 = first
    q2, _, st2 = second
    return _pack_shared_dgrad(q1, st1, q2, st2)


class _PreparedSharedWeights:
    """Explicit snapshot owned by the result of prepare_w8a8_weights."""

    def __init__(self, weights, forward, dgrad, stream):
        self.weights = weights
        self.versions = tuple(t._version for t in weights)
        self.forward = forward
        self.dgrad = dgrad
        self.stream = stream
        self.ready = stream.record_event()

    def validate(self, w1, w2):
        if any(
            expected is not actual or version != actual._version
            for expected, actual, version in zip(self.weights, (w1, w2), self.versions)
        ):
            raise ValueError("Shared weights changed after prepare_w8a8_weights")


class _PreparedWeightsWithShared(tuple):
    def __new__(cls, routed, shared):
        result = super().__new__(cls, routed)
        result.shared = shared
        return result


def _prepare_shared_planes(w1, w2):
    megatron, _ = _routed_weight_layout(w1, w2)
    if megatron:
        blocks = tuple(_block_quant(weight[0]) for weight in (w1, w2))
        forward = tuple(t for q, _, scale in blocks for t in (q, scale.view(torch.uint8)))
        return forward, tuple((q, scale) for q, scale, _ in blocks)
    native = getattr(_extension(), "quantize_shared_w8a8_2d", None)
    if native is not None:
        forward, first, second = native(w1.contiguous(), w2.contiguous())
        return tuple(forward), (tuple(first), tuple(second))
    blocks = tuple(_block_quant(value[0]) for value in (w1, w2))
    forward = tuple(operand for q, scale, _ in blocks for operand in (q, scale.view(torch.uint8).flatten(1)))
    return forward, blocks


@torch.no_grad()
def prepare_bundled_shared_weights(routed, shared, device, *, phase="both"):
    if phase not in ("both", "forward", "backward", "backward_recompute"):
        raise ValueError("phase must be 'both', 'forward', 'backward' or 'backward_recompute'")
    if not isinstance(shared, (tuple, list)) or len(shared) != 2:
        raise ValueError("shared_weights must contain (shared W1, shared W2)")
    w1, w2 = shared
    if any(
        not isinstance(t, torch.Tensor)
        or t.device != device
        or t.dtype != torch.bfloat16
        or t.ndim != 3
        or not t.is_contiguous()
        or t.is_inference()
        for t in shared
    ):
        raise ValueError("shared_weights must contain two local contiguous versioned BF16 masters")
    if w1.shape[0] != 1:
        from ._shared_training import fold

        w1, w2 = fold(w1, w2)
    _, (_, h, f) = _routed_weight_layout(w1, w2)
    if min(h, f) <= 0 or h % 64 or f % 64:
        raise ValueError("shared_weights require H and F aligned to 64")
    stream = torch.npu.current_stream(device)
    w1.record_stream(stream)
    w2.record_stream(stream)
    forward, blocks = _prepare_shared_planes(w1, w2)
    fwd = forward if phase in ("both", "forward") else (forward[:2] if phase == "backward_recompute" else ())
    dgrad = () if phase == "forward" else _shared_dgrad_from_blocks(*blocks)
    snapshot = _PreparedSharedWeights(tuple(shared), fwd, dgrad, stream)
    return _PreparedWeightsWithShared(routed, snapshot)


def _shared_w1_transposed(w1, operand=None):
    gate, up = w1[0].chunk(2)
    return (operand or _shared_operand)(torch.cat((gate.T, up.T)))


def _shared_weight_snapshot(owner, weights, backward):
    if any(weight.is_inference() for weight in weights):
        return None, None
    snapshot = tuple((weight._version, weight.data_ptr()) for weight in weights)
    cached = owner._mx_shared_weight_planes.get(backward)
    if cached is not None:
        sources, saved_snapshot, _, _, _ = cached
        if snapshot == saved_snapshot and all(source() is weight for source, weight in zip(sources, weights)):
            return snapshot, cached
    return snapshot, None


def _shared_weight_planes(owner, w1, w2, *, cacheable, backward=False):
    weights = (w1, w2)
    cacheable = cacheable and not getattr(owner, "_w8a8_standalone", False)
    snapshot, cached = _shared_weight_snapshot(owner, weights, backward) if cacheable else (None, None)
    if cached is not None:
        _, _, planes, producer, ready = cached
        stream = torch.npu.current_stream(w1.device)
        if stream != producer:
            stream.wait_event(ready)
            for plane in planes:
                plane.record_stream(stream)
        return planes

    w1, w2 = _canonical_shared_weights(w1, w2)
    block_weights = not getattr(owner, "flexbal", False) or getattr(owner, "_shared_weight_quant", "1d") == "2d"
    operand = _shared_block_operand if block_weights else _shared_operand
    if backward:
        first = _shared_w1_transposed(w1, operand) if block_weights else _shared_w1_transposed(w1)
        planes = (*first, *operand(w2[0].T))
    else:
        planes = (*operand(w1), *operand(w2))
    if snapshot is not None:
        # The two layouts are immutable snapshots with separate readiness events.
        stream = torch.npu.current_stream(w1.device)
        owner._mx_shared_weight_planes[backward] = (
            tuple(ref(weight) for weight in weights),
            snapshot,
            planes,
            stream,
            stream.record_event(),
        )
    return planes


def _require_symmetric_weights(
    buffer,
    prepared,
    *,
    need_forward=True,
    need_dgrad=True,
    allow_unregistered=False,
):
    """Return the live slot and verified forward addresses for this phase."""
    if prepared is not None and len(prepared) == 2:
        forward_pairs = tuple(w.forward_pair for w in prepared) if need_forward else ()
        dgrad_pairs = tuple(w.dgrad_pair for w in prepared) if need_dgrad else ()
        pairs = (*forward_pairs, *dgrad_pairs)
        if pairs and all(pair is not None and len(pair) == 2 for pair in pairs):
            planes = tuple(tensor for pair in pairs for tensor in pair)
            addresses = buffer._symmetric_weight_addresses(planes)
            if not addresses and allow_unregistered:
                return None, ()
            if addresses:
                _, base, _ = buffer._symmetric_weight_range
                stride = buffer._symmetric_weight_layer_bytes
                slot = int((addresses[0] - base) // stride)
                if all(
                    slot * stride <= addr - base <= (slot + 1) * stride - t.nbytes for addr, t in zip(addresses, planes)
                ):
                    check_epoch = getattr(buffer, "_check_symmetric_slot_epoch", None)
                    for weight in prepared:
                        weight_slot = getattr(weight, "_sym_slot", None)
                        epoch = getattr(weight, "_sym_epoch", None)
                        if weight_slot is not None and weight_slot != slot:
                            raise ValueError(
                                f"Registered weight snapshot slot {weight_slot} does not match arena slot {slot}"
                            )
                        if epoch is not None and check_epoch is not None:
                            check_epoch(slot, epoch, "execution")
                    return slot, addresses[:4] if need_forward else ()
    raise ValueError(
        "FlexBal requires registered forward and dgrad weights in one layer slot. "
        "Use prepare_w8a8_weights(..., sym_buffer=buffer, symmetric_layer=layer_id)"
    )


def _physical_weight_planes(
    owner, mapping, q1, q2, *, owner_push=False, direct_home=False, backward=False, symmetric_weights=()
):
    balance = owner._balance
    home = q1[0].shape[0]
    ready_shape = (2, 2 * home, balance.aic_workers, 16)
    ready = getattr(owner, "_mx_replica_ready", None)
    if ready is None:
        ready = mapping.new_empty(ready_shape)
        owner._mx_replica_ready = ready
    inputs = (*q1, *q2)
    shapes = tuple((2 * home, *value.shape[1:]) for value in inputs)
    staged_udma_pull = direct_home and not owner_push and getattr(owner, "_p1_udma_replica_pipeline", False)
    # The caller stream is serialized across launches. Every call overwrites
    # the slots it executes, with new readiness lines and no residency tags.
    compact = direct_home and not owner_push and (not backward or staged_udma_pull)
    if compact:
        shapes = tuple(value.shape for value in inputs)
    # GMM1 recompute saves the invocation's physical (or guest-only) W1 in autograd.
    # Allocate W1/S1 independently so retaining it does not pin W2/S2 or get overwritten.
    save_for_recompute = not backward and getattr(owner, "gmm1_save_type", "bf16") == "none"

    def alloc_group(sub_shapes, sub_inputs, persistent):
        sub_key = tuple((tuple(shape), value.dtype) for shape, value in zip(sub_shapes, sub_inputs))
        arena, views = getattr(owner, "_replica_execution_arena", (None, {})) if persistent else (None, {})
        group = views.get(sub_key)
        if group is not None:
            return group
        sizes = tuple(math.prod(shape) * value.element_size() for shape, value in zip(sub_shapes, sub_inputs))
        strides = tuple((size + 511) // 512 * 512 for size in sizes)
        required = sum(strides)
        with torch.inference_mode(False):
            if arena is None or arena.numel() < required:
                arena, views = sub_inputs[0].new_empty((required,), dtype=torch.uint8), {}
            group = []
            offset = 0
            for shape, value, size, stride in zip(sub_shapes, sub_inputs, sizes, strides):
                group.append(arena[offset : offset + size].view(value.dtype).view(shape))
                offset += stride
            group = tuple(group)
            if persistent:
                views[sub_key] = group
                owner._replica_execution_arena = arena, views
        return group

    if save_for_recompute:
        planes = alloc_group(shapes[:2], inputs[:2], False) + alloc_group(shapes[2:], inputs[2:], True)
    else:
        planes = alloc_group(shapes, inputs, True)
    if not direct_home:
        for result, source in zip(planes, inputs):
            result[:home].view(torch.uint8).copy_(source.view(torch.uint8))
    descriptor = balance.make_forward_descriptor(mapping, ready, owner_push, staged_udma_pull, symmetric_weights)
    return planes[:2], planes[2:], (descriptor, ready)


def _execution_weights(owner, q1, q2, placement, allocations, *, owner_push=False, direct_home=False, backward=False):
    if placement is None or not placement.uses_physical:
        allocations.remember((*q1, *q2))
        return q1, q2, ()
    # A saved tensor hook may unpack new dgrad storage. Always validate
    # those live addresses, even when the forward used direct home weights.
    symmetric_weights = None if backward else getattr(placement, "_forward_addresses", None)
    if symmetric_weights is None:
        symmetric_weights = owner._symmetric_weight_addresses((*q1, *q2))
    else:
        del placement._forward_addresses
    if not symmetric_weights:
        raise ValueError("FlexBal requires registered MXFP8 weights")
    first, second, replica = _physical_weight_planes(
        owner,
        placement.mapping,
        q1,
        q2,
        owner_push=owner_push,
        direct_home=direct_home,
        backward=backward,
        symmetric_weights=symmetric_weights,
    )
    caller = torch.npu.current_stream()
    # The four views share one backing allocation across caller streams.
    first[0].record_stream(caller)
    allocations.remember((first[0], replica[1]))
    return first, second, replica


def _launch_forward(
    owner, x, ids, p, w1, w2, out, limit, save_gate_up, save_dispatch, capture, shared, placement=None, prepared=None
):
    allocations = _extension()._StreamAllocations()
    rank_launch = getattr(placement, "rank_launch", ())
    if prepared is not None:
        caller = torch.npu.current_stream(x.device)
        for operand in prepared:
            if not rank_launch:
                if caller == operand.stream:
                    allocations.remember(operand.forward_pair + (operand.dgrad_pair or ()))
                else:
                    caller.wait_event(operand.ready)
                    if placement is not None:
                        for value in operand.forward_pair:
                            value.record_stream(caller)
        q1, q2 = (operand.forward_pair for operand in prepared)
    else:
        legacy, _ = _routed_weight_layout(w1, w2)
        if legacy:
            w1, w2 = w1.transpose(-1, -2), w2.transpose(-1, -2)
        q1, q2 = _block_quant(w1)[:2], _block_quant(w2)[:2]
    direct_home = placement is not None and placement.uses_physical and _flexbal_direct_home(owner)
    home_q1 = q1
    home = (*q1, *q2) if direct_home else ()
    q1, q2, replica = _execution_weights(
        owner,
        q1,
        q2,
        placement,
        allocations,
        owner_push=False,
        direct_home=direct_home,
    )
    state = owner._plan.training_forward(
        x,
        ids,
        p,
        q1[0],
        q2[0],
        q1[1],
        q2[1],
        out,
        limit,
        save_gate_up,
        save_dispatch,
        capture,
        p.dtype == torch.float32,
        allocations,
        shared,
        owner.dispatch_bf16,
        getattr(owner, "_launch_udma_stages", owner._udma_stages),
        replica[0] if replica else None,
        home,
        *rank_launch,
    )
    if rank_launch:
        placement.rank_launch = ()
    w1_saved = (*q1, *home_q1) if (direct_home and save_gate_up == "none") else q1
    return state, w1_saved, allocations


def _provided_weights(ctx, owner, device, needs_routed, sw1, sw2, recompute_shared, *, flexbal):
    # Resolve per graph outside owner._lock so providers may prepare into owner's slot.
    result = ctx.backward_weights_provider()
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        raise ValueError("backward_weights_provider must return (routed, shared)")
    routed, shared = result
    bundled = getattr(routed, "shared", None)
    if bundled is not None:
        if shared is not None:
            raise ValueError("Supply shared weights in either prepared_weights or prepared_shared_weights")
        if sw1 is not None and sw2 is not None:
            bundled.validate(sw1, sw2)
        shared = bundled
    if flexbal:
        if routed is None:
            raise ValueError("FlexBal backward_weights_provider must return registered routed weights")
    elif (routed is not None) != needs_routed:
        raise ValueError("backward_weights_provider must match the prepared weight groups used in forward")
    if (shared is not None) != ctx.has_prepared_shared:
        raise ValueError("backward_weights_provider must match the prepared weight groups used in forward")
    bwd_slot = None
    needs_stage = False
    forward_w1 = ()
    if routed is not None:
        if (
            not isinstance(routed, (tuple, list))
            or len(routed) != 2
            or not all(isinstance(w, PreparedW8A8Weight) for w in routed)
        ):
            raise ValueError("backward_weights_provider requires both routed dgrad pairs")
        routed = _ordered_pairs(routed)
        if any(w.dgrad_pair is None or len(w.dgrad_pair) != 2 for w in routed):
            raise ValueError("backward_weights_provider requires both routed dgrad pairs")
        e = owner.num_experts // owner._runtime.world_size
        h, f = owner.hidden, owner.intermediate_hidden
        if flexbal:
            expected_dgrad = (
                ((e, h, 2 * f), (e, h, f // 32, 2)),
                ((e, f, h), (e, f, h // 64, 2)),
            )
            for w, (q_shape, s_shape) in zip(routed, expected_dgrad):
                q, scale = w.dgrad_pair
                if (
                    not isinstance(q, torch.Tensor)
                    or not isinstance(scale, torch.Tensor)
                    or q.device != device
                    or scale.device != device
                    or q.dtype != torch.float8_e4m3fn
                    or scale.dtype != torch.float8_e8m0fnu
                    or tuple(q.shape) != q_shape
                    or tuple(scale.shape) != s_shape
                    or not q.is_contiguous()
                    or not scale.is_contiguous()
                ):
                    raise ValueError("Provided routed dgrad weights must match the local layer shape, dtype and device")
            bwd_slot, _ = _require_symmetric_weights(
                owner,
                routed,
                need_forward=False,
                allow_unregistered=True,
            )
            needs_stage = bwd_slot is None
            if needs_stage:
                bwd_slot = 0
        elif ctx.recompute:
            forward_w1 = routed[0].forward_pair
            if forward_w1 is None or len(forward_w1) != 2:
                raise ValueError("backward_weights_provider requires forward W1 for GMM1 recompute")
            _check_routed_forward_pair(routed[0], e, 2 * f, h, "W1 recompute")
    if shared is not None:
        if not isinstance(shared, (PreparedSharedW8A8Weights, _PreparedSharedWeights)) or len(shared.dgrad) != 4:
            raise ValueError("backward_weights_provider requires both packed shared dgrad pairs")
        if recompute_shared and len(shared.forward) < 2:
            raise ValueError("backward_weights_provider requires forward shared W1 for Gate/Up recompute")
    return routed, forward_w1, bwd_slot, shared, needs_stage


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
        placement=None,
        sequence=0,
        prepared=None,
        weight_grad_dtype=torch.float32,
        weight_grad_out=(),
        backward_weights_provider=None,
        weight_slot=None,
        prepared_shared=None,
        *extra,
    ):
        ctx.placement, ctx.sequence = placement, sequence
        ctx.weight_grad_dtype = weight_grad_dtype
        ctx.weight_grad_out = weight_grad_out
        ctx.extended = bool(extra)
        ctx.separate = bool(extra and extra[0] is not None)
        ctx.restore = extra[2] if extra else None
        sx = extra[0] if ctx.separate else x
        ctx.legacy_weights, _ = _routed_weight_layout(w1, w2)
        ctx.rebuild_dispatch = None if owner.save_dispatched_x else owner.dispatch_rebuilder
        factory = getattr(owner, "dispatch_rebuilder_factory", None)
        if not owner.save_dispatched_x and factory is not None:
            ctx.rebuild_dispatch = factory(ids, w1.shape[0] * (2 if placement and placement.uses_physical else 1))
        replay_x = not owner.save_dispatched_x and ctx.rebuild_dispatch is None
        capture = getattr(owner, "_timer_capture", None)
        ctx.capture = capture
        if capture is not None:
            capture.claim()
        recompute = owner.gmm1_save_type == "none"
        external_forward = getattr(owner, "shared_forward", None)
        finish_forward = None
        if sw1 is not None and external_forward is not None:
            finish_forward = start_shared_forward(external_forward, x, sw1, sw2, owner.save_shared_gate_up, limit)
        shared = (
            ()
            if sw1 is None or finish_forward is not None
            else _shared_forward_inputs(
                sx, sw1, sw2, owner, placement, owner.shared_gmm1_save_type, limit, prepared_shared=prepared_shared
            )
        )
        if ctx.separate:
            shared = _separate_forward(shared, extra[1])
        ctx.shared_backward = getattr(owner, "shared_backward", None)
        ctx.shared_mx = sw1 is not None and owner.shared_precision == "mxfp8"
        shared_z = shared[3] if shared and owner.save_shared_gate_up else None
        state, w1_forward, allocations = _launch_forward(
            owner,
            x,
            ids,
            p,
            w1,
            w2,
            out,
            limit,
            owner.gmm1_save_type,
            owner.save_dispatched_x,
            capture is not None,
            shared,
            placement,
            prepared,
        )
        is_flexbal = getattr(owner, "flexbal", False)
        if not is_flexbal and backward_weights_provider is not None and prepared is not None:
            # Native backward obtains forward W1 from backward_weights_provider when recomputing.
            w1_forward = ()
        elif recompute and backward_weights_provider is not None and weight_slot is not None:
            if not (placement is not None and placement.uses_physical):
                # A bypassed plan must snapshot W1 before slot 0 can be restaged.
                w1_forward = tuple(t.view(torch.uint8).clone().view(t.dtype) for t in w1_forward)
                allocations.remember(w1_forward)
            elif len(w1_forward) == 4:
                # Guest slots in w1_forward[:2] are freshly allocated per call;
                # snapshot direct home W1/S1 before slot 0 can be restaged.
                home_snap = tuple(t.view(torch.uint8).clone().view(t.dtype) for t in w1_forward[2:])
                w1_forward = (*w1_forward[:2], *home_snap)
                allocations.remember(home_snap)
        if weight_slot is not None and hasattr(owner, "_mark_symmetric_slot_used"):
            owner._mark_symmetric_slot_used(weight_slot, torch.npu.current_stream(x.device))
        if prepared_shared is None:
            prepared_shared = getattr(placement, "prepared_shared", None)
        ctx.backward_weights_provider = backward_weights_provider
        ctx.has_prepared_shared = prepared_shared is not None
        shared_dgrad = ()
        shared_w1 = ()
        ctx.has_shared_w1 = False
        ctx.shared_dgrad_ready = None
        if prepared_shared is not None:
            if placement is not None:
                placement.prepared_shared = None
            if backward_weights_provider is None:
                shared_dgrad = prepared_shared.dgrad
                shared_w1 = prepared_shared.forward[:2] if shared_z is None else ()
                ctx.has_shared_w1 = bool(shared_w1)
                ctx.shared_dgrad_ready = prepared_shared.ready
        blocks = getattr(placement, "shared_blocks", None)
        if blocks is not None:
            placement.shared_blocks = None
            with torch.npu.stream(owner._weight_stream):
                shared_dgrad = _shared_dgrad_from_blocks(*blocks)
                ctx.shared_dgrad_ready = owner._weight_stream.record_event()
        ctx.has_shared_dgrad = bool(shared_dgrad)
        if placement is not None:
            placement.physical_counts = state.counts
        if finish_forward is not None:
            shared_z = finish_shared_forward(
                finish_forward, out, sw2.numel() // x.shape[-1], owner.shared_gmm1_save_type, limit
            )
        if capture is not None:
            capture.forward = state.timer
        if placement is not None and placement.uses_physical:
            offsets = state.offsets
        else:
            offsets = torch.cat((state.counts.new_zeros(1), state.counts.cumsum(0, dtype=torch.int32)))
        ctx.dispatch_bf16 = owner.dispatch_bf16
        ctx.source_replay = replay_x
        routes = state.routes
        buffers = [routes, offsets]
        dispatch = state.dispatch if owner.save_dispatched_x else (x if replay_x else None)
        scales = state.scales if owner.save_dispatched_x else None
        token = ts = None
        if not is_flexbal or not replay_x:
            layout = state.counts if (not is_flexbal or ctx.rebuild_dispatch is not None) else offsets[-1:]
            ctx.backward_layout = layout.to("cpu", non_blocking=True)
            ctx.counts_ready = torch.npu.current_stream().record_event()
        if owner.save_dispatched_x:
            buffers.extend(t for t in (dispatch, scales, token, ts) if t is not None)
        if shared_z is not None:
            buffers.append(shared_z)
        if not recompute:
            buffers.append(state.gate_up)
        allocations.remember(buffers)
        ctx.allocations = allocations
        ctx.owner, ctx.limit, ctx.recompute, ctx.p_dtype = owner, limit, recompute, p.dtype
        dgrad = (
            (*prepared[0].dgrad_pair, *prepared[1].dgrad_pair)
            if prepared is not None and backward_weights_provider is None
            else ()
        )
        epochs = tuple(getattr(w, "_sym_epoch", None) for w in prepared) if prepared is not None else ()
        ctx.saved_weight_slot = (
            (weight_slot, epochs[0])
            if backward_weights_provider is None
            and epochs
            and epochs[0] is not None
            and all(e == epochs[0] for e in epochs)
            else None
        )
        ctx.save_for_backward(
            w1 if prepared is None else None,
            w2 if prepared is None else None,
            dispatch,
            scales,
            token,
            ts,
            routes,
            offsets,
            sx if ctx.separate or (sw1 is not None and not replay_x) else None,
            sw1,
            sw2,
            shared_z,
            *dgrad,
            *(w1_forward if recompute else (state.gate_up,)),
            *shared_w1,
            *shared_dgrad,
        )
        ctx.mark_non_differentiable(state.counts)
        ctx.set_materialize_grads(False)  # Backward never reads the counts gradient.
        if ctx.separate:
            ctx.set_materialize_grads(True)
            ctx.mark_dirty(out, extra[1])
            return out, state.counts, extra[1]
        ctx.mark_dirty(out)
        return out, state.counts

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _counts=None, shared_dy=None):
        w1, w2, dispatch, scales, token, ts, routes, offsets, shared_x, sw1, sw2, shared_z, *saved = ctx.saved_tensors
        shared_dgrad = ()
        if ctx.has_shared_dgrad:
            saved, shared_dgrad = saved[:-4], saved[-4:]
        shared_w1 = ()
        if ctx.has_shared_w1:
            saved, shared_w1 = saved[:-2], saved[-2:]
        owner = ctx.owner
        is_flexbal = getattr(owner, "flexbal", False)
        provided_routed = provided_shared = None
        bwd_slot = None
        needs_bwd_stage = False
        if ctx.backward_weights_provider is not None:
            recompute_shared = sw1 is not None and shared_z is None
            provided_routed, forward_w1, bwd_slot, provided_shared, needs_bwd_stage = _provided_weights(
                ctx, owner, dy.device, w1 is None, sw1, sw2, recompute_shared, flexbal=is_flexbal
            )
            if provided_routed is not None:
                weights = (*provided_routed[0].dgrad_pair, *provided_routed[1].dgrad_pair)
                if not is_flexbal and ctx.recompute:
                    saved = forward_w1
        elif w1 is None:
            weights, saved = saved[:4], saved[4:]
        capture = ctx.capture
        runtime = owner._runtime
        placement = ctx.placement
        physical = placement is not None and placement.uses_physical
        destinations = ctx.weight_grad_out
        shared_destinations = destinations[2:]
        # The packed guest plane, its ready flags and the owner's queue must
        # use the same orientation on the entire EP group. Keep the canonical
        # path for layouts without complete 256x256 producer tiles.
        direct_dw = (
            ctx.legacy_weights
            and physical
            and ctx.weight_grad_dtype == torch.float32
            and owner.hidden % 256 == 0
            and owner.intermediate_hidden % 256 == 0
        )
        transpose_output = ctx.legacy_weights and physical and not direct_dw
        routed_destinations = () if transpose_output else destinations[:2]
        with owner._lock:
            runtime.ensure_alive()
            caller = runtime.use_caller_stream()
            active_slot = None
            if provided_routed is not None:
                if needs_bwd_stage:
                    provided_routed = owner._stage_symmetric_weights(
                        provided_routed, slot=0, need_forward=False, need_dgrad=True, caller_stream=caller
                    )
                    weights = (*provided_routed[0].dgrad_pair, *provided_routed[1].dgrad_pair)
                    active_slot = 0
                else:
                    active_slot = bwd_slot
                    check_epoch = getattr(owner, "_check_symmetric_slot_epoch", None)
                    for weight in provided_routed:
                        w_epoch = getattr(weight, "_sym_epoch", None)
                        if w_epoch is not None and check_epoch is not None:
                            check_epoch(bwd_slot, w_epoch, "backward")
                        if caller != weight.stream:
                            caller.wait_event(weight.ready)
                            if is_flexbal:
                                for tensor in weight.dgrad_pair:
                                    tensor.record_stream(caller)
            elif ctx.saved_weight_slot is not None:
                active_slot, epoch = ctx.saved_weight_slot
                if hasattr(owner, "_check_symmetric_slot_epoch"):
                    owner._check_symmetric_slot_epoch(active_slot, epoch, "backward")
            replica_pipeline = not owner._udma_stages or (
                getattr(owner, "_p1_udma_replica_pipeline", False) and w1 is None and dy.shape[0] % 64 == 0
            )
            shared_fast_ok = (
                (ctx.shared_mx and getattr(owner, "fuse_shared_and_redispatch", False) and ctx.shared_backward is None)
                if getattr(owner, "num_shared_experts", 1) > 0
                else (sw1 is None and ctx.shared_backward is None)
            )
            flexbal_fast_path = bool(
                physical
                and shared_fast_ok
                and ctx.source_replay
                and not ctx.dispatch_bf16
                and replica_pipeline
                and w1 is None
            )
            source = dispatch if shared_x is None else shared_x
            finish_shared = None
            if sw1 is not None and ctx.shared_backward is not None:
                external_z = callback_gate_up(shared_z, source.shape[0], ctx.limit)
                finish_shared = ctx.shared_backward(source, sw1, sw2, external_z, dy, ctx.limit)
            counts = None
            if is_flexbal and ctx.source_replay:
                rows = owner.max_recv_tokens
            else:
                ctx.counts_ready.synchronize()
                if not is_flexbal or ctx.rebuild_dispatch is not None:
                    counts = ctx.backward_layout.tolist()
                    rows = sum(counts)
                else:
                    rows = int(ctx.backward_layout.item())
            maps = routes[:rows]
            # Keep the compact MXFP8 descriptor for the FlexBal kernel. Native and
            # BF16 paths use separate views into capacity-strided raw planes.
            if not ctx.recompute and (not is_flexbal or saved[0].dtype == torch.bfloat16):
                saved = _saved_gate_up_planes(saved[0], rows, owner.intermediate_hidden, ctx.limit)
            token_pair = () if token is None else (token, ts)
            if ctx.rebuild_dispatch is not None:
                padded_rows = sum((n + 63) // 64 * 64 for n in counts)
                rebuilt = ctx.rebuild_dispatch()
                if ctx.dispatch_bf16 and isinstance(rebuilt, (tuple, list)) and len(rebuilt) == 3:
                    raise ValueError("dispatch_bf16 requires raw BF16 X or a directly quantized token-axis X")
                dispatch, scales, token_pair, p = _validate_rebuilt_dispatch(
                    rebuilt, owner, rows, padded_rows, ctx.p_dtype, ctx.recompute
                )
            else:
                if flexbal_fast_path:
                    p = dy.new_empty((0,), dtype=ctx.p_dtype)
                else:
                    p = maps[:, 3].contiguous().view(torch.float32).to(ctx.p_dtype)
                if dispatch is None:
                    dispatch = token
                elif not ctx.source_replay:
                    dispatch = dispatch[:rows]
                    if scales is not None:
                        scales = scales[:rows]
            plan = owner._prepare_w8a8_backward(dy)
            contiguous_dy = dy.contiguous()
            if contiguous_dy is not dy:
                dy.record_stream(caller)
                ctx.allocations.remember((contiguous_dy,))
            if w1 is not None:
                w1.record_stream(caller)
                w2.record_stream(caller)
                dgrad_w1, dgrad_w2 = (w1, w2) if ctx.legacy_weights else (w1.transpose(-1, -2), w2.transpose(-1, -2))
                weights = (*_block_quant(dgrad_w1)[:2], *_block_quant(dgrad_w2)[:2])
            home_weights = weights if physical else ()
            q1, q2, replica = _execution_weights(
                owner,
                weights[:2],
                weights[2:],
                placement,
                ctx.allocations,
                direct_home=bool(home_weights),
                backward=True,
            )
            weights = (*q1, *q2)
            recompute_w1 = saved
            if ctx.recompute and len(saved) == 4:
                recompute_w1 = saved[:2]
                home_weights = (*home_weights, *saved[2:])
            shared = ()
            recompute_shared = sw1 is not None and shared_z is None
            dsw1 = dsw2 = None
            if sw1 is not None and ctx.shared_backward is None:
                if recompute_shared:
                    shared_z = source.new_empty((2, source.shape[0], sw2.numel() // source.shape[-1]))
                if shared_destinations:
                    dsw1, dsw2 = shared_destinations
                else:
                    dsw1 = sw1.new_empty(sw1.shape, dtype=ctx.weight_grad_dtype)
                    dsw2 = sw2.new_empty(sw2.shape, dtype=ctx.weight_grad_dtype)
                shared = (source, sw1, sw2, shared_z, dsw1, dsw2)
                if ctx.shared_mx:
                    if provided_shared is not None:
                        if caller != provided_shared.stream:
                            caller.wait_event(provided_shared.ready)
                        shared_dgrad = provided_shared.dgrad
                        shared_w1 = provided_shared.forward[:2] if recompute_shared else ()
                        if is_flexbal and caller != provided_shared.stream:
                            for plane in shared_w1:
                                plane.record_stream(caller)
                    elif shared_dgrad and ctx.shared_dgrad_ready is not None and caller is not None:
                        caller.wait_event(ctx.shared_dgrad_ready)
                    if recompute_shared:
                        weight_operand = (
                            _shared_block_operand
                            if (not is_flexbal or getattr(owner, "_shared_weight_quant", "1d") == "2d")
                            else _shared_operand
                        )
                        if not shared_w1:
                            gate_up, _ = _canonical_shared_weights(sw1, sw2)
                            shared_w1 = weight_operand(gate_up)
                    if shared_dgrad:
                        dgrad_planes = shared_dgrad
                        if is_flexbal and (provided_shared is None or caller != provided_shared.stream):
                            if caller is not None:
                                for plane in dgrad_planes:
                                    plane.record_stream(caller)
                    else:
                        dgrad_planes = _shared_weight_planes(
                            owner,
                            sw1,
                            sw2,
                            backward=True,
                            cacheable=w1 is None and is_flexbal and getattr(owner, "fuse_shared_and_redispatch", False),
                        )
                    # The fused backward prepares all shared activation planes.
                    # Recompute also needs the forward Gate/Up weight and its scales.
                    if recompute_shared:
                        shared += tuple(shared_w1)
                    shared += tuple(dgrad_planes)
            if capture is not None:
                capture.begin_backward()
            if finish_shared is not None:
                shared_dx, dsw1, dsw2 = finish_shared()
            balance_args = {}
            if physical:
                balance_args = {
                    "balance_map": placement.mapping,
                    "balance_offset": owner._balance_offset,
                    "balance_epoch": owner._gradient_epoch + 1,
                    "replica": replica[0],
                    "home_weights": home_weights,
                }
                balance_args.update(flexbal_fast_path=flexbal_fast_path, route_weights_from_maps=flexbal_fast_path)
            if ctx.separate:
                shared_dx = torch.empty_like(source)
                up = shared_dx if ctx.shared_mx else torch.empty_like(source)
                shared += (shared_dy.contiguous(), shared_dx, up)
            if not is_flexbal and counts is not None and not token_pair:
                balance_args["token_pitch_rows"] = sum((n + 255) // 256 * 256 for n in counts)
            dx, dp, dw1, dw2, timer = plan.backward(
                contiguous_dy,
                p,
                dispatch,
                scales,
                maps,
                offsets,
                () if ctx.recompute else saved,
                (*weights, *recompute_w1) if ctx.recompute else weights,
                ctx.limit,
                capture is not None,
                ctx.allocations,
                shared,
                recompute_shared,
                ctx.source_replay,
                token_pair,
                ctx.dispatch_bf16,
                getattr(owner, "_launch_udma_stages", owner._udma_stages),
                transpose_weight_grad=ctx.legacy_weights and not transpose_output,
                fp32_weight_grad=ctx.weight_grad_dtype == torch.float32,
                weight_grad_out=routed_destinations,
                **balance_args,
            )
            if physical:
                owner._gradient_epoch += 1
            if active_slot is not None and hasattr(owner, "_mark_symmetric_slot_used"):
                owner._mark_symmetric_slot_used(active_slot, caller)
            if routed_destinations or shared_destinations:
                torch.autograd.graph.increment_version((*routed_destinations, *shared_destinations))
            if capture is not None:
                capture.backward = timer
        if ctx.separate and not ctx.shared_mx:
            shared_dx.add_(up)
        if ctx.restore is not None:
            from ._shared_training import restore_grads

            restore_grads(ctx.restore, shared_destinations)
        if finish_shared is not None:
            dx = (dx.float() + shared_dx.float()).to(dx.dtype)
        if transpose_output:
            # Owner reduction writes the canonical tile layout.
            dw1, dw2 = dw1.transpose(-1, -2), dw2.transpose(-1, -2)
            if destinations:
                destinations[0].copy_(dw1)
                destinations[1].copy_(dw2)
            else:
                dw1, dw2 = dw1.contiguous(), dw2.contiguous()
        if destinations:
            dw1 = dw2 = None
        if shared_destinations:
            dsw1 = dsw2 = None
        suffix = (shared_dx if ctx.separate else None, None, None) if ctx.extended else ()
        return None, None, dx, None, dp, dw1, dw2, None, dsw1, dsw2, None, None, None, None, None, None, None, None, *suffix


def _separate_forward(state, output):
    if len(state) == 8:
        state = (*state[:4], *_shared_operand(state[0]), *state[4:])
    return (*state, output)


def _shared_forward_inputs(x, w1, w2, owner, placement=None, save_type="none", limit=0.0, prepared_shared=None):
    if w1 is None:
        return ()
    state = (x, w1, w2, shared_buffer(x, w2.numel() // x.shape[-1], save_type, limit))
    if prepared_shared is None:
        prepared_shared = getattr(placement, "prepared_shared", None)
    if prepared_shared is not None:
        caller = torch.npu.current_stream(x.device)
        if caller != prepared_shared.stream:
            caller.wait_event(prepared_shared.ready)
        return state + prepared_shared.forward
    if owner.shared_precision == "mxfp8":
        prepared = getattr(placement, "shared_weight_planes", None)
        if prepared is None:
            state += _shared_weight_planes(owner, w1, w2, cacheable=False)
        else:
            planes, ready = prepared
            placement.shared_weight_planes = None
            caller = torch.npu.current_stream()
            caller.wait_event(ready)
            for tensor in planes:
                tensor.record_stream(caller)
            state += planes
    return state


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
    return_counts=True,
    prepared_shared=None,
    backward_weights_provider=None,
    shared_x=None,
    shared_out=None,
):
    runtime = buffer._runtime
    with buffer._lock:
        runtime.ensure_alive()
        caller = runtime.use_caller_stream()
        is_flexbal = getattr(buffer, "flexbal", False)
        sequence = getattr(buffer, "_sequence", 0)
        limit = training_clamp(activation_clamp)
        bs, h, f = y.shape[0], buffer.hidden, buffer.intermediate_hidden
        e = buffer.num_experts // runtime.world_size
        match = validate_inputs(buffer, bs, x, ids, p)
        match(y, (bs, h), (torch.bfloat16,), "y")
        weight_types = (torch.bfloat16,) if prepared is None else (torch.float32, torch.bfloat16)
        legacy, _ = _routed_weight_layout(w1, w2, (e, h, f))
        shapes = ((e, 2 * f, h), (e, h, f))
        for weight, (_, n, k), name in zip((w1, w2), shapes, ("l1_weights", "l2_weights")):
            match(weight, (e, k, n) if legacy else (e, n, k), weight_types, name, contiguous=prepared is None)
        bundled_shared = getattr(prepared, "shared", None)
        if prepared is not None:
            if len(prepared) != 2 or not all(isinstance(w, PreparedW8A8Weight) for w in prepared):
                raise ValueError("prepared_weights must contain the two outputs of prepare_w8a8_weights")
            if all(w.forward_pair is not None for w in prepared) or all(w.dgrad_pair is not None for w in prepared):
                prepared = _ordered_pairs(prepared)
            for operand, shape in zip(prepared, shapes):
                if operand.forward_row_major:
                    _check_routed_forward_pair(operand, *shape, "Routed weight")
                elif operand.forward_pair is None or tuple(operand.forward_pair[0].shape) != shape:
                    raise ValueError("Prepared routed weights must match the local layer shape and device")
                if operand.forward_pair[0].device != w1.device:
                    raise ValueError("Prepared routed weights must match the local layer shape and device")
        masters = (sw1, sw2)
        extra = ()
        separate = shared_x is not None or shared_out is not None
        if separate or buffer.num_shared_experts > 1:
            from ._shared_training import prepare

            if buffer.shared_forward is not None or buffer.shared_backward is not None:
                raise ValueError("Multiple or separate shared experts require the built-in training path")
            sw1, sw2, weight_grad_out, extra = prepare(
                buffer.num_shared_experts,
                x,
                y,
                sw1,
                sw2,
                shared_x,
                shared_out,
                weight_grad_out,
                prepared=prepared_shared is not None or bundled_shared is not None,
                other=(w1, w2, ids, p, stats),
            )
        shared = validate_shared(buffer, sw1, sw2, match, prepared_shared, extra[0].shape[1] if separate else None)
        if bundled_shared is not None:
            if prepared_shared is not None:
                raise ValueError("Supply shared weights in either prepared_weights or prepared_shared_weights")
            if (
                not shared
                or not buffer.flexbal
                or not buffer.fuse_shared_and_redispatch
                or buffer.shared_precision != "mxfp8"
                or buffer._shared_weight_quant != "2d"
            ):
                raise ValueError("Prepared shared weights require fused FlexBal with native 2D MXFP8 shared weights")
            bundled_shared.validate(*masters)
            if len(bundled_shared.forward) != 4:
                raise ValueError("prepared_shared_weights requires both forward pairs")
            prepared_shared = bundled_shared
        inputs = (x, ids, p, w1, w2, *shared)
        if prepared_shared is not None:
            inputs = (*inputs, *prepared_shared.forward, *prepared_shared.dgrad)
        if stats is not None:
            match(stats, (e,), (torch.int32,), "cumulative_local_expert_recv_stats")
        input_ranges = validate_flexbal_outputs(inputs, y, stats, collect_ranges=weight_grad_out is not None)
        gradients = torch.is_grad_enabled() and (
            any(t.requires_grad for t in (x, p, w1, w2, *shared)) or (separate and extra[0].requires_grad)
        )
        if backward_weights_provider is not None:
            if not callable(backward_weights_provider) or (
                prepared is None if is_flexbal else (prepared is None and prepared_shared is None)
            ):
                raise ValueError("backward_weights_provider must be callable and requires prepared weights")
        elif gradients and (
            (prepared is not None and any(w.dgrad_pair is None for w in prepared))
            or (prepared_shared is not None and not prepared_shared.dgrad)
        ):
            raise ValueError("Forward-only prepared weights require backward_weights_provider for training")
        fwd_slot, forward_addresses = None, ()
        needs_fwd_stage = False
        if is_flexbal:
            require_dgrad = gradients and backward_weights_provider is None
            fwd_slot, forward_addresses = _require_symmetric_weights(
                buffer,
                prepared,
                need_dgrad=require_dgrad,
                allow_unregistered=True,
            )
            needs_fwd_stage = fwd_slot is None
            if needs_fwd_stage and require_dgrad:
                raise ValueError(
                    "FlexBal requires registered forward and dgrad weights in one layer slot, "
                    "or pass backward_weights_provider to stage framework-quantized weights into slot 0"
                )
        weight_grad_dtype = resolve_weight_grad_dtype(weight_grad_dtype, weight_grad_out)
        destinations = ()
        if weight_grad_out is not None:
            if not gradients:
                raise ValueError("weight_grad_out requires an autograd-enabled W8A8 training call")
            # Provider-backed snapshots can contain just the forward pair.
            routed = (t for operand in (prepared or ()) for t in (*operand.forward_pair, *(operand.dgrad_pair or ())))
            destinations = _validate_weight_grad_out(
                weight_grad_out,
                weight_grad_dtype,
                (w1, w2, *shared),
                routed,
                bool(shared) and getattr(buffer, "shared_backward", None) is None,
                input_ranges=input_ranges,
            )
        placement = None
        experts = e
        if getattr(buffer, "fuse_shared_and_redispatch", False) and (
            buffer.shared_forward
            or buffer.shared_backward
            or buffer.dispatch_rebuilder
            or buffer.dispatch_rebuilder_factory
            or buffer.save_dispatched_x
        ):
            raise ValueError("Fused shared and redispatch requires native shared forward/backward and source replay")
        if is_flexbal:
            from ._rank_plan import W8A8DeviceRankPlan as DeviceRankPlan

            if buffer.dispatch_rebuilder is not None and buffer.dispatch_rebuilder_factory is None:
                raise ValueError("Use dispatch_rebuilder_factory(physical_ids, local_slots) with FlexBal")
            if ids.numel() > buffer.max_recv_tokens:
                raise ValueError("Average execution count exceeds max_recv_tokens")
            if needs_fwd_stage:
                prepared = buffer._stage_symmetric_weights(
                    prepared, slot=0, need_forward=True, need_dgrad=False, caller_stream=caller
                )
                fwd_slot, forward_addresses = _require_symmetric_weights(buffer, prepared, need_dgrad=False)
            timer_capture = getattr(buffer, "_timer_capture", None)
            physical, mapping, workspace = buffer._balance.rank_outputs(ids, timer_capture is not None)
            # Registered weights must be visible before the Planner rendezvous.
            for weight in prepared:
                if caller != weight.stream:
                    caller.wait_event(weight.ready)
            # The fused rank planner consumes the same registered home planes as forward.
            defer_plan = _flexbal_direct_home(buffer)
            if prepared_shared is not None and caller != prepared_shared.stream:
                caller.wait_event(prepared_shared.ready)
            prepare_shared = (
                prepared_shared is None
                and bool(shared)
                and buffer.shared_forward is None
                and buffer.shared_precision == "mxfp8"
            )
            cache_shared = (
                prepare_shared
                and prepared is not None
                and buffer.fuse_shared_and_redispatch
                and not buffer._w8a8_standalone
            )
            reuse_shared_dgrad = (
                prepare_shared
                and gradients
                and buffer.shared_backward is None
                and not cache_shared
                and buffer._shared_weight_quant == "2d"
                and h % 64 == 0
                and (sw2.numel() // h) % 64 == 0
            )
            shared_planes = shared_blocks = weights_ready = None
            if cache_shared:
                _, cached = _shared_weight_snapshot(buffer, (sw1, sw2), backward=False)
                if cached is not None:
                    _, _, shared_planes, _, weights_ready = cached
            enqueue_weights = prepare_shared and shared_planes is None
            before_plan = caller.record_event() if enqueue_weights else None
            if not defer_plan:
                buffer._balance.rank_plan(
                    ids,
                    physical,
                    mapping,
                    workspace,
                    buffer.max_recv_tokens,
                    buffer.flexbal_proportional,
                )
            if enqueue_weights:
                stream = buffer._weight_stream
                stream.wait_event(before_plan)
                with torch.no_grad(), torch.npu.stream(stream):
                    sw1.record_stream(stream)
                    sw2.record_stream(stream)
                    if reuse_shared_dgrad:
                        shared_planes, shared_blocks = _prepare_shared_planes(sw1, sw2)
                    else:
                        shared_planes = _shared_weight_planes(buffer, sw1, sw2, cacheable=cache_shared)
                    weights_ready = stream.record_event()
            placement = DeviceRankPlan(
                physical,
                mapping,
                workspace,
                e,
                buffer.max_recv_tokens,
                buffer.flexbal_proportional,
                fixed_owner=True,
            )
            placement.shared_blocks = shared_blocks
            placement.prepared_shared = prepared_shared
            if defer_plan:
                # Invocation-owned placement, under the buffer lock. Deferred
                # planning requires fully fused execution without callbacks.
                placement._forward_addresses = forward_addresses
                placement.rank_launch = (
                    buffer._balance,
                    (ids, mapping, workspace),
                    buffer.flexbal_proportional,
                )
            if shared_planes is not None:
                placement.shared_weight_planes = (shared_planes, weights_ready)
            if timer_capture is not None and workspace is not None:
                timer_capture.rank_workspace = workspace
            if placement.uses_physical:
                ids, experts = physical, 2 * e
        if is_flexbal:
            buffer._prepare(bs, experts=experts)
        else:
            buffer._prepare(bs)
        # Native forward records the tensors it reads; these originals are converted in Python.
        if prepared is None:
            w1.record_stream(caller)
            w2.record_stream(caller)
        if gradients:
            outputs = W8A8Function.apply(
                buffer,
                limit,
                x,
                ids,
                p,
                w1,
                w2,
                y,
                sw1,
                sw2,
                placement,
                sequence,
                prepared,
                weight_grad_dtype,
                destinations,
                backward_weights_provider,
                fwd_slot,
                prepared_shared,
                *extra,
            )
            y, counts = outputs[:2]
        else:
            provider = getattr(buffer, "shared_forward", None)
            finish = None
            if sw1 is not None and provider is not None:
                finish = start_shared_forward(provider, x, sw1, sw2, False, limit)
            shared_inputs = (
                ()
                if finish is not None
                else _shared_forward_inputs(
                    extra[0] if separate else x, sw1, sw2, buffer, placement, prepared_shared=prepared_shared
                )
            )
            if separate:
                shared_inputs = _separate_forward(shared_inputs, extra[1])
            counts = _launch_forward(
                buffer, x, ids, p, w1, w2, y, limit, "none", False, False, shared_inputs, placement, prepared
            )[0].counts
            if fwd_slot is not None and hasattr(buffer, "_mark_symmetric_slot_used"):
                buffer._mark_symmetric_slot_used(fwd_slot, caller)
            if prepared_shared is not None and placement is not None:
                placement.prepared_shared = None
            if finish is not None:
                finish_shared_forward(finish, y, sw2.numel() // x.shape[-1], "none", limit)
        if placement and placement.uses_physical and (return_counts or stats is not None):
            # Public counts describe logical home experts, including rows a replica executed.
            totals = placement.source_counts()
            counts = totals[:, runtime.rank * e : (runtime.rank + 1) * e].sum(0, dtype=torch.int32)
        if placement is not None:
            buffer._sequence += 1
            buffer.last_plan = placement
        if stats is not None:
            stats.add_(counts)
            stats.record_stream(caller)
    if separate:
        return y, extra[1]
    return y, counts if return_counts else None
