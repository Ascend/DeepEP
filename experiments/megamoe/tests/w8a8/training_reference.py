# Copyright (c) 2026, Lu Lu

"""W8A8 training oracle using independent Torch NPU quantization and GEMMs.

Inputs are the global token snapshot and the weights belonging to this rank.
Expert rows follow expert, source rank, token, TopK slot order.
"""

import torch

from experiments.megamoe.tests.bf16.npu_baseline import (
    _activation_operands,
    _decode_e8m0,
    _w8a8_saved_roundtrip,
)
from experiments.megamoe.tests.w8a8.block_weights import block_quant


def feature_quant(value):
    """Group each row along its feature axis."""
    import torch_npu

    return torch_npu.npu_dynamic_mx_quant(
        value.contiguous(), axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn, scale_alg=1
    )


def block_weight_quant(value):
    return block_quant(value)[:2]


def weight_quantizer(mode):
    return {"2d": block_weight_quant, "1d": feature_quant}[mode]


def decode_feature(pair):
    data, scale = pair
    width = data.size(1)
    # E8M0 is stored as exponent bytes. Take its bit pattern, then expand
    # each scale over the corresponding 32 columns.
    values = _decode_e8m0(scale.view(torch.uint8).flatten(1))
    return (data.float() * values.repeat_interleave(32, dim=1)[:, :width]).to(torch.bfloat16)


def token_quant(value):
    """Group along the token axis of a single expert, zero-padding its tail."""
    padded_rows = (value.size(0) + 63) // 64 * 64
    packed = value.new_zeros((value.size(1), padded_rows))
    packed[:, : value.size(0)].copy_(value.T)
    return feature_quant(packed)


def mx_matmul(left, right, *, output_dtype=torch.bfloat16):
    """Inputs are independent E4M3/E8M0 pairs in [M,K] and [N,K] order."""
    import torch_npu

    a, sa = left
    b, sb = right
    return torch_npu.npu_quant_matmul(
        a,
        b.T,
        sb.transpose(0, 1),
        pertoken_scale=sa,
        output_dtype=output_dtype,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )


def _routed_forward_swiglu(gate_up, limit):
    # Keep H in FP32 and evaluate silu(g) * u via g * sigmoid(g) * u
    # (bitwise identical to torch_npu.npu_swiglu on Ascend 950).
    g, u, _, _ = _activation_operands(gate_up, limit)
    if gate_up.device.type == "npu":
        import torch_npu

        return torch_npu.npu_swiglu(torch.cat((g, u), dim=-1), dim=-1)
    return (g * torch.sigmoid(g)) * u


def _dual_axis_dp(products):
    """Match Ascend 950 FP32 AR without letting the routed row count select the reduction tree."""
    width = products.size(-1)
    main = 1 << (width.bit_length() - 1)
    tail = width - main
    if tail:
        products = torch.cat((products[:, :tail] + products[:, main:], products[:, tail:main]), dim=1)
    # AR folds 16 consecutive vectors at a time, then folds the remaining vectors.
    lanes = 64
    while main > lanes:
        group = min(16 * lanes, main)
        blocks = products.reshape(len(products), main // group, group)
        while group > lanes:
            group //= 2
            blocks = blocks[..., :group] + blocks[..., group:]
        products = blocks.flatten(1)
        main = products.size(-1)
    return products.sum(dim=-1)


def _dual_axis_backward(dh, gate_up, limit, clip_source=None):
    # Match FP32 SwiGLU reference gradient order:
    #   sig  = sigmoid(g)
    #   silu = g * sig
    #   h    = silu * u (FP32, passed directly to MXFP8 quantization without BF16 rounding)
    #   dg   = ((dh * u) * sig) * (1 + g * (1 - sig))
    #   du   = dh * silu
    g, u, gate_mask, up_mask = _activation_operands(gate_up, limit, clip_source)
    sig = torch.sigmoid(g)
    silu = g * sig
    h = silu * u
    dh_fp32 = dh.float()
    dg = ((dh_fp32 * u) * sig) * (1.0 + g * (1.0 - sig))
    du = dh_fp32 * silu
    if 0 < limit < torch.finfo(torch.float32).max:
        dg = torch.where(gate_mask, dg, 0.0)
        du = torch.where(up_mask, du, 0.0)
    return h, dg.bfloat16(), du.bfloat16()


class SharedMXLinear(torch.autograd.Function):
    """Dense shared projection using independently quantized forward, dgrad and wgrad operands."""

    @staticmethod
    def forward(ctx, x, weight, weight_quant=None):
        ctx.save_for_backward(x, weight)
        ctx.weight_quant = weight_quant or feature_quant
        return mx_matmul(feature_quant(x), ctx.weight_quant(weight))

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dx = mx_matmul(feature_quant(dy), ctx.weight_quant(weight.T))
        dw = mx_matmul(token_quant(dy), token_quant(x))
        return (dx, dw, None)[: len(ctx.needs_input_grad)]


@torch.no_grad()
def run_shared_mx_reference(
    x,
    w1,
    w2,
    dy,
    limit,
    *,
    weight_quant=None,
    weight_grad_dtype=torch.float32,
    forward_activation=None,
    backward_activation=None,
    save_mode="bf16",
    dx_mode="split",
):
    """Return y, dX and native-dtype dW1/dW2. Optionally return both dX variants by name."""
    if save_mode not in ("bf16", "mxfp8", "none"):
        raise ValueError(f"Unresolved shared save mode: {save_mode}")
    quant = weight_quant or block_weight_quant
    gate_weight, up_weight = w1[0].chunk(2)
    x_feature = feature_quant(x)

    def project():
        return torch.cat([mx_matmul(x_feature, quant(weight)) for weight in (gate_weight, up_weight)], dim=-1)

    raw = project()
    if forward_activation is None:
        forward_hp = _routed_forward_swiglu(raw, limit)
    else:
        gate, up = raw.float().chunk(2, dim=-1)
        forward_hp = forward_activation(gate, up).bfloat16()
    y = mx_matmul(feature_quant(forward_hp), quant(w2[0]))

    gate_up = project() if save_mode == "none" else raw
    clip_source = None
    if save_mode == "mxfp8":
        gate_up = _w8a8_saved_roundtrip(raw)
        clip_source = raw
    dh = mx_matmul(feature_quant(dy), quant(w2[0].T))
    if backward_activation is None:
        h, dgate, dup = _dual_axis_backward(dh, gate_up, limit, clip_source)
        hp = h
    else:
        # A framework backward differentiates its own activation. For compressed
        # state reconstruct finite FP32 inputs and apply the raw masks separately.
        # At the inclusive boundary a decoded value may retain a nonzero gradient.
        masked = clip_source is not None and 0 < limit < torch.finfo(torch.float32).max
        if masked:
            gate, up, gate_mask, up_mask = _activation_operands(gate_up, limit, clip_source)
        else:
            gate, up = gate_up.float().chunk(2, dim=-1)
        with torch.enable_grad():
            gate, up = gate.detach().requires_grad_(), up.detach().requires_grad_()
            hp = backward_activation(gate, up).bfloat16()
            dgate, dup = torch.autograd.grad(hp, (gate, up), dh)
        if masked:
            dgate = torch.where(gate_mask, dgate, 0.0)
            dup = torch.where(up_mask, dup, 0.0)
        dgate, dup = dgate.bfloat16(), dup.bfloat16()
    dz = torch.cat((dgate, dup), dim=-1)
    if dx_mode not in ("split", "merged", "both"):
        raise ValueError(f"Unknown shared dX reference: {dx_mode}")
    dx_variants = {}
    if dx_mode != "merged":
        dx_gate = mx_matmul(feature_quant(dgate), quant(gate_weight.T))
        dx_up = mx_matmul(feature_quant(dup), quant(up_weight.T))
        dx_variants["split"] = (dx_gate.float() + dx_up.float()).bfloat16()
    if dx_mode != "split":
        # Both halves start on MX group boundaries. Only the complete
        # Gate-then-Up reduction is rounded to BF16.
        if gate_weight.size(0) % 32:
            raise ValueError("Merged shared dX requires MX-aligned Gate and Up halves")
        dx_variants["merged"] = mx_matmul(feature_quant(dz), quant(w1[0].T))
    dx = dx_variants if dx_mode == "both" else dx_variants[dx_mode]
    dw1 = mx_matmul(token_quant(dz), token_quant(x), output_dtype=weight_grad_dtype).unsqueeze(0)
    dw2 = mx_matmul(token_quant(dy), token_quant(hp), output_dtype=weight_grad_dtype).unsqueeze(0)
    return y, dx, dw1, dw2


@torch.no_grad()
def run_reference(
    inputs,
    device,
    expert_start,
    save_mode="mxfp8",
    swiglu_limit=0.0,
    *,
    x_wire="bf16",
    weight_quant=None,
    weight_grad_dtype=torch.float32,
):
    """Return route results and rank-local weight gradients on CPU."""
    if save_mode not in ("bf16", "mxfp8", "none"):
        raise ValueError(f"Unresolved W8A8 save mode: {save_mode}")
    if x_wire not in ("mxfp8", "bf16"):
        raise ValueError("The X communication dtype must be mxfp8 or bf16")
    ids, x, dy, p, w1, w2 = (inputs[key] for key in ("ids", "x", "dy", "p", "w1", "w2"))
    # Use the original BF16 inputs for both independent directions.
    if any(t.dtype != torch.bfloat16 for t in (x, dy, w1, w2)):
        raise TypeError("X, dY, W1 and W2 must be BF16")
    weight_quant = weight_quant or block_weight_quant
    indices = [(ids == expert_start + i).nonzero(as_tuple=True) for i in range(w1.size(0))]
    result = dict(
        ids=ids,
        counts=torch.tensor([rows.numel() for rows, _ in indices], dtype=torch.int64),
        routes=[],
        dw1=torch.zeros_like(w1, device="cpu", dtype=weight_grad_dtype),
        dw2=torch.zeros_like(w2, device="cpu", dtype=weight_grad_dtype),
        reference="w8a8",
        topk_weight_dtype=p.dtype,
    )
    for expert, (rows, slots) in enumerate(indices):
        if rows.numel() == 0:
            continue
        xr, do, prob = (value.to(device) for value in (x[rows], dy[rows], p[rows, slots, None]))
        w1e, w2e = w1[expert].to(device), w2[expert].to(device)
        x_feature, w1_forward = feature_quant(xr), weight_quant(w1e)
        raw = mx_matmul(x_feature, w1_forward)
        forward_hp = _routed_forward_swiglu(raw, swiglu_limit) * prob.float()
        y = mx_matmul(feature_quant(forward_hp), weight_quant(w2e))

        clip_source = None
        if save_mode == "mxfp8":
            clip_source = raw
            z = _w8a8_saved_roundtrip(raw)
        elif save_mode == "none":
            z = mx_matmul(x_feature, w1_forward)
        else:
            z = raw

        do_feature = feature_quant(do)
        dhp = mx_matmul(do_feature, weight_quant(w2e.T))
        h, dg, du = _dual_axis_backward(dhp.float() * prob.float(), z, swiglu_limit, clip_source)
        hp = h * prob.float()
        dz = torch.cat((dg, du), dim=-1)
        dp = _dual_axis_dp(dhp.float() * h).to(p.dtype)
        dy_wgrad = decode_feature(do_feature) if x_wire == "mxfp8" else do
        result["dw2"][expert].copy_(
            mx_matmul(token_quant(dy_wgrad), token_quant(hp), output_dtype=weight_grad_dtype).cpu()
        )
        # Scheme A derives the wgrad input from the actual FP8 payload;
        # scheme B takes both directions directly from the dispatched BF16.
        x_wgrad = decode_feature(x_feature) if x_wire == "mxfp8" else xr
        result["dw1"][expert].copy_(
            mx_matmul(token_quant(dz), token_quant(x_wgrad), output_dtype=weight_grad_dtype).cpu()
        )
        dx = mx_matmul(feature_quant(dz), weight_quant(w1e.T))
        result["routes"].append(dict(rows=rows, slots=slots, y=y.cpu(), dx=dx.cpu(), dp=dp.cpu()))
    return result
