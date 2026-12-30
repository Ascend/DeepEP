# Copyright (c) 2026, Lu Lu
# Modified by guofanfeng 2026

"""NPU small-op reference with MegaMoE's declared numerical boundaries.

BigOp and the auxiliary contract reference share FP32 activation/derivative
arithmetic and ordered FP32 route sums, with BF16 GEMM inputs and outputs.
CPU FP64 mathematical truth is implemented independently in cpu_reference.py.
"""

import torch


BIGOP_REFERENCE_VERSION = "fp32-boundaries-v3-topk-dtype"


def _grouped_matmul(input_tokens, weight, tokens_per_expert):
    """BigOp split-M grouped GEMM; group_list contains counts, not prefix sums."""
    import torch_npu

    group_list = tokens_per_expert.to(torch.int64).to(input_tokens.device)
    # A single split-M weight retains its expert axis, including E=1.
    weight_list = (
        [weight.contiguous()]
        if weight.shape[0] == 1
        else [weight[expert].contiguous() for expert in range(weight.shape[0])]
    )
    return torch_npu.npu_grouped_matmul(
        [input_tokens.contiguous()],
        weight_list,
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
    )[0]


def _grouped_wgrad(input_tokens, grad_output, tokens_per_expert):
    """BigOp grouped weight gradient; preserve the transposed left-hand view."""
    import torch_npu

    group_list = tokens_per_expert.to(torch.int64).to(input_tokens.device)
    return torch_npu.npu_grouped_matmul(
        [input_tokens.T],
        [grad_output],
        group_list=group_list,
        split_item=3,
        group_type=2,
        group_list_type=1,
    )[0]


def _clipped_swiglu_npu(gate_up, limit, grad=None):
    """Independent FP32 CANN activation used by FSDPTurbo's clipped path."""
    from cann_ops_nn import clipped_swiglu, clipped_swiglu_grad

    args = dict(
        group_index=None,
        dim=-1,
        alpha=1.0,
        limit=limit or torch.finfo(torch.float32).max,
        bias=0.0,
        interleaved=False,
        clamp_mode=0,
    )
    x = gate_up.float().contiguous()
    if grad is None:
        return clipped_swiglu(x, **args)
    dy = grad.float().contiguous()
    try:
        return clipped_swiglu_grad(dy, x, **args)
    except TypeError as error:
        if "_clipped_swiglu_grad() takes 2 positional arguments" not in str(error):
            raise
        # Some CANN wheels expose keyword-only attributes through the implementation.
        from importlib import import_module

        op = import_module("cann_ops_nn.ops.activation.clipped_swiglu_grad.clipped_swiglu_grad")
        return op._clipped_swiglu_grad(dy, x, **args)


def shared_bf16_activation(gate, up, limit, *, w8a8=False):
    """Reference for native BF16 shared experts, independent of the training kernel."""

    class NativeSwiGLU(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate_up):
            ctx.save_for_backward(gate_up)
            # Both clipped and unclipped BF16 shared experts use accurate FP32 division.
            if not w8a8:
                return _swiglu_fp32(gate_up, limit)
            return _clipped_swiglu_npu(gate_up, limit)

        @staticmethod
        def backward(ctx, grad):
            (gate_up,) = ctx.saved_tensors
            if not w8a8 or not limit:
                _, dg, du = _shared_swiglu_backward(grad, gate_up, limit, w8a8=w8a8)
                return torch.cat((dg, du), dim=-1).to(gate_up.dtype)
            return _clipped_swiglu_npu(gate_up, limit, grad)

    return NativeSwiGLU.apply(torch.cat((gate, up), dim=-1))


def _shared_swiglu_backward(dh, gate_up, limit, clip_source=None, *, w8a8=False):
    """Shared projection gradients and the BF16 activation consumed by dW2."""
    h, dg, du = _swiglu_h_and_grads(dh, gate_up, limit, clip_source, w8a8=w8a8)
    return h.bfloat16(), dg, du


def _swiglu_h_and_grads(dh, gate_up, limit, clip_source=None, *, w8a8=False):
    """Return unweighted FP32 H and BF16 projection gradients."""
    gate, up, gate_mask, up_mask = _activation_operands(gate_up, limit, clip_source)
    if gate.device.type == "npu" and w8a8 and limit > 0:
        # Clipped W8A8 legacy SwiGLU helper.
        z = torch.cat((gate, up), dim=-1)
        h = _clipped_swiglu_npu(z, limit)
        dg, du = _clipped_swiglu_npu(z, limit, dh).chunk(2, dim=-1)
        return h, (dg * gate_mask).bfloat16(), (du * up_mask).bfloat16()
    denominator = 1.0 + torch.exp(-gate)
    sigmoid = 1.0 / denominator
    if w8a8 and not limit:
        silu = _clipped_swiglu_npu(torch.cat((gate, torch.ones_like(gate)), dim=-1), 0.0)
    else:
        silu = gate / denominator
    slope = 1.0 + (1.0 - sigmoid) * gate
    dh = dh.float()
    dgate = ((dh * up) * sigmoid) * slope
    dup = dh * silu
    if 0 < limit < torch.finfo(torch.float32).max:
        dgate = torch.where(gate_mask, dgate, 0.0)
        dup = torch.where(up_mask, dup, 0.0)
    return silu * up, dgate.bfloat16(), dup.bfloat16()


@torch.no_grad()
def run_shared_bf16_reference(x, w1, w2, dy, activate, *, save_mode="bf16", limit=0.0, framework_forward=False):
    """Use grouped weight gradients and keep the shared forward uncompressed."""
    if save_mode not in ("bf16", "mxfp8", "none"):
        raise ValueError(f"Unresolved shared save mode: {save_mode}")
    gate_weight, up_weight = w1[0].chunk(2)
    counts = torch.tensor([x.size(0)], dtype=torch.int64, device=x.device)

    def project(*, external=False):
        # The external forward saves the framework's linear results verbatim.
        if external:
            return torch.nn.functional.linear(x, gate_weight), torch.nn.functional.linear(x, up_weight)
        # At H=7168, F=2560 dense linear rounds some of the last 512 columns
        # differently. Use the same split-M, single-expert GEMM contract as routed.
        return tuple(_grouped_matmul(x, w.T.unsqueeze(0), counts) for w in (gate_weight, up_weight))

    @torch.enable_grad()
    def tracked_activation(gate, up):
        # Keep the supplied activation's derivative, including framework-specific clipping.
        return activate(gate.requires_grad_().float(), up.requires_grad_().float()).bfloat16()

    gate, up = project(external=framework_forward)
    hp = tracked_activation(gate, up) if save_mode == "bf16" else activate(gate.float(), up.float()).bfloat16()
    y = torch.nn.functional.linear(hp, w2[0])
    dh = _grouped_matmul(dy, w2, counts)
    if save_mode == "mxfp8":
        raw = torch.cat((gate, up), dim=-1)
        hp, dgate, dup = _shared_swiglu_backward(dh, _w8a8_saved_roundtrip(raw), limit, raw)
    else:
        if save_mode == "none":
            gate, up = project()
            hp = tracked_activation(gate, up)
        dgate, dup = torch.autograd.grad(hp, (gate, up), dh)

    dx = (dgate @ gate_weight).float() + (dup @ up_weight).float()
    dw_gate = _grouped_wgrad(dgate, x, counts)
    dw_up = _grouped_wgrad(dup, x, counts)
    dw1 = torch.cat((dw_gate, dw_up), dim=-2).reshape_as(w1)
    dw2 = _grouped_wgrad(dy, hp, counts).reshape_as(w2)
    return y, dx.bfloat16(), dw1, dw2


def _round_to_e4m3fn(value):
    """BigOp saturated E4M3FN arithmetic with ties-to-even rounding."""
    magnitude = value.abs().clamp(max=448.0)
    tiny = torch.finfo(torch.float32).tiny
    exponent = torch.floor(torch.log2(magnitude.clamp_min(tiny))).clamp(-6, 8)
    quantum = torch.where(magnitude < 2.0**-6, 2.0**-9, torch.exp2(exponent - 3.0))
    rounded = (torch.round(magnitude / quantum) * quantum).clamp(max=448.0)
    return torch.where(value < 0, -rounded, rounded)


def _decode_e8m0(code):
    # Generate the independent oracle on CPU. NPU exp2 can drop 2**-126.
    table = torch.tensor([2.0 ** (i - 127) for i in range(255)] + [float("nan")], dtype=torch.float32)
    return table.to(code.device)[code.long()]


def _w8a8_saved_roundtrip(value):
    """W8A8 uses ceiling scaling and retains the sign of underflowed activations."""
    if value.shape[-1] % 32:
        raise ValueError("MXFP8 saved-state baseline requires last dimension % 32 == 0")
    blocks = value.reshape(-1, value.shape[-1] // 32, 32)
    maximum = blocks.float().abs().amax(dim=-1, keepdim=True)
    bits = maximum.contiguous().view(torch.int32)
    raw_biased = bits >> 23
    # Match device ceil(log2(amax / 448)): 448 = 1.75 * 2^8 (FP32 mantissa 0x600000).
    ceiled_biased = (bits + 0x001FFFFF) >> 23
    code = torch.where(raw_biased == 255, 255, (ceiled_biased - 8).clamp_min(0))
    scale = _decode_e8m0(code)
    # E8M0 code zero is the NPU multiplier floor, including tiny normal BF16 groups.
    inverse_code = torch.where(code == 255, 255, 254 - code)
    reciprocal = torch.where(code == 0, 0.0, _decode_e8m0(inverse_code)).to(torch.bfloat16)
    normalized = (blocks * reciprocal).to(torch.bfloat16).float()
    rounded = torch.copysign(_round_to_e4m3fn(normalized), normalized)
    return (rounded * scale).to(torch.bfloat16).reshape(value.shape)


def _mxfp8_saved_roundtrip(value):
    """BigOp BF16 reciprocal scaling, E4M3 RINT and BF16 decoding per 32 values."""
    if value.shape[-1] % 32:
        raise ValueError("MXFP8 saved-state baseline requires last dimension % 32 == 0")
    blocks = value.reshape(-1, value.shape[-1] // 32, 32)
    maximum = blocks.float().abs().amax(dim=-1, keepdim=True)
    exponent = (torch.floor(torch.log2(maximum.clamp_min(torch.finfo(torch.float32).tiny))) - 8.0).clamp(-127, 127)
    exponent = torch.where(maximum == 0, -127.0, exponent)
    scale = torch.exp2(exponent)
    reciprocal = torch.exp2(-exponent).to(torch.bfloat16)
    normalized = (blocks * reciprocal).to(torch.bfloat16).float()
    return (_round_to_e4m3fn(normalized) * scale).to(torch.bfloat16).reshape(value.shape)


def _activation_operands(gate_up, limit, raw=None):
    """Clip FP32 operands; MXFP8 derivative masks use raw forward decisions."""
    gate, up = gate_up.float().chunk(2, dim=-1)
    gate_mask = up_mask = 1.0
    if 0 < limit < torch.finfo(torch.float32).max:
        raw_gate, raw_up = (gate_up if raw is None else raw).float().chunk(2, dim=-1)
        gate_mask = raw_gate <= limit
        up_mask = (raw_up >= -limit) & (raw_up <= limit)
        gate = torch.where(raw_gate > limit, limit, gate)
        up = torch.where(raw_up < -limit, -limit, up)
        up = torch.where(raw_up > limit, limit, up)
        # Decoding can cross a boundary even when the raw value was inside.
        # Clip the reconstructed operand, retaining the original gradient mask.
        gate, up = gate.clamp_max(limit), up.clamp(-limit, limit)
    return gate, up, gate_mask, up_mask


def _swiglu_fp32(gate_up, limit, raw=None):
    gate, up, _, _ = _activation_operands(gate_up, limit, raw)
    silu = gate / (1.0 + torch.exp(-gate))
    return silu * up


def _swiglu_backward_fp32(grad_h, gate_up, limit, raw=None):
    """Keep dH and the derivative in FP32; only dGate/dUp are BF16 outputs."""
    gate, up, gate_mask, up_mask = _activation_operands(gate_up, limit, raw)
    denominator = 1.0 + torch.exp(-gate)
    silu = gate / denominator
    sigmoid = torch.ones_like(gate) / denominator
    grad_h = grad_h.float()
    dg = (grad_h * up) * (sigmoid * (1.0 + gate * (1.0 - sigmoid))) * gate_mask
    du = grad_h * silu * up_mask
    return torch.cat((dg, du), dim=-1).to(gate_up.dtype)


@torch.no_grad()
def run_baseline(
    inputs,
    device,
    expert_start,
    save_mode="bf16",
    swiglu_limit=0.0,
    *,
    reference="megamoe",
    trace=None,
    inference=False,
):
    """Run the selected reference with public w1=[E,2F,H], w2=[E,H,F].

    Pack expert-major, then source-rank/token order. The reference names select
    reporting roles, not different rounding rules. Forward stays uncompressed;
    backward reuses saved Gate/Up or recomputes them for save=none.
    """
    if save_mode not in ("none", "bf16", "mxfp8"):
        raise ValueError(f"Unresolved save mode: {save_mode}")
    if reference not in ("megamoe", "bigop"):
        raise ValueError(f"Unknown NPU reference: {reference}")
    ids = inputs["ids"]
    indices = [(ids == expert_start + expert).nonzero(as_tuple=True) for expert in range(len(inputs["w1"]))]
    counts = torch.tensor([rows.numel() for rows, _ in indices], dtype=torch.int64, device="cpu")
    rows = torch.cat([rows for rows, _ in indices])
    slots = torch.cat([slots for _, slots in indices])
    result = {
        "ids": ids,
        "routes": [],
        "counts": counts,
        "reference": reference,
        "topk_weight_dtype": inputs["p"].dtype,
    }
    if inference:
        result["weights"] = inputs["p"]
    if trace is not None:
        trace.update(rows=rows.clone(), slots=slots.clone(), counts=counts.clone())
    if not rows.numel():
        if inference:
            return result
        result.update(
            dw1=torch.zeros(inputs["w1"].shape, dtype=torch.bfloat16, device="cpu"),
            dw2=torch.zeros(inputs["w2"].shape, dtype=torch.bfloat16, device="cpu"),
        )
        return result

    def tensor(value):
        return value.to(device=device, dtype=torch.bfloat16).contiguous()

    x = tensor(inputs["x"][rows])
    weight1 = tensor(inputs["w1"].transpose(1, 2))
    weight2 = tensor(inputs["w2"].transpose(1, 2))
    forward_z = _grouped_matmul(x, weight1, counts)
    forward_h = _swiglu_fp32(forward_z, swiglu_limit)
    if inference:
        expert_y = _grouped_matmul(forward_h.to(forward_z.dtype), weight2, counts)
        result["routes"].append({"rows": rows, "slots": slots, "y": expert_y.cpu()})
        return result
    dy = tensor(inputs["dy"][rows])
    p = inputs["p"][rows, slots, None].to(device=device).contiguous()
    forward_hp = (forward_h * p.float()).to(forward_z.dtype)
    y = _grouped_matmul(forward_hp, weight2, counts)

    raw_z = _grouped_matmul(x, weight1, counts) if save_mode == "none" else forward_z
    z = _mxfp8_saved_roundtrip(raw_z) if save_mode == "mxfp8" else raw_z
    raw = raw_z if save_mode == "mxfp8" else None
    h = _swiglu_fp32(z, swiglu_limit, raw)
    hp = (h * p.float()).to(z.dtype)
    dhp = _grouped_matmul(dy, weight2.transpose(1, 2).contiguous(), counts)
    dw2 = _grouped_wgrad(hp, dy, counts).reshape_as(weight2).transpose(1, 2).contiguous()
    dp = (dhp.float() * h).sum(dim=-1).to(p.dtype)
    grad_swiglu = dhp.float() * p.float()
    dz = _swiglu_backward_fp32(grad_swiglu, z, swiglu_limit, raw)
    dx = _grouped_matmul(dz, weight1.transpose(1, 2).contiguous(), counts)
    dw1 = _grouped_wgrad(x, dz, counts).reshape_as(weight1).transpose(1, 2).contiguous()
    if trace is not None:
        # These are reference-side NPU intermediates, not fused-kernel dumps.
        trace.update(
            (name, value.detach().cpu().clone())
            for name, value in dict(raw_z=raw_z, forward_y=y, z=z, h=h, hp=hp, dhp=dhp, dp=dp, dz=dz).items()
        )
    result.update(dw1=dw1.cpu(), dw2=dw2.cpu())
    y, dx, dp = y.cpu(), dx.cpu(), dp.cpu()
    offset = 0
    for expert, (expert_rows, expert_slots) in enumerate(indices):
        stop = offset + expert_rows.numel()
        if stop > offset:
            result["routes"].append(
                {
                    "rows": expert_rows,
                    "slots": expert_slots,
                    "y": y[offset:stop],
                    "dx": dx[offset:stop],
                    "dp": dp[offset:stop],
                }
            )
        else:
            result["dw1"][expert].zero_()
            result["dw2"][expert].zero_()
        offset = stop
    return result


@torch.no_grad()
def unpermute_routes(buffer, ids, device, *, reference="megamoe", topk_weight_dtype=torch.bfloat16):
    """Combine transported routes using the selected numerical contract.

    buffer=[M,TopK,2H+1] carries BF16 y/dx and input-dtype dp exactly as FP32.
    Both reference roles combine y and dx in TopK order in FP32, then cast once.
    """
    if reference not in ("megamoe", "bigop", "w8a8"):
        raise ValueError(f"Unknown NPU reference: {reference}")
    m, topk = ids.shape
    hidden = (buffer.shape[-1] - 1) // 2
    if topk_weight_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Route-weight gradients require BF16 or FP32")
    result = {"dtopk_weights": buffer[:, :, -1].to(topk_weight_dtype).clone()}
    routes = buffer[:, :, : 2 * hidden].to(device=device, dtype=torch.bfloat16)
    y = torch.zeros((m, hidden), dtype=torch.float32, device=device)
    dx = torch.zeros((m, hidden), dtype=torch.float32, device=device)
    for slot in range(topk):
        y += routes[:, slot, :hidden].float()
        dx += routes[:, slot, hidden:].float()
    return {**result, "y": y.to(torch.bfloat16).cpu(), "dx": dx.to(torch.bfloat16).cpu()}
