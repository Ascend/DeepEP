"""Shifted four-stream hyper-connections and direct MegaMoE input views.

The functions run in eager Torch on the input device. No framework is
loaded until the caller actually asks for a view or a computation.
"""

import math


def _check(name, value, device, shape, dtype, *, column=False):
    import torch

    if (
        not isinstance(value, torch.Tensor)
        or tuple(value.shape) != shape
        or value.device != device
        or value.dtype != dtype
    ):
        raise ValueError(f"{name} must be {dtype} with shape {shape} on {device}")
    if not value.is_contiguous() and not (column and value.stride(0) == 1 and value.stride(1) >= shape[0]):
        raise ValueError(f"{name} needs contiguous storage" + (" or column-major scales" if column else ""))


def _disjoint(outputs, inputs=()):
    """Validate all writes before the first copy, including byte views of MX scales."""
    spans = []
    for index, tensor in enumerate((*inputs, *outputs)):
        if tensor is None or not tensor.numel():
            continue
        lo = tensor.data_ptr()
        size = 1 + sum((d - 1) * s for d, s in zip(tensor.shape, tensor.stride()))
        hi = lo + size * tensor.element_size()
        if index >= len(inputs) and any(lo < end and start < hi for start, end in spans):
            raise ValueError("mHC output buffers must not overlap inputs or other outputs")
        spans.append((lo, hi))


def mhc_outputs(sym_buffer, num_tokens, *, use_a4=None):
    """Expose live rows of the allocated MX buffers without copying or changing their ownership."""
    import torch

    sym_buffer._runtime.ensure_alive()
    capacity, width = sym_buffer.num_max_tokens_per_rank, sym_buffer.hidden
    if type(num_tokens) is not int or not 0 <= num_tokens <= capacity:
        raise ValueError("num_tokens must be an integer within the allocated capacity")
    packed = sym_buffer.mma_type == "fp4xfp4"
    if use_a4 is not None and use_a4 is not packed:
        raise ValueError("use_a4 must match the buffer precision")
    if width <= 0 or width % 64 or sym_buffer.mma_type not in ("fp4xfp4", "fp8xfp4", "fp8xfp8"):
        raise ValueError("mHC needs an MX buffer with the hidden width divisible by 64")

    device = getattr(sym_buffer.x, "device", None)

    def rows(name, cols, stored, exposed):
        value = getattr(sym_buffer, name)
        _check(name, value, device, (capacity, cols), stored)
        if exposed == torch.int16 and value.storage_offset() % 2:
            raise ValueError(f"{name} requires two-byte alignment for paired scales")
        return value.view(exposed)

    views = {
        "y_fp8": rows("x", width, torch.float8_e4m3fn, torch.float8_e4m3fn),
        "y_fp8_routed_sf": rows("x_sf", width // 32, torch.float8_e8m0fnu, torch.int16),
        "y_fp4": rows("x_fp4", width // 2, torch.uint8, torch.int8) if packed else None,
        "y_routed_sf": rows("x_fp4_sf", width // 32, torch.float8_e8m0fnu, torch.int16) if packed else None,
    }
    # A short batch must not alias even the unused tail of a different view.
    _disjoint(views.values())
    return {name: value[:num_tokens] if value is not None else None for name, value in views.items()}


def _write_mx(source, payload, scales, *, fp4):
    """Round in FP32 at the spacing of each binade, then pack the element codes."""
    import torch

    if payload is None or not source.numel():
        return
    x = source.float().unflatten(-1, (-1, 32))
    peak = x.abs().amax(dim=-1)
    ratio = peak * (1.0 / 7.25) if fp4 else peak.clamp_min(1e-4) / 448.0
    # A rounded log can land directly on the boundary. Compare against the
    # reconstructed power of two before choosing the larger exponent.
    exponent = torch.floor(torch.log2(ratio.clamp_min(2.0**-126)))
    exponent += (torch.exp2(exponent) < ratio).float()
    if fp4:
        exponent = torch.where(ratio < 2.0**-126, -127.0, exponent)
    sf = (exponent + 127).to(torch.uint8)
    amplitude = (x.abs() * torch.exp2(-exponent.unsqueeze(-1))).clamp_max(6.0 if fp4 else 448.0)
    bits = 1 if fp4 else 3
    base = 0 if fp4 else -6
    binade = torch.floor(torch.log2(amplitude.clamp_min(2.0**base)))
    digits = torch.round(amplitude * torch.exp2(bits - binade))
    codes = digits + (binade - base) * (1 << bits) + torch.signbit(x).float() * (8 if fp4 else 128)
    if fp4:
        codes = codes[..., ::2] + 16 * codes[..., 1::2]
    payload.view(torch.uint8).copy_(codes.flatten(1).to(torch.uint8))
    scales.copy_(sf.contiguous().view(torch.int16))


def quantize_mhc_input(sym_buffer, y_bf16, *, use_a4=None):
    """Write already-normalized BF16 rows to the buffer, preserving unused capacity."""
    import torch

    if getattr(y_bf16, "ndim", None) != 2:
        raise ValueError("y_bf16 must be a matrix")
    n = y_bf16.shape[0]
    out = mhc_outputs(sym_buffer, n, use_a4=use_a4)
    _check("y_bf16", y_bf16, sym_buffer.x.device, (n, sym_buffer.hidden), torch.bfloat16)
    _disjoint(out.values(), (y_bf16,))
    with torch.no_grad():
        _write_mx(y_bf16, out["y_fp8"], out["y_fp8_routed_sf"], fp4=False)
        _write_mx(y_bf16, out["y_fp4"], out["y_routed_sf"], fp4=True)


def _scale_for(name, payload, *options):
    selected = [sf for sf in options if sf is not None]
    if len(selected) != int(payload is not None):
        raise ValueError(f"{name} requires one matching scale tensor")
    return selected[0] if selected else None


def mega_mhc(
    x,
    residual,
    shifted_prev_mix,
    post_mix,
    comb_res_mix,
    fn,
    mix_scales,
    mix_bases,
    hc_mult,
    hc_norm_eps,
    hc_pre_eps,
    hc_post_scale,
    sinkhorn_eps,
    num_sinkhorn_iters,
    rmsnorm_weight,
    rmsnorm_eps,
    rmsnorm_scale,
    new_residual,
    new_prev_mix,
    new_post_mix,
    new_comb_res_mix,
    y_bf16=None,
    y_fp8=None,
    y_gemm_sf=None,
    y_routed_sf=None,
    y_shared_sf=None,
    shared_sf_block_m=0,
    y_fp4=None,
    y_fp8_gemm_sf=None,
    y_fp8_routed_sf=None,
):
    """Update mHC state and write one or more of BF16, routed FP4 and shared FP8.

    Residual mixing uses input streams along the first matrix axis. The
    projected pre-mix is for the next call. This call consumes the supplied
    shifted mix for the RMS-normalized output.
    """
    import torch

    if type(hc_mult) is not int or hc_mult != 4:
        raise ValueError("hc_mult must be 4")
    if type(num_sinkhorn_iters) is not int or num_sinkhorn_iters <= 0:
        raise ValueError("num_sinkhorn_iters must be positive")
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] <= 0 or x.shape[1] % 1024:
        raise ValueError("x requires a positive hidden dimension divisible by 1024")
    if y_shared_sf is not None or shared_sf_block_m:
        raise ValueError("Use per-row MX scales instead of a separate shared scale block")
    if all(dst is None for dst in (y_bf16, y_fp8, y_fp4)):
        raise ValueError("At least one activation output is required")
    if any(not math.isfinite(v) or v <= 0 for v in (hc_norm_eps, sinkhorn_eps, rmsnorm_eps)):
        raise ValueError("Normalization epsilons must be positive and finite")
    if not all(math.isfinite(v) for v in (hc_pre_eps, hc_post_scale, rmsnorm_scale)) or hc_pre_eps < 0:
        raise ValueError("Invalid mHC scales or pre-mix epsilon")

    t, h = x.shape
    f, b = torch.float32, torch.bfloat16
    channels = (t, 4, 1)
    matrix = (t, 4, 4)
    inputs = (
        ("x", x, (t, h), b),
        ("residual", residual, (t, 4, h), b),
        ("post_mix", post_mix, channels, f),
        ("comb_res_mix", comb_res_mix, matrix, f),
        ("shifted_prev_mix", shifted_prev_mix, channels, f),
        ("fn", fn, (24, 4 * h), f),
        ("mix_bases", mix_bases, (24,), f),
        ("mix_scales", mix_scales, (3,), f),
        ("rmsnorm_weight", rmsnorm_weight, (h,), f if getattr(rmsnorm_weight, "dtype", None) == f else b),
    )
    states = (
        ("new_residual", new_residual, (t, 4, h), b),
        ("new_comb_res_mix", new_comb_res_mix, matrix, f),
        ("new_post_mix", new_post_mix, channels, f),
        ("new_prev_mix", new_prev_mix, channels, f),
    )
    for name, value, shape, dtype in inputs + states:
        _check(name, value, x.device, shape, dtype)
    for name, value, width, dtype in (
        ("y_bf16", y_bf16, h, b),
        ("y_fp8", y_fp8, h, torch.float8_e4m3fn),
        ("y_fp4", y_fp4, h // 2, torch.int8),
    ):
        if value is not None:
            _check(name, value, x.device, (t, width), dtype)

    # In FP8-only calls the original unqualified scale arguments apply to FP8.
    extra = (y_gemm_sf, y_routed_sf)
    scale4 = _scale_for("y_fp4", y_fp4, *extra) if y_fp4 is not None else None
    scale8 = _scale_for("y_fp8", y_fp8, y_fp8_gemm_sf, y_fp8_routed_sf, *(() if y_fp4 is not None else extra))
    for sf in (scale4, scale8):
        if sf is not None:
            _check("MX scales", sf, x.device, (t, h // 64), torch.int16, column=True)
    _disjoint(
        [entry[1] for entry in states] + [y_bf16, y_fp4, y_fp8, scale4, scale8],
        [entry[1] for entry in inputs],
    )
    if t == 0:
        return

    with torch.no_grad():
        streams = torch.bmm(comb_res_mix.transpose(1, 2), residual.float())
        new_residual.copy_(streams.add_(post_mix * x.float().unsqueeze(1)))
        streams = new_residual.float()
        flat = streams.flatten(1)
        scores = torch.nn.functional.linear(flat, fn)
        scores /= torch.sqrt(flat.square().mean(1, keepdim=True) + hc_norm_eps)
        pre, post, comb = scores.split((4, 4, 16), dim=1)
        new_prev_mix[..., 0].copy_(torch.sigmoid(pre * mix_scales[0] + mix_bases[:4]) + hc_pre_eps)
        new_post_mix[..., 0].copy_(torch.sigmoid(post * mix_scales[1] + mix_bases[4:8]) * hc_post_scale)
        routing = (comb * mix_scales[2] + mix_bases[8:]).reshape(matrix).softmax(dim=-1) + sinkhorn_eps
        for step in range(num_sinkhorn_iters):
            if step:
                routing /= routing.sum(-1, keepdim=True) + sinkhorn_eps
            routing /= routing.sum(-2, keepdim=True) + sinkhorn_eps
        new_comb_res_mix.copy_(routing)

        pooled = (streams * shifted_prev_mix).sum(1).bfloat16().float()
        pooled /= torch.sqrt(pooled.square().mean(-1, keepdim=True) + rmsnorm_eps)
        normalized = (pooled * rmsnorm_weight.float() * rmsnorm_scale).bfloat16()
        if y_bf16 is not None:
            y_bf16.copy_(normalized)
        _write_mx(normalized, y_fp4, scale4, fp4=True)
        _write_mx(normalized, y_fp8, scale8, fp4=False)
