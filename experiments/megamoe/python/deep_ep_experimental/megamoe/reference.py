# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Small NumPy oracle; no custom operators and no communication implementation.

Models finite BF16, MXFP4 and MXFP8 data. Cube accumulation and elementary
functions may round differently from the host.
"""

import numpy as np

FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
_code = np.arange(127)
FP8_POSITIVE = np.where(_code < 8, _code * 2.0**-9, (1 + (_code % 8) / 8) * np.exp2(_code // 8 - 7)).astype(np.float32)


def bf16(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32)


def fp8_decode(codes):
    codes = np.asarray(codes, dtype=np.uint8)
    magnitude = codes & 127
    if np.any(magnitude == 127):
        raise ValueError("FP8 NaN is outside the finite test contract")
    return FP8_POSITIVE[magnitude] * np.where(codes & 128, -1.0, 1.0).astype(np.float32)


def fp8_encode(x):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("FP8 conversion requires finite values")
    return _nearest_even(x, FP8_POSITIVE, 7)


def _nearest_even(x, levels, sign_bit):
    """Round magnitudes with ties resolved by the low bit of the encoding."""
    value = np.minimum(np.abs(x), levels[-1])
    upper = np.searchsorted(levels, value)
    lower = np.maximum(upper - 1, 0)
    dl, du = value - levels[lower], levels[upper] - value
    choose_low = (dl < du) | ((dl == du) & ((lower % 2) == 0))
    code = np.where(choose_low, lower, upper).astype(np.uint8)
    return code | (np.signbit(x).astype(np.uint8) << sign_bit)


def quantize_deepgemm(x, fp4=False):
    """Encode MX rows, retaining FP32 until the payload is rounded.

    Each 32-column group has its own upward-rounded E8M0 scale. The zero
    group in E2M1 has scale byte zero. FP8 uses a nonzero minimum peak.
    """
    x = np.asarray(x, dtype=np.float32)
    if not x.ndim or x.shape[-1] == 0 or x.shape[-1] % 32 or not np.isfinite(x).all():
        raise ValueError("MX encoding needs finite values in groups of 32 columns")
    groups = x.reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    peak = np.max(np.abs(groups), axis=-1)
    if fp4:
        target = peak * np.float32(1 / 7.25)
    else:
        target = np.maximum(peak, np.float32(1e-4)) / np.float32(448)
    # Take log2 in double so a float one ULP above a power of two is
    # distinguishable from that power at large exponents.
    target = np.where(target < np.finfo(np.float32).tiny, 2.0**-127, target.astype(np.float64))
    exponent = np.ceil(np.log2(target)).astype(np.int32)
    normalized = np.ldexp(groups, -exponent[..., None]).reshape(x.shape)
    scales = (exponent + 127).astype(np.uint8)
    if not fp4:
        return fp8_encode(normalized), scales
    codes = _nearest_even(normalized, FP4[:8], 3)
    return codes[..., 0::2] | (codes[..., 1::2] << 4), scales


def rms_weight_data(hidden, seed):
    """Seeded, nonuniform FP32 gamma shared across all ranks."""
    return np.random.default_rng(seed).uniform(0.75, 1.25, size=hidden).astype(np.float32)


def combine_rms_norm(combined, gamma, eps):
    """Round the reduction before normalizing, as for a separate BF16 operator."""
    x = bf16(combined)
    gamma = np.asarray(gamma, dtype=np.float32)
    if gamma.shape != (x.shape[-1],) or not np.isfinite(gamma).all():
        raise ValueError("RMSNorm requires one finite weight per hidden channel")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("RMSNorm epsilon must be positive and finite")
    inv = np.reciprocal(np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps)))
    return bf16((x * inv) * gamma)


def quantize_input(x, *, scale_alg=0):
    """Use exponent-only scaling for inference and the 448 ceiling for W8A8 training."""
    x = bf16(x)
    if x.shape[-1] % 32 or not np.isfinite(x).all():
        raise ValueError("Finite inputs and K divisible by 32 are required")
    blocks = x.reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    maximum = np.abs(blocks).max(axis=-1)
    safe_max = np.maximum(maximum, 2.0**-119)
    if scale_alg == 0:
        exponent = np.maximum(np.floor(np.log2(safe_max)) - 8, -127)
    elif scale_alg == 1:
        exponent = np.ceil(np.log2(safe_max / 448.0))
    else:
        raise ValueError("scale_alg must be 0 or 1")
    scale = np.exp2(exponent).astype(np.float32)
    codes = fp8_encode((blocks / scale[..., None]).reshape(x.shape))
    return codes, (exponent + 127).astype(np.uint8)


def dequantize_input(codes, scales):
    scale = np.exp2(np.asarray(scales, dtype=np.int16) - 127).astype(np.float32)
    return fp8_decode(codes) * np.repeat(scale, 32, axis=-1)


def unpack_weight(pair, *, weight_bits=4):
    packed, scales = pair
    packed = np.asarray(packed, dtype=np.uint8)
    if weight_bits == 4:
        values = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.float32)
        values[..., ::2], values[..., 1::2] = FP4[packed & 15], FP4[packed >> 4]
    elif weight_bits == 8:
        values = fp8_decode(packed)
    else:
        raise ValueError("weight_bits must be 4 or 8")
    shape = (*values.shape[:-1], values.shape[-1] // 32)
    scale = np.exp2(np.asarray(scales, dtype=np.int16).reshape(shape) - 127).astype(np.float32)
    return values * np.repeat(scale, 32, axis=-1)


def make_weights(experts, hidden, intermediate, seed, *, weight_bits=4):
    """Generate FP4 routed or FP8 shared weights and non-uniform E8M0 scales off the hot path."""
    if weight_bits not in (4, 8):
        raise ValueError("weight_bits must be 4 or 8")
    rng = np.random.default_rng(seed)
    result = []
    for n, k in ((2 * intermediate, hidden), (hidden, intermediate)):
        if weight_bits == 4:
            packed = rng.integers(0, 256, (experts, n, k // 2), dtype=np.uint8)
        else:
            # 含FP4无法表示的FP8值，防止Golden只覆盖FP4展开的退化子集。
            packed = fp8_encode(rng.uniform(-6, 6, (experts, n, k)).astype(np.float32))
        exponent = int(np.floor(-0.5 * np.log2(k))) - 2
        scales = rng.integers(127 + exponent - 1, 127 + exponent + 2, (experts, n, k // 64, 2), dtype=np.uint8)
        result.append((packed, scales))
    return tuple(result)


def expert_forward(
    x,
    w1,
    w2,
    *,
    route_weight=None,
    route_weight_before_quant=False,
    routed_mode="a8w4",
    activation_clamp=None,
    soft_clamp=False,
    shared=False,
    panel=False,
    urma=False,
):
    """Evaluate a projection from dequantized input and planar weights.

    A shared expert uses no route weight. In A4W4 plans its input and
    intermediate activations are still FP8.
    """
    if routed_mode not in ("a4w4", "a8w4", "a8w8"):
        raise ValueError("Unknown MX projection mode")
    gate, up = np.split(bf16(x @ w1.T), 2, axis=-1)
    if activation_clamp is not None:
        limit = np.float32(activation_clamp)
        if limit <= 0 or not np.isfinite(limit):
            raise ValueError("SwiGLU needs a positive finite clamp")
        if soft_clamp:
            gate = limit * np.tanh(gate / limit)
            up = limit * np.tanh(up / limit)
        else:
            gate = np.minimum(gate, limit)
            up = np.clip(up, -limit, limit)
    elif soft_clamp:
        raise ValueError("Soft SwiGLU requires activation_clamp")
    value = gate / (1 + np.exp(np.clip(-gate, -80, 80))) * up
    weight = None if route_weight is None else np.asarray(route_weight, dtype=np.float32).reshape(-1, 1)
    if shared and weight is not None:
        raise ValueError("Shared experts do not take routing weights")
    if weight is not None and route_weight_before_quant:
        value *= weight
    # LL uses upward-rounded FP8 scales even for post-GMM2 weighting
    # and the unweighted shared projection. Ordinary A8W4 uses MaxExp.
    # URMA rounds SwiGLU (including pre-weighting when requested)
    # to BF16 before computing each 32-value group's maximum exponent.
    if panel or (route_weight_before_quant and not urma) or routed_mode == "a4w4":
        packed = routed_mode == "a4w4" and not shared
        pair = quantize_deepgemm(value, fp4=packed)
        activation = unpack_weight(pair) if packed else dequantize_input(*pair)
    else:
        activation = dequantize_input(*quantize_input(value))
    result = bf16(activation @ w2.T)
    if weight is not None and not route_weight_before_quant:
        result *= weight
    return result


def local_reference(
    x,
    indices,
    weights,
    l1,
    l2,
    first_expert,
    *,
    route_weight_before_quant=False,
    routed_mode="a8w4",
    activation_clamp=None,
    soft_clamp=False,
):
    """One owner's contribution, before adding shared results or normalizing."""
    result = np.zeros_like(x, dtype=np.float32)
    for local in range(len(l1)):
        token, slot = np.where(indices == first_expert + local)
        if token.size:
            contribution = expert_forward(
                x[token],
                l1[local],
                l2[local],
                route_weight=weights[token, slot],
                route_weight_before_quant=route_weight_before_quant,
                routed_mode=routed_mode,
                activation_clamp=activation_clamp,
                soft_clamp=soft_clamp,
            )
            np.add.at(result, token, contribution)
    return result


def row_relative_rmse(actual, expected, *, limit=0.02, atol=2.0**-14):
    """Worst token RMS error, with an absolute noise floor for silent rows."""
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape or expected.ndim != 2 or expected.shape[-1] == 0:
        raise ValueError("Expected two matching token-by-hidden matrices")
    if limit <= 0 or atol <= 0:
        raise ValueError("Relative and absolute tolerances must be positive")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        return float("inf")
    rms = np.sqrt(np.mean(expected * expected, axis=1))
    error = np.sqrt(np.mean((actual - expected) ** 2, axis=1))
    return float(np.max(error / np.maximum(rms, atol / limit), initial=0.0))


def error_metrics(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError("Reference and result shapes differ")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        return {"finite": False, "relative_rmse": None, "max_abs": None}
    diff = actual.astype(np.float64) - expected
    denominator = max(float(np.sqrt(np.mean(expected.astype(np.float64) ** 2))), 1e-12)
    return {
        "finite": True,
        "relative_rmse": float(np.sqrt(np.mean(diff**2))) / denominator,
        "max_abs": float(np.abs(diff).max(initial=0)),
    }
