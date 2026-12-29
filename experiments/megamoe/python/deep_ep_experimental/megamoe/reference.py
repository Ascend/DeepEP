# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Small NumPy oracle; no custom operators and no communication implementation.

Finite test data only. BF16/GMM output rounding and MXFP8 intermediate rounding
are modeled; this is not a bitwise emulator of Cube accumulation or exp.
"""

import numpy as np
from .numerics import normalize_clamp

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
    value = np.minimum(np.abs(x), 448)
    upper = np.searchsorted(FP8_POSITIVE, value).clip(0, 126)
    lower = np.maximum(upper - 1, 0)
    dl, du = value - FP8_POSITIVE[lower], FP8_POSITIVE[upper] - value
    choose_low = (dl < du) | ((dl == du) & ((lower % 2) == 0))
    code = np.where(choose_low, lower, upper).astype(np.uint8)
    return code | (np.signbit(x).astype(np.uint8) << 7)


def quantize_input(x):
    """ComputeMaxExp/ComputeScale: floor(log2(block_amax))-8, block size 32."""
    x = bf16(x)
    if x.shape[-1] % 32 or not np.isfinite(x).all():
        raise ValueError("Finite inputs and K divisible by 32 are required")
    blocks = x.reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    maximum = np.abs(blocks).max(axis=-1)
    exponent = np.maximum(np.floor(np.log2(np.maximum(maximum, 2.0**-119))) - 8, -127)
    scale = np.exp2(exponent).astype(np.float32)
    codes = fp8_encode((blocks / scale[..., None]).reshape(x.shape))
    return codes, (exponent + 127).astype(np.uint8)


def dequantize_input(codes, scales):
    scale = np.exp2(np.asarray(scales, dtype=np.int16) - 127).astype(np.float32)
    return fp8_decode(codes) * np.repeat(scale, 32, axis=-1)


def fp4_to_fp8(packed):
    """Represent the same finite FP4 values as E4M3 bytes using the original E8M0 scales."""
    lut = fp8_encode(FP4)
    codes = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.uint8)
    codes[..., ::2] = lut[packed & 15]
    codes[..., 1::2] = lut[packed >> 4]
    return codes


def unpack_weight(pair, *, fp8=False):
    packed, scales = pair
    packed = np.asarray(packed, dtype=np.uint8)
    if fp8:
        values = fp8_decode(packed)
    else:
        values = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.float32)
        values[..., ::2], values[..., 1::2] = FP4[packed & 15], FP4[packed >> 4]
    shape = (*values.shape[:-1], values.shape[-1] // 32)
    scale = np.exp2(np.asarray(scales, dtype=np.int16).reshape(shape) - 127).astype(np.float32)
    return values * np.repeat(scale, 32, axis=-1)


def make_weights(experts, hidden, intermediate, seed, *, native_fp8=False):
    """Generate packed FP4 or native E4M3 weights with non-uniform E8M0 scales."""
    rng = np.random.default_rng(seed)
    result = []
    for n, k in ((2 * intermediate, hidden), (hidden, intermediate)):
        if native_fp8:
            packed = rng.integers(48, 80, (experts, n, k), dtype=np.uint8)
            packed |= rng.integers(0, 2, packed.shape, dtype=np.uint8) << 7
        else:
            packed = rng.integers(0, 256, (experts, n, k // 2), dtype=np.uint8)
        exponent = int(np.floor(-0.5 * np.log2(k))) - 2
        scales = rng.integers(127 + exponent - 1, 127 + exponent + 2, (experts, n, k // 64, 2), dtype=np.uint8)
        result.append((packed, scales))
    return tuple(result)


def expert_forward(x, w1, w2, activation_clamp=None, route_weights=None):
    first = bf16(x @ w1.T)
    gate, up = np.split(first, 2, axis=-1)
    limit = normalize_clamp(activation_clamp)
    gate = np.minimum(gate, limit)
    up = np.clip(up, -limit, limit)
    activated = gate / (1 + np.exp(np.clip(-gate, -80, 80))) * up
    if route_weights is not None:
        activated = activated * np.asarray(route_weights, dtype=np.float32)[:, None]
    activated = bf16(activated)
    quantized = dequantize_input(*quantize_input(activated))
    return bf16(quantized @ w2.T)


def local_reference(x, indices, weights, l1, l2, first_expert, activation_clamp=None):
    """One rank's contribution to one source rank. l1/l2 contain local experts only."""
    result = np.zeros_like(x, dtype=np.float32)
    for local in range(len(l1)):
        token, slot = np.where(indices == first_expert + local)
        if token.size:
            contribution = expert_forward(x[token], l1[local], l2[local], activation_clamp)
            np.add.at(result, token, contribution * weights[token, slot, None])
    return result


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


def expand_fp4_to_fp8(pair):
    """Exact offline E2M1 -> E4M3 conversion, preserving MX scale bytes.

    This is used only for benchmark fixture preparation, never in forward.
    The native shared API accepts arbitrary finite FP8 E4M3 values.
    """
    packed, scales = pair
    packed = np.asarray(packed, dtype=np.uint8)
    lut = fp8_encode(FP4)
    codes = np.empty((*packed.shape[:-1], packed.shape[-1] * 2), dtype=np.uint8)
    codes[..., ::2], codes[..., 1::2] = lut[packed & 15], lut[packed >> 4]
    return codes, np.asarray(scales, dtype=np.uint8).copy()


# 将参考权重转换为指定 K 分组和半字节顺序的 LiquidQuant 表示。
def liquid_quantize(folded, *, group_k=256, high_first=False):
    """Create test weights from an already smoothed FP32 or BF16 [E,N,K] tensor."""
    import torch

    if group_k not in (64, 256):
        raise ValueError("LiquidQuant requires groups of 64 or 256")
    if folded.ndim != 3 or folded.shape[-1] % 256 or not folded.is_floating_point():
        raise ValueError("Expected floating point [E,N,K] with K divisible by 256")
    if folded.device.type != "cpu" or not torch.isfinite(folded).all():
        raise ValueError("Expected finite CPU weights")
    w = folded.float()
    channel = w.abs().amax(-1).clamp_min(1e-12) / 119
    w8 = torch.round(w / channel.unsqueeze(-1)).clamp(-119, 119).int().unflatten(-1, (-1, group_k))
    lo, hi = torch.aminmax(w8, dim=-1)
    step = ((hi - lo + 7) // 15).clamp_min(1)
    code = torch.round((w8 - lo.unsqueeze(-1)).float() / step.unsqueeze(-1)).clamp(0, 15).byte().flatten(-2)
    even, odd = code[..., ::2], code[..., 1::2]
    low, high = (odd, even) if high_first else (even, odd)
    return low + high * 16, channel, step.byte(), (lo + 128).byte()


# 按原始分组参数还原单个专家的权重，作为设备解码的独立对照。
def restore(raw, expert, *, high_first=False):
    """Use signed wide integers, independent of tile order and device XOR."""
    import torch

    packed, _, step, offset = raw
    low = packed[expert].int() % 16
    high = packed[expert].int() // 16
    pair = (high, low) if high_first else (low, high)
    code = torch.stack(pair, -1).reshape(low.size(0), step.size(-1), -1)
    value = code * step[expert].int().unsqueeze(-1) + offset[expert].int().unsqueeze(-1) - 128
    if value.min() < -128 or value.max() > 127:
        raise ValueError("LiquidQuant result does not fit INT8")
    return value.flatten(1)


# 按行峰值对参考激活做 INT8 量化，返回编码及反量化比例。
def quantize(values):
    """Quantize reference rows and return integer codes plus FP32 scales."""
    import torch

    scale = values.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
    return torch.round(values / scale).clamp(-127, 127).int(), scale


# 按 TopK 分配逐专家计算两层投影，生成校验融合前向所需的参考结果。
def int4_forward(x, ids, probs, w1, w2, smooth1, smooth2, *, high_first=(False, False)):
    """Evaluate logical weights in global expert order using CPU tensors.

    Each expert result is restored to its original TopK slot before the final
    weighted sum. Route execution remains independent from the device path.
    """
    import torch

    from .validation import check_routing

    check_routing(ids.tolist(), probs.tolist(), w1[0].size(0), ids.size(1), allow_mask=True, zero_mask=True)
    q, sx = quantize(x.float() * smooth1)
    slots = torch.zeros((*ids.shape, x.size(1)), dtype=torch.bfloat16)
    for e in ids[ids >= 0].unique().tolist():
        tokens, indices = torch.where(ids == e)
        dot1 = q[tokens] @ restore(w1, e, high_first=high_first[0]).T
        y1 = (dot1.float() * sx[tokens] * w1[1][e]).bfloat16()
        gate, up = y1.float().chunk(2, -1)
        act = (gate * torch.sigmoid(gate) * up).bfloat16()
        qa, sa = quantize(act.float() * smooth2)
        dot2 = qa @ restore(w2, e, high_first=high_first[1]).T
        y2 = (dot2.float() * sa * w2[1][e]).bfloat16()
        qr, sr = quantize(y2.float())
        slots[tokens, indices] = (qr.float() * sr).bfloat16()
    total = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(ids.size(1)):
        total += slots[:, slot].float() * probs[:, slot, None]
    return total.bfloat16()
