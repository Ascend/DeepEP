# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Small NumPy oracle; no custom operators and no communication implementation.

Finite test data only. BF16/GMM output rounding and MXFP8 intermediate rounding
are modeled; this is not a bitwise emulator of Cube accumulation or exp.
"""

from __future__ import annotations

import hashlib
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


# MXFP4 / group64 quantization and packed layouts.
_MX_BLOCK = 32
_LQQ_GROUP_K = 64
_SUPPORTED_ROTATE_BLOCKS = (32, 64, 128, 256)


def _hadamard_matrix(block: int) -> np.ndarray:
    """Normalized Sylvester Hadamard matrix ``R`` with ``R @ R.T == I``."""
    if type(block) is not int or block not in _SUPPORTED_ROTATE_BLOCKS:
        raise ValueError(f"rotate_block must be one of {_SUPPORTED_ROTATE_BLOCKS}, got {block!r}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < block:
        h = np.block([[h, h], [h, -h]]).astype(np.float32)
    return (h / np.float32(np.sqrt(block))).astype(np.float32)


def _resolve_rotate_matrix(block: int, matrix_id: str | None) -> tuple[str, np.ndarray]:
    expected = f"hadamard{block}"
    if matrix_id is None:
        matrix_id = expected
    if not isinstance(matrix_id, str) or matrix_id != expected:
        raise ValueError(f"rotate_matrix_id must be {expected!r} for rotate_block={block}")
    return matrix_id, _hadamard_matrix(block)


def _rotation_hash(matrix: np.ndarray, matrix_id: str) -> str:
    payload = np.ascontiguousarray(matrix, dtype=np.float32).tobytes()
    return hashlib.sha256(matrix_id.encode("utf-8") + b":" + payload).hexdigest()


def _smooth_hash(smooth2: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(smooth2, dtype=np.float32).tobytes()).hexdigest()


def _rotate_last_dim(x: np.ndarray, block: int, matrix: np.ndarray | None = None) -> np.ndarray:
    """Apply block-diagonal Hadamard rotation along the last dimension in FP32."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] % block:
        raise ValueError(f"last dimension {arr.shape[-1] if arr.ndim else None} must be divisible by {block}")
    if matrix is None:
        matrix = _hadamard_matrix(block)
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape != (block, block):
        raise ValueError(f"rotation matrix must be [{block},{block}]")
    shaped = arr.reshape(*arr.shape[:-1], arr.shape[-1] // block, block)
    # Row-vector convention: x_rot[b, :] = x[b, :] @ R_block.
    return np.matmul(shaped, matrix).reshape(arr.shape).astype(np.float32)


def _e8m0_bytes_from_amax(amax: np.ndarray) -> np.ndarray:
    """E8M0 byte matching the Ascend BF16 exponent-window rule (scale = 2^(byte-127))."""
    amax = np.asarray(amax, dtype=np.float32)
    _, exponent = np.frexp(amax)  # amax = mantissa * 2**exponent, 0.5 <= mantissa < 1
    floor_log2 = exponent - 1  # floor(log2(amax)); -1 for zero
    byte = floor_log2.astype(np.int32) - 2 + 127
    byte = np.where(amax == 0.0, 0, byte)
    return np.clip(byte, 0, 254).astype(np.uint8)


def _e8m0_scale(sf: np.ndarray) -> np.ndarray:
    sf = np.asarray(sf, dtype=np.uint8)
    # E8M0 0 means 2^-127 (the device/OCP convention); 255 is NaN and rejected above.
    scale = np.zeros(sf.shape, dtype=np.float32)
    nonzero = sf != 0
    scale[nonzero] = np.exp2(sf[nonzero].astype(np.float32) - np.float32(127.0)).astype(np.float32)
    if not np.all(nonzero):  # 2^-127 is a float32 subnormal, construct by bits to avoid FTZ differences.
        scale[~nonzero] = np.array(0x00400000, dtype=np.uint32).view(np.float32)
    return scale


def _e2m1_encode_scaled(scaled: np.ndarray) -> np.ndarray:
    value = np.asarray(scaled, dtype=np.float32)
    # Prefer even codes on equal FP32 distances, including after BF16 overflow.
    order = np.array([0, 2, 4, 6, 1, 3, 5, 7], dtype=np.uint8)
    distances = np.abs(np.abs(value)[..., None] - FP4[order])
    mag_code = order[distances.argmin(axis=-1)]
    sign = ((value < 0) & (mag_code != 0)).astype(np.uint8) << 3
    return (mag_code | sign).astype(np.uint8)


def _mxfp4_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize FP32 ``[..., K]`` to packed E2M1 (low nibble even K) and E8M0/32."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] % _MX_BLOCK:
        raise ValueError(f"MXFP4 requires last dimension divisible by {_MX_BLOCK}")
    if not np.isfinite(arr).all():
        raise ValueError("MXFP4 quantization requires finite values")
    arr = bf16(arr)
    blocks = arr.reshape(*arr.shape[:-1], arr.shape[-1] // _MX_BLOCK, _MX_BLOCK)
    amax = np.abs(blocks).max(axis=-1)
    sf = _e8m0_bytes_from_amax(amax)
    scale = _e8m0_scale(sf)
    scaled = (blocks / scale[..., None]).reshape(arr.shape).astype(np.float32)
    codes = _e2m1_encode_scaled(scaled).reshape(arr.shape)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << np.uint8(4))).astype(np.uint8)
    return packed, sf


def _lqq_quantize_w2(w2_folded: np.ndarray, *, group_k: int = _LQQ_GROUP_K) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """LiquidQuant two-level quantization: per-channel INT8 [-119,119] + per-group64 UINT4."""
    if group_k != _LQQ_GROUP_K:
        raise ValueError(f"Only group_k={_LQQ_GROUP_K} is part of the LQQ group64 recipe")
    w = np.asarray(w2_folded, dtype=np.float32)
    if w.ndim < 1 or w.shape[-1] % group_k:
        raise ValueError(f"W2 last dimension must be divisible by {group_k}")
    if not np.isfinite(w).all():
        raise ValueError("W2 must be finite")
    amax = np.abs(w).max(axis=-1)
    s1 = (np.maximum(amax, np.float32(1e-12)) / np.float32(119.0)).astype(np.float32)
    q8 = np.clip(np.rint(w / s1[..., None]), -119, 119).astype(np.int32)
    groups = w.shape[-1] // group_k
    qg = q8.reshape(*w.shape[:-1], groups, group_k)
    gmin = qg.min(axis=-1)
    gmax = qg.max(axis=-1)
    step = np.clip((gmax - gmin + 14) // 15, 1, 16).astype(np.uint8)
    step_f = step.astype(np.float32)
    q4 = np.clip(np.rint((qg - gmin[..., None]).astype(np.float32) / step_f[..., None]), 0, 15).astype(np.uint8)
    offset = (gmin + 128).astype(np.uint8)
    # Byte-carry invariant: q4*step + offset must stay in one byte.
    restored = q4.astype(np.int32) * step[..., None].astype(np.int32) + offset[..., None].astype(np.int32)
    if restored.min() < 0 or restored.max() > 255:
        raise ValueError("LiquidQuant q4*step+offset would overflow a byte")
    if (offset < 9).any() or (offset > 247).any():
        raise ValueError("LiquidQuant offset must stay in [9,247]")
    if (step < 1).any() or (step > 16).any():
        raise ValueError("LiquidQuant step must stay in [1,16]")
    # Golden G64 pairs k=j in the low nibble with k=j+32 in the high nibble.
    packed = (q4[..., :32] | (q4[..., 32:] << np.uint8(4))).reshape(*w.shape[:-1], w.shape[-1] // 2)
    return packed, step, offset, s1


def _pack_blocks(array, rows, width):
    """[E,N,K] to [E,ceil(N/rows),K/width,rows,width], padding only the last N tile."""
    e, n, k = array.shape
    if n % rows:
        array = np.pad(array, ((0, 0), (0, -n % rows), (0, 0)))
    return array.reshape(e, -1, rows, k // width, width).swapaxes(2, 3).copy()


def _unpack_blocks(array, experts, n, k, rows, width):
    if array.shape != (experts, (n + rows - 1) // rows, k // width, rows, width):
        raise ValueError("Packed weight shape does not match logical dimensions")
    return array.swapaxes(2, 3).reshape(experts, -1, k)[:, :n].copy()


def _pack_w2_nz(q4, step, offset, s1):
    # Each K64 group has 32 packed bytes and two metadata bytes. Both use N256 tiles.
    e, n, _ = q4.shape
    meta = np.stack((step, offset), axis=-1).reshape(e, n, -1)
    padded_s1 = np.pad(s1, ((0, 0), (0, -n % 256))).reshape(e, -1, 256)
    return _pack_blocks(q4, 256, 32), _pack_blocks(meta, 256, 2), padded_s1


def _unpack_w2_nz(q4_nz, meta_nz, s1_nz, experts, n, k):
    if s1_nz.shape != (experts, (n + 255) // 256, 256):
        raise ValueError("W2 channel scale shape does not match logical dimensions")
    q4 = _unpack_blocks(q4_nz, experts, n, k // 2, 256, 32)
    meta = _unpack_blocks(meta_nz, experts, n, k // 32, 256, 2).reshape(experts, n, k // 64, 2)
    return q4, meta[..., 0].copy(), meta[..., 1].copy(), s1_nz.reshape(experts, -1)[:, :n].copy()
