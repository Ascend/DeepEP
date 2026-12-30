"""LiquidQuant's offline W4A8 representation (arXiv:2509.01229, section 4).

Weights use [..., N, K] order. Two consecutive K codes share one byte, with
the even K code in the low nibble. Each K group carries a uint8 integer step
and a uint8 rotation offset; each output channel carries one float32 scale.
This module is also the CPU oracle for the device implementation.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LiquidQuantWeights:
    packed: np.ndarray
    group_params: np.ndarray
    channel_scale: np.ndarray
    group_size: int

    @property
    def shape(self):
        return (*self.packed.shape[:-1], self.packed.shape[-1] * 2)

    def int8(self):
        """Decode without floating point, including the paper's unsigned rotation."""
        codes = np.empty(self.shape, dtype=np.uint8)
        codes[..., 0::2] = self.packed & 15
        codes[..., 1::2] = self.packed >> 4
        grouped = codes.reshape(*self.group_params.shape[:-1], self.group_size)
        step = self.group_params[..., 0, None].astype(np.uint16)
        offset = self.group_params[..., 1, None].astype(np.uint16)
        rotated = grouped.astype(np.uint16) * step + offset
        if np.any(rotated > 255):
            raise ValueError("LiquidQuant metadata produces an overflowing unsigned byte")
        return np.bitwise_xor(rotated.astype(np.uint8), np.uint8(128)).view(np.int8).reshape(self.shape)

    def dequantize(self):
        return self.int8().astype(np.float32) * self.channel_scale[..., None]

    def to(self, device):
        """Copy the packed representation; do not materialize INT8 weights on device."""
        import torch

        return (
            torch.from_numpy(self.packed).to(device),
            torch.from_numpy(self.group_params).to(device),
            torch.from_numpy(self.channel_scale).to(device),
        )


def quantize_weights(weight, group_size=64):
    """Quantize finite [..., N, K] FP weights using the paper's protective range.

    Integer group steps round to nearest (ties to even), with a minimum of
    one for constant and narrow groups. Codes saturate to [0, 15]. A zero
    channel uses unit scale, making all-zero channels exact and division safe.
    """
    weight = np.asarray(weight, dtype=np.float32)
    if weight.ndim < 2 or not weight.size or not np.isfinite(weight).all():
        raise ValueError("weights must be a finite, nonempty [..., N, K] array")
    if not isinstance(group_size, int) or group_size < 2 or group_size % 2 or weight.shape[-1] % group_size:
        raise ValueError("group_size must be even and divide K")
    maximum = np.max(np.abs(weight), axis=-1)
    channel_scale = np.where(maximum == 0, np.float32(1), maximum / np.float32(119)).astype(np.float32)
    q8 = np.clip(np.rint(weight / channel_scale[..., None]), -119, 119).astype(np.int16)
    grouped = q8.reshape(*q8.shape[:-1], -1, group_size)
    minimum = grouped.min(axis=-1)
    span = grouped.max(axis=-1) - minimum
    step = np.maximum(1, np.rint(span.astype(np.float32) / np.float32(15))).astype(np.uint8)
    codes = np.clip(np.rint((grouped - minimum[..., None]) / step[..., None]), 0, 15).astype(np.uint8)
    flat = codes.reshape(q8.shape)
    packed = flat[..., 0::2] | (flat[..., 1::2] << 4)
    params = np.stack((step, (128 + minimum).astype(np.uint8)), axis=-1)
    return LiquidQuantWeights(
        np.ascontiguousarray(packed),
        np.ascontiguousarray(params),
        np.ascontiguousarray(channel_scale),
        group_size,
    )


def quantize_activations(x):
    """Per-token symmetric INT8 quantization and float32 dequantization scales."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("activations must be a finite, nonempty [M, K] array")
    maximum = np.max(np.abs(x), axis=-1)
    scale = np.where(maximum == 0, np.float32(1), maximum / np.float32(127)).astype(np.float32)
    quantized = np.clip(np.rint(x / scale[:, None]), -127, 127).astype(np.int8)
    return quantized, scale


def matmul_reference(x_int8, token_scale, weights):
    """Integer MMA oracle for one expert, followed by the two FP32 scales."""
    x_int8 = np.asarray(x_int8)
    token_scale = np.asarray(token_scale, dtype=np.float32)
    if x_int8.dtype != np.int8 or x_int8.ndim != 2 or len(weights.shape) != 2:
        raise ValueError("reference requires INT8 [M,K] and one [N,K] expert")
    if x_int8.shape[1] != weights.shape[1] or token_scale.shape != (x_int8.shape[0],):
        raise ValueError("activation, weight, and scale shapes disagree")
    # Use INT64 for the oracle so an INT32 overflow cannot silently validate itself.
    accumulator = x_int8.astype(np.int64) @ weights.int8().astype(np.int64).T
    if np.any(accumulator < np.iinfo(np.int32).min) or np.any(accumulator > np.iinfo(np.int32).max):
        raise OverflowError("INT8 matmul exceeds the INT32 accumulator range")
    return accumulator.astype(np.float32) * token_scale[:, None] * weights.channel_scale[None, :]


def ep32_metadata(weights, activation_scale):
    """Pack four K64 groups plus per-column FIX multipliers into K/32 bytes.

    Each K256 stripe has three rows of N little-endian uint16 values.
    Row zero contains four step-minus-one nibbles in K order. Row one
    contains both rotated minima for the first K128 and row two for the
    second K128. The last eight N-byte rows contain uint64 FIX parameters
    with an FP32 multiplier in the low word.
    """
    *batch, n, k = weights.shape
    if weights.group_size != 64 or k % 256 or k < 1024 or n % 32:
        raise ValueError("EP32 LiquidGEMM requires group 64, K>=1024 aligned to 256 and N aligned to 32")
    if not np.isfinite(activation_scale) or activation_scale <= 0:
        raise ValueError("activation_scale must be positive and finite")
    p = weights.group_params
    if p.shape != (*batch, n, k // 64, 2) or np.any((p[..., 0] == 0) | (p[..., 0] > 16)):
        raise ValueError("invalid group steps")
    out = np.zeros((*batch, k // 32, n), np.uint8)
    stripes = out[..., :3 * (k // 128), :].reshape(*batch, k // 256, 3, n, 2)
    steps = np.swapaxes(p[..., 0], -2, -1) - 1
    step_pairs = steps[..., ::2, :] | (steps[..., 1::2, :] << 4)
    stripes[..., 0, :, 0] = step_pairs[..., ::2, :]
    stripes[..., 0, :, 1] = step_pairs[..., 1::2, :]
    minimum = np.swapaxes(p[..., 1], -2, -1)
    stripes[..., 1:, :, 0] = minimum[..., ::2, :].reshape(*batch, k // 256, 2, n)
    stripes[..., 1:, :, 1] = minimum[..., 1::2, :].reshape(*batch, k // 256, 2, n)
    multipliers = np.ascontiguousarray(weights.channel_scale * np.float32(activation_scale), dtype='<f4')
    fix = multipliers.view('<u4').astype('<u8')
    out[..., -8:, :] = fix.view(np.uint8).reshape(*batch, 8, n)
    return out.reshape(*batch, n, k // 64, 2)


def decode_ep32_pairs(packed, metadata):
    """Mirror the Ascend two-byte SIMD decode for layout and carry tests."""
    *batch, n, half = packed.shape
    k = 2 * half
    plane = metadata.reshape(*batch, k // 32, n)
    stripes = plane[..., :3 * (k // 128), :].reshape(*batch, k // 256, 3, n, 2)
    steps = stripes[..., 0, :, :].swapaxes(-1, -2).reshape(*batch, k // 128, n)
    step = np.stack((steps & 15, steps >> 4), -2).reshape(*batch, k // 64, n)
    step = (np.swapaxes(step, -1, -2).astype(np.uint16) + 1)[..., None]
    minimum = stripes[..., 1:, :, :].swapaxes(-1, -2).reshape(*batch, k // 64, n)
    offset = np.swapaxes(minimum, -1, -2).astype(np.uint16)[..., None] * 257
    code = packed.reshape(*batch, n, k // 64, 32).astype(np.uint16)
    pair = (code & 15) | ((code & 240) << 4)
    result = (pair * step + offset) ^ 0x8080
    return np.ascontiguousarray(result, dtype='<u2').view('i1').reshape(*batch, n, k)


# For the BF16 E640 calibration (input sigma 0.2), use powers of two so the
# BF16 multiply matches round-to-nearest-even on the decoded source exactly.
ACTIVATION_SCALES = (1.0 / 128, 1.0 / 256)


def pack_ep32_fixture(raw):
    """Requantize the same FP4 benchmark tensors expert by expert, on CPU."""
    from .reference import unpack_weight

    if len(raw) != 2:
        raise ValueError("expected two projections")
    result = []
    for (w, sf), scale in zip(raw, ACTIVATION_SCALES):
        packed = np.empty_like(w)
        meta = np.empty_like(sf)
        for expert in range(len(w)):
            weight = quantize_weights(unpack_weight((w[expert], sf[expert])))
            packed[expert] = weight.packed
            meta[expert] = ep32_metadata(weight, scale)
        result.append((packed, meta))
    return tuple(result)


def calibrated_forward(x, first, second, clamp=None, *, token_scale=None):
    """CPU oracle for the calibrated EP32 INT8 x INT4 path."""
    from .reference import bf16
    from .numerics import normalize_clamp

    def project(v, w, scale, encoded=False):
        q = v.astype(np.float32) if encoded else np.clip(np.rint(v / scale), -128, 127)
        # Exact FP32 dot for groups with abs(dot) and partial sums below 2**24.
        # Chunk K, then accumulate the exact integer partials in FP64.
        rhs = w.int8().astype(np.float32)
        acc = np.zeros((len(v), len(rhs)), np.float64)
        for i in range(0, rhs.shape[1], 512):
            acc += q[:, i:i+512] @ rhs[:, i:i+512].T
        # Ascend 950 VQS322BF16_PRE retains ten mantissa bits of a channel multiplier.
        multiplier = w.channel_scale * np.float32(scale)
        multiplier = (multiplier.view(np.uint32) & np.uint32(0xffffe000)).view(np.float32)
        return bf16(acc.astype(np.float32) * multiplier)

    if token_scale is None:
        projected = project(bf16(x), first, ACTIVATION_SCALES[0])
    else:
        if (x.dtype != np.int8 or token_scale.dtype != np.float32 or token_scale.shape != (len(x),)
                or (x == -128).any() or not np.isfinite(token_scale).all() or (token_scale <= 0).any()):
            raise ValueError("expected signed INT8 codes and finite positive FP32 scales")
        projected = project(x, first, ACTIVATION_SCALES[0], encoded=True)
        projected *= token_scale[:, None] / np.float32(ACTIVATION_SCALES[0])
    gate, up = np.split(projected, 2, axis=-1)
    limit = normalize_clamp(clamp)
    gate = np.minimum(gate, limit)
    up = np.clip(up, -limit, limit)
    hidden = bf16(gate / (1 + np.exp(np.clip(-gate, -80, 80))) * up)
    return project(hidden, second, ACTIVATION_SCALES[1])


@dataclass(frozen=True)
class LiquidProjections:
    """Own the two device projections for one expert set."""
    up: tuple
    down: tuple
    shared: bool


def pair_k32_planes(packed):
    """Arrange adjacent NZ planes so a byte stores values 32 K positions apart."""
    *batch, n, half = packed.shape
    if n % 256 or half % 128 or packed.dtype != np.uint8:
        raise ValueError("expected packed UINT4 bytes with N and K divisible by 256")
    source = packed.reshape(*batch, n, half // 32, 32)
    first, second = np.split(source, 2, axis=-1)
    codes = np.empty_like(source)
    codes[..., 0::2] = (first & 15) | (second << 4)
    codes[..., 1::2] = (first >> 4) | (second & 240)
    # Physically order [N256, K64, 256, 32] before the NZ format cast.
    nz = codes.reshape(*batch, n // 256, 256, half // 32, 32).swapaxes(-2, -3)
    nz = nz.reshape(*batch, half // 16, n, 16)
    return np.ascontiguousarray(nz.swapaxes(-2, -3)).reshape(packed.shape)


def _prepare_packed(pairs, shared):
    import torch
    from .api import transform_weights_for_mega_moe

    tensors = []
    for weight, metadata in pairs:
        if shared and weight.ndim == 3:
            if len(weight) != 1:
                raise ValueError("expected a single shared expert")
            weight, metadata = weight[0], metadata[0]
        tensors.append((torch.from_numpy(pair_k32_planes(weight)).npu(), torch.from_numpy(metadata).npu()))
    return LiquidProjections(*transform_weights_for_mega_moe(*tensors), shared)


def prepare_liquid_weights(first, second, *, shared=False):
    """Prepare two LiquidQuantWeights in [gate | up] and down order for H4096/I1536."""
    experts = () if shared else (first.shape[0],)
    if first.shape != (*experts, 3072, 4096) or second.shape != (*experts, 4096, 1536):
        raise ValueError("expected H4096/I1536 with [E,N,K] routed or [N,K] shared weights")
    pairs = []
    for weight, scale in zip((first, second), ACTIVATION_SCALES):
        if (weight.packed.dtype != np.uint8 or weight.group_params.dtype != np.uint8
                or weight.channel_scale.shape != weight.shape[:-1] or not np.isfinite(weight.channel_scale).all()
                or not (weight.channel_scale > 0).all()):
            raise ValueError("expected uint8 codes/parameters and positive finite channel scales")
        # Check carry safety before committing either projection to device memory.
        for index in np.ndindex(experts):
            q = LiquidQuantWeights(weight.packed[index], weight.group_params[index],
                                   weight.channel_scale[index], weight.group_size)
            q.int8()
        pairs.append((weight.packed, ep32_metadata(weight, scale)))
    return _prepare_packed(pairs, shared)


def int8_int4_mega_moe(y, weights, sym_buffer, *, x=None, shared_weights=None,
                       cumulative_local_expert_recv_stats=None, activation_clamp=None, timer=None):
    """Run EP32 INT8 x INT4. Omit x to consume prefilled x and x_sf in sym_buffer.

    PackTail accepts INT8 [-127,127] and one positive FP32 dequantization
    scale per row. The caller prepares both before launch. Passing BF16
    explicitly retains the calibrated input path.
    """
    import torch
    from .api import _run

    if not isinstance(weights, LiquidProjections) or weights.shared:
        raise TypeError("expected prepared routed LiquidQuant projections")
    if sym_buffer.num_shared_experts:
        if not isinstance(shared_weights, LiquidProjections) or not shared_weights.shared:
            raise TypeError("expected prepared shared LiquidQuant projections")
    elif shared_weights is not None:
        raise ValueError("buffer does not have a shared expert")
    balanced = x is None and getattr(sym_buffer, "_plan_options", {}).get("balanced_packtail", False)
    minimum = 1 if balanced else 257
    if y.ndim != 2 or y.dtype != torch.bfloat16 or not minimum <= y.shape[0] <= 512:
        raise ValueError(f"expected BF16 y with {minimum}..512 rows")
    bs = y.shape[0]
    if x is None:
        if (sym_buffer.num_shared_experts or (not balanced and bs not in (448, 512)) or sym_buffer.num_experts != 640
                or sym_buffer.num_topk != 8 or weights.up[0].shape[-1] != 4096 * 17 // 32):
            raise ValueError("buffered INT8 requires PackTail E640 S0 TopK8, BS448/512 or a balanced root")
        q, scales = sym_buffer.x[:bs], sym_buffer.x_sf[:bs]
        if (q.shape != y.shape or q.dtype != torch.int8 or scales.shape != (bs,)
                or scales.dtype != torch.float32 or q.device != y.device or scales.device != q.device
                or not q.is_contiguous() or not scales.is_contiguous()):
            raise ValueError("expected contiguous INT8 [BS,H] and FP32 [BS] in sym_buffer")
        x = (q, scales)
    elif x.ndim != 2 or x.dtype != torch.bfloat16 or y.shape != x.shape:
        raise ValueError("explicit x must be BF16 with the same shape as y")
    _run(x, sym_buffer.topk_idx[:bs], sym_buffer.topk_weights[:bs], weights.up, weights.down, sym_buffer,
         out=y, timer=timer, cumulative_stats=cumulative_local_expert_recv_stats, activation_clamp=activation_clamp,
         shared_l1_weights=shared_weights.up if shared_weights else None,
         shared_l2_weights=shared_weights.down if shared_weights else None, liquid=True)
