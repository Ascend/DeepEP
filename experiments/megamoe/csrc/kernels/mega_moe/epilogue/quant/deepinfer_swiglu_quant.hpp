// Copyright (c) 2026, Lu Lu
// Modified by Jimsu7 2026

// DeepInfer compatibility: FP32 SwiGLU -> MXFP8 or MXFP4, without an intermediate BF16 rounding.
// Scale rounding adapts the MIT implementation to separate
// gate/up UB tiles and compact row-major SF. Scheduling and completion remain with the caller.
#ifndef DEEPEP_OPTIMIZED_MEGAMOE_DEEPINFER_SWIGLU_QUANT_HPP
#define DEEPEP_OPTIMIZED_MEGAMOE_DEEPINFER_SWIGLU_QUANT_HPP
#if defined(__DAV_C310__)
#include <c_api/asc_simd.h>

namespace MegaMoeOptimizedImpl {
#if DEEPEP_MEGAMOE_WAVE_28
// The unweighted Wave epilogue has a bounded FP32 result and 128 columns.
// Shift by 3 exponents before jamming. Even the smallest meaningful midpoint
// (0.25 * 2^-127) is then normal, so exponent subtraction is valid for every
// nonzero E2M1 code. Smaller magnitudes still round to signed zero.
__simd_vf__ inline void QuantizeMxFp4Compact128(__ubuf__ bfloat16_t* gateInput, __ubuf__ bfloat16_t* upInput,
                                                __ubuf__ uint8_t* output, __ubuf__ uint32_t* scales, uint32_t rows,
                                                float clamp)
{
    const vector_bool lanes = asc_create_mask_b16(PAT_ALL);
    const vector_bool pairMask = asc_create_mask_b32(PAT_VL64);
    vector_uint16_t zeros, magMask, exponentMask, group;
    asc_duplicate_scalar(zeros, 0U);
    asc_duplicate_scalar(magMask, 0x7fffU);
    asc_duplicate_scalar(exponentMask, 0x7f80U);
    vector_int16_t ids;
    asc_arange(ids, 0);
    asc_shiftright_scalar(group, reinterpret_cast<vector_uint16_t&>(ids), 5, lanes);
    vector_uint32_t sfIndex;
    asc_duplicate_scalar(sfIndex, 0x06040200U);
    for (uint32_t row = 0; row < rows; ++row) {
        vector_bfloat16_t gateBf16, upBf16;
        vector_float gate[2], up[2], value[2];
        asc_loadalign_postupdate(gateBf16, gateInput, 256);
        asc_loadalign_postupdate(upBf16, upInput, 256);
        asc_intlv(reinterpret_cast<vector_uint16_t&>(gate[0]), reinterpret_cast<vector_uint16_t&>(gate[1]), zeros,
                  reinterpret_cast<vector_uint16_t&>(gateBf16));
        asc_intlv(reinterpret_cast<vector_uint16_t&>(up[0]), reinterpret_cast<vector_uint16_t&>(up[1]), zeros,
                  reinterpret_cast<vector_uint16_t&>(upBf16));
#pragma unroll
        for (uint32_t p = 0; p < 2U; ++p) {
            asc_min_scalar(gate[p], gate[p], clamp, pairMask);
            asc_min_scalar(up[p], up[p], clamp, pairMask);
            asc_max_scalar(up[p], up[p], -clamp, pairMask);
            asc_exp_sub(value[p], reinterpret_cast<vector_float&>(zeros), gate[p], pairMask);
        }
#pragma unroll
        for (uint32_t p = 0; p < 2U; ++p) {
            asc_add_scalar(value[p], value[p], 1.0f, pairMask);
            asc_div(value[p], gate[p], value[p], pairMask);
            asc_mul(value[p], value[p], up[p], pairMask);
            asc_mul_scalar(value[p], value[p], 8.0f, pairMask);
        }

        // All 7.25 * 2^k transitions and E2M1 midpoints have an even high half.
        // Jam discarded bits into the low bit to preserve equality and side.
        vector_uint16_t tail, head, mag, sign;
        asc_deintlv(tail, head, reinterpret_cast<vector_uint16_t&>(value[0]),
                    reinterpret_cast<vector_uint16_t&>(value[1]));
        asc_min_scalar(tail, tail, 1, lanes);
        asc_or(head, head, tail, lanes);
        asc_and(mag, head, magMask, lanes);
        asc_xor(sign, head, mag, lanes);

        // Reduce consecutive 16-lane blocks and pair their maxima for MX32.
        vector_uint16_t blocks, even, odd, peak, scale, expanded;
        asc_reduce_max_datablock(blocks, mag, lanes);
        asc_deintlv(even, odd, blocks, blocks);
        asc_max(peak, even, odd, lanes);
        vector_bool normal, finite;
        asc_ge_scalar(normal, peak, 0x0368U, lanes);
        asc_lt_scalar(finite, peak, 0x7f80U, lanes);
        asc_add_scalar(scale, peak, 0xfd97U, lanes);  // -(0xe8 + (3 << 7) + 1)
        asc_and(scale, scale, exponentMask, lanes);
        asc_select(scale, scale, zeros, normal);
        asc_select(scale, scale, exponentMask, finite);
        asc_gather(expanded, scale, group);

        vector_uint16_t exponents;
        vector_uint8_t packedScale;
        asc_shiftright_scalar(exponents, scale, 7, lanes);
        asc_gather(packedScale, reinterpret_cast<vector_uint8_t&>(exponents),
                   reinterpret_cast<vector_uint8_t&>(sfIndex));
        asc_storealign_1st(scales + row, reinterpret_cast<vector_uint32_t&>(packedScale), 0);

        vector_int16_t norm;
        asc_sub(norm, reinterpret_cast<vector_int16_t&>(mag), reinterpret_cast<vector_int16_t&>(expanded), lanes);
        asc_add_scalar(norm, norm, 0x3e00, lanes);  // (127 - 3) << 7
        asc_max_scalar(norm, norm, 0, lanes);
        asc_min_scalar(norm, norm, 0x40c0, lanes);  // 6.0
        asc_or(head, reinterpret_cast<vector_uint16_t&>(norm), sign, lanes);
        asc_lt_scalar(finite, expanded, 0x7f80U, lanes);
        asc_select(head, head, zeros, finite);
        vector_fp4x2_e2m1_t out;
        asc_bfloat162e2m1x2_rn(out, reinterpret_cast<vector_bfloat16_t&>(head), lanes);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output + row * 64U),
                                    reinterpret_cast<vector_uint32_t&>(out), pairMask);
    }
}

__simd_callee__ inline void PrepareMxFp4(vector_float& x, vector_uint32_t& peak, vector_uint32_t& exponentMask,
                                         vector_uint32_t& invBias, vector_bool mask)
{
    vector_uint32_t scale, inverse, zero;
    vector_bool normal, finite;
    asc_duplicate_scalar(zero, 0U);
    asc_lt_scalar(finite, peak, 0x7f800000U, mask);
    // FP4 scale transitions occur at 7.25 times a power of two.
    // Work on the positive FP32 bit pattern to preserve the threshold tie.
    asc_ge_scalar(normal, peak, 0x01e80000U, mask);
    asc_add_scalar(scale, peak, 0U - 0x00e80001U, mask);
    asc_and(scale, scale, exponentMask, mask);
    asc_select(peak, scale, zero, normal);
    asc_select(peak, peak, exponentMask, finite);
    asc_sub(inverse, invBias, peak, mask);

    asc_mul(x, x, reinterpret_cast<vector_float&>(inverse), mask);
    asc_min_scalar(x, x, 6.0F, mask);
    asc_max_scalar(x, x, -6.0F, mask);
    asc_select(reinterpret_cast<vector_uint32_t&>(x), reinterpret_cast<vector_uint32_t&>(x), zero, finite);
}
#endif
// Convert one pair of 32-lane groups. On each E2M1 interval, adding a
// power of two gives an FP32 ULP of 0.5, 1 or 2. The low bits of the sum
// are already the nearest-even integer. Add the interval's code origin
// (0, 2 or 4) so the two boundary codes agree from either side.
__simd_callee__ inline void EncodeMxFp4(vector_uint32_t& codes, vector_float& x, vector_uint32_t& peak,
                                        vector_uint32_t& exponentMask, vector_uint32_t& invBias, vector_bool mask)
{
    vector_uint32_t ratio, scale, inverse, zero;
    vector_bool normal, finite;
    asc_duplicate_scalar(zero, 0U);
    asc_lt_scalar(finite, peak, 0x7f800000U, mask);
    // The E8M0 scale uses the rounded FP32 product before ceil(log2).
    asc_mul_scalar(reinterpret_cast<vector_float&>(ratio), reinterpret_cast<vector_float&>(peak), 1.0f / 7.25f, mask);
    asc_ge_scalar(normal, ratio, 0x00800000U, mask);
    asc_add_scalar(scale, ratio, 0x007fffffU, mask);
    asc_and(scale, scale, exponentMask, mask);
    asc_select(peak, scale, zero, normal);
    asc_select(peak, peak, exponentMask, finite);
    asc_sub(inverse, invBias, peak, mask);

    vector_float magnitude, sum;
    vector_uint32_t sign, bias, base;
    asc_shiftright_scalar(sign, reinterpret_cast<vector_uint32_t&>(x), 31, mask);
    asc_shiftleft_scalar(sign, sign, 3, mask);
    asc_abs(magnitude, x, mask);
    asc_mul(magnitude, magnitude, reinterpret_cast<vector_float&>(inverse), mask);
    asc_min_scalar(magnitude, magnitude, 6.0f, mask);
    asc_max_scalar(reinterpret_cast<vector_float&>(bias), magnitude, 1.0f, mask);
    asc_and(bias, bias, exponentMask, mask);
    asc_add_scalar(base, bias, 0U - (127U << 23), mask);
    asc_shiftright_scalar(base, base, 22, mask);
    asc_add_scalar(bias, bias, 22U << 23, mask);
    asc_add(sum, magnitude, reinterpret_cast<vector_float&>(bias), mask);
    asc_sub(codes, reinterpret_cast<vector_uint32_t&>(sum), bias, mask);
    asc_add(codes, codes, base, mask);
    asc_or(codes, codes, sign, mask);
    asc_select(codes, codes, zero, finite);
}

__simd_callee__ inline void SmoothMxLane(vector_float& x, float limit, vector_bool lanes)
{
    // Same cut and order of operations as the staged SmoothBound. The
    // denominator caps |z| at 10 without an overflowing scalar reciprocal.
    constexpr float cut = 1.0F / 128.0F;
    vector_float z, magnitude, cubic, exp2x, zero;
    vector_bool regular;
    asc_abs(magnitude, x, lanes);
    asc_mul_scalar(magnitude, magnitude, 0.1F, lanes);
    asc_max_scalar(magnitude, magnitude, limit, lanes);
    asc_div(z, x, magnitude, lanes);
    asc_abs(magnitude, z, lanes);
    asc_ge_scalar(regular, magnitude, cut, lanes);

    asc_min_scalar(magnitude, magnitude, cut, lanes);
    asc_mul(cubic, magnitude, magnitude, lanes);
    asc_mul_scalar(cubic, cubic, -1.0F / 3.0F, lanes);
    asc_add_scalar(cubic, cubic, 1.0F, lanes);
    asc_mul(cubic, cubic, x, lanes);

    asc_duplicate_scalar(zero, 0.0F);
    asc_mul_scalar(z, z, -2.0F, lanes);
    asc_exp_sub(exp2x, zero, z, lanes);
    asc_add_scalar(magnitude, exp2x, -1.0F, lanes);
    asc_add_scalar(exp2x, exp2x, 1.0F, lanes);
    asc_div(z, magnitude, exp2x, lanes);
    asc_mul_scalar(z, z, limit, lanes);
    asc_select(x, z, cubic, regular);
}

// Non-panel callers provide their own metadata stride and weight slot. URMA
// gathers a weight in slot 0, while MTE passes the model's metadata layout.
template <bool ApplyRouteWeight, bool PackedFp4 = false, bool Smooth = false, bool PanelLayout = false,
          uint32_t WeightStride = 0U, uint32_t WeightIndex = 0U, bool MnScale = false>
__simd_vf__ inline void DeepInferSwiGluQuant(__ubuf__ bfloat16_t* gateInput, __ubuf__ bfloat16_t* upInput,
                                             __ubuf__ uint8_t* output, __ubuf__ int16_t* scales,
                                             __ubuf__ float* routeWeights, uint32_t rows, uint32_t columns,
                                             uint32_t inputStride, uint32_t outputStride, float clamp)
{
    const vector_bool groupMask = asc_create_mask_b32(PAT_VL32);
    const vector_bool pairMask = asc_create_mask_b32(PAT_VL64);
    static_assert(!ApplyRouteWeight || PanelLayout || WeightIndex < WeightStride);
    static_assert(!MnScale || (!PackedFp4 && !PanelLayout));
    const auto upperMask = asc_not(groupMask, pairMask);
    vector_bfloat16_t zero;
    asc_duplicate_scalar(zero, 0);
    vector_int32_t arange;
    vector_uint32_t highGroup, exponentMask, invBias;
    asc_arange(arange, 0);
    asc_add_scalar(highGroup, reinterpret_cast<vector_uint32_t&>(arange), 32, groupMask);
    asc_duplicate_scalar(exponentMask, 0x7f800000u);
    asc_duplicate_scalar(invBias, 0x7f000000u);
    // A panel contains 128 gate/up pairs per row. Load both A8 rows
    // before writing their in-place result so the four exps can overlap.
    constexpr bool Paired = PanelLayout && !PackedFp4 && !Smooth;
    constexpr uint32_t Batch = Paired ? 2U : 1U;
    constexpr uint32_t Vectors = 2U * Batch;
    const uint32_t rowWidth = PanelLayout ? 128U : columns;
    const uint32_t pitch = PanelLayout ? 128U : outputStride;
    for (uint32_t row = 0; row < rows; row += Batch) {
        // Reuse a valid input on an odd tail. Only valid rows are stored.
        const uint32_t second = row + 1U < rows ? row + 1U : row;
        vector_float routeWeight[Batch];
        if constexpr (ApplyRouteWeight) {
#pragma unroll
            for (uint32_t r = 0; r < Batch; ++r) {
                if constexpr (PanelLayout && PackedFp4) {
                    asc_loadalign_brc_postupdate(routeWeight[r], routeWeights, 1);
                } else {
                    const uint32_t index = PanelLayout ? (r ? second : row) : row * WeightStride + WeightIndex;
                    auto pointer = routeWeights + index;
                    asc_loadalign_brc_postupdate(routeWeight[r], pointer, 1);
                }
            }
        }
        for (uint32_t col = 0; col < rowWidth; col += 128U) {
            vector_float gate[Vectors], up[Vectors], value[Vectors];
            vector_uint32_t codes[2];
#pragma unroll
            for (uint32_t r = 0; r < Batch; ++r) {
                vector_bfloat16_t gateBf16, upBf16;
                if constexpr (PanelLayout && PackedFp4) {
                    asc_loadalign_postupdate(gateBf16, gateInput, 256);
                    asc_loadalign_postupdate(upBf16, upInput, 256);
                } else {
                    const uint32_t pos = PanelLayout ? (r ? second : row) * 256U : row * inputStride + col;
                    asc_loadalign(gateBf16, gateInput + pos);
                    asc_loadalign(upBf16, upInput + pos);
                }
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[2 * r]),
                          reinterpret_cast<vector_bfloat16_t&>(gate[2 * r + 1]), zero, gateBf16);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[2 * r]),
                          reinterpret_cast<vector_bfloat16_t&>(up[2 * r + 1]), zero, upBf16);
            }
#pragma unroll
            for (uint32_t pair = 0; pair < Vectors; ++pair) {
                if constexpr (Smooth) {
                    SmoothMxLane(gate[pair], clamp, pairMask);
                    SmoothMxLane(up[pair], clamp, pairMask);
                } else {
                    asc_min_scalar(gate[pair], gate[pair], clamp, pairMask);
                    asc_min_scalar(up[pair], up[pair], clamp, pairMask);
                    asc_max_scalar(up[pair], up[pair], -clamp, pairMask);
                }
                asc_exp_sub(value[pair], reinterpret_cast<vector_float&>(zero), gate[pair], pairMask);
            }
#pragma unroll
            for (uint32_t pair = 0; pair < Vectors; ++pair) {
                asc_add_scalar(value[pair], value[pair], 1.0f, pairMask);
                asc_div(value[pair], gate[pair], value[pair], pairMask);
                asc_mul(value[pair], value[pair], up[pair], pairMask);
                if constexpr (ApplyRouteWeight) asc_mul(value[pair], value[pair], routeWeight[pair / 2], pairMask);
            }
#pragma unroll
            for (uint32_t pair = 0; pair < Vectors; ++pair) {
                const uint32_t dstRow = row + pair / 2U;
                const uint32_t half = pair & 1U;
                const bool valid = pair < 2U || dstRow < rows;
                vector_uint32_t bits[2];
                asc_abs(reinterpret_cast<vector_float&>(bits[0]), value[pair], pairMask);
#if DEEPEP_MEGAMOE_WAVE_28
                if constexpr (Paired || (PackedFp4 && !PanelLayout)) {
#else
                if constexpr (Paired) {
#endif
                    asc_reduce_max(bits[1], bits[0], upperMask);
                } else {
                    asc_gather(bits[1], bits[0], highGroup);
                    asc_reduce_max(bits[1], bits[1], groupMask);
                }
                asc_reduce_max(bits[0], bits[0], groupMask);
                asc_duplicate(bits[0], bits[0], pairMask);
                asc_duplicate(bits[1], bits[1], pairMask);
                asc_select(bits[0], bits[0], bits[1], groupMask);
                if constexpr (PackedFp4) {
#if DEEPEP_MEGAMOE_WAVE_28
                    if constexpr (!PanelLayout) {
                        PrepareMxFp4(value[pair], bits[0], exponentMask, invBias, pairMask);
                    } else {
                        EncodeMxFp4(codes[pair], value[pair], bits[0], exponentMask, invBias, pairMask);
                    }
#else
                    EncodeMxFp4(codes[pair], value[pair], bits[0], exponentMask, invBias, pairMask);
#endif
                } else {
                    // ceil_pow2(max(amax,1e-4)/448)，不能仅取BF16最大指数再减8。
                    asc_max_scalar(bits[0], bits[0], 0x38d1b717u, pairMask);
                    asc_add_scalar(bits[0], bits[0], 0x001fffffu, pairMask);
                    asc_and(bits[0], bits[0], exponentMask, pairMask);
                    asc_add_scalar(reinterpret_cast<vector_int32_t&>(bits[0]),
                                   reinterpret_cast<vector_int32_t&>(bits[0]), -0x04000000, pairMask);
                    asc_min_scalar(bits[0], bits[0], 0x7f000000u, pairMask);
                    vector_uint32_t invScale;
                    asc_sub(invScale, invBias, bits[0], pairMask);
                    asc_mul(value[pair], value[pair], reinterpret_cast<vector_float&>(invScale), pairMask);
                    vector_fp8_e4m3fn_t quantized;
                    asc_float2e4m3_rn_sat(quantized, value[pair], pairMask, ASC_DISPERSE_FIRST_QUARTER);
                    if (valid) {
                        const uint32_t pos = dstRow * pitch + col + half * 64U;
                        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output + pos),
                                                    reinterpret_cast<vector_uint32_t&>(quantized), pairMask);
                    }
                }
                asc_shiftright_scalar(bits[0], bits[0], 23, pairMask);
                asc_gather(bits[1], bits[0], highGroup);
                vector_uint8_t packed, unused;
                asc_intlv(packed, unused, reinterpret_cast<vector_uint8_t&>(bits[0]),
                          reinterpret_cast<vector_uint8_t&>(bits[1]));
                // Each int16 holds two E8M0 scales. Transpose whole pairs so
                // ND2NZ sees contiguous M rows, including short fragments.
                const uint32_t kPair = col / 64U + pair;
                const uint32_t index = PanelLayout
                                           ? half * 128U + dstRow
                                           : (MnScale ? kPair * rows + row : row * (outputStride / 64U) + kPair);
                if (valid) asc_storealign_1st(scales + index, reinterpret_cast<vector_int16_t&>(packed), 0);
            }
#if DEEPEP_MEGAMOE_WAVE_28
            if constexpr (PackedFp4 && !PanelLayout) {
                const vector_bool lanes = asc_create_mask_b16(PAT_ALL);
                vector_uint16_t tail, head;
                asc_deintlv(tail, head, reinterpret_cast<vector_uint16_t&>(value[0]),
                            reinterpret_cast<vector_uint16_t&>(value[1]));
                // A sticky low bit preserves the FP32 side of every E2M1 rounding midpoint.
                asc_min_scalar(tail, tail, 1, lanes);
                asc_or(head, head, tail, lanes);
                vector_fp4x2_e2m1_t out;
                asc_bfloat162e2m1x2_rn(out, reinterpret_cast<vector_bfloat16_t&>(head), lanes);
                asc_storealign_pack_quarter(
                    reinterpret_cast<__ubuf__ uint32_t*>(output + (row * outputStride + col) / 2U),
                    reinterpret_cast<vector_uint32_t&>(out), pairMask);
            } else if constexpr (PackedFp4) {
#else
            if constexpr (PackedFp4) {
#endif
                // One contiguous 64-byte store for 128 columns. The low nibble
                // holds the even element, the high nibble the odd element.
                vector_uint32_t even, odd;
                asc_deintlv(even, odd, codes[0], codes[1]);
                asc_shiftleft_scalar(odd, odd, 4, pairMask);
                asc_or(even, even, odd, pairMask);
                auto dst = output + (PanelLayout ? row * 64U : (row * outputStride + col) / 2U);
                asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst), even, pairMask);
            }
        }
    }
}
}  // namespace MegaMoeOptimizedImpl
#endif
#endif
