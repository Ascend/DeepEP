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

template <bool ApplyRouteWeight, bool PackedFp4 = false, bool Smooth = false, bool PanelLayout = false>
__simd_vf__ inline void DeepInferSwiGluQuant(__ubuf__ bfloat16_t* gateInput, __ubuf__ bfloat16_t* upInput,
                                             __ubuf__ uint8_t* output, __ubuf__ int16_t* scales,
                                             __ubuf__ float* routeWeights, uint32_t rows, uint32_t columns,
                                             uint32_t inputStride, uint32_t outputStride, float clamp)
{
    const vector_bool groupMask = asc_create_mask_b32(PAT_VL32);
    const vector_bool pairMask = asc_create_mask_b32(PAT_VL64);
    vector_bfloat16_t zero;
    asc_duplicate_scalar(zero, 0);
    vector_int32_t arange;
    vector_uint32_t highGroup, exponentMask, invBias;
    asc_arange(arange, 0);
    asc_add_scalar(highGroup, reinterpret_cast<vector_uint32_t&>(arange), 32, groupMask);
    asc_duplicate_scalar(exponentMask, 0x7f800000u);
    asc_duplicate_scalar(invBias, 0x7f000000u);
    // The native LL FP4 consumer receives one 128-column panel per VF.
    // Keep the row traversal static even when the VF call is not inlined.
    constexpr bool FixedPanel = PanelLayout && PackedFp4;
    const uint32_t rowWidth = FixedPanel ? 128U : columns;
    for (uint32_t row = 0; row < rows; ++row) {
        vector_float routeWeight;
        if constexpr (ApplyRouteWeight && FixedPanel) {
            asc_loadalign_brc_postupdate(routeWeight, routeWeights, 1);
        } else if constexpr (ApplyRouteWeight) {
            auto pointer = routeWeights + (PanelLayout ? row : row * META_INFO_SIZE + WEIGHT_INDEX);
            asc_loadalign_brc_postupdate(routeWeight, pointer, 1);
        }
        for (uint32_t col = 0; col < rowWidth; col += 128U) {
            vector_bfloat16_t gateBf16, upBf16;
            vector_float gate[2], up[2], value[2];
            vector_uint32_t codes[2];
            if constexpr (FixedPanel) {
                asc_loadalign_postupdate(gateBf16, gateInput, 256);
                asc_loadalign_postupdate(upBf16, upInput, 256);
            } else {
                asc_loadalign(gateBf16, gateInput + row * inputStride + col);
                asc_loadalign(upBf16, upInput + row * inputStride + col);
            }
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[0]), reinterpret_cast<vector_bfloat16_t&>(gate[1]),
                      zero, gateBf16);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[0]), reinterpret_cast<vector_bfloat16_t&>(up[1]), zero,
                      upBf16);
#pragma unroll
            for (uint32_t pair = 0; pair < 2; ++pair) {
                if constexpr (Smooth) {
                    SmoothMxLane(gate[pair], clamp, pairMask);
                    SmoothMxLane(up[pair], clamp, pairMask);
                } else {
                    asc_min_scalar(gate[pair], gate[pair], clamp, pairMask);
                    asc_min_scalar(up[pair], up[pair], clamp, pairMask);
                    asc_max_scalar(up[pair], up[pair], -clamp, pairMask);
                }
                asc_exp_sub(value[pair], reinterpret_cast<vector_float&>(zero), gate[pair], pairMask);
                asc_add_scalar(value[pair], value[pair], 1.0f, pairMask);
                asc_div(value[pair], gate[pair], value[pair], pairMask);
                asc_mul(value[pair], value[pair], up[pair], pairMask);
                if constexpr (ApplyRouteWeight) asc_mul(value[pair], value[pair], routeWeight, pairMask);
                vector_uint32_t bits[2];
                asc_abs(reinterpret_cast<vector_float&>(bits[0]), value[pair], pairMask);
                asc_gather(bits[1], bits[0], highGroup);
#pragma unroll
                for (uint32_t group = 0; group < 2; ++group) {
                    asc_reduce_max(bits[group], bits[group], groupMask);
                    asc_duplicate(bits[group], bits[group], pairMask);
                }
                asc_select(bits[0], bits[0], bits[1], groupMask);
                if constexpr (PackedFp4) {
                    EncodeMxFp4(codes[pair], value[pair], bits[0], exponentMask, invBias, pairMask);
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
                    asc_storealign_pack_quarter(
                        reinterpret_cast<__ubuf__ uint32_t*>(output + row * outputStride + col + pair * 64U),
                        reinterpret_cast<vector_uint32_t&>(quantized), pairMask);
                }
                asc_shiftright_scalar(bits[0], bits[0], 23, pairMask);
                asc_gather(bits[1], bits[0], highGroup);
                vector_uint8_t packed, unused;
                asc_intlv(packed, unused, reinterpret_cast<vector_uint8_t&>(bits[0]),
                          reinterpret_cast<vector_uint8_t&>(bits[1]));
                // The LL projection consumes the pair plane directly in L1.
                const uint32_t index = PanelLayout ? pair * 128U + row :
                    row * (outputStride / 64U) + col / 64U + pair;
                asc_storealign_1st(scales + index, reinterpret_cast<vector_int16_t&>(packed), 0);
            }
            if constexpr (PackedFp4) {
                // One contiguous 64-byte store for 128 columns. The low nibble
                // holds the even element, the high nibble the odd element.
                vector_uint32_t even, odd;
                asc_deintlv(even, odd, codes[0], codes[1]);
                asc_shiftleft_scalar(odd, odd, 4, pairMask);
                asc_or(even, even, odd, pairMask);
                auto dst = output + (FixedPanel ? row * 64U : (row * outputStride + col) / 2U);
                asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst), even, pairMask);
            }
        }
    }
}
}  // namespace MegaMoeOptimizedImpl
#endif
#endif
