// Shared lossless BF16 codec. UBMem reserves the frame tails for readiness.
// URMA carries its format in the wave notification and packs the row without frame markers.
#pragma once
#include <c_api/reg_compute/reg_compute.h>

namespace UbxCombine::Ep16::WaveCodec {
constexpr uint32_t wireBytes = Row::packedBytes;
constexpr uint32_t rawBytes = Row::payload;
constexpr uint32_t body = Row::body;
constexpr uint32_t scratch = 9984U;
constexpr uint32_t plane = Row::groups * 32U;
constexpr bool compress = wireBytes < rawBytes;
static_assert(body + Row::width + 32U <= scratch);
__aicore__ inline constexpr bool Fits(uint32_t misses)
{
    return compress && misses <= wireBytes - body;
}
template <uint16_t Blocks>
__simd_callee__ inline void SamplePalette(__ubuf__ uint8_t* raw, vector_uint8_t& a, vector_uint8_t& palette)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    const auto magnitude = asc_duplicate_scalar(uint8_t(127));
    const auto bins = asc_create_mask_b16(PAT_ALL);
    const auto one = asc_duplicate_scalar(uint16_t(1));
    vector_uint16_t hist = one;
    for (uint16_t i = 0; i < Blocks; ++i) {
        vector_uint8_t low, high;
        asc_loadalign_deintlv(low, high, raw + i * 512U);
        uint32_t n = Row::elements - i * 256U;
        if constexpr (Row::elements < Blocks * 256U)
            asc_frequency_histogram_bin0(hist, asc_and(high, magnitude, bytes), asc_update_mask_b8(n));
        else
            asc_frequency_histogram_bin0(hist, asc_and(high, magnitude, bytes), bytes);
    }
    // One maximum over four-bin windows, weighted by the number of signs
    // encoded per bin. The fourth bin's negative values remain literals.
    const auto mask = asc_duplicate_scalar(uint16_t(127));
    auto prev = asc_arange(int16_t(-1));
    auto next = asc_arange(int16_t(1));
    auto last = asc_arange(int16_t(2));
    const auto h0 = asc_gather(hist, asc_and(reinterpret_cast<vector_uint16_t&>(prev), mask, bins));
    const auto h2 = asc_gather(hist, asc_and(reinterpret_cast<vector_uint16_t&>(next), mask, bins));
    const auto h3 = asc_gather(hist, asc_and(reinterpret_cast<vector_uint16_t&>(last), mask, bins));
    const auto hits = asc_add(asc_add(hist, h2, bins), h3, bins);
    auto best = asc_reduce_max(asc_add(asc_add(hits, hits, bins), h0, bins), bins);
    a = asc_gather(reinterpret_cast<vector_uint8_t&>(best), asc_duplicate_scalar(uint8_t(2)));
    // Window indices in wire order. Keep the four padding bytes zero.
    auto offsets = asc_duplicate_scalar(0x7f020100U);
    const auto indices = asc_add(a, reinterpret_cast<vector_uint8_t&>(offsets), bytes);
    uint32_t count = 4U;
    palette =
        asc_select(asc_and(indices, magnitude, bytes), asc_duplicate_scalar(uint8_t(0)), asc_update_mask_b8(count));
}
// Keep all eight low bits. The sign bit plus two indices encode either
// six signed matches or those same six and the fourth positive bin.
template <bool Framed, bool ExportCount = false>
__simd_callee__ inline void EncodeBody(__ubuf__ uint8_t* raw, __ubuf__ uint8_t* packet, __ubuf__ uint32_t* count)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    const auto magnitude = asc_duplicate_scalar(uint8_t(127));
    vector_uint8_t a, palette;
    SamplePalette<(Framed && Row::groups > 1U) ? 2U : 1U>(raw, a, palette);
    if constexpr (!Framed) {
        // A fixed-length URMA payload includes the unused tail.
        const auto padding = asc_duplicate_scalar(uint8_t(0));
        for (uint16_t i = Row::palette; i < wireBytes; i += 256U) asc_storealign(packet + i, padding, bytes);
        asc_mem_bar(VST_VST);
    }
    uint32_t paletteBytes = 8U;
    asc_storealign(packet + Row::palette, palette, asc_update_mask_b8(paletteBytes));
    auto* ends = reinterpret_cast<__ubuf__ uint32_t*>(packet + Row::palette + 8U);
    auto* residual = packet + body;
    const auto fourth = asc_and(asc_add_scalar(a, uint8_t(127), bytes), magnitude, bytes);
    const auto bias = asc_duplicate_scalar(uint8_t(0x80));
    const auto lowMask = asc_duplicate_scalar(uint8_t(0x7d));
    vector_store_unalign residualState;
    asc_squeeze_and_storeunalign_init();
    for (uint16_t i = 0; i < Row::groups; ++i) {
        vector_uint8_t low, high, packed;
        asc_loadalign_deintlv(low, high, raw + i * 512U);
        // Inactive UB lanes must not change the exception count or transmit stale bytes.
        if constexpr (Row::elements != Row::width) {
            uint32_t n = Row::elements - i * 256U;
            const auto valid = asc_update_mask_b8(n);
            high = asc_select(high, a, valid);
            low = asc_select(low, asc_duplicate_scalar(uint8_t(0)), valid);
        }
        auto sign = asc_lt_scalar(reinterpret_cast<vector_int8_t&>(high), int8_t(0), bytes);
        // The three consecutive bins encode as 0,1,2. Set the high bit
        // to keep subtraction in [1,255], then ignore bit 7 for modulo 128.
        const auto delta = asc_sub(asc_or(high, bias, bytes), a, bytes);
        // Masking out bit 1 leaves zero only at offsets 0 and 2.
        const auto lo = asc_ne_scalar(asc_and(delta, lowMask, bytes), uint8_t(0), bytes);
        const auto offset = asc_and(delta, magnitude, bytes);
        const auto hi = asc_ge_scalar(offset, uint8_t(2), bytes);
        const auto miss = asc_ge_scalar(offset, uint8_t(3), bytes);
        asc_storealign(packet + i * 256U, low, bytes);
        const auto literal = asc_and(miss, asc_ne(high, fourth, bytes), bytes);
        asc_storealign(packet + Row::width + i * 32U, asc_or(sign, literal, bytes));
        asc_storealign(packet + Row::width + plane + i * 32U, lo);
        asc_storealign(packet + Row::width + 2U * plane + i * 32U, hi);
        asc_squeeze_and_storeunalign(residual, packed, residualState, high, literal);
        asc_storealign_squeeze_status(ends + i);
    }
    // Snapshot the existing counter before finalizing. No packet reload.
    if constexpr (ExportCount) asc_storealign_squeeze_status(count);
    asc_squeeze_and_storeunalign_finalize(residual, residualState);
}
template <bool ExportCount = false>
__simd_vf__ inline void Encode(__ubuf__ uint8_t* raw, __ubuf__ uint8_t* packet, __ubuf__ uint32_t* count = nullptr)
{
    EncodeBody<false, ExportCount>(raw, packet, count);
}

__simd_callee__ inline void LoadPalette(__ubuf__ uint8_t* packet, vector_uint8_t& p0, vector_uint8_t& p1,
                                        vector_uint8_t& p2, vector_uint8_t& p3)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    const uint32_t palette = reinterpret_cast<__ubuf__ uint32_t*>(packet + Row::palette)[0];
    asc_duplicate_scalar(p0, uint8_t(palette), bytes);
    asc_duplicate_scalar(p1, uint8_t(palette >> 8U), bytes);
    asc_duplicate_scalar(p2, uint8_t(palette >> 16U), bytes);
    asc_duplicate_scalar(p3, uint8_t(palette >> 24U), bytes);
}
__simd_callee__ inline void DecodePacked256(__ubuf__ uint8_t* packet, uint32_t g, uint32_t& begin, vector_uint8_t p0,
                                            vector_uint8_t p1, vector_uint8_t p2, vector_uint8_t sign,
                                            vector_uint8_t zero, vector_uint8_t fourth, vector_uint8_t& left,
                                            vector_uint8_t& right)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    auto* masks = reinterpret_cast<__ubuf__ uint32_t*>(packet + Row::width);
    auto* table = reinterpret_cast<__ubuf__ uint32_t*>(packet + Row::palette);
    vector_bool negative, bit0, bit1;
    asc_loadalign(negative, masks + 8U * g);
    asc_loadalign(bit0, masks + plane / 4U + 8U * g);
    asc_loadalign(bit1, masks + 2U * plane / 4U + 8U * g);
    const auto miss = asc_and(asc_and(bit0, bit1, bytes), negative, bytes);
    vector_uint8_t residuals, positions, values, high, signs, low;
    asc_load(residuals, packet + body + begin);
    begin = table[2U + g];
    asc_unsqueeze(positions, miss);
    asc_gather(values, residuals, positions);
    asc_select(high, p1, p0, bit0);
    const auto upper = asc_select(fourth, p2, bit0);
    asc_select(high, upper, high, bit1);
    asc_select(signs, sign, zero, negative);
    high = asc_select(values, asc_or(high, signs, bytes), miss);
    asc_loadalign(low, packet + 256U * g);
    asc_intlv(left, right, low, high);
}
template <bool Unit>
__simd_callee__ inline void AddBF16x128(vector_float& even, vector_float& odd, vector_bfloat16_t data,
                                        vector_float weight)
{
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_float x, y;
    asc_bfloat162float(x, data, mask16, ASC_POSITION_EVEN);
    asc_bfloat162float(y, data, mask16, ASC_POSITION_ODD);
    if constexpr (!Unit) {
        asc_mul(x, x, weight, all);
        asc_mul(y, y, weight, all);
    }
    asc_add(even, even, x, all);
    asc_add(odd, odd, y, all);
}
template <bool First, bool Unit>
__simd_callee__ inline void DecodeFold128(__ubuf__ float* accum, vector_bfloat16_t data, vector_float weight)
{
    vector_float even, odd;
    if constexpr (First) {
        asc_duplicate_scalar(even, 0.0f, asc_create_mask_b32(PAT_ALL));
        odd = even;
    } else {
        asc_loadalign_deintlv(even, odd, accum);
    }
    AddBF16x128<Unit>(even, odd, data, weight);
    asc_storealign_intlv(reinterpret_cast<__ubuf__ uint32_t*>(accum), reinterpret_cast<vector_uint32_t&>(even),
                         reinterpret_cast<vector_uint32_t&>(odd));
}
template <bool First, bool Unit>
__simd_callee__ inline void DecodeBody(__ubuf__ uint8_t* packet, __ubuf__ float* accum, float weight, bool packed)
{
    vector_float factors;
    asc_duplicate_scalar(factors, weight, asc_create_mask_b32(PAT_ALL));
    if (packed) {
        const auto bytes = asc_create_mask_b8(PAT_ALL);
        vector_uint8_t p0, p1, p2, fourth, sign, zero;
        LoadPalette(packet, p0, p1, p2, fourth);
        asc_duplicate_scalar(sign, uint8_t(128), bytes);
        asc_duplicate_scalar(zero, uint8_t(0), bytes);
        uint32_t begin = 0U;
        for (uint16_t g = 0; g < Row::groups; ++g) {
            const uint32_t col = 256U * g;
            vector_uint8_t left, right;
            DecodePacked256(packet, g, begin, p0, p1, p2, sign, zero, fourth, left, right);
            DecodeFold128<First, Unit>(accum + col, reinterpret_cast<vector_bfloat16_t&>(left), factors);
            DecodeFold128<First, Unit>(accum + col + 128U, reinterpret_cast<vector_bfloat16_t&>(right), factors);
        }
    } else {
        auto* raw = reinterpret_cast<__ubuf__ bfloat16_t*>(packet);
        for (uint16_t i = 0; i < 2U * Row::groups; ++i) {
            vector_bfloat16_t data;
            asc_loadalign(data, raw + 128U * i);
            DecodeFold128<First, Unit>(accum + 128U * i, data, factors);
        }
    }
}
template <bool First>
__simd_vf__ inline void DecodeAddRow(__ubuf__ uint8_t* packet, __ubuf__ float* accum, float weight)
{
    DecodeBody<First, false>(packet, accum, weight, true);
}
template <bool First>
__simd_callee__ inline void DecodeFoldTwo128(__ubuf__ float* accum, vector_uint8_t a, vector_uint8_t b, vector_float wa,
                                             vector_float wb)
{
    vector_float even, odd;
    if constexpr (First) {
        asc_duplicate_scalar(even, 0.0f, asc_create_mask_b32(PAT_ALL));
        odd = even;
    } else {
        asc_loadalign_deintlv(even, odd, accum);
    }
    AddBF16x128<false>(even, odd, reinterpret_cast<vector_bfloat16_t&>(a), wa);
    AddBF16x128<false>(even, odd, reinterpret_cast<vector_bfloat16_t&>(b), wb);
    asc_storealign_intlv(reinterpret_cast<__ubuf__ uint32_t*>(accum), reinterpret_cast<vector_uint32_t&>(even),
                         reinterpret_cast<vector_uint32_t&>(odd));
}
template <bool PackedA, bool PackedB, bool First = false>
__simd_callee__ inline void DecodePairBody(__ubuf__ uint8_t* a, __ubuf__ uint8_t* b, __ubuf__ float* accum, float wa,
                                           float wb)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_float weightA, weightB;
    asc_duplicate_scalar(weightA, wa, all);
    asc_duplicate_scalar(weightB, wb, all);
    vector_uint8_t a0, a1, a2, b0, b1, b2, sign, zero;
    vector_uint8_t a3, b3;
    if constexpr (PackedA) LoadPalette(a, a0, a1, a2, a3);
    if constexpr (PackedB) LoadPalette(b, b0, b1, b2, b3);
    asc_duplicate_scalar(sign, uint8_t(128), bytes);
    asc_duplicate_scalar(zero, uint8_t(0), bytes);
    uint32_t beginA = 0U, beginB = 0U;
    for (uint16_t g = 0; g < Row::groups; ++g) {
        const uint32_t col = 256U * g;
        vector_uint8_t aLeft, aRight, bLeft, bRight;
        if constexpr (PackedA) {
            DecodePacked256(a, g, beginA, a0, a1, a2, sign, zero, a3, aLeft, aRight);
        } else {
            asc_loadalign(aLeft, a + 2U * col);
            asc_loadalign(aRight, a + 2U * col + 256U);
        }
        if constexpr (PackedB) {
            DecodePacked256(b, g, beginB, b0, b1, b2, sign, zero, b3, bLeft, bRight);
        } else {
            asc_loadalign(bLeft, b + 2U * col);
            asc_loadalign(bRight, b + 2U * col + 256U);
        }
        DecodeFoldTwo128<First>(accum + col, aLeft, bLeft, weightA, weightB);
        DecodeFoldTwo128<First>(accum + col + 128U, aRight, bRight, weightA, weightB);
    }
}
template <bool PackedA, bool PackedB, bool First>
__simd_vf__ inline void DecodeAddPair(__ubuf__ uint8_t* a, __ubuf__ uint8_t* b, __ubuf__ float* accum, float wa,
                                      float wb)
{
    DecodePairBody<PackedA, PackedB, First>(a, b, accum, wa, wb);
}
// Keep the final multiply, subtotal addition and BF16 rounding in registers.
template <bool WithDirect>
__simd_callee__ inline void Finish128(__ubuf__ float* sum, __ubuf__ uint16_t* out, vector_uint8_t direct,
                                      vector_uint8_t subtotal, vector_float weight, vector_bool oddLane)
{
    vector_float even, odd;
    asc_loadalign_deintlv(even, odd, sum);
    if constexpr (WithDirect) AddBF16x128<false>(even, odd, reinterpret_cast<vector_bfloat16_t&>(direct), weight);
    vector_float unit;
    asc_duplicate_scalar(unit, 1.0f, asc_create_mask_b32(PAT_ALL));
    AddBF16x128<false>(even, odd, reinterpret_cast<vector_bfloat16_t&>(subtotal), unit);
    const auto all = asc_create_mask_b32(PAT_ALL);
    auto lo = asc_float2bfloat16_rn_sat(even, all, ASC_POSITION_EVEN);
    auto hi = asc_float2bfloat16_rn_sat(odd, all, ASC_POSITION_ODD);
    const auto rounded =
        asc_select(reinterpret_cast<vector_uint16_t&>(hi), reinterpret_cast<vector_uint16_t&>(lo), oddLane);
    asc_storealign(out, rounded, asc_create_mask_b16(PAT_ALL));
}
template <bool WithDirect, bool PackedDirect>
__simd_vf__ inline void FinishPacked(__ubuf__ uint8_t* subtotal, __ubuf__ float* sum, __ubuf__ uint16_t* out,
                                     __ubuf__ uint8_t* direct, float factor)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    auto laneBits = asc_duplicate_scalar(uint32_t(0xffffU));
    const auto oddLane = asc_eq_scalar(reinterpret_cast<vector_uint16_t&>(laneBits), uint16_t(0), mask16);
    vector_float weight;
    asc_duplicate_scalar(weight, factor, asc_create_mask_b32(PAT_ALL));
    vector_uint8_t p0, p1, p2, d0, d1, d2, sign, zero;
    asc_duplicate_scalar(sign, uint8_t(128), bytes);
    asc_duplicate_scalar(zero, uint8_t(0), bytes);
    vector_uint8_t p3, d3;
    LoadPalette(subtotal, p0, p1, p2, p3);
    if constexpr (PackedDirect) LoadPalette(direct, d0, d1, d2, d3);
    uint32_t ds = 0U, ss = 0U;
    for (uint16_t g = 0; g < Row::groups; ++g) {
        const uint32_t col = 256U * g;
        vector_uint8_t left, right, dl = zero, dr = zero;
        if constexpr (PackedDirect) {
            DecodePacked256(direct, g, ds, d0, d1, d2, sign, zero, d3, dl, dr);
        } else if constexpr (WithDirect) {
            asc_loadalign(dl, direct + 2U * col);
            asc_loadalign(dr, direct + 2U * col + 256U);
        }
        DecodePacked256(subtotal, g, ss, p0, p1, p2, sign, zero, p3, left, right);
        Finish128<WithDirect>(sum + col, out + col, dl, left, weight, oddLane);
        Finish128<WithDirect>(sum + col + 128U, out + col + 128U, dr, right, weight, oddLane);
    }
}
}  // namespace UbxCombine::Ep16::WaveCodec
