#pragma once
#include <c_api/reg_compute/reg_compute.h>
#include <deep_ep/layout/ep/ep32_roce_protocol.hpp>

// The code table, literal offsets and sign plane are shared by all three hops.
namespace UbxCombine::Ep32::WaveCodec {
struct Row {
    static constexpr uint32_t elements = DEEPEP_EP32_ROW_HIDDEN;
    static constexpr uint32_t width = (elements + 255U) & ~255U;
    static constexpr uint32_t groups = width / 256U;
    static constexpr uint32_t payload = elements * 2U;
    static constexpr uint32_t palette = width + 3U * groups * 32U;
    static constexpr uint32_t body = palette + 8U + groups * 4U;
};
constexpr uint32_t firstFrame = (Row::body + 503U) / 504U;
constexpr uint32_t rawFrames = (Row::payload + 503U) / 504U;
constexpr uint32_t body = Row::body;
constexpr uint32_t scratch = 9984U;
constexpr uint32_t plane = Row::groups * 32U;
static_assert(body + Row::width + 32U <= scratch);
// A histogram lane starts at one. Removing a winner by zeroing its
// count therefore picks three distinct magnitudes even for constant rows.
__simd_callee__ inline vector_uint8_t TakeMode(vector_uint16_t& hist)
{
    const auto bins = asc_create_mask_b16(PAT_ALL);
    auto best = asc_reduce_max(hist, bins);
    auto i = asc_arange(int16_t(0));
    const auto index = asc_gather(best, asc_duplicate_scalar(uint16_t(1)));
    hist =
        asc_select(hist, asc_duplicate_scalar(uint16_t(0)), asc_ne(reinterpret_cast<vector_uint16_t&>(i), index, bins));
    return asc_gather(reinterpret_cast<vector_uint8_t&>(best), asc_duplicate_scalar(uint8_t(2)));
}
// Two index planes select three arbitrary magnitudes. The fourth code
// carries a literal high byte. Low bytes and all sign bits are lossless.
__simd_vf__ inline void Encode(__ubuf__ uint8_t* raw, __ubuf__ uint8_t* packet, __ubuf__ uint32_t* count,
                               uint32_t epoch)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    const auto magnitude = asc_duplicate_scalar(uint8_t(127));
    auto hist = asc_duplicate_scalar(uint16_t(1));
    constexpr uint16_t samples = 2U;
    for (uint16_t i = 0; i < samples; ++i) {
        vector_uint8_t low, high;
        asc_loadalign_deintlv(low, high, raw + i * 512U);
        asc_frequency_histogram_bin0(hist, asc_and(high, magnitude, bytes), bytes);
    }
    const auto a = TakeMode(hist);
    const auto b = TakeMode(hist);
    const auto c = TakeMode(hist);
    const auto positions = asc_arange(int8_t(0));
    auto palette = asc_select(a, asc_duplicate_scalar(uint8_t(0)), asc_eq_scalar(positions, int8_t(0), bytes));
    palette = asc_select(b, palette, asc_eq_scalar(positions, int8_t(1), bytes));
    palette = asc_select(c, palette, asc_eq_scalar(positions, int8_t(2), bytes));
    uint32_t paletteBytes = 8U;
    asc_storealign(packet + Row::palette, palette, asc_update_mask_b8(paletteBytes));
    auto* ends = reinterpret_cast<__ubuf__ uint32_t*>(packet + Row::palette + 8U);
    auto* residual = packet + body;
    vector_store_unalign residualState;
    asc_squeeze_and_storeunalign_init();
    for (uint16_t i = 0; i < Row::groups; ++i) {
        vector_uint8_t low, high, packed;
        asc_loadalign_deintlv(low, high, raw + i * 512U);
        auto sign = asc_lt_scalar(reinterpret_cast<vector_int8_t&>(high), int8_t(0), bytes);
        const auto key = asc_and(high, magnitude, bytes);
        const auto other = asc_ne(key, a, bytes);
        const auto lo = asc_and(other, asc_ne(key, c, bytes), bytes);
        const auto hi = asc_and(other, asc_ne(key, b, bytes), bytes);
        const auto literal = asc_and(lo, hi, bytes);
        asc_storealign(packet + i * 256U, low, bytes);
        asc_storealign(packet + Row::width + i * 32U, asc_or(sign, literal, bytes));
        asc_storealign(packet + Row::width + plane + i * 32U, lo);
        asc_storealign(packet + Row::width + 2U * plane + i * 32U, hi);
        asc_squeeze_and_storeunalign(residual, packed, residualState, high, literal);
        asc_storealign_squeeze_status(ends + i);
    }
    // The last offset already records the true literal count. Pad
    // only one frame via the live stream, before looking up its size.
    // For a raw fallback the copy below replaces the payload.
    vector_uint8_t tmp;
    const auto zeros = asc_duplicate_scalar(uint8_t(0));
    asc_squeeze_and_storeunalign(residual, tmp, residualState, zeros, bytes);
    asc_squeeze_and_storeunalign(residual, tmp, residualState, zeros, bytes);
    asc_squeeze_and_storeunalign_finalize(residual, residualState);
    asc_mem_bar(VST_LD);
    // 504 = 8 * 63. 8323 * 63 - 2^19 = 61, so for x < 8192
    // the product below rounds down exactly as x / 63 does.
    static_assert((body + Row::width + 503U) / 8U < 8192U);
    const uint32_t size = body + ends[Row::groups - 1U];
    const uint32_t x = (size + 503U) >> 3U;
    const uint32_t request = (x * 8323U) >> 19U;
    const uint32_t n = request >= rawFrames ? rawFrames : request;
    // Both representations use one vector launch and one fixed-size
    // reservation. Raw rows use the full frame count as their tag.
    asc_mem_bar(VST_VST);
    uint32_t one = 1U;
    asc_storealign(count, asc_duplicate_scalar(n), asc_update_mask_b32(one));
    const uint32_t copy = (n == rawFrames) * (Row::payload / 256U);
    for (uint32_t block = 0U; block < copy; ++block) {
        vector_uint8_t x;
        asc_loadalign(x, raw + block * 256U);
        asc_storealign(packet + block * 256U, x, bytes);
    }
    asc_mem_bar(VST_VLD);
    const uint32_t active = n * 2U;
    const auto all = asc_create_mask_b32(PAT_ALL);
    auto seq = asc_arange(int32_t(0));
    const auto u = reinterpret_cast<vector_uint32_t&>(seq);
    auto odd = asc_and(u, asc_duplicate_scalar(1U), all);
    auto frame = asc_shiftright_scalar(u, uint16_t(1), all);
    auto where = asc_add(asc_mul_scalar(frame, 126U, all), asc_add_scalar(u, 126U, all), all);
    auto* words = reinterpret_cast<__ubuf__ uint32_t*>(packet);
    auto move = asc_lt_scalar(u, active - 2U, all);
    auto payload = asc_gather(words, where, move);
    auto values = asc_select(asc_duplicate_scalar(epoch), asc_duplicate_scalar(~epoch), asc_eq_scalar(odd, 0U, all));
    values = asc_select(asc_duplicate_scalar(~epoch ^ n), values, asc_eq_scalar(u, 1U, all));
    asc_mem_bar(VLD_VST);
    asc_scatter(words, payload, asc_add_scalar(u, 126U * n, all), move);
    asc_scatter(words, values, where, asc_lt_scalar(u, active, all));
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
// Keep the two FP32 lane streams in registers through the last sum.
// The outgoing representation uses the same RNE rounding as CAST_RINT.
template <bool Final>
__simd_callee__ inline void StoreSum(__ubuf__ float* accum, __ubuf__ uint16_t* out, uint32_t col, vector_float even,
                                     vector_float odd)
{
    if constexpr (Final) {
        const auto all = asc_create_mask_b32(PAT_ALL);
        const auto half = asc_create_mask_b16(PAT_ALL);
        auto bits = asc_duplicate_scalar(uint32_t(0xffffU));
        auto lanes = asc_eq_scalar(reinterpret_cast<vector_uint16_t&>(bits), uint16_t(0), half);
        auto lo = asc_float2bfloat16_rn_sat(even, all, ASC_POSITION_EVEN);
        auto hi = asc_float2bfloat16_rn_sat(odd, all, ASC_POSITION_ODD);
        asc_storealign(
            out + col,
            asc_select(reinterpret_cast<vector_uint16_t&>(hi), reinterpret_cast<vector_uint16_t&>(lo), lanes), half);
    } else {
        asc_storealign_intlv(reinterpret_cast<__ubuf__ uint32_t*>(accum), reinterpret_cast<vector_uint32_t&>(even),
                             reinterpret_cast<vector_uint32_t&>(odd));
    }
}
template <bool First, bool Unit, bool Final = false>
__simd_callee__ inline void DecodeFold128(__ubuf__ float* accum, vector_bfloat16_t data, vector_float weight,
                                          __ubuf__ uint16_t* out = nullptr, uint32_t col = 0U)
{
    vector_float even, odd;
    if constexpr (First) {
        asc_duplicate_scalar(even, 0.0f, asc_create_mask_b32(PAT_ALL));
        odd = even;
    } else {
        asc_loadalign_deintlv(even, odd, accum);
    }
    AddBF16x128<Unit>(even, odd, data, weight);
    StoreSum<Final>(accum, out, col, even, odd);
}
template <bool First, bool Unit, bool Final = false>
__simd_callee__ inline void DecodeBody(__ubuf__ uint8_t* packet, __ubuf__ float* accum, float weight, bool packed,
                                       __ubuf__ uint16_t* out = nullptr)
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
            DecodeFold128<First, Unit, Final>(accum + col, reinterpret_cast<vector_bfloat16_t&>(left), factors, out,
                                              col);
            DecodeFold128<First, Unit, Final>(accum + col + 128U, reinterpret_cast<vector_bfloat16_t&>(right), factors,
                                              out, col + 128U);
        }
    } else {
        auto* raw = reinterpret_cast<__ubuf__ bfloat16_t*>(packet);
        for (uint16_t i = 0; i < 2U * Row::groups; ++i) {
            vector_bfloat16_t data;
            asc_loadalign(data, raw + 128U * i);
            DecodeFold128<First, Unit, Final>(accum + 128U * i, data, factors, out, 128U * i);
        }
    }
}
// Short rows already occupy their final UB slot. Move only the two
// overwritten words per frame, leaving all other BF16 bits in place.
__simd_vf__ inline void StampRaw(__ubuf__ uint8_t* packet, uint32_t epoch)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    auto seq = asc_arange(int32_t(0));
    const auto u = reinterpret_cast<vector_uint32_t&>(seq);
    auto frame = asc_shiftright_scalar(u, uint16_t(1), all);
    auto where = asc_add(asc_mul_scalar(frame, 126U, all), asc_add_scalar(u, 126U, all), all);
    auto* words = reinterpret_cast<__ubuf__ uint32_t*>(packet);
    auto move = asc_lt_scalar(u, 2U * (rawFrames - 1U), all);
    auto saved = asc_gather(words, where, move);
    auto odd = asc_and(u, asc_duplicate_scalar(1U), all);
    auto tags = asc_select(asc_duplicate_scalar(epoch), asc_duplicate_scalar(~epoch), asc_eq_scalar(odd, 0U, all));
    tags = asc_select(asc_duplicate_scalar(~epoch ^ rawFrames), tags, asc_eq_scalar(u, 1U, all));
    // The last frame has a gap before the stash. Do not send stale UB data.
    uint32_t gap = rawFrames * 126U - Row::payload / 4U;
    auto zeros = asc_duplicate_scalar(0U);
    asc_storealign(words + Row::payload / 4U, zeros, asc_update_mask_b32(gap));
    asc_storealign(words + Row::payload / 4U + 64U, zeros, asc_update_mask_b32(gap));
    asc_mem_bar(VLD_VST);
    asc_scatter(words, saved, asc_add_scalar(u, 126U * rawFrames, all), move);
    asc_scatter(words, tags, where, asc_lt_scalar(u, rawFrames * 2U, all));
}

// The stash is in the last frame. Restore the displaced words in
// registers in the same VF that decodes the row and consumes the gate.
__simd_callee__ inline void RestoreWire(__ubuf__ uint8_t* packet, uint32_t frames)
{
    auto* words = reinterpret_cast<__ubuf__ uint32_t*>(packet);
    const auto all = asc_create_mask_b32(PAT_ALL);
    auto seq = asc_arange(int32_t(0));
    const auto u = reinterpret_cast<vector_uint32_t&>(seq);
    const auto valid = asc_lt_scalar(u, 2U * (frames - 1U), all);
    auto chunk = asc_shiftright_scalar(u, uint16_t(1), all);
    auto offset = asc_add(asc_mul_scalar(chunk, 128U, all), asc_and(u, asc_duplicate_scalar(1U), all), all);
    auto saved = asc_gather(words, asc_add_scalar(u, frames * 126U, all), valid);
    asc_mem_bar(VLD_VST);
    asc_scatter(words, saved, asc_add_scalar(offset, 126U, all), valid);
}
template <bool First, bool Last>
__simd_vf__ inline void ConsumeWire(__ubuf__ uint8_t* packet, __ubuf__ float* sum, float gate, uint32_t frames,
                                    __ubuf__ uint16_t* result)
{
    RestoreWire(packet, frames);
    asc_mem_bar(VST_VLD);
    asc_mem_bar(VST_LD);
    DecodeBody<First, false, Last>(packet, sum, gate, frames != rawFrames, result);
}
template <bool First, bool Final>
__simd_callee__ inline void DecodeFoldTwo128(__ubuf__ float* accum, vector_uint8_t a, vector_uint8_t b, vector_float wa,
                                             vector_float wb, __ubuf__ uint16_t* out, uint32_t col)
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
    StoreSum<Final>(accum, out, col, even, odd);
}
template <bool PackedA, bool PackedB, bool First, bool Final = false>
__simd_callee__ inline void DecodePairBody(__ubuf__ uint8_t* a, __ubuf__ uint8_t* b, __ubuf__ float* accum, float wa,
                                           float wb, __ubuf__ uint16_t* out = nullptr)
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
        DecodeFoldTwo128<First, Final>(accum + col, aLeft, bLeft, weightA, weightB, out, col);
        DecodeFoldTwo128<First, Final>(accum + col + 128U, aRight, bRight, weightA, weightB, out, col + 128U);
    }
}
__simd_vf__ inline void RestoreWirePair(__ubuf__ uint8_t* a, __ubuf__ uint8_t* b, uint32_t frames)
{
    // Equal frame counts share both index vectors. Read the two
    // trailers before restoring either packet's displaced words.
    const auto mask = asc_create_mask_b32(PAT_ALL);
    auto seq = asc_arange(int32_t(0));
    const auto u = reinterpret_cast<vector_uint32_t&>(seq);
    const auto valid = asc_lt_scalar(u, 2U * (frames - 1U), mask);
    const auto chunk = asc_shiftright_scalar(u, uint16_t(1), mask);
    const auto index = asc_add(asc_mul_scalar(chunk, 128U, mask), asc_and(u, asc_duplicate_scalar(1U), mask), mask);
    const auto offset = asc_add_scalar(index, 126U, mask);
    const auto saved = asc_add_scalar(u, frames * 126U, mask);
    auto* left = reinterpret_cast<__ubuf__ uint32_t*>(a);
    auto* right = reinterpret_cast<__ubuf__ uint32_t*>(b);
    auto la = asc_gather(left, saved, valid);
    auto lb = asc_gather(right, saved, valid);
    asc_mem_bar(VLD_VST);
    asc_scatter(left, la, offset, valid);
    asc_scatter(right, lb, offset, valid);
    asc_mem_bar(VST_VLD);
    asc_mem_bar(VST_LD);
}
template <bool PackedA, bool PackedB, bool First>
__simd_vf__ inline void DecodeAddPair(__ubuf__ uint8_t* a, __ubuf__ uint8_t* b, __ubuf__ float* accum, float wa,
                                      float wb)
{
    DecodePairBody<PackedA, PackedB, First>(a, b, accum, wa, wb);
}
template <bool PackedA, bool PackedB, bool First = false>
__simd_vf__ inline void FinishPair(__ubuf__ uint8_t* a, __ubuf__ uint8_t* b, __ubuf__ float* accum, float wa, float wb,
                                   __ubuf__ uint16_t* out)
{
    DecodePairBody<PackedA, PackedB, First, true>(a, b, accum, wa, wb, out);
}
}  // namespace UbxCombine::Ep32::WaveCodec
