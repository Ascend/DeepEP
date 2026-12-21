// Host and device boundary for a prepared, symmetric W4 layer.
#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "../mega_moe_optimized_tiling.hpp"
#include "../common/ll_window_layout.hpp"
#if defined(__NPU_DEVICE__)
#include "execution.hpp"
#endif
#include <stdexcept>
#include <cstdint>

template<bool Four, bool Trace>
__global__ __mix__(1, 2) void mega_moe_ll_kernel(
    GM_ADDR context, GM_ADDR input, GM_ADDR sf, GM_ADDR ids, GM_ADDR gates,
    GM_ADDR w1, GM_ADDR w2, GM_ADDR s1, GM_ADDR s2,
    GM_ADDR shared1, GM_ADDR shared2, GM_ADDR exp1, GM_ADDR exp2,
    GM_ADDR y, GM_ADDR counts, GM_ADDR work, GM_ADDR timer,
    uint32_t bs, float clamp, uint64_t channels, uint64_t ffts, uint32_t h, uint32_t inner,
    uint32_t k, uint32_t local, uint32_t shared, uint32_t world)
{
#if defined(__NPU_DEVICE__)
    static_assert(Four == NativeWave::LL::Packed);
    asc_init();
    util_set_ffts_config(ffts);
    // Mc2MoeContext: EP rank precedes the 16-byte aligned peer address array.
    const auto rank = asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(context));
    auto* peers = reinterpret_cast<__gm__ uint64_t*>(context + 16);
    auto* base = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peers + rank));
    const NativeWave::LL::Args args{
        bs, rank, clamp, peers, base, work, input, sf, w1, w2, shared1, shared2,
        reinterpret_cast<__gm__ int16_t*>(s1), reinterpret_cast<__gm__ int16_t*>(s2),
        reinterpret_cast<__gm__ int16_t*>(exp1), reinterpret_cast<__gm__ int16_t*>(exp2),
        reinterpret_cast<__gm__ int32_t*>(ids), reinterpret_cast<__gm__ int32_t*>(counts),
        reinterpret_cast<__gm__ float*>(gates), reinterpret_cast<__gm__ bfloat16_t*>(y), channels,
        Trace ? reinterpret_cast<__gm__ int64_t*>(timer) : nullptr, h, inner, k, local, shared, world};
    NativeWave::LL::run<Trace>(args);
#endif
}

template<bool Four, bool Trace>
void LaunchNativePlan(uint32_t blocks, uint32_t, void* stream, const MegaMoeOptimizedTilingData& t,
                      uint64_t ffts, uint8_t** io)
{
    if (blocks != 32 || !t.llChannels || t.bs > NativeWave::Window::Rows || t.bs == 0)
        throw std::invalid_argument("Invalid LL launch");
    mega_moe_ll_kernel<Four, Trace><<<32, 0, stream>>>(
        io[0], Four ? io[17] : io[1], Four ? io[18] : io[2], io[3], io[4],
        io[5], io[6], io[7], io[8], io[9], io[10], io[11], io[12],
        io[13], io[14], io[15], io[16], t.bs, t.clampLimit, t.llChannels, ffts,
        t.h, t.hiddenDim / 2U, t.topK, t.moeExpertPerRank, t.sharedExpertNum, t.epWorldSize);
}

template void LaunchNativePlan<DEEPEP_LL_PACKED, true>(
    uint32_t, uint32_t, void*, const MegaMoeOptimizedTilingData&, uint64_t, uint8_t**);
template void LaunchNativePlan<DEEPEP_LL_PACKED, false>(
    uint32_t, uint32_t, void*, const MegaMoeOptimizedTilingData&, uint64_t, uint8_t**);
