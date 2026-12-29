// Host and device boundary for a prepared, symmetric W4 layer.
#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "mega_moe_optimized_tiling.hpp"
#include "common/mega_moe_window_layout.hpp"
#if defined(__NPU_DEVICE__)
#include "mega_moe_panel_pipeline.hpp"
#endif
#include <stdexcept>
#include <cstdint>

template <unsigned Cores, bool Four, bool Trace, bool SingleOwner, bool Preweight, bool Variable>
__global__ __mix__(1, 2) void mega_moe_panel_kernel(GM_ADDR context, GM_ADDR input, GM_ADDR sf, GM_ADDR ids,
                                                    GM_ADDR gates, GM_ADDR w1, GM_ADDR w2, GM_ADDR s1, GM_ADDR s2,
                                                    GM_ADDR shared1, GM_ADDR shared2, GM_ADDR exp1, GM_ADDR exp2,
                                                    GM_ADDR y, GM_ADDR counts, GM_ADDR work, GM_ADDR timer, uint32_t bs,
                                                    float clamp, uint64_t channels, uint64_t ffts, uint32_t h,
                                                    uint32_t inner, uint32_t k, uint32_t local, uint32_t shared,
                                                    uint32_t world)
{
#if defined(__NPU_DEVICE__)
    static_assert(Four == MegaMoePanel::Packed);
    // The directory format is common to all ranks. A full directory can
    // serve a short local batch when the common bound exceeds the AIV count.
    using MegaMoePanel::Window;
    __builtin_assume(bs > 0U && bs <= Window::Rows);
    if constexpr (SingleOwner)
        __builtin_assume(bs <= Window::VectorCores);
    else if constexpr (!Variable)
        __builtin_assume(bs > Window::VectorCores);
    asc_init();
    util_set_ffts_config(ffts);
    // Mc2MoeContext: EP rank precedes the 16-byte aligned peer address array.
    const auto rank = asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(context));
    auto* peers = reinterpret_cast<__gm__ uint64_t*>(context + 16);
    auto* base = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peers + rank));
    const MegaMoePanel::Args args{bs,
                                  rank,
                                  clamp,
                                  peers,
                                  base,
                                  work,
                                  input,
                                  sf,
                                  w1,
                                  w2,
                                  shared1,
                                  shared2,
                                  reinterpret_cast<__gm__ int16_t*>(s1),
                                  reinterpret_cast<__gm__ int16_t*>(s2),
                                  reinterpret_cast<__gm__ int16_t*>(exp1),
                                  reinterpret_cast<__gm__ int16_t*>(exp2),
                                  reinterpret_cast<__gm__ int32_t*>(ids),
                                  reinterpret_cast<__gm__ int32_t*>(counts),
                                  reinterpret_cast<__gm__ float*>(gates),
                                  reinterpret_cast<__gm__ bfloat16_t*>(y),
                                  channels,
                                  Trace ? reinterpret_cast<__gm__ int64_t*>(timer) : nullptr,
                                  h,
                                  inner,
                                  k,
                                  local,
                                  shared,
                                  world};
    MegaMoePanel::run<Trace, SingleOwner, Preweight, Variable>(args);
#endif
}

template <bool Four, bool Trace, bool SingleOwner, bool Preweight, bool Variable>
static void LaunchOwners(void* stream, const MegaMoeOptimizedTilingData& t, uint64_t ffts, uint8_t** io)
{
    mega_moe_panel_kernel<DEEPEP_PANEL_CORES, Four, Trace, SingleOwner, Preweight, Variable>
        <<<MegaMoePanel::Window::MatrixCores, 0, stream>>>(
            io[0], Four ? io[17] : io[1], Four ? io[18] : io[2], io[3], io[4], io[5], io[6], io[7], io[8], io[9],
            io[10], io[11], io[12], io[13], io[14], io[15], io[16], t.bs, t.clampLimit, t.peerChannels, ffts, t.h,
            t.hiddenDim / 2U, t.topK, t.moeExpertPerRank, t.sharedExpertNum, t.epWorldSize);
}

template <unsigned Cores, bool Four, bool Trace, bool Preweight>
void LaunchPanelKernel(uint32_t blocks, uint32_t, void* stream, const MegaMoeOptimizedTilingData& t, uint64_t ffts,
                       uint8_t** io)
{
    using MegaMoePanel::Window;
    if (blocks != Window::MatrixCores || !t.peerChannels || !t.bs || t.bs > Window::Rows)
        throw std::invalid_argument("Invalid panel launch");
    if (!t.protocolBs || t.bs > t.numMaxTokensPerRank || t.protocolBs > t.numMaxTokensPerRank ||
        t.numMaxTokensPerRank > Window::Rows)
        throw std::invalid_argument("Invalid panel protocol capacity");
    // The directory format is common to every rank, so the protocol follows the
    // negotiated bound. Variable permits -1 slots. Dispatch checks this launch.
    const bool variable = t.variableTokenCounts != 0U;
    const bool single = Window::singleOwner(t.protocolBs);
    if (single && variable)
        LaunchOwners<Four, Trace, true, Preweight, true>(stream, t, ffts, io);
    else if (single)
        LaunchOwners<Four, Trace, true, Preweight, false>(stream, t, ffts, io);
    else if (variable)
        LaunchOwners<Four, Trace, false, Preweight, true>(stream, t, ffts, io);
    else
        LaunchOwners<Four, Trace, false, Preweight, false>(stream, t, ffts, io);
}

template void LaunchPanelKernel<DEEPEP_PANEL_CORES, DEEPEP_PANEL_FP4, true, true>(uint32_t, uint32_t, void*,
                                                                                  const MegaMoeOptimizedTilingData&,
                                                                                  uint64_t, uint8_t**);
template void LaunchPanelKernel<DEEPEP_PANEL_CORES, DEEPEP_PANEL_FP4, false, true>(uint32_t, uint32_t, void*,
                                                                                   const MegaMoeOptimizedTilingData&,
                                                                                   uint64_t, uint8_t**);
template void LaunchPanelKernel<DEEPEP_PANEL_CORES, DEEPEP_PANEL_FP4, true, false>(uint32_t, uint32_t, void*,
                                                                                   const MegaMoeOptimizedTilingData&,
                                                                                   uint64_t, uint8_t**);
template void LaunchPanelKernel<DEEPEP_PANEL_CORES, DEEPEP_PANEL_FP4, false, false>(uint32_t, uint32_t, void*,
                                                                                    const MegaMoeOptimizedTilingData&,
                                                                                    uint64_t, uint8_t**);
