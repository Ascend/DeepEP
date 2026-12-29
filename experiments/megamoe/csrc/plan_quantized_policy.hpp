// Internal launch policy shared by Plan construction and host tests.
#ifndef DEEPEP_MEGAMOE_PLAN_QUANTIZED_POLICY_HPP
#define DEEPEP_MEGAMOE_PLAN_QUANTIZED_POLICY_HPP

#include <cstdint>
#include <string_view>

#include "kernels/mega_moe/common/mega_moe_aiv0_tail.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"

namespace deepep::megamoe {

inline constexpr int64_t kDedupAutoMinBatch = 512;
inline constexpr int64_t kEp4PrefillMaxTokens = MegaMoeImpl::EP4_PREFILL_MAX_TOKENS;

constexpr int ResolveBinaryToggle(std::string_view setting)
{
    if (setting == "0") return 0;
    if (setting == "1") return 1;
    return -1;
}

// Governance knob DEEPEP_MEGAMOE_DEDUP: auto | off | both.
// Returns 1 when Dedup (dispatch + combine) is enabled, 0 when off, -1 if invalid.
constexpr int ResolveDedupSetting(std::string_view setting)
{
    if (setting == "auto" || setting == "both") return 1;
    if (setting == "off") return 0;
    return -1;
}

constexpr bool Ep4RouteShape(int64_t world, int64_t localExperts, int64_t topK, int64_t hidden)
{
    return world == 4 && localExperts == 128 && topK == MegaMoeImpl::EP4_TOPK && hidden == 2560;
}

// Scheduling does not depend on the row encoding or the physical window.
template <typename Tiling>
inline bool SupportsEp4S0Prefill(const Tiling& t, uint32_t copyBytes)
{
    using namespace MegaMoeImpl;
    constexpr uint8_t required = DEDUP_DISPATCH | DEDUP_COMBINE | DEDUP_COMBINE_PIPELINE | DEDUP_CACHED_PREPASS;
    return t.sharedExpertNum == 0U && t.bs >= kDedupAutoMinBatch && t.bs <= kEp4PrefillMaxTokens &&
           t.aicNum > 0U && t.blockAivNum == 2U * t.aicNum &&
           Ep4RouteShape(t.epWorldSize, t.moeExpertPerRank, t.topK, t.h) &&
           t.hiddenDim == 1280U && t.maxOutputSize > 0U &&
           copyBytes == EP4_PACKED_RECORD_BYTES && t.scratchWaveSlots == 0U &&
           (t.dedupMode & required) == required && (t.decodeEarlyShared & HEADTAIL_PREPASS);
}

template <typename Tiling>
inline bool Ep4DescriptorFits(const Tiling& t)
{
    using namespace MegaMoeImpl;
    const auto capacity = DedupTokenCapacity(&t);
    return capacity >= t.bs && capacity <= EP4_PACKED_MAX_TOKENS &&
           t.maxOutputSize > 0U && t.maxOutputSize <= EP4_PACKED_MAX_ROWS &&
           t.maxOutputSize / 256U + t.moeExpertPerRank < (1U << EP4_TILE_BITS);
}

constexpr bool Ep4DefaultWsCombine(uint32_t bs)
{
    return bs >= 2048U;
}

constexpr uint32_t Ep4DefaultW0Groups(uint32_t bs, int expertOrder = 0)
{
    return (expertOrder == 0 && bs >= 4096U) ? 8U : 0U;
}

constexpr int ResolveEp4ExpertOrder(std::string_view setting)
{
    if (setting == "0") return 0;
    if (setting == "1") return 1;
    if (setting == "2") return 2;
    return -1;
}

// Default Expert-Order v2 policy (backed by 48-layer Ascend 950PR AB/BA benchmarks and protected
// by branchless SIMD adaptive uniform-routing fallback):
//   - MXFP8 Dedup Combine: mode 1 (CMHC: Cold20->Med44->Hot24->Cold40, scale-invariant, W0=0)
//     gains -4.01% (BS1024), -1.97% (BS2048), -0.96% (BS4096), -0.69% (BS8192).
//   - Default lossless BF16: mode 2 (CHMC: Cold20->Hot24->Med44->Cold40, W0=0) for BS<3072 or BS>=6144
//     gains -3.57% (BS1024), -1.26% (BS2048), -0.59% (BS8192) with 100% BITWISE_EXACT parity,
//     while keeping natural order 0 (+ W0=8) in [3072, 6144) (BS4096) for zero regression.
constexpr int Ep4DefaultExpertOrder(bool mxfp8DedupCombine, uint32_t bs)
{
    if (mxfp8DedupCombine) return 1;
    return (bs < 3072U || bs >= 6144U) ? 2 : 0;
}

constexpr bool Ep4DefaultSlices8(uint32_t bs)
{
    return bs <= 3276U || (bs > MegaMoeImpl::DEDUP_MAX_TOKENS && bs <= kEp4PrefillMaxTokens);
}

// Exact EP4 S=0 default AIV0 tail split in half-waves:
//   [512, 1023] -> 0, [1024, 3276] -> 3, [3277, 4096] -> 4, [4097, 8192] -> 6.
constexpr uint32_t Ep4DefaultTailHalfWaves(uint32_t bs)
{
    if (bs < kDedupAutoMinBatch || bs > kEp4PrefillMaxTokens) return 0U;
    if (bs < 1024U) return 0U;
    if (bs <= 3276U) return 3U;
    if (bs <= MegaMoeImpl::DEDUP_MAX_TOKENS) return 4U;
    return 6U;
}

struct Ep4PrefillOptions {
    bool wsCombine = false;
    bool fastInit = true;
    bool slices8 = true;
    bool postFix = true;
};

template <typename Tiling>
inline bool SelectEp4S0Prefill(Tiling& t, uint32_t copyBytes, Ep4PrefillOptions opt = {})
{
    using namespace MegaMoeImpl;
    if (t.dedupPipelineOpt != DEDUP_DISPATCH_DEEP || !SupportsEp4S0Prefill(t, copyBytes) || !Ep4DescriptorFits(t)) {
        return false;
    }
    t.ep4S0Prefill = EP4_S0_PACKED | (opt.postFix ? EP4_S0_POST_FIX : 0U) | EP4_S0_BATCH |
                     ((opt.wsCombine && t.scratchWaveSlots == 0U) ? EP4_S0_WS_COMBINE : 0U) |
                     (opt.fastInit ? EP4_S0_FAST_INIT : 0U);
    t.mGroupsPerWave = EP4_S0_WAVE_GROUPS;
    if (opt.slices8) t.dispatchBatchSlices = 8U;
    return true;
}

}  // namespace deepep::megamoe

#endif
