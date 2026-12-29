// Copyright (c) 2026, Lu Lu

#pragma once

#include "mega_moe_constants.hpp"
#include "mega_moe_dedup_layout.hpp"

namespace MegaMoeImpl {

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGA_MOE_TAIL_HD __host_aicore__
#else
#define MEGA_MOE_TAIL_HD
#endif

// Independent flags in the existing private byte. No flag changes peer addressing.
constexpr uint8_t EP4_S0_PACKED = 1U;
constexpr uint8_t EP4_S0_ADAPTIVE_TAIL = 2U;
constexpr uint8_t EP4_S0_POST_FIX = 4U;
constexpr uint8_t EP4_S0_BATCH = 8U;
constexpr uint8_t EP4_S0_WS_COMBINE = 16U;  // bit 4: AIV0/AIV1 dynamic two-ended work-stealing combine
// bit 5 (32U) reserved.
constexpr uint8_t EP4_S0_FAST_INIT = 64U;   // bit 6: bulk-copy expert counts to UB/stack once on AIV0/AIC/AIV1
constexpr uint8_t EP4_S0_UB216 = 1U << 7;
static_assert((EP4_S0_PACKED | EP4_S0_ADAPTIVE_TAIL | EP4_S0_POST_FIX | EP4_S0_BATCH |
               EP4_S0_WS_COMBINE | EP4_S0_FAST_INIT | EP4_S0_UB216) == 0xDFU);
// EP4 S0 optional switches packed in ep4S0ExpOpt (offset 70, all default 0):
//   bit 3: MXFP8 Dedup Combine enable (always uses decoupled 6-slot 64B-aligned ring + fused Unpermute)
//   bit 4: GMM2 10xN256 -> 5xN512 (L1A-resident paired N256 tiles)
//   bit 5: W0 short-wave hot-expert avoidance (0=off/20, 1=8 M-groups)
constexpr uint8_t EP4_EXP_MXFP8_DEDUP_COMBINE = 0x08U;
constexpr uint8_t EP4_EXP_GMM2_N512 = 0x10U;
constexpr uint8_t EP4_EXP_W0_8 = 0x20U;
constexpr uint32_t EP4_MXFP8_COMBINE_TEMP_FLOATS = 192U;
constexpr uint32_t EP4_MXFP8_COMBINE_TEMP_BYTES = EP4_MXFP8_COMBINE_TEMP_FLOATS * sizeof(float);
constexpr uint32_t EP4_DECOUPLED_COMBINE_OUT_SLOTS = 6U;
constexpr uint32_t EP4_MXFP8_COMBINE_MAX_STRIDE = 2688U;  // 2656B rounded up to 64B

MEGA_MOE_TAIL_HD constexpr uint32_t DecodeEp4W0Groups(uint8_t expOpt)
{
    return (expOpt & EP4_EXP_W0_8) ? 8U : 0U;
}

MEGA_MOE_TAIL_HD constexpr uint32_t Ep4Mxfp8CombineStrideBytes(uint32_t baseQuantBytes)
{
    return ((baseQuantBytes + 63U) / 64U) * 64U;
}
constexpr uint32_t EP4_PR_UB_BYTES = 216U * 1024U;
// Bound planar SwiGLU input copies to <= 208 KiB on small-UB devices (950PR)
// without changing the logical M256 tile or its ready sequence.
constexpr uint32_t EP4_PR_ACT_ROWS = 160U;
constexpr uint32_t EP4_PR_ACT_INPUT_END = (L1_TILE_M_256 + EP4_PR_ACT_ROWS) * L1_TILE_N * sizeof(uint16_t);
constexpr uint32_t EP4_PR_ACT_QUANT_END = L1_TILE_M_256 * L1_TILE_N * 3U +
                                          L1_TILE_M_256 * L1_TILE_N / 32U * 5U;
static_assert(EP4_PR_ACT_INPUT_END <= 208U * 1024U && EP4_PR_ACT_QUANT_END <= 208U * 1024U);
constexpr uint32_t EP4_S0_WAVE_GROUPS = 20U;

// The producer, AIV1 credit consumer and launch diagnostics must agree.
template <typename Tiling>
MEGA_MOE_TAIL_HD constexpr bool Gmm2WaveLagEnabled(const Tiling& t)
{
    if (t.bs >= 4096U) return true;
    constexpr uint8_t pipeline = DEDUP_DISPATCH | DEDUP_COMBINE | DEDUP_COMBINE_PIPELINE | DEDUP_CACHED_PREPASS;
    return t.bs >= 512U && t.epWorldSize == 4U && t.sharedExpertNum == 0U &&
           t.moeExpertPerRank == 128U && t.topK == 10U && t.h == 2560U && t.hiddenDim == 1280U &&
           (t.dedupMode & pipeline) == pipeline && t.scratchWaveSlots == 0U;
}

MEGA_MOE_TAIL_HD constexpr bool PrioritizeDedupFix(bool hasActivation, bool postDispatch, bool dispatchDone)
{
    return !hasActivation || (postDispatch && dispatchDone);
}

// Scheduled EP4 uses 20 M-groups per wave. Keep the last wave intact and
// approximate an 18-group tail by taking whole slices of the preceding wave.
MEGA_MOE_TAIL_HD constexpr uint32_t Ep4TailSuffixSlices(uint32_t slices, uint32_t lastGroups)
{
    constexpr uint32_t targetGroups = 18U;
    static_assert(targetGroups <= EP4_S0_WAVE_GROUPS);
    if (lastGroups >= targetGroups) return 0U;
    return (slices * (targetGroups - lastGroups) + EP4_S0_WAVE_GROUPS / 2U) / EP4_S0_WAVE_GROUPS;
}

// Bit 2 still means shared input on all shared-expert plans. Only S0
// non-Ring Dedup prefill can use it as the third whole-wave bit.
static_assert(AIV0_TAIL_WAVES_EXT == 4U && !(AIV0_TAIL_WAVES_EXT & AIV0_TAIL_WAVES_MASK));

constexpr uint8_t EncodeAiv0TailWaves(uint32_t count)
{
    return ((count & 1U) ? AIV0_TAIL_WAVES_LOW : 0U) | ((count & 2U) ? AIV0_TAIL_WAVES_HIGH : 0U) |
           (count & AIV0_TAIL_WAVES_EXT);
}

MEGA_MOE_TAIL_HD constexpr uint32_t DecodeAiv0TailWaves(uint8_t flags)
{
    return ((flags & AIV0_TAIL_WAVES_LOW) ? 1U : 0U) | ((flags & AIV0_TAIL_WAVES_HIGH) ? 2U : 0U);
}

MEGA_MOE_TAIL_HD constexpr uint32_t DecodeAiv0TailHalfWaves(uint8_t flags, uint8_t dedupMode)
{
    return 2U * DecodeAiv0TailWaves(flags) + ((dedupMode & DEDUP_TAIL_HALF_WAVE) ? 1U : 0U);
}

MEGA_MOE_TAIL_HD constexpr bool SupportsAiv0TailWaves(uint8_t dedupMode)
{
    constexpr uint8_t required = DEDUP_COMBINE | DEDUP_COMBINE_PIPELINE;
    return (dedupMode & required) == required;
}

MEGA_MOE_TAIL_HD constexpr bool SupportsExtendedAiv0Tail(uint32_t shared, uint8_t dedupMode)
{
    return !shared && SupportsAiv0TailWaves(dedupMode);
}

template <typename Tiling>
MEGA_MOE_TAIL_HD constexpr uint32_t DecodeAiv0TailHalfWaves(const Tiling& t)
{
    const uint32_t low = DecodeAiv0TailHalfWaves(t.decodeEarlyShared, t.dedupMode);
    const bool extended = SupportsExtendedAiv0Tail(t.sharedExpertNum, t.dedupMode);
    return low | (extended ? (t.decodeEarlyShared & AIV0_TAIL_WAVES_EXT) << 1U : 0U);
}

MEGA_MOE_TAIL_HD constexpr uint64_t Aiv0TailSplitWave(uint64_t waveCount, uint32_t tailWaves)
{
    return waveCount > tailWaves ? waveCount - tailWaves : waveCount;
}

// EP4 S0 expert execution order (2-bit zero-conflict encoding in prefillAiv1RowSlots[7:6], offset 195).
//   0: NATURAL (physical order 0..127)
//   1: CMHC    (Cold20 -> Med44 -> Hot24 -> Cold40)
//   2: CHMC    (Cold20 -> Hot24 -> Med44 -> Cold40)
constexpr uint32_t EP4_EXPERT_ORDER_SHIFT = 6U;
constexpr uint8_t EP4_EXPERT_ORDER_MASK = 3U << EP4_EXPERT_ORDER_SHIFT;
constexpr uint8_t EP4_EXPERT_ORDER_NATURAL = 0U;
constexpr uint8_t EP4_EXPERT_ORDER_CMHC = 1U;
constexpr uint8_t EP4_EXPERT_ORDER_CHMC = 2U;
static_assert((0x3FU & EP4_EXPERT_ORDER_MASK) == 0U);

MEGA_MOE_TAIL_HD constexpr uint8_t EncodeEp4ExpertOrder(uint8_t mode)
{
    if (mode > EP4_EXPERT_ORDER_CHMC) return 0U;
    return static_cast<uint8_t>(mode << EP4_EXPERT_ORDER_SHIFT);
}

MEGA_MOE_TAIL_HD constexpr uint8_t DecodeEp4ExpertOrder(uint8_t prefillAiv1RowSlots)
{
    const uint8_t mode = (prefillAiv1RowSlots & EP4_EXPERT_ORDER_MASK) >> EP4_EXPERT_ORDER_SHIFT;
    return mode <= EP4_EXPERT_ORDER_CHMC ? mode : EP4_EXPERT_ORDER_NATURAL;
}

static_assert(EncodeEp4ExpertOrder(0U) == 0x00U && DecodeEp4ExpertOrder(0x00U) == 0U);
static_assert(DecodeEp4ExpertOrder(0x3FU) == 0U);
static_assert(EncodeEp4ExpertOrder(1U) == 0x40U && DecodeEp4ExpertOrder(0x40U) == 1U);
static_assert(EncodeEp4ExpertOrder(2U) == 0x80U && DecodeEp4ExpertOrder(0x80U) == 2U);
static_assert(DecodeEp4ExpertOrder(0xC0U) == 0U);

#undef MEGA_MOE_TAIL_HD

}  // namespace MegaMoeImpl
