// Copyright (c) 2026, Lu Lu
#pragma once
#include "mega_moe_constants.hpp"

#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_SCHEDULE_INLINE __host__ __aicore__ constexpr inline
#else
#define MEGAMOE_SCHEDULE_INLINE constexpr inline
#endif

namespace MegaMoeOptimizedImpl {
// Flash route specialization uses the optimized MTE plan.
constexpr int64_t TOPO_TYPE_MTE = 0U;  // mte

// The optimized A8W4 kernel gets contiguous E4M3 and E8M0 tensors from
// forward(). Direct reads require complete pairs of 32-element scale groups.
template <typename T>
MEGAMOE_SCHEDULE_INLINE bool CanReuseSharedInput(const T* t, bool hasInputScales)
{
    return t->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 && t->sharedExpertNum != 0U && hasInputScales &&
           t->h != 0U && t->h % MXFP_DIVISOR_SIZE == 0U;
}

// AIV1 starts each shared expert at blockIdx and strides by blockNum.
// All experts therefore use the same leading set of activation writers.
MEGAMOE_SCHEDULE_INLINE uint32_t SharedActivationTiles(uint32_t bs, uint32_t outputDim)
{
    const uint32_t m = (bs + L1_TILE_M_256 - 1U) / L1_TILE_M_256;
    const uint32_t n = (outputDim / ACTIVATION_N_HALF + L1_TILE_N - 1U) / L1_TILE_N;
    return m * n;
}

MEGAMOE_SCHEDULE_INLINE uint32_t SharedWriterCount(uint32_t tiles, uint32_t blocks)
{
    return tiles < blocks ? tiles : blocks;
}

// All ranks and all producers/consumers must agree on the route format and
// input barrier. Each Flash route owner handles one peer during decode or
// two peers during prefill. Every expert count carries the input epoch.
template <typename T>
MEGAMOE_SCHEDULE_INLINE bool FlashShape(const T* t)
{
    return t->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 && t->topoType == TOPO_TYPE_MTE && t->epWorldSize == 64U &&
           t->aicNum == 32U && t->blockAivNum == 64U && t->h == 5120U && t->hiddenDim == 4608U && t->topK == 6U &&
           t->sharedExpertNum == 1U && (t->moeExpertPerRank == 6U || t->moeExpertPerRank == 7U) &&
           t->variableTokenCounts == 0U;
}

// Size by buffer capacity, never by the number of matches on an individual rank.
// Switch to two words per expert above 2.5 routes per expert on average.
template <typename T>
MEGAMOE_SCHEDULE_INLINE bool FlashWideCounts(const T* t)
{
    return FlashShape(t) && t->numMaxTokensPerRank * 12ULL > 64ULL * t->moeExpertPerRank * 5U;
}

template <typename T>
MEGAMOE_SCHEDULE_INLINE bool IsFlashEp64(const T* t)
{
    return FlashShape(t) && t->bs > 0U && t->bs <= 1024U;
}

template <typename T>
MEGAMOE_SCHEDULE_INLINE bool FlashDecode(const T* t)
{
    return IsFlashEp64(t) && t->bs <= SHARED_DECODE_MAX_BS;
}

template <typename T>
MEGAMOE_SCHEDULE_INLINE bool FlashPrefill(const T* t)
{
    return IsFlashEp64(t) && t->bs > SHARED_DECODE_MAX_BS;
}

// Shift only the second bank for short batches. Data, markers and queue
// drains must all map a given owner to exactly the same pair of peers.
MEGAMOE_SCHEDULE_INLINE uint32_t FlashPeer(uint32_t owner, uint32_t bank, uint32_t bs, uint32_t experts)
{
    if (bank == 0U) return owner;
    const uint32_t shift = bs <= 32U ? (experts == 6U ? 1U : 2U) : 0U;
    return 32U + ((owner + shift) & 31U);
}

namespace schedule_detail {
MEGAMOE_SCHEDULE_INLINE uint64_t CeilDiv(uint64_t n, uint64_t d)
{
    return (n + d - 1U) / d;
}
}  // namespace schedule_detail
// 参数均为已校验的本次launch配置；outputDim是2I，不能传容量或某个专家M。
MEGAMOE_SCHEDULE_INLINE uint32_t CalcWaveMGroupsPerWave(bool isA8W4, uint32_t bs, uint32_t outputDim, uint32_t hidden,
                                                        uint32_t aic)
{
    const uint64_t gmm2Tiles = schedule_detail::CeilDiv(hidden, L1_TILE_N);
    if (isA8W4) {
        const uint64_t gmm1Tasks = schedule_detail::CeilDiv(outputDim / ACTIVATION_N_HALF, GMM1_FUSED_TILE_N);
        const uint64_t twoRounds = schedule_detail::CeilDiv(uint64_t(aic) * 2U, gmm1Tasks);
        if (bs <= W4A8_SMALL_BATCH_MAX_TOKENS) return static_cast<uint32_t>(twoRounds * 2U);
        const uint64_t oneGmm2Round = schedule_detail::CeilDiv(aic, gmm2Tiles);
        return static_cast<uint32_t>(twoRounds > oneGmm2Round ? twoRounds : oneGmm2Round);
    }
    const uint64_t gmm1Tiles = schedule_detail::CeilDiv(outputDim, L1_TILE_N);
    const uint64_t fourRounds = schedule_detail::CeilDiv(uint64_t(aic) * 4U, gmm1Tiles);
    const uint64_t oneGmm2Round = schedule_detail::CeilDiv(aic, gmm2Tiles);
    return static_cast<uint32_t>(fourRounds > oneGmm2Round ? fourRounds : oneGmm2Round);
}

MEGAMOE_SCHEDULE_INLINE bool UseGmm2WaveLag(uint32_t bs)
{
    return bs >= W4A8_GMM2_LAG_MIN_TOKENS;
}
}  // namespace MegaMoeOptimizedImpl
#undef MEGAMOE_SCHEDULE_INLINE
