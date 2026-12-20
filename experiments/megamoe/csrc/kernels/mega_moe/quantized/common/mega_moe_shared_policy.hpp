// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
#pragma once
#include <cstdint>

#if defined(__NPU_DEVICE__)
#define MEGAMOE_SHARED_POLICY_INLINE __aicore__ inline
#else
#define MEGAMOE_SHARED_POLICY_INLINE inline
#endif

namespace MegaMoeOptimizedImpl {
// bs 始终是本卡实际输入行数，不是接收容量，也不是某个专家 slice 的 M。
constexpr uint32_t SHARED_DECODE_MAX_BS = 256U;
MEGAMOE_SHARED_POLICY_INLINE constexpr bool UsesCountEpochInputReady(bool isA8W4, uint32_t bs)
{
    return isA8W4 && bs <= SHARED_DECODE_MAX_BS;
}

// Flash decode: counts occupy the low 24 bits of an epoch-tagged word.
// A single destination rank needs at most 256 * 6 flattened top-k positions.
// The inline marker and length use bits 23 and 22, leaving two 11-bit fields.
constexpr uint32_t FLASH_POSITION_BITS = 11U;
constexpr uint32_t FLASH_POSITION_MASK = (1U << FLASH_POSITION_BITS) - 1U;
constexpr uint32_t FLASH_PAIR_BIT = 1U << (2U * FLASH_POSITION_BITS);
constexpr uint32_t FLASH_INLINE_BIT = FLASH_PAIR_BIT << 1U;
static_assert(SHARED_DECODE_MAX_BS * 6U <= FLASH_POSITION_MASK + 1U);

MEGAMOE_SHARED_POLICY_INLINE constexpr uint32_t PackFlashPositions(uint32_t first, uint32_t second, bool pair)
{
    return FLASH_INLINE_BIT | first | (pair ? FLASH_PAIR_BIT | (second << FLASH_POSITION_BITS) : 0U);
}

MEGAMOE_SHARED_POLICY_INLINE constexpr uint32_t FlashPosition(uint32_t word, uint32_t ordinal)
{
    return (word >> (FLASH_POSITION_BITS * ordinal)) & FLASH_POSITION_MASK;
}

// Wide records keep the epoch in both words. One route has its own
// marker; for 2..4 the top two payload bits hold count - 1. Long lists
// carry a raw count and keep their positions in the normal index array.
constexpr uint32_t FLASH_SINGLE = 1U << 21U;
constexpr uint32_t FLASH_PAYLOAD = (1U << 22U) - 1U;
struct FlashCountWords {
    uint32_t low;
    uint32_t high;
};

MEGAMOE_SHARED_POLICY_INLINE constexpr FlashCountWords PackFlashQuad(uint32_t epochWord, uint32_t count, uint32_t p0,
                                                                     uint32_t p1, uint32_t p2, uint32_t p3)
{
    if (count == 0U || count > 4U) return {epochWord | count, epochWord};
    if (count == 1U) return {epochWord | FLASH_SINGLE | p0, epochWord};
    return {epochWord | ((count - 1U) << 22U) | p0 | (p1 << FLASH_POSITION_BITS),
            epochWord | (count >= 3U ? p2 : 0U) | (count == 4U ? p3 << FLASH_POSITION_BITS : 0U)};
}

MEGAMOE_SHARED_POLICY_INLINE constexpr uint64_t FlashQuadPositions(uint32_t low, uint32_t high)
{
    return (low & FLASH_PAYLOAD) | (static_cast<uint64_t>(high & FLASH_PAYLOAD) << 22U);
}

// A third match for one expert must go through vector compaction.
MEGAMOE_SHARED_POLICY_INLINE constexpr bool AppendFlashPair(uint32_t& word, uint32_t position)
{
    if ((word & FLASH_PAIR_BIT) || position > FLASH_POSITION_MASK) return false;
    word |= (word & FLASH_INLINE_BIT) ? (FLASH_PAIR_BIT | (position << FLASH_POSITION_BITS))
                                      : (FLASH_INLINE_BIT | position);
    return true;
}

// 输入协议与路由分工只有这三种有效组合；不是随执行进度变化的 ready 状态。
enum class InputPreparationMode {
    CountEpoch,  // 双 AIV 先准备输入/路由；由逐槽 count/epoch 到达检查代替输入跨卡握手。
    AllAivRankBarrier,  // 双 AIV 先准备输入/路由，再做输入跨卡握手。
    Aiv1RouteOverlap,   // 路由延后交给 AIV1，与 AIC/AIV0 的共享专家 GMM1 重叠。
};

MEGAMOE_SHARED_POLICY_INLINE constexpr InputPreparationMode SelectInputPreparationMode(bool isA8W4,
                                                                                       uint32_t sharedExperts,
                                                                                       uint32_t bs,
                                                                                       bool variableTokenCounts = false)
{
    // ragged ranks可能跨越decode阈值，必须选同一跨rank握手；共享GEMM分块仍可各卡独立。
    if (variableTokenCounts) return InputPreparationMode::AllAivRankBarrier;
    if (UsesCountEpochInputReady(isA8W4, bs)) {
        return InputPreparationMode::CountEpoch;
    }
    return isA8W4 && sharedExperts > 0U ? InputPreparationMode::Aiv1RouteOverlap
                                        : InputPreparationMode::AllAivRankBarrier;
}

constexpr uint32_t SHARED_POLL_GROUP = 4U;
MEGAMOE_SHARED_POLICY_INLINE constexpr bool GroupSharedPoll(uint32_t lines)
{
    return lines >= SHARED_POLL_GROUP;
}

// Only for persistent completion lines: a ready line cannot be reset during
// this launch. Retry an incomplete group and handle the final 1..3 singly.
template <typename ReadLine>
MEGAMOE_SHARED_POLICY_INLINE constexpr bool PollSharedLines(uint32_t& confirmed, uint32_t limit, ReadLine read)
{
    while (confirmed + SHARED_POLL_GROUP <= limit) {
        const int32_t a = read(confirmed);
        const int32_t b = read(confirmed + 1U);
        const int32_t c = read(confirmed + 2U);
        const int32_t d = read(confirmed + 3U);
        if (a < 1 || b < 1 || c < 1 || d < 1) return false;
        confirmed += SHARED_POLL_GROUP;
    }
    while (confirmed < limit) {
        if (read(confirmed) < 1) return false;
        ++confirmed;
    }
    return true;
}

// 共享专家的 GEMM 分块策略；不再混入路由执行核/同步协议。
struct SharedExpertPolicy {
    bool useSmallBatchTiles;
    uint32_t gmm1TileN;
    uint32_t gmm2TileN;
};
MEGAMOE_SHARED_POLICY_INLINE constexpr SharedExpertPolicy SelectSharedExpertPolicy(bool isA8W4, uint32_t sharedExperts,
                                                                                   uint32_t bs)
{
    const bool smallBatch = sharedExperts > 0U && UsesCountEpochInputReady(isA8W4, bs);
    return {smallBatch, smallBatch ? 192U : 256U, smallBatch ? 224U : 256U};
}
}  // namespace MegaMoeOptimizedImpl
#undef MEGAMOE_SHARED_POLICY_INLINE
