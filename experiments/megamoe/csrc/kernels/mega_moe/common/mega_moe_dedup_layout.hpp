// Copyright (c) 2026, Lu Lu

#ifndef MEGA_MOE_DEDUP_LAYOUT_HPP
#define MEGA_MOE_DEDUP_LAYOUT_HPP

#include <stdint.h>
#include "mega_moe_constants.hpp"

namespace MegaMoeImpl {

constexpr uint8_t DEDUP_DISPATCH = 1U;
constexpr uint8_t DEDUP_COMBINE = 2U;
constexpr uint8_t DEDUP_COMBINE_PIPELINE = 4U;
// bit 3 (8U) reserved.
constexpr uint8_t DEDUP_CACHED_PREPASS = 16U;
constexpr uint8_t DEDUP_COMPACT_ROWS = 32U;
constexpr uint8_t DEDUP_ROUTE_BATCHED = 64U;
constexpr uint8_t DEDUP_TAIL_HALF_WAVE = 128U;
static_assert((DEDUP_DISPATCH | DEDUP_COMBINE | DEDUP_COMBINE_PIPELINE | DEDUP_CACHED_PREPASS | DEDUP_COMPACT_ROWS |
               DEDUP_ROUTE_BATCHED | DEDUP_TAIL_HALF_WAVE) == 0xF7U,
              "MegaMoE Dedup flags overlap");
constexpr uint8_t DEDUP_DISPATCH_DEEP = 1U;
constexpr uint32_t DEDUP_DISPATCH_DEEP_SLOTS = 8U;
constexpr uint32_t DEDUP_DISPATCH_DEEP_BATCH = 64U;
constexpr uint32_t DEDUP_COMBINE_BATCH_ROWS = 128U;
constexpr uint32_t DEDUP_COMBINE_SLOTS = 2U;
constexpr uint32_t DEDUP_GROUP = 1U;
constexpr uint32_t DEDUP_FIRST = 2U;
constexpr uint32_t DEDUP_LAST = 4U;
constexpr uint32_t DEDUP_ROW_WORDS = 8U;
constexpr uint32_t DEDUP_GROUP_HEADER_WORDS = 8U;
constexpr uint32_t DEDUP_MEMBER_WORDS = 4U;
constexpr uint32_t DEDUP_MAX_TOKENS = 4096U;
constexpr uint32_t EP4_PREFILL_MAX_TOKENS = 8192U;
constexpr uint32_t EP4_8K_UB_BYTES = 216U * 1024U;
constexpr uint32_t DEDUP_ID_BATCH_TOKENS = 64U;

constexpr uint32_t DEDUP_MIN_UB_BYTES = 192U * 1024U;

// Row descriptor: source rank, flat top-k index, flags, ready tile, ready
// counter. Group records are indexed by [source rank, source token].
enum DedupRowWord { ROW_RANK, ROW_TOPK, ROW_FLAGS };
enum DedupGroupWord { GROUP_MASK, GROUP_FIRST_ROW, GROUP_LAST_ROW };
enum DedupMemberWord { MEMBER_ROW, MEMBER_TILE, MEMBER_COUNTER };

// EP4, K10, M256. Bit ranges are inclusive, in increasing order.
// w0: rank 0..1, flat 2..18, member bit17 19..28, member bit18 (slot 9) 29.
// w1: ready tile 0..10, ready counter in cache lines 11..28.
// w2: flags 0..2, mask 3..12, member bit16 13..22, member bit18 (slots 0..8) 23..31.
// LAST supplies the member planes and the ten low halves in words 3..7.
constexpr uint32_t EP4_RANK_BITS = 2U;
constexpr uint32_t EP4_TILE_BITS = 11U;
constexpr uint32_t EP4_COUNTER_SHIFT = 4U;
static_assert(INT_CACHELINE == (1U << EP4_COUNTER_SHIFT));
constexpr uint32_t EP4_TOPK = 10U;
constexpr uint32_t EP4_FLAT_MASK = 0x1ffffU;
constexpr uint32_t EP4_UPPER_SHIFT = EP4_RANK_BITS + 17U;
constexpr uint32_t EP4_PACKED_MAX_TOKENS = EP4_PREFILL_MAX_TOKENS;
constexpr uint32_t EP4_PACKED_MAX_ROWS = 4U * EP4_PACKED_MAX_TOKENS * EP4_TOPK;
constexpr uint32_t EP4_PACKED_RECORD_BYTES = 2560U + 96U + 64U;
constexpr uint32_t EP4_COMBINE_SLICES = 4U;
constexpr uint32_t EP4_AIV1_COMBINE_ROWS = 32U;
constexpr uint32_t EP4_MASK_SHIFT = 3U;
constexpr uint32_t EP4_HIGH_SHIFT = EP4_MASK_SHIFT + EP4_TOPK;
constexpr uint32_t EP4_TOP_SHIFT = EP4_HIGH_SHIFT + EP4_TOPK;
constexpr uint32_t EP4_SPILL_SHIFT = EP4_UPPER_SHIFT + 1U;
constexpr uint32_t EP4_SPILL_BIT = 1U << (EP4_TOPK - 1U);
constexpr uint32_t EP4_PAIR_BASE = 3U;
static_assert(EP4_PAIR_BASE + EP4_TOPK / 2U == DEDUP_ROW_WORDS);
static_assert(EP4_HIGH_SHIFT + EP4_TOPK < 32U);
static_assert(EP4_TOP_SHIFT + EP4_TOPK - 1U == 32U);
static_assert(EP4_UPPER_SHIFT + EP4_TOPK + 1U <= 32U);
static_assert(EP4_PACKED_MAX_TOKENS * EP4_TOPK <= EP4_FLAT_MASK + 1U);
static_assert(EP4_PACKED_MAX_ROWS <= (1U << 19U));
// A 192 KiB cached prepass must accommodate at least one aligned strip.
// 128 expert triples, EP4 prefix, optional 128-word exec->phys order, two route lists, then groups + LAST +
// descriptors.
constexpr uint32_t EP4_ORDER_WORDS = 128U;
constexpr uint32_t EP4_ORDER_PACKED_WORDS = EP4_ORDER_WORDS / 4U;
constexpr uint32_t EP4_PREPASS_FIXED = 128U * 3U + 512U + 2U * ((EP4_PACKED_MAX_TOKENS + 7U) & ~7U);
constexpr uint32_t EP4_PREPASS_WORDS =
    DEDUP_GROUP_HEADER_WORDS + EP4_TOPK * DEDUP_MEMBER_WORDS + 1U + EP4_TOPK * DEDUP_ROW_WORDS;
constexpr uint32_t EP4_PREPASS_CHUNK =
    (DEDUP_MIN_UB_BYTES / sizeof(int32_t) - EP4_PREPASS_FIXED) / EP4_PREPASS_WORDS / 32U * 32U;
static_assert(EP4_PREPASS_CHUNK == 224U);
static_assert((EP4_PREPASS_FIXED + EP4_PREPASS_CHUNK * EP4_PREPASS_WORDS) * sizeof(int32_t) <= DEDUP_MIN_UB_BYTES);
static_assert((EP4_PREPASS_FIXED + EP4_ORDER_WORDS + EP4_PREPASS_CHUNK * EP4_PREPASS_WORDS) * sizeof(int32_t) <=
              DEDUP_MIN_UB_BYTES);
static_assert(EP4_PACKED_MAX_ROWS / 256U + 128U < (1U << EP4_TILE_BITS));
static_assert(128U * ((EP4_PACKED_MAX_ROWS + 255U) / 256U) < (1U << 18U));
static_assert(EP4_TILE_BITS + 18U <= 32U);

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#define DEDUP_HOST_DEVICE __forceinline__[aicore]
#else
#define DEDUP_HOST_DEVICE inline
#endif

DEDUP_HOST_DEVICE uint32_t Ep4Flat(uint32_t rankWord)
{
    return (rankWord >> EP4_RANK_BITS) & EP4_FLAT_MASK;
}

DEDUP_HOST_DEVICE uint32_t Ep4ReadyWord(uint32_t tile, uint32_t counter)
{
    // counter is in int32 elements and every ready slot starts on a cache line.
    static_assert(EP4_TILE_BITS >= EP4_COUNTER_SHIFT);
    return (counter << (EP4_TILE_BITS - EP4_COUNTER_SHIFT)) | tile;
}

DEDUP_HOST_DEVICE uint32_t Ep4Counter(uint32_t word)
{
    return (word >> EP4_TILE_BITS) << EP4_COUNTER_SHIFT;
}

// 'slot' is the even slot of a pair. Always encodes full 19-bit member rows;
// upper/top bit planes remain 0 for narrow rows (< 2^17).
DEDUP_HOST_DEVICE uint32_t Ep4PackPair(uint32_t lo, uint32_t hi, uint32_t slot, uint32_t& high, uint32_t& upper,
                                       uint32_t& top)
{
    high |= (((lo >> 16U) & 1U) | ((hi >> 15U) & 2U)) << slot;
    upper |= (((lo >> 17U) & 1U) | ((hi >> 16U) & 2U)) << slot;
    top |= ((lo >> 18U) | ((hi >> 17U) & 2U)) << slot;
    return (lo & 0xffffU) | (hi << 16U);
}

DEDUP_HOST_DEVICE uint32_t Ep4Member(uint32_t pair, uint32_t flags, uint32_t rankWord, uint32_t slot)
{
    const uint32_t low = (pair >> (16U * (slot & 1U))) & 0xffffU;
    const uint32_t row = low | (((flags >> (EP4_HIGH_SHIFT + slot)) & 1U) << 16U);
    const uint32_t top = (flags >> EP4_TOP_SHIFT) | ((rankWord >> EP4_SPILL_SHIFT) & EP4_SPILL_BIT);
    return row | (((rankWord >> (EP4_UPPER_SHIFT + slot)) & 1U) << 17U) | (((top >> slot) & 1U) << 18U);
}

// These three stages consume only the rank and the guarded EP4 shape. All
// communication addresses, offsets and source strides still come from tiling.
template <typename Config>
DEDUP_HOST_DEVICE Config Ep4StageConfig(const Config& runtime)
{
    Config config = runtime;
    config.topK = EP4_TOPK;
    config.tokenHiddenDim = 2560U;
    config.moeExpertPerRank = 128U;
    config.worldSize = 4U;
    return config;
}

// Only local scratch and work distribution shrink. SHMEM offsets, including
// the epoch-tagged remote count table, must never move as the batch changes.
template <typename Tiling>
DEDUP_HOST_DEVICE uint32_t DedupTokenCapacity(const Tiling* t)
{
    return (t->dedupMode & DEDUP_COMPACT_ROWS) ? t->bs : t->numMaxTokensPerRank;
}

DEDUP_HOST_DEVICE uint32_t DedupUnpermuteIdBytes(uint32_t topK)
{
    return DEDUP_ID_BATCH_TOKENS * topK * sizeof(int32_t);
}

DEDUP_HOST_DEVICE uint32_t DedupGroupWords(uint32_t topK)
{
    return DEDUP_GROUP_HEADER_WORDS + ((topK + 1U) / 2U) * 2U * DEDUP_MEMBER_WORDS;
}

DEDUP_HOST_DEVICE uint32_t DedupWeightBytes(uint32_t topK)
{
    return ((topK * sizeof(float) + 31U) / 32U) * 32U;
}

DEDUP_HOST_DEVICE uint32_t DedupCombineUbBytes(uint32_t hidden, uint32_t topK, uint32_t outSlots = 6U,
                                               uint32_t outSlotBytes = 0U, uint32_t quantTempBytes = 0U)
{
    const uint32_t resolvedOutSlot =
        outSlotBytes != 0U ? ((outSlotBytes + 255U) / 256U) * 256U : ((hidden * sizeof(uint16_t) + 255U) / 256U) * 256U;
    return DEDUP_COMBINE_BATCH_ROWS * (DEDUP_ROW_WORDS * sizeof(int32_t) + DedupWeightBytes(topK)) +
           DEDUP_COMBINE_SLOTS * hidden * topK * sizeof(uint16_t) + outSlots * resolvedOutSlot +
           hidden * sizeof(float) + quantTempBytes;
}

DEDUP_HOST_DEVICE uint32_t DedupDeepDispatchUbBytes(uint32_t recordBytes, uint32_t topK, uint32_t maxRows,
                                                    uint32_t experts, uint32_t tileM)
{
    const uint32_t counters = (((maxRows + tileM - 1U) / tileM + experts + 7U) / 8U) * 8U;
    return DEDUP_DISPATCH_DEEP_BATCH * DEDUP_ROW_WORDS * sizeof(int32_t) +
           DEDUP_DISPATCH_DEEP_SLOTS * (recordBytes + DedupGroupWords(topK) * sizeof(int32_t) + topK * 256U) +
           3U * counters * sizeof(int32_t);
}

#undef DEDUP_HOST_DEVICE

}  // namespace MegaMoeImpl

#endif
