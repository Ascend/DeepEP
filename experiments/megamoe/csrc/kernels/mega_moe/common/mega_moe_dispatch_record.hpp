// Copyright (c) 2026, Lu Lu
// Routed MX activation record shared by tiling, peer memory and device copies.
#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_DISPATCH_RECORD_HPP
#define DEEPEP_OPTIMIZED_MEGA_MOE_DISPATCH_RECORD_HPP

#include <cstdint>
#include "mega_moe_constants_quant.hpp"

namespace MegaMoeOptimizedImpl {

struct QuantProcessConfig {
    uint32_t quantTokenAlignBytes;
    uint32_t quantScaleAlignBytes;
    uint32_t quantTokenScaleAlignBytes;
    uint32_t quantScaleNumAlignPerToken;
    uint32_t payloadBytes;  // Unpadded token bytes, two FP4 values per byte.
};

// Only the activation payload is packed. Both MXFP8 and MXFP4 have one
// E8M0 byte per 32 logical channels. Only pre-quant routing carries a weight
// block. Post-quant MTE must use the same stride as the compatibility kernel.
#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_RECORD_INLINE __host__ __aicore__ constexpr inline
#else
#define MEGAMOE_RECORD_INLINE constexpr inline
#endif
#if DEEPEP_MEGAMOE_WAVE_28
// One private Wave metadata word per row. The source token is local to
// this pass. Wave accepts up to 65536 tokens and forward checks topK <= 32.
namespace CombineImpl {
struct CombineTokenRoute {
    uint32_t dstRankId;
    uint32_t tokenIdx;
    uint32_t topkIdx;
};

constexpr uint32_t RankBits = 10U;
constexpr uint32_t SlotBits = 5U;
constexpr uint32_t TokenShift = RankBits + SlotBits;
static_assert(HCCL_MAX_RANK_SIZE <= (1U << RankBits));
static_assert(W4A8_PAIRED_GATE_UP_MAX_TOKENS <= (1U << (31U - TokenShift)));

MEGAMOE_RECORD_INLINE int32_t EncodeRoute(uint32_t rank, uint32_t token, uint32_t slot)
{
    return static_cast<int32_t>((token << TokenShift) | (slot << RankBits) | rank);
}

MEGAMOE_RECORD_INLINE CombineTokenRoute DecodeRoute(uint32_t word)
{
    return {word & ((1U << RankBits) - 1U), word >> TokenShift, (word >> RankBits) & ((1U << SlotBits) - 1U)};
}
}  // namespace CombineImpl
#endif
template <class Tiling>
MEGAMOE_RECORD_INLINE uint32_t RouteWeightCount(const Tiling& t)
{
    return t.topkWeightsPrefetch ? t.topK : 0U;
}

MEGAMOE_RECORD_INLINE QuantProcessConfig MakeMxDispatchRecord(uint32_t hidden, uint32_t elemsPerByte,
                                                              uint32_t weightCount)
{
    if (!hidden || (elemsPerByte != 1U && elemsPerByte != 2U) || hidden % elemsPerByte != 0U) return {};
    const uint32_t tokenBytes = (hidden / elemsPerByte + 255U) / 256U * 256U;
    const uint32_t scaleCount = (hidden + 31U) / 32U;
    const uint32_t scaleBytes = (scaleCount + 31U) / 32U * 32U;
    // The wire carries all K weights. The expert metadata only keeps
    // the one selected by the token's routing slot.
    const uint32_t weightBytes = (weightCount * sizeof(float) + 31U) / 32U * 32U;
    return {tokenBytes, scaleBytes, tokenBytes + scaleBytes + weightBytes, scaleCount, hidden / elemsPerByte};
}

#undef MEGAMOE_RECORD_INLINE
}  // namespace MegaMoeOptimizedImpl
#endif
