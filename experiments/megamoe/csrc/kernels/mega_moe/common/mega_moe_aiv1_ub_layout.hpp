// Copyright (c) 2026, Lu Lu
// AIV1 GM resident scratch: host/device share one byte-accurate plan.
#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_AIV1_UB_LAYOUT_HPP
#define DEEPEP_OPTIMIZED_MEGA_MOE_AIV1_UB_LAYOUT_HPP

#include <cstdint>
#include "mega_moe_dispatch_record.hpp"

namespace MegaMoeOptimizedImpl {
struct Aiv1ResidentUbLayout {
    // On A4W4 the next wave's dispatch can overlap the upper half of a GMM1 FIX write.
    static constexpr uint32_t A4DispatchLimit = 112U * 1024U;
    // Double the activation row span to amortize the UB events for
    // Flash. Both the launch check and the kernel consume this layout.
    static constexpr uint32_t ActivationRows = 128U;
    static constexpr uint32_t ActivationColumns = 256U;
    static constexpr uint32_t ActivationBytes =
        ActivationRows * ActivationColumns * 2U * 2U + ActivationRows * 32U + ActivationRows * ActivationColumns / 32U;
    static constexpr uint32_t CombineMetaRows = 256U;
    static constexpr uint32_t MetaWords = 8U;
#if (!defined(__DAV_C310_CUBE__) && !defined(__DAV_C310_VEC__)) || DEEPEP_MEGAMOE_WAVE_28
    static constexpr uint32_t RouteStep = 256U;
#endif
    uint64_t dispatchBase;
    uint64_t routeIndicesBase;
    uint64_t dispatchCopyBase;
    uint64_t expertCountsBase;
    uint64_t dispatchMetaBase;
    uint64_t dispatchEnd;
    uint64_t combineRowsBase;
    uint64_t combineMetaBase;
    uint64_t end;
    uint32_t combineRowCount;
    bool valid;
};

#if defined(__CCE_AICORE__)
#define MEGAMOE_UB_PLAN_INLINE __host__ __aicore__ constexpr inline
#else
#define MEGAMOE_UB_PLAN_INLINE constexpr inline
#endif

MEGAMOE_UB_PLAN_INLINE uint64_t AlignResidentUb(uint64_t n)
{
    return (n + 31U) / 32U * 32U;
}

// 与DispatchBuffInit逐项相同；不能只预算token ring而漏掉index、prefix和metadata。
MEGAMOE_UB_PLAN_INLINE Aiv1ResidentUbLayout MakeAiv1ResidentUbLayout(uint32_t hidden, uint32_t world, uint32_t experts,
                                                                     uint32_t routeItems, uint32_t dispatchSlots,
                                                                     uint32_t tokenScaleBytes, uint32_t combineSlots,
                                                                     uint32_t elemsPerByte, uint32_t weightCount)
{
    const auto record = MakeMxDispatchRecord(hidden, elemsPerByte, weightCount);
    constexpr uint64_t activationBytes = Aiv1ResidentUbLayout::ActivationBytes;
    const uint64_t routeBase = activationBytes + AlignResidentUb(uint64_t(world) * experts * 4U);
    // The copy ring needs one 16-word record for each owner rank. Derive the
    // floor from the launch instead of tying it to a model shape. Host sizing
    // and device pointer arithmetic consume the same value.
    const uint32_t ownerWords = world * 16U;
    const uint32_t residentWords = routeItems < ownerWords ? ownerWords : routeItems;
    const uint64_t copyBase = routeBase + AlignResidentUb(uint64_t(residentWords) * 4U);
    const uint64_t expertBase = copyBase + uint64_t(dispatchSlots) * tokenScaleBytes;
    const uint64_t meta = expertBase + AlignResidentUb(uint64_t(experts) * 4U);
    const uint64_t dispatchEnd = meta + uint64_t(dispatchSlots) * Aiv1ResidentUbLayout::MetaWords * 4U;
    const uint64_t rowsBase = AlignResidentUb(dispatchEnd);
    const uint64_t metaBase = rowsBase + uint64_t(combineSlots) * AlignResidentUb(uint64_t(hidden) * 2U);
    return {activationBytes,
            routeBase,
            copyBase,
            expertBase,
            meta,
            dispatchEnd,
            rowsBase,
            metaBase,
            metaBase + uint64_t(Aiv1ResidentUbLayout::CombineMetaRows) * Aiv1ResidentUbLayout::MetaWords * 4U,
            combineSlots,
            hidden != 0U && world != 0U && experts != 0U && routeItems != 0U && dispatchSlots >= 1U &&
                dispatchSlots <= 6U && combineSlots >= 1U && combineSlots <= 6U && tokenScaleBytes != 0U &&
                tokenScaleBytes == record.quantTokenScaleAlignBytes};
}

// Dispatch shares UB with the 128-row activation tile and the Combine ring.
#if (!defined(__DAV_C310_CUBE__) && !defined(__DAV_C310_VEC__)) || DEEPEP_MEGAMOE_WAVE_28
MEGAMOE_UB_PLAN_INLINE uint32_t RouteBatchCapacity(uint64_t bytes)
{
    constexpr uint32_t step = Aiv1ResidentUbLayout::RouteStep;
    return bytes / (step * sizeof(int32_t)) * step;
}

template <typename Config>
MEGAMOE_UB_PLAN_INLINE void LimitRouteBatch(Config& config, uint32_t limit, uint32_t tokens)
{
    if (limit < static_cast<uint32_t>(config.routeItemsPerBatch)) {
        config.routeItemsPerBatch = static_cast<int32_t>(limit);
        config.routeBatchCount = static_cast<int32_t>((tokens + limit - 1U) / limit);
    }
}

#endif
// Preserve the slot count whenever a single aligned route batch still fits.
template <typename Tiling>
constexpr void FitAiv1Dispatch(Tiling& t, uint32_t ubBytes, int32_t minSlots, uint32_t combineSlots,
                               uint32_t elemsPerByte = 1U)
{
#if (!defined(__DAV_C310_CUBE__) && !defined(__DAV_C310_VEC__)) || DEEPEP_MEGAMOE_WAVE_28
    constexpr uint32_t step = Aiv1ResidentUbLayout::RouteStep;
#else
    constexpr uint32_t step = 256U;
#endif
    const uint32_t limit = ubBytes < 256U * 1024U ? ubBytes : 256U * 1024U;
    auto& config = t.dispatchBufferConfig;
    for (int32_t slots = config.bufferCount; slots >= minSlots; --slots) {
        const auto layout =
            MakeAiv1ResidentUbLayout(t.h, t.epWorldSize, t.moeExpertPerRank, step, slots, config.copyBufferBytes,
                                     combineSlots, elemsPerByte, RouteWeightCount(t));
        if (!layout.valid || layout.end > limit) continue;
#if (!defined(__DAV_C310_CUBE__) && !defined(__DAV_C310_VEC__)) || DEEPEP_MEGAMOE_WAVE_28
        config.bufferCount = slots;
        LimitRouteBatch(config, step + RouteBatchCapacity(limit - layout.end), t.numMaxTokensPerRank);
#else
        const auto capacity = step + (limit - layout.end) / (step * sizeof(int32_t)) * step;
        config.bufferCount = slots;
        if (capacity < static_cast<uint32_t>(config.routeItemsPerBatch)) {
            config.routeItemsPerBatch = static_cast<int32_t>(capacity);
            config.routeBatchCount = static_cast<int32_t>((t.numMaxTokensPerRank + capacity - 1U) / capacity);
        }
#endif
        return;
    }
    // Leave unsupported layouts intact for the existing launch-time diagnostic.
}
#undef MEGAMOE_UB_PLAN_INLINE
}  // namespace MegaMoeOptimizedImpl
#endif
