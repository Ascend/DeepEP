// Copyright (c) 2026, Lu Lu
// AIV1 GM resident scratch: host/device share one byte-accurate plan.
#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_AIV1_UB_LAYOUT_HPP
#define DEEPEP_OPTIMIZED_MEGA_MOE_AIV1_UB_LAYOUT_HPP

#include <cstdint>

namespace MegaMoeOptimizedImpl {
struct Aiv1ResidentUbLayout {
    static constexpr uint32_t MaxBytes = 256U * 1024U;
    // Double the activation row span to amortize the UB events for
    // Flash. Both the launch check and the kernel consume this layout.
    static constexpr uint32_t ActivationRows = 128U;
    static constexpr uint32_t ActivationColumns = 256U;
    static constexpr uint32_t ActivationBytes =
        ActivationRows * ActivationColumns * 2U * 2U + ActivationRows * 32U + ActivationRows * ActivationColumns / 32U;
    static constexpr uint32_t CombineMetaRows = 384U;
    static constexpr uint32_t MetaWords = 8U;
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
                                                                     uint32_t tokenScaleBytes, uint32_t combineSlots)
{
    const uint64_t activationBytes = Aiv1ResidentUbLayout::ActivationBytes;
    const uint64_t routeBase = activationBytes + AlignResidentUb(uint64_t(world) * experts * 4U);
    // A wide EP64 count snapshot must remain live during all token copies.
    const bool flash = hidden == 5120U && world == 64U && (experts == 6U || experts == 7U);
    const uint32_t residentWords = flash && routeItems < 1024U ? 1024U : routeItems;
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
                dispatchSlots <= 6U && combineSlots >= 1U && combineSlots <= 6U && tokenScaleBytes >= hidden};
}

// Keep the dispatch ring as deep as possible. The route reader can split a
// peer at any batch boundary, so trim its scratch before dropping copy slots.
struct Aiv1DispatchCapacity {
    uint32_t routeItems;
    uint32_t slots;
};

MEGAMOE_UB_PLAN_INLINE Aiv1DispatchCapacity FitAiv1Dispatch(uint32_t hidden, uint32_t world, uint32_t experts,
                                                            uint32_t routeItems, uint32_t dispatchSlots,
                                                            uint32_t tokenScaleBytes, uint32_t combineSlots,
                                                            uint32_t ubBytes)
{
    constexpr uint32_t batch = 256U;
    const uint32_t limit = ubBytes < Aiv1ResidentUbLayout::MaxBytes ? ubBytes : Aiv1ResidentUbLayout::MaxBytes;
    for (uint32_t slots = dispatchSlots; slots > 0U; --slots) {
        const auto layout =
            MakeAiv1ResidentUbLayout(hidden, world, experts, batch, slots, tokenScaleBytes, combineSlots);
        if (layout.end <= limit) {
            const uint32_t extra = (limit - layout.end) / (batch * sizeof(int32_t));
            const uint32_t reserved = (layout.dispatchCopyBase - layout.routeIndicesBase) / sizeof(int32_t);
            const uint32_t capacity = reserved + extra * batch;
            return {routeItems < capacity ? routeItems : capacity, slots};
        }
    }
    // The launcher reports the required and available bytes if even one slot cannot fit.
    return {batch, 1U};
}
#undef MEGAMOE_UB_PLAN_INLINE
}  // namespace MegaMoeOptimizedImpl
#endif
