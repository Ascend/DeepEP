// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_A8W4_K_PLAN_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_A8W4_K_PLAN_H
#include <cstdint>
#if DEEPEP_MEGAMOE_WAVE_28
#include <type_traits>
#endif

namespace MegaMoeOptimizedImpl::GmmKernel {
// 相同资源图供GMM1/GMM2交接；四个B槽容纳两个K512/N128配对窗口。
struct A8W4BufferPlan {
    static constexpr uint32_t AStages = 3, BStages = 4, ScaleStages = 2;
    static constexpr uint32_t ABytes = 64U * 1024U, BBytes = 64U * 1024U;
    static constexpr uint32_t ScaleBytes = 16U * 1024U;
    // 对齐DS的小M输出槽间距；物理半槽128x128 FP32，实际MMAD的M仍由问题给出。
    static constexpr uint32_t SmallL0CHalfElements = 128U * 128U;
    static constexpr uint32_t ABase = 0, BBase = AStages * ABytes;
    static constexpr uint32_t ScaleABase = BBase + BStages * BBytes;
    static constexpr uint32_t ScaleBBase = ScaleABase + ScaleStages * ScaleBytes;
    static constexpr uint16_t BFull = 4, BEmpty = 8;
#if DEEPEP_MEGAMOE_WAVE_28
    static constexpr bool Compact = true;
    // There are four independent full/empty pairs. A fifth physical page
    // shares credit 1. No adjacent windows, including 4 and 0, alias a credit.
    static constexpr uint32_t BCredits = BStages;
    __aicore__ static constexpr uint32_t BToken(uint32_t slot)
    {
        return Compact && slot == BCredits ? 1U : slot;
    }
    // Packed weights retain one decoded page per credit and roll the final page.
    static constexpr uint32_t BKeep = BCredits;
    __aicore__ static constexpr bool CanHoldB(uint32_t m, uint32_t n, uint32_t k)
    {
        return Compact && m > 128U && n == 256U && k >= BKeep * 256U && k % 256U == 0U;
    }
    __aicore__ static constexpr uint32_t NextStreamingB(uint32_t slot)
    {
        return slot < BKeep ? slot + 1U : BKeep;
    }
#endif
    static_assert(ScaleBBase + ScaleStages * ScaleBytes == 512U * 1024U);
    static_assert(BFull + BStages <= BEmpty && BEmpty + BStages <= 12);
};
// Shared by AIC and AIV0: B must use exactly the same K window on both cores.
#if DEEPEP_MEGAMOE_WAVE_28
struct RoutedWeightReusePlan : A8W4BufferPlan {
    static constexpr uint32_t AStages = 2U, BStages = 5U;
    static constexpr uint32_t BBase = AStages * ABytes;
    static_assert(BBase + BStages * BBytes == ScaleABase);
    static_assert(BKeep + 1U == BStages);
};
template <bool Packed>
using WeightBufferPlan = std::conditional_t<Packed && A8W4BufferPlan::Compact, RoutedWeightReusePlan, A8W4BufferPlan>;

#endif
struct A8W4KPlan {
    uint32_t ka;
    uint32_t kb;
    uint32_t bColumns;
};
__aicore__ constexpr inline A8W4KPlan MakeA8W4KPlan(uint32_t m)
{
    // 每个B槽最多64KiB，不能把K512*N256误当成一槽。
    // AIC/AIV0都使用此计划，确保K外层、N半块内层的生产消费顺序一致。
    if (m <= 128U) {
        return {512U, 512U, 128U};
    }
    return {256U, 256U, 256U};
}
}  // namespace MegaMoeOptimizedImpl::GmmKernel
#endif
