// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#ifndef MEGA_MOE_A8W4_K_PLAN_H
#define MEGA_MOE_A8W4_K_PLAN_H
#include <cstdint>

namespace UrmaMegaMoeImpl::GmmKernel {
// Shared by AIC and AIV0: B must use exactly the same K window on both cores.
struct A8W4BDeepResources {
    static constexpr uint32_t AStages = 2U, BStages = 4U, ScaleStages = 2U;
    static constexpr uint32_t ABytes = 64U * 1024U, BBytes = 64U * 1024U, ScaleBytes = 32U * 1024U;
    // Half-L1 Bank-Interleaved 512 KiB L1 map (Ascend 950 has two independent 256 KiB half-banks):
    //   LOW  [0, 256K):   A[0] [0,64K) | SA[0] [64,96K)  | SB[0] [96,128K)  | B[0] [128,192K) | B[2] [192,256K)
    //   HIGH [256, 512K): B[1] [256,320K) | B[3] [320,384K) | A[1] [384,448K) | SA[1] [448,480K) | SB[1] [480,512K)
    // Consecutive B slots alternate LOW (0,2) <-> HIGH (1,3), eliminating AIV MTE3 write vs AIC MTE1 read collisions.
    // Meanwhile [0, 128K) and [384, 512K) remain strictly disjoint from B[0..3] [128, 384K) for PauseForLowL1().
    static constexpr uint32_t ABase = 0U;
    static constexpr uint32_t ScaleABase = 64U * 1024U;
    static constexpr uint32_t ScaleBBase = 96U * 1024U;
    static constexpr uint32_t BBase = 128U * 1024U;
    static constexpr uint32_t ASlotOffsets[AStages] = {0U, 384U * 1024U};
    static constexpr uint32_t ScaleASlotOffsets[ScaleStages] = {64U * 1024U, 448U * 1024U};
    static constexpr uint32_t ScaleBSlotOffsets[ScaleStages] = {96U * 1024U, 480U * 1024U};
    static constexpr uint32_t BSlotOffsets[BStages] = {128U * 1024U, 256U * 1024U, 192U * 1024U, 320U * 1024U};
    static constexpr uint16_t BFull = 4U, BEmpty = 8U, ContextEnd = 2U, Aiv1FlagOffset = 16U;
    static_assert(BSlotOffsets[0] + BBytes == BSlotOffsets[2] && BSlotOffsets[2] + BBytes == 256U * 1024U);
    static_assert(BSlotOffsets[1] == 256U * 1024U && BSlotOffsets[1] + BBytes == BSlotOffsets[3]);
    static_assert(BSlotOffsets[3] + BBytes == ASlotOffsets[1]);
    static_assert(ASlotOffsets[1] + ABytes == ScaleASlotOffsets[1]);
    static_assert(ScaleASlotOffsets[1] + ScaleBytes == ScaleBSlotOffsets[1]);
    static_assert(ScaleBSlotOffsets[1] + ScaleBytes == 512U * 1024U);
    static_assert(ContextEnd < BFull && BFull + BStages <= BEmpty && BEmpty + BStages <= 12U);
};

// Tile-phase-aligned asymmetric AIV0:AIV1 ownership on tile-local kIdx in [0, kGmLoop).
// INVARIANT: For ALL kGmLoop >= 1 and ALL asymMode, kIdx < A8W4BDeepResources::BStages (4)
// ALWAYS returns false (owned by AIV0). This mathematically guarantees:
//   1. All 4 initial BEmpty credits at Begin() go to AIV0.
//   2. All 4 trailing BEmpty credits emitted at kIdx + 4 >= kGmLoop land on kIdx' < 4 of a
//      future tile -> ALWAYS go to AIV0 (zero cross-tile lookahead needed, and step-boundary
//      transitions between asymMode==0 and asymMode>0 require zero pipeline drain!).
//   3. All 4 final unconsumed BEmpty credits at End() belong exclusively to AIV0 (0 for AIV1).
//   4. On long K-loops (GMM1, kGmLoop >= 12), AIV0 owns an extended head window [0, head) so
//      AIV1 can run the prior tile's UbRoutedActivation + StoreQuant on PIPE_V/MTE3 completely
//      in parallel with AIV0 filling head slots before joining on the tail [head, kGmLoop).
// Modes:
//   0 = 1:0 (Single AIV0 100%)
//   1 = 4:1 (GMM1-only: head=8 stride-3 [20%], GMM2 0% -> AIV1 exits early after last GMM1 wave)
//   2 = 3:1 (GMM1-only, auto default: head=8 stride-2 [30%], GMM2 0%)
//   3 = 2:1 (GMM1-only: head=6 stride-2 [35%], GMM2 0%)
//   4 = 5:3 (GMM1-only: head=4 stride-2 [40%], GMM2 0%)
//   5 = 1:1 (GMM1 head=4 stride-2 [40%], GMM2 head=4 stride-2 [33%])
//  11 = GMM1 head=5 strict alternating (k=5,7,9,11,13,15,17,19 -> 8/20 AIV1, 12/20 AIV0)
//  12 = GMM1 head=7 strict alternating (k=7,9,11,13,15,17,19 -> 7/20 AIV1, 13/20 AIV0)
//  13 = GMM2 full strict alternating ODD  (k=1,3,5,7 -> 4/9 AIV1, 5/9 AIV0; needs nextAsymMode on prev tile)
//  15 = GMM2 full strict alternating EVEN (k=0,2,4,6,8 -> 5/9 AIV1, 4/9 AIV0; pair 13/15 => exact 50/50 + 0 L1 bank
//  conflict!)
__aicore__ constexpr inline bool IsAiv1Gmm1OnlyMode(uint32_t asymMode)
{
    return (asymMode >= 1U && asymMode <= 4U) || asymMode == 11U || asymMode == 12U;
}

__aicore__ constexpr inline bool IsAiv1TileSlot(uint32_t kIdx, uint32_t kGmLoop, uint32_t asymMode)
{
    if (asymMode == 0U) return false;
    if (asymMode == 13U) {
        return (kIdx & 1U) == 1U;
    }
    if (asymMode == 15U) {
        return (kIdx & 1U) == 0U;
    }
    if (kIdx < A8W4BDeepResources::BStages) return false;
    const bool longK = (kGmLoop >= 12U);
    if (IsAiv1Gmm1OnlyMode(asymMode) && !longK) return false;
    if (asymMode == 1U) {
        constexpr uint32_t head = 8U;
        if (kIdx < head) return false;
        const uint32_t d = kIdx - head;
        const uint32_t q = (d < 65536U) ? ((d * 43691U) >> 17U) : (d / 3U);
        return (d - q * 3U) == 0U;
    }
    if (asymMode == 2U) {
        constexpr uint32_t head = 8U;
        return (kIdx >= head) && (((kIdx - head) & 1U) == 0U);
    }
    if (asymMode == 3U) {
        constexpr uint32_t head = 6U;
        return (kIdx >= head) && (((kIdx - head) & 1U) == 0U);
    }
    if (asymMode == 4U || asymMode == 5U) {
        return ((kIdx - A8W4BDeepResources::BStages) & 1U) == 0U;
    }
    if (asymMode == 11U) {
        constexpr uint32_t head = 5U;
        return (kIdx >= head) && (((kIdx - head) & 1U) == 0U);
    }
    if (asymMode == 12U) {
        constexpr uint32_t head = 7U;
        return (kIdx >= head) && (((kIdx - head) & 1U) == 0U);
    }
    return false;
}
struct A8W4KPlan {
    uint32_t ka;
    uint32_t kb;
};
__aicore__ constexpr inline A8W4KPlan MakeA8W4KPlan(uint32_t m, uint32_t n, bool allowDynamicB)
{
    const uint32_t kb = (n == 512U) ? 128U : (allowDynamicB && m <= 128U && n <= 128U ? 512U : 256U);
    const uint32_t alignedM = (m + 15U) / 16U * 16U;
    if (alignedM == 0U || m >= n) {
        return {kb, kb};
    }
    const uint32_t capacityDepth = A8W4BDeepResources::ABytes / (alignedM * kb);
    const uint32_t cappedDepth = capacityDepth < 4U ? capacityDepth : 4U;
    const uint32_t depth = cappedDepth > 0U ? cappedDepth : 1U;
    return {depth * kb, kb};
}
}  // namespace UrmaMegaMoeImpl::GmmKernel
#endif
