// Copyright (c) 2026, FlexBal contributors
#pragma once

#include "kernels/mega_moe/common/mega_moe_forward_transport.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp"

namespace deepep::megamoe::flexbal {
using namespace MegaMoeTransport;
using namespace MegaMoeTrainW8A8;

// Physical execution has one guest slot per home expert. Never infer the
// logical E from a partial batch or an active-expert count.
constexpr bool FitsTrainingShape(int64_t world, int64_t slots, int64_t m, int64_t k, int64_t h, int64_t f)
{
    // Fold readiness uses one bit per M group and 16-bit route offsets.
    // Slot limits depend on the actual target (wide small-world builds).
    return world > 0 && (world & (world - 1)) == 0 && slots > 0 && m > 0 && k > 0 &&
           h > 0 && f > 0 && f % 256 == 0 && m % kFlexFoldRows == 0 &&
           FitsFlexFold(world, slots, m, k, h);
}

// Public UDMA stages and internal replica transfers have separate policies.
constexpr uint32_t kForwardPipeline = kFlexProduce | kFlexFix | kFlexCombine | kFlexFold | kFlexShared;
constexpr uint32_t kBackwardPipeline = kFlexGrad | kFlexDx | kFlexDp | kFlexOwner;
constexpr uint32_t kForwardPolicy = kFlexDirectRows | kFlexDeferQuiet | kFlexFrontload | kFlexFixCarry |
    kFlexMetaBatch | kFlexFinalPacked | kFlexGuestPrefix | kFlexPeerCut | kFlexSaveBatch | kFlexGmm2Lag2 |
    kFlexRouteSplit | kFlexBurst8 | kFlexSharedEarly;
constexpr uint32_t kBackwardPolicy = kRotateTokenQp4 | kReplicaW1Mte | kOwnerDp | kOwnerFold | kOwnerSum |
    kOwnerBalance | kHpPipe | kGradFirst | kDpHandoff | kTailX | kDpOverlap;

// All training wheels select the same transport for a given input and output layout.
constexpr uint32_t DefaultBackwardFlags(const TrainParams& a)
{
    if (!a.fp32WeightGrad) return kBackwardPolicy;
    // A packed FP32 partial can use every available owner lane after
    // mixed W1.T retires. W2.T and token team selection still use kOwnerDwGet.
    const bool packed = a.hidden % 256U == 0 && a.ffn % 256U == 0;
    const bool sharedOk = a.shared.f == 0U
        ? ((a.udmaStages & kFlexGrad) != 0U)
        : (a.shared.f % 256U == 0U && a.shared.m == a.tokens &&
           (a.shared.quantizeBackwardTokens || HasExternalSharedBackwardOperands(a.shared)));
    const bool flexWave = HasSavedGateUp(a.saveMode) || (a.balanceMap && a.replaySourceX && !a.dispatchBf16);
    const bool replay = packed && a.flexbalFastPath && flexWave &&
        sharedOk && a.tokens && a.tokens % 256U == 0 && FitsDpPage(a.ffn, a.mapStride);
    if (replay) {
        // Large expert weights (H>=5120, F>=2048: DS Pro / P1 / Flash) exceed
        // 11-22 MB per W2.T and 22-44 MB per W1.T per guest slot; pulling them
        // asynchronously via AIV0 spare UDMA QPs (kOwnerDwGet + kMixedW1Pull)
        // avoids stalling AIV1 MTE before DispatchTiles.
        if (a.hidden >= 5120U && a.ffn >= 2048U) {
            return (kBackwardPolicy & ~kReplicaW1Mte) | kMixedW1Pull | kOwnerDwGet |
                   kReuseOwnerList | kOwnerAllPeerGet;
        }
        return kBackwardPolicy | kReuseOwnerList | kOwnerAllPeerGet;
    }
    return kOwnerDp | kHpPipe | kGradFirst | kDpOverlap | kMixedW1Pull | kReuseOwnerList |
           (!a.transposeWeightGrad || packed ? kOwnerDwGet : 0U) | (packed ? kOwnerAllPeerGet : 0U);
}

// Deterministic launch-wide capability checks also apply to diagnostic
// overrides. No rank-local load, receipt, or timing input may enter these.
constexpr uint32_t EligibleBackwardFlags(const TrainParams& a, uint32_t flags)
{
    // SUM takes G2_SEQUENCE slots 0/1, dP 2/3, fold 4 and paired work donation 5.
    // Wide owners reuse their queue in batches after publishing all producers.
    // They have no early handoff or partner queue.
    if (a.experts > 2U * MegaMoeBalance::kMaxHomeExperts)
        flags &= ~(kOwnerDp | kOwnerBalance | kOwnerFold | kGradFirst | kDpHandoff | kDpOverlap | kTailX);
    if (a.experts < 6U) flags &= ~kOwnerBalance;
    if (a.experts < 5U) flags &= ~kOwnerFold;
    if (a.experts < 4U || !FitsDpPage(a.ffn, a.mapStride))
        flags &= ~(kOwnerDp | kOwnerBalance | kGradFirst | kDpHandoff | kDpOverlap);
    if (a.fp32WeightGrad) flags &= ~(kOwnerSum | kOwnerPrefetch | kPackedPartials);
    if (UsesSplitDxRows(a.hidden) && !(a.udmaStages & kFlexDx)) flags &= ~(kDx32 | kDxWide | kGuestPipe | kTailX);
    return flags;
}

}  // namespace deepep::megamoe::flexbal
