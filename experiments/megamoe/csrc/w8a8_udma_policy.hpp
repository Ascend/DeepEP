// Copyright (c) 2026, Lu Lu
#pragma once

#include <atomic>
#include <cstdint>

#include "flexbal_train_policy.hpp"

namespace deepep::megamoe {

inline uint32_t W8A8TrainingTransport(uint32_t stages)
{
    stages = MegaMoeTransport::W8A8StageMask(stages);
#if defined(DEEPEP_MEGAMOE_UDMA)
    stages |= MegaMoeTransport::kW8A8UdmaTuning | MegaMoeTransport::kW8A8UdmaSchedule;
#endif
    return stages;
}

// Both symmetric payloads and each expert's dY/dX scratch have 2*H bytes
// per row. Preserve the logical H and H/32 widths inside each aligned row.
inline uint32_t W8A8MxRowBytes(uint32_t stages, MegaMoeTransport::Stage stage, uint32_t hidden, bool bf16)
{
    if (!MegaMoeTransport::UseW8A8DirectRows(stages) || !(stages & stage) || bf16 ||
        hidden < 1024U || hidden > 8192U || hidden % 64U) return 0;
    return (hidden + hidden / 32U + 127U) & ~127U;
}

// A Gate/Up pair is one job. Grow a Wave only within its current GMM1
// round budget, looking for an exact divisor of the nominal expert load.
// A dense workspace may join two interior Waves if this saves an AIC round.
template <class T>
inline void ConfigureW8A8Dispatch(T& t)
{
    const uint32_t groups = t.mGroupsPerWave;
    if (groups < 2U || groups % 2U || !t.aicNum || !t.moeExpertPerRank || t.scratchWaveSlots ||
        !MegaMoeTransport::UseW8A8UdmaSchedule(t.udmaStages) || !MegaMoeTransport::UseTunedDispatchWindow(t)) return;
    const uint64_t jobs = (uint64_t(t.hiddenDim) / 2U + 255U) / 256U;
    const uint64_t down = (uint64_t(t.h) + 255U) / 256U;
    const uint64_t rows = uint64_t(t.bs) * t.topK;
    const uint64_t unit = uint64_t(t.moeExpertPerRank) * 256U;
    const auto rounds = [&](uint64_t n) { return (n + t.aicNum - 1U) / t.aicNum; };
    const uint64_t budget = rounds(groups * jobs) * t.aicNum;
    const uint32_t limit = MegaMoeTransport::kMaxDispatchRows * t.aicNum / 256U;
    if (!rows || !jobs || !down) return;
    for (uint32_t edge = groups; edge <= limit && edge * jobs <= budget; edge += 2U) {
        if (rows % (unit * edge)) continue;
        t.mGroupsPerWave = edge;
        const uint32_t steady = 2U * edge;
        if (steady <= limit && rows % (unit * steady) == 0U &&
            (rounds(steady * jobs) < 2U * rounds(edge * jobs) || rounds(steady * down) < 2U * rounds(edge * down))) {
            t.mGroupsPerWave = steady;
            t.udmaStages |= MegaMoeTransport::kW8A8PhasedDispatch;
        }
        return;
    }
}

// Set on a real launch. Read outside the benchmark loop, without a device fence.
inline std::atomic<uint32_t> flexForwardTransportFlags = 0;
inline std::atomic<uint32_t> flexForwardMask = 0;
inline std::atomic<uint32_t> flexBackwardMask = 0;
inline std::atomic<uint32_t> flexBackwardTransportFlags = 0;

inline uint32_t FlexBackwardTransport(const MegaMoeTrainW8A8::TrainParams& a)
{
    using namespace MegaMoeTransport;
    constexpr uint32_t full = kFlexGrad | kFlexDx | kFlexDp | kFlexOwner;
    const bool noShared = a.shared.f == 0U && !a.shared.useRoutedQuantizedInput &&
                          !a.shared.mxDy.data && !a.shared.mxXToken.data && !a.shared.mxDyToken.data;
    if ((a.udmaStages & full) != full ||
        (!noShared &&
         !(a.shared.quantizeBackwardTokens ||
           MegaMoeTrainW8A8::HasExternalSharedBackwardOperands(a.shared)))) return 0U;
    const uint32_t flags = UseW8A8UdmaSchedule(a.udmaStages) ? flexbal::DefaultBackwardFlags(a) : 0U;
    return flexbal::EligibleBackwardFlags(a, flags);
}

inline uint32_t FlexLaunch(uint32_t stages, bool backward, bool eligible, bool hasFlexBal,
                           bool dedicatedSources = false, uint32_t forwardCapabilities = ~0U,
                           bool fusedForward = false)
{
    using namespace MegaMoeTransport;
    const uint32_t scheduled = W8A8TrainingTransport(stages);
    const uint32_t transport = hasFlexBal ? scheduled & ~kW8A8UdmaSchedule : scheduled;
    auto& active = backward ? flexBackwardMask : flexForwardMask;
    active = 0;
    if (!backward) flexForwardTransportFlags = 0;
    const bool sourceOnly = backward && hasFlexBal && dedicatedSources && !eligible;
    if ((!eligible && !sourceOnly) || W8A8StageMask(stages) != 31U || kW8A8Default != 31U) return transport;
    if (sourceOnly) return scheduled;
    uint32_t flags = (backward ? 15U : 31U) << kFlexShift;
    if (!backward) flags &= forwardCapabilities;
    const bool direct = !backward && hasFlexBal && (flags & kFlexProduce) && UseW8A8UdmaSchedule(scheduled);
    uint32_t internal = direct ? kFlexDirectRows : 0U;
    if (direct && (flags & kFlexCombine)) {
        if (fusedForward && (flags & flexbal::kForwardPipeline) == flexbal::kForwardPipeline &&
            (forwardCapabilities & kFlexFinalPacked)) {
            internal = flexbal::kForwardPolicy;
        } else {
            internal |= kFlexDeferQuiet | kFlexFrontload | kFlexFixCarry | kFlexMetaBatch | kFlexGuestPrefix |
                        kFlexPeerCut | kFlexRouteSplit | kFlexBurst8;
            if (flags & kFlexFold) internal |= kFlexFinalPacked | kFlexSharedEarly | kFlexGmm2Lag2;
        }
    }
    if (!backward) {
        internal &= forwardCapabilities;
        flexForwardTransportFlags = internal >> 16U;
    }
    active = flags >> kFlexShift;
    return (backward ? scheduled : transport) | flags | internal;
}

}  // namespace deepep::megamoe
