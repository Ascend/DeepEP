// Copyright (c) 2026, Lu Lu
#pragma once

// Included after kernel_operator.h by both MegaMoE backends.
namespace MegaMoeTail {
using namespace AscendC;

// A dedicated activation slot starts at zero. The inline FP8 FFN reuses
// the gate slot, where phase 1 already means that the AIC has retired FIX.
constexpr int32_t kActivationReady = 1;
constexpr int32_t kActivationAfterGate = 2;

__aicore__ inline void PublishActivation(__gm__ int32_t* slot, int32_t phase = kActivationReady)
{
    // Publish even on an idle producer. Both the data and MX scales must
    // reach GM before the scalar store becomes visible to another core.
    PipeBarrier<PIPE_ALL>();
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
    WriteGmByPassDCache(slot, phase);
}

// Call after the local routed credits drain and before the output AIV join.
// Only AIC reads the activation. AIV0 may start the weight prologue using
// the existing L1 credits. Direct FIX writes need no AIV1 participation.
template <class Completion = void, class WaitActivation, class Gmm2>
__aicore__ inline void Run(WaitActivation waitActivation, Gmm2 gmm2)
{
    constexpr bool vectorWriteback = !Std::IsSame<Completion, void>::value;
    if constexpr (g_coreType == AIC) {
        SetFlag<HardEvent::FIX_S>(0);
        WaitFlag<HardEvent::FIX_S>(0);
        waitActivation();
    } else if (GetSubBlockIdx() != 0U) {
        if constexpr (vectorWriteback) {
            // The last Combine and shared writeback reuse the same UB.
            PipeBarrier<PIPE_ALL>();
            Completion::InitConsumer();
        } else {
            return;
        }
    }
    gmm2();
    if constexpr (g_coreType == AIC && vectorWriteback) {
        Completion::DrainProducer();
    }
}
}  // namespace MegaMoeTail
