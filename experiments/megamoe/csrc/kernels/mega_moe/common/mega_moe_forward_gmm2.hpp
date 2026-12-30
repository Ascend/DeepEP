// Copyright (c) 2026, FlexBal contributors
#pragma once
#include "mega_moe_transport.hpp"

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_FORWARD_GMM2_HD __host_aicore__
#else
#define MEGAMOE_FORWARD_GMM2_HD
#endif

namespace MegaMoeImpl {

// Only the dense direct path has launch-lifetime data and monotonic row
// counters. Its AIV1 never waits on a send until Dispatch and W1/W2 finish.
MEGAMOE_FORWARD_GMM2_HD constexpr uint32_t ForwardGmm2Depth(uint32_t mode, uint32_t slots, bool lagged)
{
    using namespace MegaMoeTransport;
    constexpr uint32_t required = kFlexGmm2Lag2 | kFlexProduce | kFlexCombine | kFlexDirectRows;
    constexpr uint32_t diagnostic = kDiagInputs | kDiagActivation | kDiagPublish;
    return lagged && !slots && (mode & required) == required && !(mode & diagnostic) &&
           (mode & 31U) == 31U ? 2U : 1U;
}

// AIC and AIV0 keep exactly the original G1 cuts, including cuts spanning
// experts and the split tail. AIC may pull the oldest G2 in front of this
// G1, but can never issue a newer G2 first. The independent G2 block cursor
// therefore sees the same problems in the same order on every core.
template <class Range>
struct ForwardGmm2Queue {
    uint32_t depth;
    Range pending{}, last{};

    template <class Finish>
    MEGAMOE_FORWARD_GMM2_HD inline void Advance(uint32_t wave, const Range& current, bool retiredEarly,
                                               const Finish& finish)
    {
        if (wave >= depth && !retiredEarly) finish(wave - depth, pending);
        pending = depth == 2U ? last : current;
        last = current;
    }

    template <class Finish>
    MEGAMOE_FORWARD_GMM2_HD inline void Drain(uint32_t waves, const Finish& finish) const
    {
        if (depth == 2U && waves >= 2U) finish(waves - 2U, pending);
        if (waves) finish(waves - 1U, last);
    }
};

}  // namespace MegaMoeImpl
#undef MEGAMOE_FORWARD_GMM2_HD
