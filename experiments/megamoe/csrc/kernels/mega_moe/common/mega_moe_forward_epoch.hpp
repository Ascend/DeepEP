// Copyright (c) 2026, FlexBal contributors
#pragma once
#include "mega_moe_constants.hpp"

namespace MegaMoeImpl {

// Native and FlexBal both use the same peer line for input and output.
// A peer may already have published n+1 while we are still waiting for n.
// Advance our own counter by exactly one even when the peer is ahead.
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING) || defined(DEEPEP_MEGAMOE_W8A8_TRAINING_FORWARD)
using ForwardRankEpoch = uint32_t;
#else
using ForwardRankEpoch = int32_t;
#endif

__aicore__ inline void WaitForwardRankEpoch(__gm__ ForwardRankEpoch* arrival, ForwardRankEpoch expected)
{
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING) || defined(DEEPEP_MEGAMOE_W8A8_TRAINING_FORWARD)
    // Epochs differ by at most one barrier. Unsigned subtraction also handles wraparound.
    while (uint32_t(AscendC::ReadGmByPassDCache(arrival) - expected) >= (1U << 31)) {}
#else
    while (AscendC::ReadGmByPassDCache(arrival) != expected) {}
#endif
}

__aicore__ inline __gm__ ForwardRankEpoch* ForwardRankCounter(GM_ADDR window, uint32_t core)
{
    return reinterpret_cast<__gm__ ForwardRankEpoch*>(window + RANK_SYNC_COUNTER_OFFSET_BYTES +
                                                       uint64_t(core) * RANK_SYNC_COUNTER_SLOT_BYTES);
}

// SendMask predicts the input handshake. Dispatch needs its exact count tag,
// even if a peer has already announced output. Never relax tag comparisons.
template <bool BeforeHandshake>
__aicore__ inline int32_t ForwardCountTag(GM_ADDR window, uint32_t core)
{
    const auto count = AscendC::ReadGmByPassDCache(ForwardRankCounter(window, core));
    return ((uint32_t(count) + (BeforeHandshake ? 1U : 0U)) & 0x7FU) | 0x80U;
}

}  // namespace MegaMoeImpl
