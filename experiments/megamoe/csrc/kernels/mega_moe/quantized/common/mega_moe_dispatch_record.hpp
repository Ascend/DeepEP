// Copyright (c) 2026, Lu Lu
// Routed MX activation record shared by tiling, peer memory and device copies.
#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_DISPATCH_RECORD_HPP
#define DEEPEP_OPTIMIZED_MEGA_MOE_DISPATCH_RECORD_HPP

#include <cstdint>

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
MEGAMOE_RECORD_INLINE QuantProcessConfig MakeMxDispatchRecord(uint32_t hidden, uint32_t elemsPerByte,
                                                              bool withWeights = true)
{
    if (!hidden || (elemsPerByte != 1U && elemsPerByte != 2U) || hidden % elemsPerByte != 0U) return {};
    const uint32_t tokenBytes = (hidden / elemsPerByte + 255U) / 256U * 256U;
    const uint32_t scaleCount = (hidden + 31U) / 32U;
    const uint32_t scaleBytes = (scaleCount + 31U) / 32U * 32U;
    return {tokenBytes, scaleBytes, tokenBytes + scaleBytes + (withWeights ? 32U : 0U), scaleCount,
            hidden / elemsPerByte};
}

#undef MEGAMOE_RECORD_INLINE
}  // namespace MegaMoeOptimizedImpl
#endif
