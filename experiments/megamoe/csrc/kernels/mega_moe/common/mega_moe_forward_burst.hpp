// Copyright (c) 2026, FlexBal contributors
#pragma once
#include "mega_moe_transport.hpp"

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_FWD_BURST_HD __host_aicore__
#else
#define MEGAMOE_FWD_BURST_HD
#endif

namespace MegaMoeImpl {
struct ForwardBurst8 {
    static constexpr uint32_t kWqeBytes = 64U;
    static constexpr uint32_t kBatch = 8U;
    static constexpr uint32_t kScratchBytes = kBatch * kWqeBytes;

    // The caller supplies the shape-gated ForwardPipeline(), never a raw user mask.
    MEGAMOE_FWD_BURST_HD static constexpr bool Enabled(uint32_t mode)
    {
        using namespace MegaMoeTransport;
        constexpr uint32_t required = kFlexBurst8 | kFlexDirectRows | kFlexProduce | kFlexCombine | 31U;
        return (mode & required) == required && !(mode & (kDiagInputs | kDiagActivation | kDiagPublish));
    }

    // Only the reserved tail page is available. Zero selects the original path.
    MEGAMOE_FWD_BURST_HD static constexpr uint32_t Scratch(uint32_t pageEnd, uint32_t pageBytes, uint32_t ubLimit)
    {
        const uint32_t end = pageEnd < ubLimit ? pageEnd : ubLimit;
        if (end < kScratchBytes || pageEnd < pageBytes || pageBytes < kScratchBytes) return 0;
        const uint32_t begin = (end - kScratchBytes) & ~(kWqeBytes - 1U);
        return begin >= pageEnd - pageBytes ? begin : 0U;
    }

    // Probe only the first tile of a new routed problem with a FIX still
    // outstanding. The caller must also observe the exact input counter.
    MEGAMOE_FWD_BURST_HD static constexpr uint32_t Rows(uint32_t mode, uint32_t pending, uint32_t m,
                                                       uint32_t offset, uint32_t tile)
    {
        if (!pending || !Enabled(mode) || tile != 256U || offset >= m || offset % 256U) return 0U;
        return m - offset < 256U ? m - offset : 256U;
    }

    MEGAMOE_FWD_BURST_HD static constexpr uint32_t FixedK(bool enabled, uint32_t n, uint32_t k,
                                                         uint32_t rows, uint32_t cols, uint32_t actualK)
    {
        return enabled && n == 3584U && (k == 3584U || k == 1792U) &&
               rows == 256U && cols == 256U && actualK == k ? k : 0U;
    }
};
}  // namespace MegaMoeImpl
#undef MEGAMOE_FWD_BURST_HD
