// Host/device policy shared by the two MTE implementations.
#pragma once

#include <cstdint>

namespace MegaMoeCountEpoch {

// Routes published after a local epoch advance use the current counter.
// Earlier publications predict the next input epoch.
#if defined(__CCE_AICORE__)
__host__ __aicore__
#endif
    constexpr inline uint32_t
    ArrivalEpoch(uint32_t counter, bool advanced)
{
    return ((counter + (advanced ? 0U : 1U)) & 0x7FU) | 0x80U;
}

}  // namespace MegaMoeCountEpoch
