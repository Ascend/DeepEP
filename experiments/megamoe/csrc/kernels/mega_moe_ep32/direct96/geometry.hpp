#pragma once
#include <cstdint>

namespace MegaMoeImpl::Direct96 {
template <uint32_t B, uint32_t E, uint32_t T, uint32_t H, uint32_t I>
struct Geometry {
    static constexpr uint32_t tokens = B, experts = E, topK = T, hidden = H, intermediate = I;
    static constexpr uint32_t lanes = 16, queues = 28, line = 512, items = B * T;
    static_assert(B && B <= 512 && B % lanes == 0 && T && T <= 8 && E && E <= 128);
    static_assert(H % 256 == 0 && I % 256 == 0);
    static constexpr uint32_t laneRows = B / lanes, laneStride = 8;
    static constexpr uint32_t targets = (laneRows * laneStride + 63U) & ~63U;
    static constexpr uint32_t needs = targets + ((laneRows + 7U) & ~7U);
    static constexpr uint32_t data = H + ((H / 32U + 31U) & ~31U);
    static constexpr uint32_t row = (data + 479U) / 480U * line;
    static constexpr uint32_t rail = (items + 31U + 126U) / 127U * line;
    static constexpr uint32_t partial = (H * 4U + 32U + line - 1) / line * line;
    static constexpr uint32_t slots = ((B > 256 ? B : 256) + queues - 1) / queues * queues;
    static constexpr uint32_t bank = 2U << 20, tickets = 1U << 12;
    static constexpr uint32_t ticketBytes = lanes * tickets * sizeof(uint32_t);
    static constexpr uint32_t sendBytes = ((slots * partial + line + bank - 1) / bank) * bank;
    static constexpr uint32_t positionBits = items <= 2048U ? 11U : 12U;
    static constexpr uint32_t positionMask = (1U << positionBits) - 1U;
    static constexpr uint32_t countStride = ((E + 7U) / 8U) * 8U;
    static_assert(countStride > E, "A completion word must follow the last expert");
    static constexpr uint32_t returnSlots = (B + queues - 1U) / queues;
    static constexpr uint32_t hostExperts = E * lanes;
    static constexpr uint32_t rankShift = 20U;
    static constexpr uint32_t rankMultiplier = ((1U << rankShift) + E - 1U) / E;
    static_assert(laneRows <= 32 && items - 1 <= positionMask && data + 32U <= row);
    static_assert(needs + laneRows <= items);
};
using Original = Geometry<96, 13, 6, 5120, 2304>;
#ifdef DEEPEP_EP32_DIRECT_BATCH
using Active = Geometry<DEEPEP_EP32_DIRECT_BATCH, DEEPEP_EP32_NATIVE_E, DEEPEP_EP32_NATIVE_T,
                        DEEPEP_EP32_NATIVE_H, DEEPEP_EP32_NATIVE_I>;
#else
using Active = Original;
#endif
} // namespace MegaMoeImpl::Direct96
