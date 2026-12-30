// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_DW1_HD __host_aicore__
#else
#define MEGAMOE_DW1_HD
#endif

namespace MegaMoeTrainW8A8 {

// WeightBlockCoord is the physical dW1 tile, not its job ordinal.
// X counts 128-token panels. Gate and Up share one dZ valid-row counter.
struct Dw1StripeInputs {
    uint32_t rows;
    MEGAMOE_DW1_HD constexpr bool XReady(int32_t panels) const
    {
        return panels >= static_cast<int32_t>((rows + 127U) / 128U);
    }
    MEGAMOE_DW1_HD constexpr bool DzReady(int32_t validRows) const
    {
        return validRows >= static_cast<int32_t>(rows);
    }
};

struct ReadyDw1State {
    static constexpr uint32_t slots = 32U;
    uint32_t first[slots]{};
    uint32_t retired[slots]{};
    uint32_t exhausted = 0, xReady = 0, probe = 0;
    uint32_t xStriped = 0;  // eligibility, never an indication of completion
    uint32_t expert = 0, job = 0, owned = 0;

    MEGAMOE_DW1_HD constexpr void Retire()
    {
        retired[expert] |= 1U << (job / 32U);
        if (retired[expert] == owned) exhausted |= 1U << expert;
    }
};

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_DW1_HD
