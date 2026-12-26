// Copyright (c) 2026, FlexBal contributors
#pragma once
#include <cstdint>

#ifndef DEEPEP_MEGAMOE_W8A8_EP32_HOME_ROWS
#define DEEPEP_MEGAMOE_W8A8_EP32_HOME_ROWS 256
#endif

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_SMALL_HD __host_aicore__
#else
#define MEGAMOE_SMALL_HD
#endif

namespace MegaMoeBalance {
// Only the contiguous 4 x 8 placement with the 200B training geometry.
// The limit bounds the *sum* retained by one owner, not each donation.
constexpr int32_t kHomeRows = DEEPEP_MEGAMOE_W8A8_EP32_HOME_ROWS;
static_assert(kHomeRows >= 0 && kHomeRows <= 256, "EP32 home budget exceeds one row group");

inline constexpr int32_t HomeRowBudget(int world, int home, int hidden, int ffn, int64_t m, int64_t k,
                                      int64_t capacity, bool proportional, bool fixed)
{
    if (world != 32 || home != 8 || hidden != 3584 || ffn != 1792 || m != 4096 || k != 8 ||
        fixed || !proportional || capacity <= m * k)
        return 0;
    return capacity - m * k < kHomeRows ? static_cast<int32_t>(capacity - m * k) : kHomeRows;
}

// Every greedy (target, expert) pair occurs at most once. A transfer exhausts
// the target quota or consumes the entire remaining expert. Keep whole pieces.
MEGAMOE_SMALL_HD constexpr bool KeepAtHome(int32_t owner, int32_t target, int32_t rows, int32_t budget)
{
    return rows > 0 && rows <= budget && owner / 8 != target / 8;
}
}  // namespace MegaMoeBalance
#undef MEGAMOE_SMALL_HD
