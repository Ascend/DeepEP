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
// Retain tiny cross-node slices at their owner on multi-node placements
// (world > 8, divisible by 8) across arbitrary (home, H, F, M, K) geometries.
// The limit bounds the *sum* retained by one owner, capped by both receive
// slack (capacity - m * k) and a small fraction (~1.56%) of average rank load.
constexpr int32_t kHomeRows = DEEPEP_MEGAMOE_W8A8_EP32_HOME_ROWS;
static_assert(kHomeRows >= 0 && kHomeRows <= 256, "home budget exceeds one row group");

inline constexpr int32_t HomeRowBudget(int world, int home, int hidden, int ffn, int64_t m, int64_t k,
                                      int64_t capacity, bool proportional, bool fixed)
{
    (void)hidden;
    (void)ffn;
    const int64_t avg = m * k;
    if (world <= 8 || (world % 8) != 0 || home <= 0 || home > 32 ||
        fixed || !proportional || capacity <= avg || avg < 2048)
        return 0;
    int64_t budget = kHomeRows;
    const int64_t slack = capacity - avg;
    const int64_t loadCap = avg / 64;
    if (slack < budget) budget = slack;
    if (loadCap < budget) budget = loadCap;
    return static_cast<int32_t>(budget);
}

// Every greedy (target, expert) pair occurs at most once. A transfer exhausts
// the target quota or consumes the entire remaining expert. Keep whole pieces.
MEGAMOE_SMALL_HD constexpr bool KeepAtHome(int32_t owner, int32_t target, int32_t rows, int32_t budget)
{
    return rows > 0 && rows <= budget && owner / 8 != target / 8;
}
}  // namespace MegaMoeBalance
#undef MEGAMOE_SMALL_HD
