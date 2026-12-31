// Copyright (c) 2026, Lu Lu
#pragma once

#include <stdint.h>

namespace MegaMoeImpl {

#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
#define EP4_SORT_HD __host_aicore__
#else
#define EP4_SORT_HD
#endif

// Sort two 64-lane vectors using a 28-stage bitonic network.
// Instance-comparator overload avoids regenerating loop-invariant masks/lane indices per stage.
template <class Compare, class Vector>
#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
__simd_callee__
#endif
    inline void
    SortEp4Keys(Vector& first, Vector& second, Compare& cmp)
{
    for (uint32_t run = 2U; run <= 64U; run <<= 1U) {
        cmp.Within(first, second, run - 1U);
        for (uint32_t step = run >> 2U; step != 0U; step >>= 1U) {
            cmp.Within(first, second, step);
        }
    }
    cmp.Across(first, second);
    for (uint32_t step = 32U; step != 0U; step >>= 1U) {
        cmp.Within(first, second, step);
    }
}

// Mode 1 (CMHC: Cold20 -> Med44 -> Hot24 -> Cold40) remap from ascending rank [0..127]:
//   exec [0..19]   <- asc [0..19]    (Cold20)
//   exec [20..87]  <- asc [60..127]  (Med44 + Hot24)
//   exec [88..127] <- asc [20..59]   (Cold40)
EP4_SORT_HD constexpr uint32_t Ep4CmhcSrcIndex(uint32_t execIdx)
{
    if (execIdx < 20U) return execIdx;
    if (execIdx < 88U) return execIdx + 40U;
    return execIdx - 68U;
}

// Mode 2 (CHMC: Cold20 -> Hot24 -> Med44 -> Cold40) remap from ascending rank [0..127]:
//   exec [0..19]   <- asc [0..19]    (Cold20)
//   exec [20..43]  <- asc [104..127] (Hot24)
//   exec [44..87]  <- asc [60..103]  (Med44)
//   exec [88..127] <- asc [20..59]   (Cold40)
EP4_SORT_HD constexpr uint32_t Ep4ChmcSrcIndex(uint32_t execIdx)
{
    if (execIdx < 20U) return execIdx;
    if (execIdx < 44U) return execIdx + 84U;
    if (execIdx < 88U) return execIdx + 16U;
    return execIdx - 68U;
}

// Adaptive uniform-routing guard for EP4 S0 128-expert reordering:
// Returns true (fall back to natural identity order 0..127) when the local 128-expert
// distribution has no meaningful skew (p90 < 2*p10 AND max < 2*p50, or all zeros).
// Verified on all 96 Qwen3.8-Flash-Next real routes (0/96 false skips; min real p90/p10 = 4.3)
// while cleanly bypassing reordering on synthetic uniform / constant distributions.
EP4_SORT_HD constexpr bool Ep4ShouldSkipReorderUniform(uint32_t p10, uint32_t p50, uint32_t p90, uint32_t maxCnt)
{
    return (maxCnt == 0U) || (p90 < 2U * p10 && maxCnt < 2U * p50);
}

#undef EP4_SORT_HD

}  // namespace MegaMoeImpl
