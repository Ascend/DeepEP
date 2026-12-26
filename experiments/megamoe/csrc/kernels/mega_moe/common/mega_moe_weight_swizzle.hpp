// Adapted from DeepGEMM-Ascend fd5d22d, scheduler.hpp::swizzled_block.
// Copyright (c) 2026 DeepSeek
// MIT License; see third-party/DeepGEMM-Ascend.LICENSE.
#pragma once
#include <cstdint>
#ifdef MEGA_MOE_HOST_TEST
#define MEGA_MOE_SWIZZLE_INLINE inline
#else
#define MEGA_MOE_SWIZZLE_INLINE __aicore__ inline
#endif

namespace MegaMoeTrainW8A8 {
struct WeightTileCoord { uint32_t m, n; };

// Visit four full M tiles before advancing N. A 32-core round within
// one band covers 4 x 8 full-K tiles. The final partial band is row-major.
MEGA_MOE_SWIZZLE_INLINE WeightTileCoord SwizzleWeightTile(uint32_t job, uint32_t ms, uint32_t ns)
{
    constexpr uint32_t groupM = 4U;
    const uint32_t tail = (ms - ms % groupM) * ns;
    if (job >= tail) return {job / ns, job % ns};
    const uint32_t column = job / groupM;
    return {column / ns * groupM + job % groupM, column % ns};
}
} // namespace MegaMoeTrainW8A8
#undef MEGA_MOE_SWIZZLE_INLINE
