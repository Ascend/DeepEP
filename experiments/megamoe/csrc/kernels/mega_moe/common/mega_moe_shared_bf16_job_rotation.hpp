// Copyright (c) 2026, FlexBal contributors
#pragma once

#include "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp"

namespace MegaMoeImpl {
constexpr uint32_t kSharedWideRows = 256U;

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint64_t SharedWideTileCount(uint32_t m, uint32_t n)
{
    return ((uint64_t(m) + kSharedWideRows - 1U) / kSharedWideRows) *
           ((uint64_t(n) + kBf16SharedDownColumns - 1U) / kBf16SharedDownColumns);
}

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint32_t SharedWeightFirstJob(uint32_t worker, uint32_t workers, uint64_t previousTiles)
{
    if (workers != 32U && workers != 36U) return worker;
    const uint32_t shift = static_cast<uint32_t>(previousTiles % workers);
    return (worker + workers - shift) % workers;
}
}  // namespace MegaMoeImpl
