// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <cstdint>

namespace MegaMoeBF16Impl {
// The caller already selected an immutable GM band and the UDMA stage bit.
// Defer peer quiet drains across all supported EP world sizes (2..128) and
// arbitrary (H, F, K) geometries; never use for the ring path.
template <class Tiling>
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr bool UseEp32Bf16BackwardBandDrain(const Tiling& t, uint32_t workers)
{
    return workers > 0U && t.epWorldSize >= 2U && t.epWorldSize <= 128U;
}
}  // namespace MegaMoeBF16Impl
