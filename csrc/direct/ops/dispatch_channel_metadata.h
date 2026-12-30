#pragma once

#include <array>
#include <cstdint>

namespace ascend_deepep::ops {
// Per-launch observation only: never consulted when selecting the next launch.
// order, P, W, Q, visit, communication cores, whole-channel peer payload (Fresh or Cached).
inline std::array<uint32_t, 7>& LastDispatchLaunch()
{
    static thread_local std::array<uint32_t, 7> launch{};
    return launch;
}
inline bool& LastDispatchChannelMetadata()
{
    static thread_local bool enabled = false;
    return enabled;
}
inline unsigned& LastDispatchChannelMetadataTileTokens()
{
    static thread_local unsigned tokens = 0;
    return tokens;
}
inline unsigned& LastDispatchOverlapOptions()
{
    static thread_local unsigned options = 0;
    return options;
}
// Every packed peer and self destination starts at a whole row. An even
// number of words keeps all channel offsets aligned for a uint2 transfer.
inline constexpr bool CanGatherScalePairs(uint64_t src, uint64_t packed, uint64_t self, uint32_t scales,
                                          uint64_t token_stride, uint64_t scale_stride)
{
    return scale_stride == 1 && (scales & 1U) == 0 && (token_stride & 1U) == 0 &&
           ((src | packed | self) & 7U) == 0;
}

// Bits 0..3: cached weight packing in SHMEM, direct output, omitted TopK, fresh packing in SHMEM.
// Bits 4..6: packed peer scales, dedicated scale helpers, flat uint2 gather (including self).
inline unsigned& LastDispatchMetadataOptions()
{
    static thread_local unsigned options = 0;
    return options;
}
}  // namespace ascend_deepep::ops
