#pragma once

#include <array>
#include <cstdint>

namespace ascend_deepep::ops {
// FP8 payloads have one byte per element, with either packed or per-row
// scales. Preserve the legacy V1 policy for other unscaled inputs.
inline constexpr bool UseWholeChannelDispatch(bool peer_dispatch, int64_t element_bytes, bool bf16, bool cached)
{
    return peer_dispatch && (element_bytes == 1 || bf16 || (cached && element_bytes == 2));
}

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
// Bits 0..3: cached weight packing in SHMEM, direct output, omitted TopK, fresh packing in SHMEM.
inline unsigned& LastDispatchMetadataOptions()
{
    static thread_local unsigned options = 0;
    return options;
}
}  // namespace ascend_deepep::ops
