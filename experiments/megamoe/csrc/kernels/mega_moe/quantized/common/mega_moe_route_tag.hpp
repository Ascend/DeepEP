// SPDX-License-Identifier: MIT
#pragma once

#include "mega_moe_constants.hpp"

#if defined(__NPU_DEVICE__) || defined(__CCE_AICORE__)
#define MEGAMOE_ROUTE_INLINE __aicore__ inline
#else
#define MEGAMOE_ROUTE_INLINE inline
#endif

namespace MegaMoeOptimizedImpl {

// tag32 uses the first word of the existing metadata record. IsFlashEp64
// bounds the rank to 0..63 and the flattened top-k position to 0..6143.
constexpr uint32_t FLASH_ROUTE_TAG = 1U << 31U;
MEGAMOE_ROUTE_INLINE constexpr uint32_t PackFlashRouteTag(uint32_t rank, uint32_t flat)
{
    return FLASH_ROUTE_TAG | (rank << 16U) | flat;
}

namespace CombineImpl {
struct CombineTokenRoute {
    uint32_t dstRankId;
    uint64_t dstRow;
};

// Local MTE and remote UDMA both consume the flattened row directly.
// Only untagged records have valid TOKEN_ID and TOPK_INDEX fields.
template <typename ReadWord>
MEGAMOE_ROUTE_INLINE constexpr CombineTokenRoute ReadCombineRoute(uint32_t topK, ReadWord read)
{
    const uint32_t rank = read(RANK_ID);
    if ((rank & FLASH_ROUTE_TAG) != 0U) {
        return {(rank >> 16U) & 63U, rank & 0xffffU};
    }
    return {rank, static_cast<uint64_t>(read(TOKEN_ID)) * topK + read(TOPK_INDEX)};
}
}  // namespace CombineImpl
}  // namespace MegaMoeOptimizedImpl
#undef MEGAMOE_ROUTE_INLINE
