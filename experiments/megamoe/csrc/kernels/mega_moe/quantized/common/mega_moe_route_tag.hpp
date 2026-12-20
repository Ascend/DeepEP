// SPDX-License-Identifier: MIT
#pragma once

#include "mega_moe_constants.hpp"

#if defined(__NPU_DEVICE__) || defined(__CCE_AICORE__)
#define MEGAMOE_ROUTE_INLINE __aicore__ inline
#else
#define MEGAMOE_ROUTE_INLINE inline
#endif

namespace MegaMoeOptimizedImpl {

// Combine metadata only. This is independent of the inter-rank count
// format. Preserve the original low 16 bits and include rank bit 6 for EP128.
constexpr uint32_t ROUTE_TAG = 1U << 31U;
constexpr uint32_t ROUTE_RANK_MASK = 0x7fU;
constexpr uint32_t ROUTE_ROW_MASK = 0xffffU;

template <typename T>
MEGAMOE_ROUTE_INLINE constexpr bool CanUseRouteTag(const T* t)
{
    // The source can have more tokens than this receiver, even for small local BS.
    return t->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 && t->epWorldSize > 0U &&
           t->epWorldSize <= ROUTE_RANK_MASK + 1U && t->numMaxTokensPerRank > 0U && t->topK > 0U &&
           static_cast<uint64_t>(t->numMaxTokensPerRank) * t->topK <= ROUTE_ROW_MASK + 1U;
}

MEGAMOE_ROUTE_INLINE constexpr uint32_t PackRouteTag(uint32_t rank, uint32_t flat)
{
    return ROUTE_TAG | (rank << 16U) | flat;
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
    if ((rank & ROUTE_TAG) != 0U) {
        return {(rank >> 16U) & ROUTE_RANK_MASK, rank & ROUTE_ROW_MASK};
    }
    return {rank, static_cast<uint64_t>(read(TOKEN_ID)) * topK + read(TOPK_INDEX)};
}
}  // namespace CombineImpl
}  // namespace MegaMoeOptimizedImpl
#undef MEGAMOE_ROUTE_INLINE
