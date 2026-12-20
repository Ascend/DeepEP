// EP64 Wave return path. The AIC and both AIVs must agree on complete-row publication.
#pragma once

#include <cstdint>

namespace MegaMoeOptimizedImpl {

#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_PEER_INLINE __host__ __aicore__ constexpr inline
#else
#define MEGAMOE_PEER_INLINE constexpr inline
#endif

constexpr uint32_t FLASH_PEER_OWNERS = 32U;
constexpr uint32_t FLASH_PEER_BATCH = 16U;
constexpr uint32_t FLASH_PEER_HIDDEN = 5120U;
constexpr uint32_t FLASH_PEER_TOPK = 6U;

template <typename Tiling>
MEGAMOE_PEER_INLINE bool UseFlashPeerRows(const Tiling& t, uint32_t jobs)
{
    return t.peerPutMode == 1U && t.epWorldSize == 64U && t.dispatchRanksPerNode == 8U &&
           t.aicNum == FLASH_PEER_OWNERS && jobs == t.aicNum && t.blockAivNum == 64U && t.h == FLASH_PEER_HIDDEN &&
           t.hiddenDim == 4608U && t.topK == FLASH_PEER_TOPK &&
           (t.moeExpertPerRank == 6U || t.moeExpertPerRank == 7U) &&
           (t.sharedExpertNum == 1U || (!t.nativeLl && !t.earlyReduce && t.sharedExpertNum == 0U)) &&
           t.topkWeightsPrefetch == 1 && !t.variableTokenCounts && t.bs > 0U && t.bs <= 1024U;
}

MEGAMOE_PEER_INLINE bool UseLocalCombine(uint32_t rank, uint32_t peer, uint32_t ranksPerNode)
{
    return rank == peer || (ranksPerNode == 8U && rank / 8U == peer / 8U);
}

// Rotate the two narrow-plane destinations in every eight-peer group. A
// local group never uses either plane. The other seven groups retain a 6:2
// split, with a single owner and a single ordered stream per destination.
MEGAMOE_PEER_INLINE uint32_t ReturnPlane(uint32_t rank, uint32_t owner)
{
    return (((owner >> 1U) + rank + (rank >> 3U)) & 3U) == 3U ? 1U : 0U;
}

MEGAMOE_PEER_INLINE uint32_t ReturnFlushThreshold(uint32_t bs)
{
    return bs <= 128U ? 1U : (bs <= 256U ? 4U : 16U);
}

MEGAMOE_PEER_INLINE uint32_t ReturnBatchRows(uint32_t bs, uint32_t sqDepth)
{
    // Two entries per row, a closing rank signal and the transport guard.
    const uint32_t limit = bs <= 256U ? 64U : 32U;
    const uint32_t fit = sqDepth > 6U ? (sqDepth - 6U) / 2U : 0U;
    return fit < limit ? fit : limit;
}

struct FlashPeerRange {
    uint32_t first;
    uint32_t count;
};

// A routed slice can cut through either end of a peer's interval in the dispatch prefix.
MEGAMOE_PEER_INLINE FlashPeerRange ClipFlashPeerRows(uint32_t lo, uint32_t hi, uint32_t first, uint32_t end)
{
    const uint32_t begin = lo > first ? lo : first;
    const uint32_t limit = hi < end ? hi : end;
    return {begin, limit > begin ? limit - begin : 0U};
}

#undef MEGAMOE_PEER_INLINE
}  // namespace MegaMoeOptimizedImpl
