// Stable per-source count records in the existing 32-byte rail slot.
#pragma once
#include <cstdint>

#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_PREFIX_INLINE __host__ __aicore__ constexpr inline
#else
#define MEGAMOE_PREFIX_INLINE constexpr inline
#endif

namespace MegaMoeOptimizedImpl::hybrid_prefix {
constexpr uint32_t Ranks = 64U;
constexpr uint32_t Stride = 8U;
constexpr uint32_t TopK = 6U;
constexpr uint32_t IndexBits = 11U;
constexpr uint32_t IndexMask = (1U << IndexBits) - 1U;
constexpr uint32_t DataBits = 2U * IndexBits;
constexpr uint32_t InlineOne = 2U << DataBits;
constexpr uint32_t InlineTwo = 3U << DataBits;
constexpr uint32_t PayloadMask = (1U << DataBits) - 1U;
static_assert(256U * TopK - 1U <= IndexMask);
static_assert(1024U * TopK - 1U <= PayloadMask);

// Low 24 bits after dropping the epoch. One index can use the entire
// payload even on prefill. A pair is packed only if both indices fit.
MEGAMOE_PREFIX_INLINE uint32_t Index(uint32_t word, uint32_t ordinal)
{
    return (word & InlineTwo) == InlineTwo ? (word >> (IndexBits * ordinal)) & IndexMask : word & PayloadMask;
}

struct SnapshotRead {
    uint32_t offset;
    uint32_t words;
};

// Count distinct sources in the low byte. The upper bits identify a
// source only when it is the sole outstanding writer.
MEGAMOE_PREFIX_INLINE SnapshotRead NextRead(uint32_t status)
{
    if ((status & 0xffU) == 1U) return {(status >> 8U) * Stride, Stride};
    return {0U, Ranks * Stride};
}
}  // namespace MegaMoeOptimizedImpl::hybrid_prefix

#undef MEGAMOE_PREFIX_INLINE
