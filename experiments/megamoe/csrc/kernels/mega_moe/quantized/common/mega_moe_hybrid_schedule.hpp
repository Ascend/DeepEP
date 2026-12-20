// Runtime choices for the dedicated EP64 transport. Queue ownership is unchanged.
#pragma once
#include "mega_moe_peer_policy.hpp"

#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_HYBRID_INLINE __host__ __aicore__ constexpr inline
#else
#define MEGAMOE_HYBRID_INLINE constexpr inline
#endif

namespace MegaMoeOptimizedImpl {
constexpr uint8_t HYBRID_LEADING = 1U;
constexpr uint8_t HYBRID_PROGRESS = 2U;
enum WaveFeature : uint16_t {
    WINDOWED = 4, PIPELINE_THREE = 8, SPLIT_DOWN = 16, HYBRID_PREFETCH_G1 = 32,
    HYBRID_PREFETCH_G2 = 64, INTERLEAVE_LEAD = 128, DENSE_PREFIX = 256, HYBRID_SHARED_SCAN = 512,
    SPLIT_SEVEN = 1024, OMIT_EMPTY = 2048, LATE_QUIET = 4096, COMPACT_WEIGHTED = 8192,
};

// Session creation opts into peer queues. Identical post-weighted or
// variable-length shapes must keep using the original MTE schedule.
template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool UseFlashA8W4Wave(const Tiling& t)
{
    return UseFlashPeerRows(t, t.aicNum) && t.topkWeightsPrefetch && t.numMaxTokensPerRank <= 1024U;
}

// Issue the first two M groups separately on decode: each supplies 18 N tiles,
// so two groups feed all 32 matrix cores. On larger batches avoid blocking
// Dispatch publication behind a completed down projection.
template <typename Tiling>
inline void ConfigurePeerWave(Tiling& t, bool packed, uint16_t requested = 0)
{
    if (!t.peerPutMode) return;
    const bool large = t.bs > 256;
    if (t.nativeLl) {
        t.hybridSchedule = HYBRID_LEADING | HYBRID_PROGRESS;
        t.hybridFeatures = SPLIT_DOWN | DENSE_PREFIX | PIPELINE_THREE | WINDOWED | LATE_QUIET |
            (packed ? 0 : HYBRID_PREFETCH_G1 | HYBRID_PREFETCH_G2 | HYBRID_SHARED_SCAN);
        return;
    }
    uint16_t allowed = large ? HYBRID_PROGRESS | COMPACT_WEIGHTED : HYBRID_LEADING;
    if (packed) {
        if (t.bs == 32) allowed |= OMIT_EMPTY;
        if (large && t.earlyReduce) allowed |= LATE_QUIET;
    } else if (!large) {
        allowed |= INTERLEAVE_LEAD | DENSE_PREFIX;
    } else {
        allowed |= HYBRID_PREFETCH_G1 | HYBRID_PREFETCH_G2;
        if (t.bs == 1024) {
            allowed |= PIPELINE_THREE | SPLIT_DOWN;
            if (t.earlyReduce) allowed |= WINDOWED;
            if (t.moeExpertPerRank == 7) allowed |= HYBRID_SHARED_SCAN;
        }
        if (t.bs == 512 && t.moeExpertPerRank == 7) allowed |= SPLIT_SEVEN;
    }
    uint16_t selected = requested ? requested & allowed : (large ? HYBRID_PROGRESS : HYBRID_LEADING);
    if (!requested && large && !packed) selected |= HYBRID_PREFETCH_G1 | HYBRID_PREFETCH_G2 | HYBRID_SHARED_SCAN;
    if (selected & INTERLEAVE_LEAD) selected |= HYBRID_LEADING;
    t.hybridSchedule = selected & 3U;
    t.hybridFeatures = selected & ~3U;
}

template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool HybridLeading(const Tiling& t)
{
    return (t.hybridSchedule & HYBRID_LEADING) && t.bs <= 256U;
}

template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool SecondDispatchGroup(const Tiling& t, uint64_t wave, uint32_t used)
{
    return HybridLeading(t) && !wave && used == 1U;
}

template <typename Tiling>
MEGAMOE_HYBRID_INLINE bool HybridProgress(const Tiling& t)
{
    return t.nativeLl || ((t.hybridSchedule & HYBRID_PROGRESS) && t.bs > 256U);
}

// Resolve the shape once in AssignRoutedOrigins, outside the AIC and AIV cursors.
enum class DownPolicy : uint8_t { Whole, Single, Tail };

template <typename Tiling>
MEGAMOE_HYBRID_INLINE DownPolicy SelectDownPolicy(const Tiling& t)
{
    if (t.nativeLl || (t.hybridFeatures & SPLIT_SEVEN)) return DownPolicy::Single;
    if (t.bs > 512U) return DownPolicy::Tail;
    return t.bs > 256U && t.moeExpertPerRank == 6U ? DownPolicy::Single : DownPolicy::Whole;
}

// A Split keeps the M256 boundary used by the FIX owner and the sender.
MEGAMOE_HYBRID_INLINE uint32_t ProjectionRows(DownPolicy policy, uint32_t expert, uint32_t experts, uint32_t rows)
{
    const bool split = policy == DownPolicy::Single || (policy == DownPolicy::Tail && expert + 2U >= experts);
    return split && rows > 256U ? 256U : rows;
}

// Prefetch at most one FP4 wave. A ready slice gets its turn before
// speculative dispatch, and a stalled slice can never starve dispatch.
MEGAMOE_HYBRID_INLINE bool CanPrefetchWave(bool prepared, uint32_t nextExpert, uint32_t localExperts)
{
    return !prepared && nextExpert < localExperts;
}
}  // namespace MegaMoeOptimizedImpl

#undef MEGAMOE_HYBRID_INLINE
