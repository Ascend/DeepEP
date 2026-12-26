#pragma once

// Host-testable scheduling decisions shared by the two MTE wave implementations.
#ifdef __NPU_DEVICE__
#define LATENT_SCHEDULE_INLINE __aicore__ inline
#else
#include <cstdint>
#define LATENT_SCHEDULE_INLINE inline
#endif

namespace Latent {
constexpr uint32_t kShortBatchRows = 256;
constexpr uint32_t kPrefillRows = 2048;
constexpr uint32_t kRouteCountBytes = 2048;
constexpr uint32_t kWaveSlots = 4;

LATENT_SCHEDULE_INLINE constexpr bool CanOverlapRoutes(bool direct, uint32_t expertsPerWorker)
{
    return direct && expertsPerWorker <= kRouteCountBytes / sizeof(int32_t);
}

// A paired input handshake is legal only when every rank uses direct routing.
// CountEpoch, ragged ranks and the unshared path retain their original protocol.
LATENT_SCHEDULE_INLINE constexpr bool CanDispatchEarly(bool routesPrepared, uint32_t sharedExperts)
{
    return routesPrepared && sharedExperts != 0U;
}

LATENT_SCHEDULE_INLINE constexpr uint32_t InitialQuantRows(uint32_t rows, bool shared, bool overlap)
{
    return shared && !overlap && rows > kPrefillRows ? kPrefillRows : rows;
}

LATENT_SCHEDULE_INLINE constexpr uint32_t WaveLag(uint32_t rows)
{
    return rows > kPrefillRows ? 3U : (rows > kShortBatchRows ? 1U : 0U);
}

// A4W4 direct UB needs AIV0 for Combine. Use it only for short, unlagged batches.
inline constexpr bool UseDualUb(uint32_t rows)
{
    return rows > 0 && rows <= kShortBatchRows;
}

// Number of waves to publish before the first Combine. Only independent
// GM rows are written. No extra activation or GMM2 queue entries are used.
LATENT_SCHEDULE_INLINE constexpr uint32_t InitialDispatchWaves(bool early, uint32_t rows, uint32_t sharedExperts,
                                                               uint32_t tileRows)
{
    if (!early || !sharedExperts || !tileRows || WaveLag(rows) <= 1U) return 2U;
    constexpr uint32_t maxLead = 60U;
    const uint64_t groups = (1U + (rows - 1U) / tileRows) * static_cast<uint64_t>(sharedExperts);
    return 1U + (groups > maxLead ? maxLead : static_cast<uint32_t>(groups));
}

LATENT_SCHEDULE_INLINE constexpr uint32_t ReductionBurst(uint32_t rows, uint32_t tiles)
{
    if (!tiles || !rows) return 0U;
    const uint32_t burst = (rows + tiles - 1U) / tiles;
    return burst < 4U ? burst : 4U;
}

// The head is the next GMM2 wave. Push once per GMM1, then drain on the
// last wave even when a rank has fewer waves than the configured lag.
template <typename Boundary>
struct WaveQueue {
    Boundary slots[kWaveSlots]{};
    uint32_t produced = 0;
    uint32_t consumed = 0;

    LATENT_SCHEDULE_INLINE void Push(const Boundary& end)
    {
        slots[produced++ % kWaveSlots] = end;
    }
    LATENT_SCHEDULE_INLINE bool Ready(uint32_t lag, bool last) const
    {
        return produced - consumed > (last ? 0U : lag);
    }
    LATENT_SCHEDULE_INLINE const Boundary& Pop()
    {
        return slots[consumed++ % kWaveSlots];
    }
};
}  // namespace Latent
#undef LATENT_SCHEDULE_INLINE
