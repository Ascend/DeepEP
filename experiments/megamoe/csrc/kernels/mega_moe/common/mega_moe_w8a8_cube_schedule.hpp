// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_CUBE_HD __host_aicore__
#else
#define MEGAMOE_CUBE_HD
#endif

#ifndef DEEPEP_MEGAMOE_W8A8_LOCAL_DW1
#define DEEPEP_MEGAMOE_W8A8_LOCAL_DW1 1
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_OWNER_DX
#define DEEPEP_MEGAMOE_W8A8_OWNER_DX 1
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_OWNER_DX_BATCH
#define DEEPEP_MEGAMOE_W8A8_OWNER_DX_BATCH 4
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_ROTATE_200B
#define DEEPEP_MEGAMOE_W8A8_ROTATE_200B 1
#endif

namespace MegaMoeTrainW8A8 {

constexpr uint32_t kOwnerDxBatch = DEEPEP_MEGAMOE_W8A8_OWNER_DX_BATCH;
static_assert(kOwnerDxBatch == 2 || kOwnerDxBatch == 4 || kOwnerDxBatch == 8);
// Only the extra ready queue uses one bit per physical slot and per
// worker-local tile. The regular drain has neither restriction.
MEGAMOE_CUBE_HD constexpr uint32_t LowBits(uint32_t count)
{
    return count >= 32U ? UINT32_MAX : (1U << count) - 1U;
}
MEGAMOE_CUBE_HD constexpr bool FitsReadyQueue(uint32_t cubes, uint32_t slots, uint32_t h, uint32_t f)
{
    return cubes == 32U && slots && slots <= 32U && h && f && !(h % 256U) && !(f % 256U) &&
           h / 256U < 2U * cubes && f / 256U < 2U * cubes &&
           2ULL * (h / 256U) * (f / 256U) <= 32U * cubes;
}

// DxStart rotates over the cumulative row groups of all nonempty slots.
// Avoid assigning the six largest-K dW remainders to the extra dX workers.
// Rotate the whole permutation together, preserving the dW1/dW2 pairing.
constexpr uint32_t kLargeGuestRows = 32U * 256U;
MEGAMOE_CUBE_HD constexpr uint32_t GuestWeightPhase(uint32_t groups, uint32_t largestGuest, uint32_t columns)
{
    const uint32_t tail = (groups * columns) % 32U;
    return largestGuest >= kLargeGuestRows && tail <= 26U ? tail : 0U;
}

// Bits are relative to the first job in this worker's range. Advance the
// cursor exactly once per issued tile, including the look-ahead for prefetch.
struct PendingTiles {
    uint32_t retired;

    MEGAMOE_CUBE_HD constexpr uint32_t Next(uint32_t job, uint32_t step)
    {
        while (retired & 1U) {
            job += step;
            retired >>= 1U;
        }
        retired >>= 1U;
        return job;
    }
};

// First job is always a rotation of [0, 32), so job / 32 is private to
// this Cube, even when adjacent experts start on different Cubes.
MEGAMOE_CUBE_HD constexpr uint32_t OwnedTileMask(uint32_t first, uint32_t jobs)
{
    return first < jobs ? LowBits((jobs - first + 31U) / 32U) : 0U;
}

// Each Cube has a single monotonically increasing local prefix. When priority
// work drains, the regular dW1 queue takes over at this exact expert and tile.
struct LocalDw1Cursor {
    uint32_t expert = 0, job = UINT32_MAX, xReady = 0;

    MEGAMOE_CUBE_HD constexpr void NextExpert()
    {
        ++expert;
        job = UINT32_MAX;
        xReady = 0;
    }

    MEGAMOE_CUBE_HD constexpr void RetireTile(uint32_t tiles)
    {
        job += 32U;
        if (job >= tiles) NextExpert();
    }

    MEGAMOE_CUBE_HD constexpr uint32_t Resume(uint32_t slot, uint32_t first) const
    {
        return slot == expert && job != UINT32_MAX ? job : first;
    }
};

// Rotation only changes which Cube owns a tile. The owner/guest handoffs
// have a separate, fixed-size schedule and must not inherit this predicate.
MEGAMOE_CUBE_HD constexpr bool FitsWeightRotation(uint32_t cubes, uint32_t h, uint32_t f)
{
    if (cubes != 32U || h % 256U || f % 256U) return false;
    // Rotate any shape whose per-expert dW2 tile count leaves a non-zero remainder on 32 Cubes.
    return ((h / 256U) * (f / 256U)) % cubes != 0U;
}

// dW2 and dW1 have respectively 2 and 4 extra 256x256 tiles on 32 Cubes.
// Give the five largest padded K values separate groups of six. Traverse
// backwards from Cube 31 for the next five, pairing smaller K with larger K.
MEGAMOE_CUBE_HD constexpr uint32_t WeightStart200B(uint32_t cube, uint32_t order, bool dw1)
{
    const uint32_t phase = order % 10U;
    const uint32_t offset = (phase < 5 ? 6U * phase : 56U - 6U * phase) + (dw1 ? 2U : 0U);
    return (cube + 32U - offset) % 32U;
}

// Generalized cube-start rotation for any non-zero dW2 remainder on 32 Cubes.
// Preserves WeightStart200B bit-for-bit when dw2Rem == 2; for other shapes
// (e.g. DS Pro rem=16, P1 rem=24, Flash rem=20), steps by (dw2Rem + dw1Rem) mod 32.
MEGAMOE_CUBE_HD constexpr uint32_t WeightStartForShape(uint32_t cube, uint32_t order, bool dw1, uint32_t dw2Rem)
{
    if (dw2Rem == 2U) return WeightStart200B(cube, order, dw1);
    const uint32_t step = (3U * dw2Rem) % 32U;
    const uint32_t offset = (order * step + (dw1 ? dw2Rem : 0U)) % 32U;
    return (cube + 32U - offset) % 32U;
}

// The owner and the two recipients must decide before any dW1 borrowing.
// Compare a worker's full rounds of remote FP32 half-tile reads to the
// largest new MXFP8 A/B read (including scales) on either recipient.
// Both quantities have a common factor 2 * 256 bytes.
MEGAMOE_CUBE_HD constexpr bool ShouldShareDw1(uint32_t cubes, uint32_t lanes, uint32_t guests,
                                              uint32_t jobs, uint32_t k)
{
    if (!cubes || lanes >= cubes || 2U * (cubes - lanes) > lanes || guests == UINT32_MAX ||
        !guests || !k || jobs < cubes) return false;
    const uint32_t remote = (jobs / cubes + (2U * jobs) / cubes) * 256U;
    const uint32_t extra = (jobs + 2U * cubes - 1U) / (2U * cubes);
    return uint64_t(guests) * remote > uint64_t(extra) * (k + k / 32U);
}

struct Dw1ShareRange {
    uint32_t begin, end;
};

MEGAMOE_CUBE_HD constexpr Dw1ShareRange Dw1Share(uint32_t cube, uint32_t first, uint32_t jobs,
                                                 uint32_t cubes, uint32_t lanes)
{
    if (!cubes || lanes >= cubes) return {jobs, jobs};
    const uint32_t donors = cubes - lanes;
    if (2U * donors > lanes || cube >= 2U * donors) return {jobs, jobs};
    const uint32_t owner = lanes + cube % donors;
    const uint32_t start = (first + owner - cube) % cubes;
    if (start >= jobs) return {jobs, jobs};
    const uint32_t rounds = (jobs - start + cubes - 1U) / cubes;
    const uint32_t cut = start + ((rounds + 1U) / 2U) * cubes;
    const uint32_t stop = cut < jobs ? cut : jobs;
    return cube < donors ? Dw1ShareRange{start, stop} : Dw1ShareRange{stop, jobs};
}

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_CUBE_HD
