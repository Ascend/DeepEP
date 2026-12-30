// Copyright (c) 2026, Lu Lu
#pragma once

namespace MegaMoeImpl {
struct ReplayPeerSpan {
    uint32_t begin, end;
};

// Rows of an expert are sorted by source rank. Share the GM probes of
// lower_bound(source) and lower_bound(source+1) until the searches diverge.
template <class SourceAt>
__aicore__ inline ReplayPeerSpan FindReplayPeerSpan(uint32_t rows, uint32_t source, uint32_t world,
                                                  const SourceAt& at)
{
    uint32_t lo = 0, hi = rows;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2U;
        const uint32_t rank = at(mid);
        if (rank < source) {
            lo = mid + 1U;
        } else if (rank > source) {
            hi = mid;
        } else {
            uint32_t left = source == 0U ? 0U : mid;
            while (lo < left) {
                const uint32_t m = lo + (left - lo) / 2U;
                if (at(m) < source) lo = m + 1U;
                else left = m;
            }
            uint32_t right = source + 1U == world ? rows : mid + 1U;
            while (right < hi) {
                const uint32_t m = right + (hi - right) / 2U;
                if (at(m) == source) right = m + 1U;
                else hi = m;
            }
            return {lo, right};
        }
    }
    return {lo, lo};
}

// Partition one expert in its canonical peer order; small EP splits a peer across workers.
template <class Boundary, class Visit>
__aicore__ inline void VisitReplayPeerRanges(uint32_t world, uint32_t worker, uint32_t workers,
                                             const Boundary& boundary, const Visit& visit)
{
    const uint32_t parts = (workers + world - 1) / world;
    for (uint32_t task = worker; task < world * parts; task += workers) {
        const uint32_t source = task / parts;
        const uint32_t begin = boundary(source), end = boundary(source + 1);
        const uint32_t share = (end - begin + parts - 1) / parts;
        const uint32_t first = begin + task % parts * share;
        if (first < end) visit(source, first, first + share < end ? first + share : end);
    }
}
}  // namespace MegaMoeImpl
