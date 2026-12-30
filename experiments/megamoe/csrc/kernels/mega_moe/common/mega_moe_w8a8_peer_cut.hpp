// Copyright (c) 2026, FlexBal contributors
#pragma once
#include "csrc/kernels/common/mega_moe_peer_rows.hpp"
#include "mega_moe_transport.hpp"

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_PEER_CUT_HD __host_aicore__
#else
#define MEGAMOE_PEER_CUT_HD
#endif

namespace MegaMoeImpl {

// Exact peer cut for any world size using one contiguous UB scan per iteration.
template <class Counts>
MEGAMOE_PEER_CUT_HD inline PeerRowCut ForwardPeerCutN(const Counts& counts, const PeerRowLimits& limits,
                                                      uint32_t peers, uint32_t rows)
{
    if (rows == 0U || peers == 0U) return {0U, 0U};
    if (rows >= limits.total) return {limits.maximum, 0U};
    uint32_t round = rows / peers;
    if (uint64_t(rows) <= uint64_t(limits.minimum) * peers) return {round, rows % peers};
    const uint32_t base = counts.expertRankBegin;
    const uint32_t before = base ? uint32_t(counts.prefix.GetValue(base - 1U)) : 0U;
    for (;;) {
        uint32_t used = 0U, active = 0U, previous = before;
        for (uint32_t peer = 0U; peer < peers; ++peer) {
            const uint32_t next = uint32_t(counts.prefix.GetValue(base + peer));
            const uint32_t count = next - previous;
            previous = next;
            used += count < round ? count : round;
            active += uint32_t(count > round);
        }
        const uint32_t left = rows - used;
        if (left < active) return {round, left};
        round += left / active;
    }
}

// The direct EP32 forward has at most 32 peers per slot. Preserve the
// canonical cut, including the partial last round in interleaved peer order.
template <class Counts>
MEGAMOE_PEER_CUT_HD inline PeerRowCut ForwardPeerCut32(const Counts& counts, const PeerRowLimits& limits,
                                                       uint32_t rows)
{
    return ForwardPeerCutN(counts, limits, 32U, rows);
}

// Scalar state local to one AIV1 and one count-table epoch. The two
// frontloaded bands can be nonadjacent. Reuse the consumed prefix only
// if the next range starts past the last fully traversed peer, otherwise
// replay from the immutable slice cuts (including on a reverse visit).
struct ForwardPeerCutCache {
    uint32_t expert = UINT32_MAX, begin = 0U, end = 0U;
    PeerTransferState initial{}, resume{};

    template <class Counts>
    MEGAMOE_PEER_CUT_HD inline const PeerTransferState* PrepareN(
        const Counts& counts, const PeerRowLimits& limits, uint32_t peers, uint32_t slot, uint32_t first,
        uint32_t last, uint32_t ownedBegin)
    {
        if (expert != slot || begin != first || end != last) {
            const PeerRowCut left = expert == slot && end == first
                                        ? initial.end
                                        : ForwardPeerCutN(counts, limits, peers, first);
            initial = {left, ForwardPeerCutN(counts, limits, peers, last), 0U, first};
            resume = initial;
            expert = slot;
            begin = first;
            end = last;
            return &initial;
        }
        return resume.destination <= ownedBegin ? &resume : &initial;
    }

    template <class Counts>
    MEGAMOE_PEER_CUT_HD inline const PeerTransferState* Prepare(
        const Counts& counts, const PeerRowLimits& limits, uint32_t slot, uint32_t first, uint32_t last,
        uint32_t ownedBegin)
    {
        return PrepareN(counts, limits, 32U, slot, first, last, ownedBegin);
    }
};

MEGAMOE_PEER_CUT_HD inline bool UseForwardPeerCut(uint32_t mode, uint32_t peers, uint32_t ranksPerNode,
                                                  const PeerRowLimits& limits, uint32_t first, uint32_t last)
{
    constexpr uint32_t required = MegaMoeTransport::kFlexDirectRows | MegaMoeTransport::kFlexPeerCut;
    return (mode & required) == required && peers >= 32U && peers <= 128U && ranksPerNode == 8U &&
           !CanUseRegularPeerSlice(limits, peers, first, last);
}

}  // namespace MegaMoeImpl
#undef MEGAMOE_PEER_CUT_HD
