// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>

#ifndef DEEPEP_MEGAMOE_W8A8_REPLICA_WINDOW
#define DEEPEP_MEGAMOE_W8A8_REPLICA_WINDOW 1
#endif

#ifndef DEEPEP_MEGAMOE_W8A8_REPLICA_COALESCE
#define DEEPEP_MEGAMOE_W8A8_REPLICA_COALESCE 1
#endif

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_REPLICA_WINDOW_HD __host_aicore__
#else
#define MEGAMOE_REPLICA_WINDOW_HD
#endif

namespace MegaMoeBalance {

// Target payload per data GET on one weight QP. The dispatch QPs, MX scale
// planes and completion lines have independent lifetimes.
constexpr uint32_t kForwardReplicaGetBytes = 112U * 1024U;
constexpr uint32_t kForwardReplicaStripe = 256U;

MEGAMOE_REPLICA_WINDOW_HD constexpr bool UseForwardReplicaWindow(uint32_t workers, uint32_t hidden, uint32_t ffn)
{
    // A one-stripe scale tail must leave a nonempty 32-byte transfer on
    // every lane, including the lane that submits the deferred data GET.
    const uint32_t small = hidden < ffn ? hidden : ffn;
    const uint32_t large = hidden < ffn ? ffn : hidden;
    return DEEPEP_MEGAMOE_W8A8_REPLICA_WINDOW && workers && !(hidden % kForwardReplicaStripe) &&
           !(ffn % kForwardReplicaStripe) && uint64_t(small) * kForwardReplicaStripe >= uint64_t(workers) * 32U * 32U &&
           uint64_t(large) * kForwardReplicaStripe <= uint64_t(workers) * kForwardReplicaGetBytes;
}

// Merge only contiguous stripes of the same plane inside a single submit
// range. Budget coalescing against dense weight workers (112 KiB/worker);
// under sparse 8-lane weight pulls each active lane issues up to 3x larger
// contiguous GETs while keeping the same stripe-aligned completion prefix.
MEGAMOE_REPLICA_WINDOW_HD constexpr uint32_t ForwardReplicaGetRows(uint32_t workers,
                                                                  uint32_t hidden, uint32_t ffn, uint32_t matrix)
{
    if (!DEEPEP_MEGAMOE_W8A8_REPLICA_COALESCE || !UseForwardReplicaWindow(workers, hidden, ffn))
        return kForwardReplicaStripe;
    // Each W1 submit covers two projections. W2 may therefore coalesce
    // twice as many stripes. Every worker's rounded slice must fit.
    const uint64_t stripeBytes = uint64_t(kForwardReplicaStripe) * (matrix ? ffn : hidden);
    const uint64_t budget = uint64_t(workers) * kForwardReplicaGetBytes;
    if (matrix && 4U * stripeBytes <= budget) return 4U * kForwardReplicaStripe;
    return (2U * stripeBytes <= budget ? 2U : 1U) * kForwardReplicaStripe;
}

// In window mode a lane has at most one projection of one slot outstanding.
// Count unmerged stripes for the bound, including a partial prefix. Without
// the window, different slots and both projections can share the same SQ.
MEGAMOE_REPLICA_WINDOW_HD constexpr uint64_t ForwardReplicaOutstanding(uint32_t workers, uint32_t slots,
                                                                      uint32_t hidden, uint32_t ffn)
{
    const uint32_t w1 = 4U * (ffn / kForwardReplicaStripe);
    const uint32_t w2 = 2U * (hidden / kForwardReplicaStripe);
    if (slots && UseForwardReplicaWindow(workers, hidden, ffn)) return w1 > w2 ? w1 : w2;
    return uint64_t(slots) * (w1 + w2);
}

struct ForwardReplicaSegment {
    uint32_t offset;
    uint32_t bytes;
};

// All workers use the same submit range. Split data and scale independently
// on 32-byte boundaries, including when the worker count is not a power of two.
MEGAMOE_REPLICA_WINDOW_HD constexpr ForwardReplicaSegment ForwardReplicaSlice(uint32_t bytes, uint32_t worker,
                                                                             uint32_t workers)
{
    const uint32_t blocks = bytes / 32U;
    const uint32_t base = blocks / workers, extra = blocks % workers;
    return {(worker * base + (worker < extra ? worker : extra)) * 32U,
            (base + uint32_t(worker < extra)) * 32U};
}

// One AIC in one routed forward launch. W1 and W2 progress independently
// across waves. Key each by the physical slot used by MxReplica::Line,
// never by a rebased weight address or the owner expert ID.
struct ForwardReplicaPrefixes {
    uint32_t slot[2] = {UINT32_MAX, UINT32_MAX};
    uint32_t visible[2] = {};

    MEGAMOE_REPLICA_WINDOW_HD constexpr uint32_t Get(uint32_t matrix, uint32_t physicalSlot) const
    {
        return slot[matrix] == physicalSlot ? visible[matrix] : 0U;
    }

    // Only MxReplica::Wait can seed this state. It samples all producer
    // lines and executes a DSB before returning their common prefix.
    MEGAMOE_REPLICA_WINDOW_HD constexpr void Observe(uint32_t matrix, uint32_t physicalSlot, uint32_t prefix)
    {
        slot[matrix] = physicalSlot;
        visible[matrix] = prefix;
    }
};

// Enable same-node short-lookahead on multi-node 8-rank-per-node FlexBal launches
// (EP16/32/64/128, any 256-aligned H/F). Every weight QP uses identical cuts.
MEGAMOE_REPLICA_WINDOW_HD constexpr uint32_t ForwardReplicaShortNode(
    bool fused, uint32_t world, uint32_t rank, uint32_t ranksPerNode, uint32_t home,
    uint32_t slots, uint32_t hidden, uint32_t ffn)
{
    return fused && world >= 16U && ranksPerNode == 8U && home > 0U && slots == 2U * home &&
           hidden && ffn && !(hidden % 256U) && !(ffn % 256U) ? rank / ranksPerNode : UINT32_MAX;
}

// Private to one AIV1 weight QP. Only one (slot, projection) can be in
// flight. Its expert stays pinned until the last W2 stripe has retired.
struct ForwardReplicaWindow {
    uint32_t slot;
    int32_t expert = -1;
    uint32_t matrix = 0;
    uint32_t issued = 0;
    uint32_t published = 0;

    // Wait() checks all Cube lines. Cover the token-only lanes too when
    // there are fewer spare weight QPs than Cubes.
    template <class Publish>
    MEGAMOE_REPLICA_WINDOW_HD static inline void PublishLines(uint32_t worker, uint32_t workers,
                                                             uint32_t cubes, Publish publish)
    {
        for (uint32_t line = worker; line < cubes; line += workers) publish(line);
    }

    // Wave ranges are half-open. Ending at (slot, 0) does not consume slot.
    // Before Dispatch only append the currently needed projection's tail.
    // After Dispatch publish it, finish every other dependency of this wave,
    // then overlap one bounded lookahead with the next Dispatch. No weight
    // needed for Combine may still be outstanding at scratch slot reuse.
    template <class Lookup, class Submit, class Retire>
    MEGAMOE_REPLICA_WINDOW_HD inline void Advance(bool beforeDispatch, uint32_t endSlot, uint32_t endRow,
                                                  uint32_t slots, uint32_t ffn, uint32_t hidden,
                                                  Lookup lookup, Submit submit, Retire retire,
                                                  uint32_t shortNode = UINT32_MAX, uint32_t nodeExperts = 64U)
    {
        while (slot < slots) {
            if (expert < 0) {
                expert = lookup(slot);
                if (expert < 0) {
                    ++slot;
                    continue;
                }
            }
            const bool needed = slot < endSlot || (slot == endSlot && endRow != 0U);
            const uint32_t rows = matrix ? hidden : ffn;
            if (needed && issued < rows) {
                submit(slot, expert, matrix, issued, rows);
                issued = rows;
            }
            if (beforeDispatch) return;
            if (issued > published) {
                retire(slot, expert, matrix, published, issued);
                published = issued;
            }
            if (published == rows) {
                issued = published = 0;
                if (matrix) {
                    ++slot;
                    expert = -1;
                }
                matrix ^= 1U;
                continue;
            }

            // At H=2F, a W1 stripe includes Gate and Up, so two W1 stripes
            // and eight W2 stripes carry equal data and scale bytes.
            // Halve both lookahead payloads for a same-node owner. The
            // required tail above still completes in the consuming wave.
            const bool local = shortNode != UINT32_MAX && nodeExperts &&
                               static_cast<uint32_t>(expert) / nodeExperts == shortNode;
            const uint32_t step = (matrix ? 4U : 1U) * (local ? 1U : 2U) * kForwardReplicaStripe;
            const uint32_t end = rows - issued < step ? rows : issued + step;
            submit(slot, expert, matrix, issued, end);
            issued = end;
            return;
        }
    }
};

}  // namespace MegaMoeBalance

#undef MEGAMOE_REPLICA_WINDOW_HD
