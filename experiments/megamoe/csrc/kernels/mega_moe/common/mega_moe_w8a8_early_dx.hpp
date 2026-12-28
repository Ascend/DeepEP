// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_EARLY_DX_HD __host_aicore__
#else
#define MEGAMOE_EARLY_DX_HD
#endif

namespace MegaMoeTrainW8A8 {

constexpr uint32_t kEarlyDxRow = 256;
constexpr uint32_t kEarlyDxDzWord = 3;

// Shifted dY starts exactly at dX group freeDxTiles. After consuming R
// source rows, the first unread byte is at least R*H bytes from that base:
// packed pitch >= H, or planar scales start at rows*H. Hence R/512 whole
// BF16 dX groups can overwrite that prefix. Never count padding as input.
struct HotDyReads {
    static constexpr uint32_t rowsPerMark = 4096U;
    static constexpr uint32_t groupsPerMark = rowsPerMark / (2U * kEarlyDxRow);

    MEGAMOE_EARLY_DX_HD static constexpr uint32_t Marks(uint32_t rows, uint32_t hidden, uint32_t pitch)
    {
        if (rows < 2U * rowsPerMark || !hidden || hidden % 256U ||
            (pitch && pitch < hidden + hidden / 32U)) return 0;
        const uint32_t marks = (rows - 1U) / rowsPerMark;
        return marks < 64U ? marks : 63U;  // D_WGRAD_READY[0] remains the aggregate.
    }

    MEGAMOE_EARLY_DX_HD static constexpr uint32_t Required(uint32_t group, uint32_t freeGroups)
    {
        return group < freeGroups ? 0U : (group - freeGroups) / groupsPerMark + 1U;
    }
};

// packedY reserves capacity BF16 rows. Keep all live dX rows at their original
// addresses. Use only the unused tail for immutable feature dY + its MX scales.
// A spare 512 bytes per slot absorbs alignment even for odd expert sizes.
struct SplitDyLayout {
    static constexpr uint32_t kAlignment = 512U;
    uint32_t single = UINT32_MAX;
    bool all = false;
    uint32_t rowBytes = 0;

    MEGAMOE_EARLY_DX_HD static constexpr uint64_t Bytes(uint32_t rows, uint32_t hidden, uint32_t pitch = 0)
    {
        return uint64_t(rows) * (pitch ? pitch : hidden + hidden / 32U);
    }

    MEGAMOE_EARLY_DX_HD constexpr void Plan(uint32_t capacity, uint32_t live, uint32_t hidden,
                                            uint32_t slots, uint32_t largest, uint32_t largestRows,
                                            uint32_t pitch = 0)
    {
        rowBytes = pitch;
        single = UINT32_MAX;
        all = false;
        if (!live || live >= capacity || !hidden || hidden % 256U) return;
        const uint64_t spare = uint64_t(capacity - live) * hidden * 2U;
        all = Bytes(live, hidden, rowBytes) + uint64_t(slots) * kAlignment <= spare;
        if (!all && largest < slots && largestRows && Bytes(largestRows, hidden, rowBytes) <= spare)
            single = largest;
    }

    MEGAMOE_EARLY_DX_HD constexpr bool Contains(uint32_t slot) const { return all || single == slot; }

    MEGAMOE_EARLY_DX_HD constexpr uint64_t Offset(uint32_t live, uint32_t hidden, uint32_t slot,
                                                  uint32_t begin) const
    {
        const uint64_t tail = uint64_t(live) * hidden * 2U;
        return tail + (all ? (Bytes(begin, hidden, rowBytes) / kAlignment + slot) * kAlignment : 0U);
    }
};

MEGAMOE_EARLY_DX_HD constexpr bool EarlyDxAliasFree(uint32_t rows, uint32_t hidden, uint32_t rowGroup,
                                                    uint32_t rowBytes = 0)
{
    const uint64_t firstRow = uint64_t(rowGroup) * kEarlyDxRow;
    // The expert's H-axis dY bytes and scale both precede this output span.
    return firstRow < rows && firstRow * hidden * 2 >= SplitDyLayout::Bytes(rows, hidden, rowBytes);
}

MEGAMOE_EARLY_DX_HD constexpr uint32_t EarlyDxDzRequired(uint32_t validRows, uint32_t stripes)
{
    return validRows * stripes;
}

// Each stripe is partitioned across all copy workers. A prefix never
// advances on a single lane's completion, even on short guest slots.
template <typename Reader>
MEGAMOE_EARLY_DX_HD constexpr uint32_t CommonW1Prefix(uint32_t known, uint32_t total, uint32_t workers, Reader read)
{
    uint32_t prefix = total;
    for (uint32_t w = 0; w < workers; ++w) {
        const int32_t done = read(w);
        if (done <= static_cast<int32_t>(known)) return known;
        if (uint32_t(done) < prefix) prefix = uint32_t(done);
    }
    return prefix;
}

// A shifted hot home has a disjoint prefix. All other experts have
// feature dY and scale at the start, followed by a disjoint suffix.
MEGAMOE_EARLY_DX_HD constexpr bool FlexDxAliasFree(uint32_t rows, uint32_t hidden, uint32_t group,
                                                   uint32_t shiftedGroups, uint32_t rowBytes = 0)
{
    return shiftedGroups ? group < shiftedGroups : EarlyDxAliasFree(rows, hidden, group, rowBytes);
}

struct EarlyDxCursor {
    uint32_t next = 0;
    uint32_t retired = 0;

    // Bits name this Cube's jobs relative to next, never global job numbers.
    // Only skip permanently ineligible jobs. A temporarily unready head must
    // remain visible to both the next probe and the ordinary dX drain.
    template <typename Eligible, typename Ready>
    MEGAMOE_EARLY_DX_HD constexpr uint32_t Find(uint32_t end, uint32_t step, uint32_t window,
                                                Eligible eligible, Ready ready)
    {
        while (next < end && ((retired & 1U) || !eligible(next))) {
            next += step;
            retired >>= 1U;
        }
        for (uint32_t i = 0, job = next; i < window && i < 32U && job < end; ++i, job += step) {
            if (!(retired & (1U << i)) && (!i || eligible(job)) && ready(job)) return job;
        }
        return UINT32_MAX;
    }

    MEGAMOE_EARLY_DX_HD constexpr void Retire(uint32_t job, uint32_t step)
    {
        retired |= 1U << ((job - next) / step);
        while (retired & 1U) {
            next += step;
            retired >>= 1U;
        }
    }

    template <typename Eligible>
    MEGAMOE_EARLY_DX_HD constexpr void Seek(uint32_t end, uint32_t step, Eligible eligible)
    {
        while (next < end && !eligible(next)) next += step;
    }

    MEGAMOE_EARLY_DX_HD constexpr bool Finished(uint32_t job, bool eligible, uint32_t step = 1U) const
    {
        if (!eligible) return false;
        if (job < next) return true;
        const uint32_t index = (job - next) / step;
        return index < 32U && (retired & (1U << index));
    }
};

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_EARLY_DX_HD
