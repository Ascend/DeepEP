// Copyright (c) 2026, Lu Lu
// Modified by xixing 2026

#pragma once
#include "csrc/kernels/common/mega_moe_wave_math.hpp"

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_BWD_WAVE_HD __host_aicore__
#else
#define MEGAMOE_BWD_WAVE_HD
#endif

namespace MegaMoeBF16Impl {
// P1 borrows a prefix of each core's P2 dW2 work. Only nonempty experts
// advance the round-robin start, by one full output grid regardless of K.
struct Dw2TilePlan {
    static constexpr uint32_t tileM = 256, tileN = 256;
    uint32_t total;

    MEGAMOE_BWD_WAVE_HD constexpr Dw2TilePlan(uint32_t m, uint32_t n)
        : total(((m + tileM - 1) / tileM) * ((n + tileN - 1) / tileN))
    {
    }

    MEGAMOE_BWD_WAVE_HD static constexpr uint32_t First(uint32_t core, uint32_t start, uint32_t cores)
    {
        return (core < start ? core + cores : core) - start;
    }

    MEGAMOE_BWD_WAVE_HD constexpr uint32_t Owned(uint32_t core, uint32_t start, uint32_t cores) const
    {
        const uint32_t first = First(core, start, cores);
        return first < total ? 1 + (total - 1 - first) / cores : 0;
    }

    MEGAMOE_BWD_WAVE_HD constexpr uint32_t NextStart(uint32_t start, uint32_t cores) const
    {
        return (start + total) % cores;
    }
};

// Rank nonempty experts by their padded reduction length, breaking ties
// by physical slot. Assign consecutive output remainders to consecutive
// cores. Each packed byte is a starting core, never a split of the K axis.
MEGAMOE_BWD_WAVE_HD inline uint32_t WeightTailStarts(const uint32_t* lengths, uint32_t count, uint32_t expert,
                                                    uint32_t dw1Tiles, uint32_t dw2Tiles, uint32_t cores)
{
    uint32_t position = 0;
    for (uint32_t i = 0; i < count; ++i) {
        position += lengths[i] > lengths[expert] || (lengths[i] == lengths[expert] && i < expert);
    }
    const uint32_t tail2 = dw2Tiles % cores;
    const uint32_t start2 = position * (dw1Tiles % cores + tail2) % cores;
    const uint32_t start1 = (start2 + tail2) % cores;
    return (start2 << 8U) | start1;
}

// Track capacity-clipped rows and the ordinal of each nonempty expert in group-list order.
struct PreparedExpertCursor {
    int64_t previousGroupEnd = 0;
    uint64_t consumedRows = 0;
    uint32_t nextOrdinal = 0;
    MEGAMOE_BWD_WAVE_HD inline bool Next(int32_t value, uint32_t listType, uint64_t capacity, uint32_t& rows,
                                         uint32_t& ordinal)
    {
        const int64_t routed = listType == 0 ? static_cast<int64_t>(value) - previousGroupEnd : value;
        if (listType == 0) previousGroupEnd = value;
        rows = 0;
        if (routed <= 0 || consumedRows >= capacity) return false;
        const uint64_t available = capacity - consumedRows, positive = static_cast<uint64_t>(routed);
        rows = static_cast<uint32_t>(positive < available ? positive : available);
        ordinal = nextOrdinal++;
        consumedRows += rows;
        return true;
    }
};

// Split a canonical expert-local interval at source-rank boundaries. The
// destination is the original row index even when a wave visits this tile early.
template <class Prefix, class Copy>
MEGAMOE_BWD_WAVE_HD inline void VisitCanonicalPeerRows(const Prefix& prefix, uint32_t sources, uint32_t experts,
                                                       uint32_t expert, uint32_t row, uint32_t end, Copy copy)
{
    if (row >= end) return;
    uint32_t lo = 0, hi = sources;
    uint32_t before = 0, after = 0;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        const uint32_t split = prefix.Get(mid * experts + expert);
        if (split <= row) {
            before = split;
            lo = mid + 1;
        } else {
            after = split;
            hi = mid;
        }
    }
    // At convergence before and after are prefix[lo-1] and prefix[lo]
    // (if present). Use the probes already read by this immutable cursor.
    uint32_t begin = before;
    for (uint32_t peer = lo; row < end && peer < sources; ++peer) {
        const uint32_t next = (peer == lo) ? after : prefix.Get(peer * experts + expert);
        const uint32_t stop = next < end ? next : end;
        if (row < stop) {
            copy(peer, row - begin, row, stop - row);
            row = stop;
        }
        begin = next;
    }
}

}  // namespace MegaMoeBF16Impl

namespace MegaMoeImpl {
// Waves count complete expert-local M tiles. A short expert can finish in
// the same logical wave in which the next expert starts, with separate flags.
template <uint32_t TileRows>
struct StagedBackwardWavePlan {
    static constexpr uint32_t tileM = TileRows;
    uint32_t rows, tiles, groups, pivot, firstTile, cores;
    uint32_t chunkTiles, chunks, lastChunkTiles;
    bool allOwners;

    MEGAMOE_BWD_WAVE_HD constexpr StagedBackwardWavePlan(uint32_t m, uint32_t n, uint32_t workers, uint32_t sourceBegin,
                                                         uint32_t precedingTiles, uint32_t chunkSize = 1,
                                                         bool allCoreOwners = false)
        : rows(m),
          tiles(m / tileM + (m % tileM != 0)),
          groups(MegaMoeImpl::WaveGroups(workers, (uint64_t(n) + 255U) / 256U, 0, 2, false)),
          pivot(sourceBegin < m ? sourceBegin / tileM : 0),
          firstTile(precedingTiles),
          cores(workers),
          chunkTiles(chunkSize),
          chunks(chunkSize > 1 ? 1U + (tiles - 1U) / chunkSize : 1U),
          lastChunkTiles(chunkSize > 1 ? tiles - (chunks - 1U) * chunkSize : 0U),
          allOwners(allCoreOwners)
    {
    }

    // Size chunks from the longest capacity-clipped peer range to spread a wave
    // across sources. A unit chunk keeps sequential visits.
    template <class Prefix>
    MEGAMOE_BWD_WAVE_HD inline uint32_t SelectChunkTiles(const Prefix& prefix, uint32_t sources, uint32_t experts,
                                                         uint32_t expert, uint32_t ranksPerNode = 0) const
    {
        if (rows <= groups * tileM) return 1U;
        uint32_t begin = 0, maxRows = 0;
        // Use node-sized source ranges only for a multi-node EP group. The
        // canonical M tiles and their addresses are independent of visit order.
        const uint32_t stride =
            ranksPerNode > 0 && ranksPerNode < sources && sources % ranksPerNode == 0 ? ranksPerNode : 1U;
        for (uint32_t first = 0; first < sources && begin < rows; first += stride) {
            const uint32_t last = first + stride - 1;
            const uint32_t rawEnd = prefix.Get(last * experts + expert);
            const uint32_t end = rawEnd < rows ? rawEnd : rows;
            const uint32_t count = end - begin;
            if (count > maxRows) maxRows = count;
            begin = end;
        }
        const uint32_t size = maxRows / tileM + (maxRows % tileM != 0);
        return size < tiles ? size : 1U;
    }

    MEGAMOE_BWD_WAVE_HD inline uint32_t TileOffset(uint32_t visit) const
    {
        if (chunkTiles == 1U) return visit;
        // Visit the same tile offset in each chunk before advancing to the next offset.
        // Once the shorter last chunk is exhausted, only the preceding chunks participate.
        const uint32_t full = lastChunkTiles * chunks;
        if (visit < full) return (visit % chunks) * chunkTiles + visit / chunks;
        visit -= full;
        return (visit % (chunks - 1U)) * chunkTiles + lastChunkTiles + visit / (chunks - 1U);
    }

    MEGAMOE_BWD_WAVE_HD inline uint32_t SliceTiles(uint32_t begin) const
    {
        const uint32_t budget = groups - (firstTile + begin) % groups;
        return tiles - begin < budget ? tiles - begin : budget;
    }

    // Dispatch, dHp and SwiGLUGrad share the rotated visit order. The row
    // argument is the start of the canonical tile, before AIV subdivision.
    MEGAMOE_BWD_WAVE_HD inline uint32_t VisitOrdinal(uint32_t tile) const
    {
        const uint32_t offset = tile >= pivot ? tile - pivot : tiles - pivot + tile;
        uint32_t ordinal = offset;
        if (chunkTiles > 1U) {
            const uint32_t column = offset % chunkTiles;
            ordinal = column * chunks + offset / chunkTiles;
            if (column > lastChunkTiles) ordinal -= column - lastChunkTiles;
        }
        return ordinal;
    }

    MEGAMOE_BWD_WAVE_HD inline uint32_t WaveId(uint32_t row) const
    {
        return (firstTile + VisitOrdinal(row / tileM)) / groups;
    }

    // Sparse owners count completed rows. Dense owners count nonempty workers.
    MEGAMOE_BWD_WAVE_HD inline uint32_t ArrivalsForRow(uint32_t row) const
    {
        if (allOwners) return rows - row < tileM ? rows - row : tileM;
        const uint32_t ordinal = VisitOrdinal(row / tileM);
        const uint32_t wave = (firstTile + ordinal) / groups;
        const uint32_t begin = wave * groups > firstTile ? wave * groups - firstTile : 0U;
        const uint32_t count = SliceTiles(begin);
        const uint32_t slot = ordinal - begin;
        const uint32_t teams = count < cores ? count : cores;
        const uint32_t team = slot % teams;
        const uint32_t dmaOwners = 1U + (cores - 1U - team) / teams;
        const uint32_t extent = rows - row < tileM ? rows - row : tileM;
        return extent < dmaOwners ? extent : dmaOwners;
    }

    // Stripe the packed visit stream, not the source IDs. Carry the row phase
    // across experts using the existing exclusive offset. Each lane visits
    // only its own 128-row windows, even when the short tile is visited first.
    template <class Visit>
    MEGAMOE_BWD_WAVE_HD inline void ForEachDyStripe(uint32_t base, uint32_t lane, uint32_t lanes, Visit visit) const
    {
        static_assert(tileM == 256);
        constexpr uint32_t window = 128U;
        const uint32_t tail = rows % tileM;
        const uint32_t tailEnd = tail ? VisitOrdinal(tiles - 1U) * tileM + tail : rows;
        const uint32_t phase = base % window;
        const uint32_t shift = (base / window) % lanes;
        const uint32_t skip = (lane + lanes - shift) % lanes;
        for (uint32_t start = skip * window; start < rows + phase; start += lanes * window) {
            uint32_t pos = start ? start - phase : 0U;
            const uint32_t end = start + window - phase;
            while (pos < rows && pos < end) {
                const uint32_t padded = pos < tailEnd ? pos : pos + tileM - tail;
                const uint32_t row = ((pivot + TileOffset(padded / tileM)) % tiles) * tileM;
                const uint32_t first = row + padded % tileM;
                const uint32_t stop = rows - row < tileM ? rows : row + tileM;
                const uint32_t count = stop - first < end - pos ? stop - first : end - pos;
                visit(row, first, count);
                pos += count;
            }
        }
    }

    // Visit every tile in wave order on every core (for sparse peer-owned UDMA).
    template <class Visit>
    MEGAMOE_BWD_WAVE_HD inline void ForEachTile(Visit visit) const
    {
        for (uint32_t begin = 0; begin < tiles;) {
            const uint32_t count = SliceTiles(begin);
            for (uint32_t slot = 0; slot < count; ++slot) {
                const uint32_t tile = (pivot + TileOffset(begin + slot)) % tiles;
                const uint32_t row = tile * tileM;
                visit(row, rows - row < tileM ? rows - row : tileM);
            }
            begin += count;
        }
    }

    // Dispatch and SwiGLUGrad partition the canonical rows between AIVs.
    // Weighted Dispatch assigns contiguous logical lanes to each team.
    template <bool ContiguousLanes = false, class Visit>
    MEGAMOE_BWD_WAVE_HD inline void ForEach(uint32_t lane, Visit visit) const
    {
        for (uint32_t begin = 0; begin < tiles;) {
            const uint32_t count = SliceTiles(begin);
            const uint32_t teams = count < cores ? count : cores;
            uint32_t team = lane % teams;
            uint32_t member = lane / teams;
            if constexpr (ContiguousLanes) {
                const uint32_t base = cores / teams, extra = cores % teams;
                const uint32_t leadingLanes = extra * (base + 1U);
                if (lane < leadingLanes) {
                    team = lane / (base + 1U);
                    member = lane % (base + 1U);
                } else {
                    team = extra + (lane - leadingLanes) / base;
                    member = (lane - leadingLanes) % base;
                }
            }
            const uint32_t owners = 1U + (cores - 1U - team) / teams;
            for (uint32_t slot = team; slot < count; slot += teams) {
                const uint32_t tile = (pivot + TileOffset(begin + slot)) % tiles;
                const uint32_t row = tile * tileM;
                visit(row, rows - row < tileM ? rows - row : tileM, member, owners);
            }
            begin += count;
        }
    }

    // AICs rotate across all M/N tiles as in forward. Visit each owned M row
    // block once so Fixpipe completion can be published once per writer.
    template <class Visit>
    MEGAMOE_BWD_WAVE_HD inline void ForEachDhpRow(uint32_t lane, uint32_t columns, uint32_t startBlock,
                                                  Visit visit) const
    {
        for (uint32_t begin = 0; begin < tiles;) {
            const uint32_t count = SliceTiles(begin);
            const uint32_t teams = count < cores ? count : cores;
            const uint32_t tasks = count * columns;
            const uint32_t dmaBase = cores / teams, dmaExtra = cores % teams;
            uint32_t task = MegaMoeImpl::GetGmmFirstOwnedTile(lane, cores, startBlock);
            while (task < tasks) {
                const uint32_t slot = task / columns;
                const uint32_t firstCol = task % columns;
                const uint32_t row = ((pivot + TileOffset(begin + slot)) % tiles) * tileM;
                const uint32_t extent = rows - row < tileM ? rows - row : tileM;
                const uint32_t dmaOwners = dmaBase + (slot < dmaExtra);
                const uint32_t arrivals = allOwners ? extent : (extent < dmaOwners ? extent : dmaOwners);
                visit(row, extent, firstCol, arrivals);
                do {
                    task += cores;
                } while (task < (slot + 1U) * columns);
            }
            startBlock = MegaMoeImpl::GetGmmNextStartBlock(startBlock, tasks, cores);
            begin += count;
        }
    }

    template <class Visit>
    MEGAMOE_BWD_WAVE_HD inline void ForEachDhpRowWithNext(uint32_t lane, uint32_t columns, uint32_t startBlock,
                                                          Visit visit) const
    {
        for (uint32_t begin = 0; begin < tiles;) {
            const uint32_t count = SliceTiles(begin);
            const uint32_t teams = count < cores ? count : cores;
            const uint32_t tasks = count * columns;
            const uint32_t dmaBase = cores / teams, dmaExtra = cores % teams;
            const uint32_t nextStartBlock = MegaMoeImpl::GetGmmNextStartBlock(startBlock, tasks, cores);
            uint32_t task = MegaMoeImpl::GetGmmFirstOwnedTile(lane, cores, startBlock);
            while (task < tasks) {
                const uint32_t slot = task / columns;
                const uint32_t firstCol = task % columns;
                const uint32_t row = ((pivot + TileOffset(begin + slot)) % tiles) * tileM;
                const uint32_t extent = rows - row < tileM ? rows - row : tileM;
                const uint32_t dmaOwners = dmaBase + (slot < dmaExtra);
                uint32_t nextTask = task;
                do {
                    nextTask += cores;
                } while (nextTask < (slot + 1U) * columns);
                bool hasNext = false;
                uint32_t nextRow = 0U, nextCol = 0U;
                if (nextTask < tasks) {
                    const uint32_t nSlot = nextTask / columns;
                    nextCol = nextTask % columns;
                    nextRow = ((pivot + TileOffset(begin + nSlot)) % tiles) * tileM;
                    hasNext = true;
                } else if (begin + count < tiles) {
                    const uint32_t nCount = SliceTiles(begin + count);
                    const uint32_t nTask = MegaMoeImpl::GetGmmFirstOwnedTile(lane, cores, nextStartBlock);
                    if (nTask < nCount * columns) {
                        const uint32_t nSlot = nTask / columns;
                        nextCol = nTask % columns;
                        nextRow = ((pivot + TileOffset(begin + count + nSlot)) % tiles) * tileM;
                        hasNext = true;
                    }
                }
                const uint32_t arrivals = allOwners ? extent : (extent < dmaOwners ? extent : dmaOwners);
                visit(row, extent, firstCol, arrivals, hasNext, nextRow, nextCol);
                task = nextTask;
            }
            startBlock = nextStartBlock;
            begin += count;
        }
    }
};
}  // namespace MegaMoeImpl

namespace MegaMoeBF16Impl {
using BackwardWavePlan = MegaMoeImpl::StagedBackwardWavePlan<128>;
}  // namespace MegaMoeBF16Impl
#undef MEGAMOE_BWD_WAVE_HD
