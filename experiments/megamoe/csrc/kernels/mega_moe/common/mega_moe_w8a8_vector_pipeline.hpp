// Copyright (c) 2026, FlexBal contributors
#pragma once

#include <cstdint>

#ifndef DEEPEP_MEGAMOE_W8A8_OVERLAP_DP
#define DEEPEP_MEGAMOE_W8A8_OVERLAP_DP 1
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_GROUPED_DP
#define DEEPEP_MEGAMOE_W8A8_GROUPED_DP 1
#endif
#ifndef DEEPEP_MEGAMOE_W8A8_DZ_128
#define DEEPEP_MEGAMOE_W8A8_DZ_128 1
#endif

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_VECTOR_PIPE_HD __host_aicore__
#else
#define MEGAMOE_VECTOR_PIPE_HD
#endif

namespace MegaMoeTrainW8A8 {

struct DpUb {
    static constexpr uint32_t batch = 8;
    static constexpr uint32_t products = 4096;
    static constexpr uint32_t gate = 65536;
    // 96 KiB product bank (4 KiB..100 KiB) fits full 8-row batches up to F=3072
    // and 4-row batches up to F=6144; second bank ends at 196 KiB (< 204 KiB maps).
    static constexpr uint32_t alternate = 100 * 1024;
    static constexpr uint32_t maps = 128 * 1024;
    static constexpr uint32_t sums = 134144;
    static constexpr uint32_t compact = 135168;
    static constexpr uint32_t padded = 135680;
    static constexpr uint32_t slot = 512;
    static constexpr uint32_t sendShift = 76 * 1024;
    // Ping-pong the map and FP32 sum or BF16 cast together. The second padded
    // output shifts by the same amount inside its existing 512-byte slot.
    static constexpr uint32_t stageBytes = batch * 8 * sizeof(int32_t);
    static constexpr uint32_t end = padded + 2 * slot + sendShift;
};
static_assert(DpUb::products + 1792 * DpUb::batch * sizeof(float) <= DpUb::gate);
static_assert(DpUb::alternate + (DpUb::alternate - DpUb::products) <= DpUb::maps + DpUb::sendShift);
static_assert(DpUb::maps + 2 * DpUb::stageBytes <= DpUb::sums);
static_assert(DpUb::sums + DpUb::stageBytes + DpUb::batch * sizeof(float) <= DpUb::compact);
static_assert(32 * sizeof(uint16_t) <= DpUb::stageBytes);
static_assert(DpUb::compact + DpUb::stageBytes + 32 * sizeof(uint16_t) <= DpUb::padded);
static_assert(DpUb::stageBytes + DpUb::batch * 32 <= DpUb::slot);

// Cached F1792 products leave the Gate bank free for the next batch.
// The tail reduction shares two guarded stripe banks and a carry stack.
// Both product banks and the following map can be in flight on MTE2.
struct GroupedDpUb {
    static constexpr uint32_t alternate = DpUb::gate;
    static constexpr uint32_t scratch = alternate + (DpUb::gate - DpUb::products);
    static constexpr uint32_t maxTailBank = (DpUb::batch - 1U) * 896U * sizeof(float) + 256U;

    MEGAMOE_VECTOR_PIPE_HD static constexpr bool Supports(uint32_t width, uint32_t stripesPerGroup)
    {
        return DEEPEP_MEGAMOE_W8A8_GROUPED_DP &&
               (width == 128 || width == 256 || width == 448 || width == 896) && width * stripesPerGroup == 1792;
    }
};
static_assert(GroupedDpUb::scratch + 2U * GroupedDpUb::maxTailBank + 33U * 32U + 256U <=
              DpUb::maps + DpUb::sendShift);

// At a dX poll boundary neither input bank may hold a prefetched dP batch.
// Full-row local dX and the UDMA WQE scratch reuse those two banks.
struct DpWindow {
    static constexpr uint32_t batches = 4;
    uint32_t limit = batches;
    uint32_t remaining = batches;

    MEGAMOE_VECTOR_PIPE_HD constexpr DpWindow(uint32_t dpBatch = DpUb::batch)
        : limit(dpBatch == 4U ? 8U : batches), remaining(dpBatch == 4U ? 8U : batches) {}

    MEGAMOE_VECTOR_PIPE_HD constexpr bool PollAfterBatch(bool hasNext)
    {
        if (!hasNext || --remaining) return false;
        remaining = limit;
        return true;
    }
};

// Each slot is a distinct (peer, QP) completion domain on one AIV1.
// Change the number of live peers, never the aggregate per-lane budget.
struct FlexDxPeers {
    static constexpr uint32_t normal = 4U, wide = 8U;
    static constexpr uint32_t normalRows = 32U, wideRows = 16U;
    static_assert(normal * normalRows == wide * wideRows);
    static_assert(256U / 32U <= wideRows);
    MEGAMOE_VECTOR_PIPE_HD static constexpr uint32_t Limit(uint32_t peers)
    {
        return peers == wide ? wideRows : normalRows;
    }
    // A vacant slot before a matching peer must not split its completion.
    // Return peers only for a fully occupied table without a match.
    template <class Window>
    MEGAMOE_VECTOR_PIPE_HD static constexpr uint32_t Find(const Window* slots, uint32_t peers, uint32_t target)
    {
        uint32_t free = peers;
        for (uint32_t i = 0; i < peers; ++i) {
            if (slots[i].peer == static_cast<int32_t>(target)) return i;
            if (slots[i].peer < 0 && free == peers) free = i;
        }
        return free;
    }
    MEGAMOE_VECTOR_PIPE_HD static constexpr uint32_t Evict(uint32_t& victim, uint32_t peers)
    {
        static_assert(!(normal & (normal - 1U)) && !(wide & (wide - 1U)));
        const uint32_t slot = victim;
        victim = (victim + 1U) & (peers - 1U);
        return slot;
    }
};

// A private four-group window in the existing staggered send order. A
// hole stays live until FIX completes. Advancing past the last group also
// retires every lookahead bit, so the next expert starts with an empty mask.
struct FlexDxWindow {
    static constexpr uint32_t depth = 4;
    uint32_t sent = 0;
    // Every AIV1 visits the same experts, but can retire different ready
    // tiles first. Rotate complete 256-row tiles by physical tile id, never
    // by a lane's issue order. A team always owns complete QP quartets.
    static constexpr uint32_t teamSize = 8U;
    static constexpr uint32_t teams = 4U;
    static constexpr uint32_t pairTeamSize = teamSize * teams / 2U;
    static constexpr uint32_t pairRows = 256U / pairTeamSize;
    static_assert(pairRows <= FlexDxPeers::wideRows);
    // rowBits is the bitwise OR of the local physical slot lengths. A full
    // turn assigns one 256-row tile to every team, including across holes.
    MEGAMOE_VECTOR_PIPE_HD static constexpr bool CanUseTeams(uint32_t rowBits, bool wide)
    {
        return !wide && rowBits != 0U && rowBits % (teams * 256U) == 0U;
    }
    uint32_t fullBefore = 0;
    MEGAMOE_VECTOR_PIPE_HD constexpr void FinishExpert(uint32_t rows) { fullBefore += rows / 256U; }
    template <uint32_t Size = teamSize>
    MEGAMOE_VECTOR_PIPE_HD constexpr uint32_t TeamWorker(uint32_t tile, uint32_t worker) const
    {
        static_assert(Size == teamSize || Size == pairTeamSize);
        constexpr uint32_t count = teams * teamSize / Size;
        // GetBalancedTokenRange returns an empty range for non-members.
        return worker / Size == (fullBefore + tile) % count ? worker % Size : Size;
    }
    MEGAMOE_VECTOR_PIPE_HD constexpr bool Done(uint32_t delta) const { return sent & (1U << delta); }
    MEGAMOE_VECTOR_PIPE_HD constexpr void Retire(uint32_t& head, uint32_t delta)
    {
        sent |= 1U << delta;
        while (sent & 1U) {
            sent >>= 1U;
            ++head;
        }
    }

    MEGAMOE_VECTOR_PIPE_HD static constexpr uint32_t Tile(uint32_t sequence, uint32_t count,
                                                          uint32_t rank, bool hot)
    {
        if (hot || count <= 1U) return sequence;
        const uint32_t stagger = sequence / 2U + (sequence & 1U) * ((count + 1U) / 2U);
        const uint32_t tile = stagger + rank % count;
        return tile >= count ? tile - count : tile;
    }
};

// One private cursor per dP sender. Each page is a complete dX polling
// interval of the original striped eight-row batches. Guests are visited
// first. The mixed page at the physical split is always left to the tail.
struct FlexDpPages {
    static constexpr uint32_t workers = 32U;
    static constexpr uint32_t rows = DpWindow::batches * workers * DpUb::batch;
    uint32_t homeNext = 0, guestFirst = 0, guestNext = 0;

    MEGAMOE_VECTOR_PIPE_HD constexpr void Init(uint32_t homeRows)
    {
        guestFirst = guestNext = (homeRows + rows - 1U) / rows * rows;
    }

    MEGAMOE_VECTOR_PIPE_HD constexpr uint32_t Candidate(uint32_t homeRows, uint32_t total) const
    {
        if (guestNext + rows <= total) return guestNext;
        if (homeNext + rows <= homeRows) return homeNext;
        return UINT32_MAX;
    }

    MEGAMOE_VECTOR_PIPE_HD constexpr void Commit(uint32_t first)
    {
        if (first >= guestFirst) guestNext += rows;
        else homeNext += rows;
    }

    // AIV0 takes a prefix of the guest-then-home page stream. Publish
    // its length plus one (zero means pending) after both stores retire.
    // The partner alone owns the rest, including any mixed and short page.
    MEGAMOE_VECTOR_PIPE_HD constexpr uint32_t Release() const
    {
        return 1U + (guestNext - guestFirst + homeNext) / rows;
    }

    MEGAMOE_VECTOR_PIPE_HD constexpr void Resume(uint32_t homeRows, uint32_t total, uint32_t release)
    {
        Init(homeRows);
        const uint32_t guests = total > guestFirst ? (total - guestFirst) / rows : 0U;
        const uint32_t done = release - 1U;
        const uint32_t taken = done < guests ? done : guests;
        guestNext += taken * rows;
        homeNext = (done - taken) * rows;
    }

    // Input is a page boundary or the next lane-owned batch. When crossing
    // the completed guest interval preserve the worker's within-page offset.
    MEGAMOE_VECTOR_PIPE_HD constexpr uint32_t TailRow(uint32_t row) const
    {
        if (row < homeNext) row = homeNext;
        if (row >= guestFirst && row < guestNext) row += guestNext - guestFirst;
        return row;
    }
};
static_assert(FlexDpPages::rows == 1024U);

// AIV1 cannot finish dP before all producers publish the final DZ_DONE.
// On light owners, reserve a heavy suffix of the home gradients for that
// publication. Guests run first or are empty. Never delay a second shared
// home or a long contributor chain in order to advance this fence.
struct OwnerGradTail {
    // The owner interval is [0, homes), followed by an equally sized guest interval.
    // Freeze the dP prefix before either of the last two populated homes.
    // UINT32_MAX keeps the all-empty case distinct from the first guest.
    MEGAMOE_VECTOR_PIPE_HD static constexpr uint32_t Handoff(uint32_t homes, const uint32_t* offsets)
    {
        uint32_t first = UINT32_MAX;
        for (uint32_t end = homes; end; --end) {
            if (offsets[end] == offsets[end - 1U]) continue;
            if (first != UINT32_MAX) return end - 1U;
            first = end - 1U;
        }
        return first;
    }
    // Move at most one local X transpose from the SUM lane to the sender.
    // Guests also consume its replay and dX budget. Charge their combined
    // rows to the sender before comparing with a typical home. Never make a
    // shared dW1, or the only remaining home, depend on this extra work.
    MEGAMOE_VECTOR_PIPE_HD static constexpr uint32_t TailX(uint32_t homes, const uint32_t* offsets, uint32_t total,
                                                           uint32_t sharedHomes)
    {
        if (!sharedHomes) return UINT32_MAX;
        const uint32_t e = Handoff(homes, offsets);
        if (e == UINT32_MAX || offsets[e + 1U] == offsets[homes] || (sharedHomes & (1U << e)))
            return UINT32_MAX;
        const uint32_t rows = offsets[e + 1U] - offsets[e];
        // The sender starts X only after its last gradient and dY. A long
        // following expert can make this later than the original X release.
        const uint32_t last = offsets[homes] - offsets[e + 1U];
        const uint64_t guest = total - offsets[homes];
        return rows >= 4096U && rows >= 2ULL * last &&
               2ULL * homes * rows >= 3ULL * (offsets[homes] + homes * guest)
                   ? e : UINT32_MAX;
    }
    MEGAMOE_VECTOR_PIPE_HD static constexpr bool Protect(uint32_t homes, uint32_t expert, uint32_t first)
    {
        return expert >= first && expert < homes;
    }
    // At the frozen dP boundary only the last nonempty home remains.
    // Long dZ tails must not detour through every live reduction queue.
    MEGAMOE_VECTOR_PIPE_HD static constexpr bool ProtectLast(uint32_t shared, uint32_t rows,
                                                            uint32_t columns, uint32_t workers)
    {
        const uint32_t tiles = ((rows + 255U) / 256U) * columns;
        return (shared & (shared - 1U)) != 0U && tiles >= 2U * workers;
    }
    MEGAMOE_VECTOR_PIPE_HD static constexpr uint32_t First(uint32_t homes, const uint32_t* offsets, uint32_t sharedHomes,
                                                          uint32_t replicas, uint32_t columns)
    {
        if (!sharedHomes || (sharedHomes & (sharedHomes - 1U)) || !replicas || replicas > 2U) return homes;
        uint32_t first = homes, active = 0, tail = 0, tiles = 0;
        for (uint32_t end = homes; end; --end) {
            const uint32_t rows = offsets[end] - offsets[end - 1U];
            if (!rows) continue;
            // ForEachDhpRow distributes one 256-row tile per column across
            // the Cube groups. Include the partial row tile in the estimate.
            tiles += (rows + 255U) / 256U;
            if (++active <= 2U) {
                first = end - 1U;
                tail = tiles;
            }
        }
        // More work than two average nonempty homes and at least two
        // rounds of gradient tiles. Tiny or balanced tails keep draining.
        return tail * active > 2U * tiles && tail * columns >= 2U * FlexDpPages::workers ? first : homes;
    }
};

// Mirrored AIV1 workers exchange one immutable word each. Zero means busy,
// one means finished, and a larger value gives the first delegated row + 2.
// Delegate only after seeing the peer's finished word. A guest prefix skips
// whole pages (four strides), so the two alternating tails never intersect.
struct OwnerDpTail {
    static constexpr uint32_t finished = 1U, bias = 2U;
    static constexpr uint32_t step = FlexDpPages::workers * DpUb::batch;
    // Upper G2_SEQUENCE slot 2 changes from request to AIV1's final
    // committed prefix when AIV0 publishes slot 3 without a request.
    MEGAMOE_VECTOR_PIPE_HD static constexpr uint32_t PrefixSlot(bool handoff)
    {
        return handoff ? 2U : 3U;
    }
    uint32_t stride = step;
    uint32_t assistFirst = UINT32_MAX, probes = 0;
    bool donated = false;

    MEGAMOE_VECTOR_PIPE_HD static constexpr uint32_t Peer(uint32_t worker)
    {
        return FlexDpPages::workers - 1U - worker;
    }
    MEGAMOE_VECTOR_PIPE_HD constexpr void SetBatch(uint32_t dpBatch)
    {
        stride = FlexDpPages::workers * (dpBatch ? dpBatch : DpUb::batch);
    }
    MEGAMOE_VECTOR_PIPE_HD constexpr bool Probe(uint32_t next, uint32_t rows)
    {
        return !donated && assistFirst == UINT32_MAX && next + 7U * stride < rows && (probes++ & 3U) == 0U;
    }
    MEGAMOE_VECTOR_PIPE_HD constexpr uint32_t Give(uint32_t next, const FlexDpPages& pages)
    {
        donated = true;
        return pages.TailRow(next + stride);
    }
};
static_assert(FlexDpPages::rows % (2U * OwnerDpTail::step) == 0);

MEGAMOE_VECTOR_PIPE_HD constexpr bool FullDzTokenTile(uint32_t rows, uint32_t columns)
{
    return DEEPEP_MEGAMOE_W8A8_DZ_128 && rows == 128 && columns == 256;
}

// A band never spans the Gate / Up boundary. The combined stream uses
// the same source offsets and the same column-major destination as two
// independent streams, including when the last band is short.
struct DzTokenBand {
    bool up;
    uint32_t column;
    MEGAMOE_VECTOR_PIPE_HD constexpr DzTokenBand(uint32_t firstPlane, uint32_t part, uint32_t bands)
        : up(firstPlane != 0U || part >= bands), column((part >= bands ? part - bands : part) * 128U) {}
    MEGAMOE_VECTOR_PIPE_HD constexpr uint64_t Offset(uint32_t feature, uint32_t ffn, uint32_t pitch,
                                                     uint32_t row) const
    {
        return uint64_t(feature + (up ? ffn : 0U) + column) * pitch + row;
    }
};

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_VECTOR_PIPE_HD
