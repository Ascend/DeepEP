// EP64 low-latency schedule for native optimized Wave plans.
// Projection tiling follows the DeepEP feat/ep64-ll-optimization study.
// See LICENSE for the DeepSeek MIT notice for adapted C310 primitives.
#pragma once
#include "../common/ll_window_layout.hpp"
#include "../../common/ascend_timer_v2.hpp"
#include <c_api/asc_simd.h>

namespace NativeWave::LL {
constexpr uint32_t Local = DEEPEP_LL_LOCAL;
constexpr bool Packed = DEEPEP_LL_PACKED;
constexpr uint32_t Capacity = 1544;  // ceil(64 * 1024 * 6 / 256) + expert tails
constexpr uint32_t Protocol = (15U << 20) + (128U << 10);
constexpr uint32_t Lines = Protocol + 8192;
// Four 128-byte sectors per completion group. Place stages that are
// 32 panels apart into distinct quarters of a sector, keeping the common
// case (up to 32 live panels) free of unrelated atomic updates.
constexpr uint32_t ProgressSlots = 4 * Capacity + 12;
constexpr uint32_t ProgressStripes = (ProgressSlots + 511U) / 512U;
constexpr uint32_t ProgressBytes = ProgressStripes * 128U * 512U;
static_assert(Lines + ProgressBytes <= Window::Results);
// The record pages have a fixed seven-expert pitch. The remainder before
// the two head pages fits a second private copy of the progress directory.
// WaveWindow zeroes both regions when the registration is created.
constexpr uint32_t Alternate = Window::Records + 2 * Window::RecordPage;
constexpr uint32_t AlternateLines = Alternate + (Lines - Protocol);
static_assert(!(Alternate & 511U));
static_assert(AlternateLines + ProgressBytes <= Window::Input - 2U * Window::Peers * 8U * sizeof(uint64_t));

// A published value always carries panels + 1 in bits [0,10].
// For seven single-row-per-source experts only, bit 31 selects a
// validated compact directory: base in [25,30], seven deltas in [11,24].
constexpr uint32_t ExtentMask = (1U << 11) - 1U;
constexpr uint32_t InlinePanels = 1U << 31;
static_assert(Capacity + 1 <= ExtentMask && Window::Peers == 64U);

__aicore__ inline uint32_t panelCount(uint32_t encoded)
{
    return (Local == 7 ? (encoded & ExtentMask) : encoded) - 1U;
}

__aicore__ inline uint32_t inlineRows(uint32_t encoded, uint32_t expert)
{
    return ((encoded >> 25) & 63U) + ((encoded >> (11U + 2U * expert)) & 3U);
}

struct Args {
    uint32_t bs, rank;
    float clamp;
    __gm__ uint64_t* peers;
    __gm__ uint8_t *window, *scratch, *x, *sx, *w1, *w2, *sw1, *sw2;
    __gm__ int16_t *s1, *s2, *ss1, *ss2;
    __gm__ int32_t *ids, *counts;
    __gm__ float* gates;
    __gm__ bfloat16_t* y;
    uint64_t channels;
    __gm__ int64_t* timer;
};

// Persistent owner words live outside the banked total and issue words.
// AIC takes its generation from its own AIV0, which retires after event 7.
__aicore__ inline __gm__ uint32_t* lifetime(const Args& a, uint32_t owner)
{
    return reinterpret_cast<__gm__ uint32_t*>(a.window + Protocol) + (40U + owner) * 16U;
}
static_assert(Protocol + (40U + 64U) * 64U <= Lines);

struct Tile {
    uint32_t block, column, expert, rows;
    bool shared, up;
};
struct Panel {
    uint32_t expert, first, rows;
};
enum Stage : uint32_t { Pulled, Up, Upper, Down, SharedUp, SharedUpper, SharedDown };

template<pipe_t Pipe>
__aicore__ inline void arrive(uint32_t sub, uint32_t id)
{
    asc_sync_intra_arrive(Pipe, (sub << 4U) | id);
}
template<pipe_t Pipe>
__aicore__ inline void take(uint32_t sub, uint32_t id)
{
    if ASCEND_IS_AIC {
        asc_sync_intra_wait(Pipe, (sub << 4U) | id);
    } else {
        asc_sync_intra_wait(Pipe, id);
    }
}
template<pipe_t From, pipe_t To>
__aicore__ inline void signal(uint32_t id)
{
    asc_sync_notify(From, To, static_cast<event_t>(id));
}
template<pipe_t From, pipe_t To>
__aicore__ inline void waitFlag(uint32_t id)
{
    asc_sync_wait(From, To, static_cast<event_t>(id));
}
template<pipe_t From, pipe_t To>
__aicore__ inline void fence(uint32_t id)
{
    signal<From, To>(id);
    waitFlag<From, To>(id);
}

// The input and result banks are registered with transport. Private GM stores
// one contiguous record per panel; no tensor is recycled while a peer reads it.
struct Flow {
    const Args& a;
    uint32_t core, epoch;
    static constexpr uint32_t Activation = Packed ? 2560 : 5120;
    static constexpr uint32_t Mid = Packed ? 1152 : 2304;
    static constexpr uint32_t PanelBytes = 256 * (Activation + 160 + Mid + 72 + 10240 + 8);
    __aicore__ inline __gm__ uint8_t* sharedBase(uint32_t block) const
    {
        return a.scratch + (512U << 10) + block * 256 * (2304 + 72 + 10240);
    }
    __aicore__ inline __gm__ uint8_t* routedBase(uint32_t block) const
    {
        return a.scratch + (16U << 20) + static_cast<uint64_t>(block) * PanelBytes;
    }
    __aicore__ inline __gm__ uint8_t* input(bool shared, bool up, uint32_t block) const
    {
        if (shared) return up ? a.x + block * 256 * 5120 : sharedBase(block);
        return routedBase(block) + (up ? 0 : 256 * (Activation + 160));
    }
    __aicore__ inline __gm__ uint8_t* scales(bool shared, bool up, uint32_t block) const
    {
        if (shared) return up ? a.sx + block * 256 * 160 : sharedBase(block) + 256 * 2304;
        return routedBase(block) + 256 * (up ? Activation : Activation + 160 + Mid);
    }
    __aicore__ inline __gm__ bfloat16_t* output(bool shared, uint32_t block) const
    {
        auto* addr = shared ? sharedBase(block) + 256 * (2304 + 72)
                            : routedBase(block) + 256 * (Activation + 160 + Mid + 72);
        return reinterpret_cast<__gm__ bfloat16_t*>(addr);
    }
    __aicore__ inline __gm__ float* weights(uint32_t block) const
    {
        return reinterpret_cast<__gm__ float*>(routedBase(block) + PanelBytes - 2048);
    }
    __aicore__ inline __gm__ uint32_t* routes(uint32_t block) const
    {
        return reinterpret_cast<__gm__ uint32_t*>(routedBase(block) + PanelBytes - 1024);
    }
    // A long seven-expert wave has eight rows or fewer per owner.
    // Group four consecutive panels of that owner's tags in one sector.
    // The sparse/skew overflow keeps the original per-panel storage.
    static constexpr uint32_t StripeStep = 5;
    static constexpr uint32_t BookOffset = 64U << 10, BookPanels = 64U;
    static_assert(32768U + Local * 64U * sizeof(uint32_t) <= BookOffset);
    static_assert(BookOffset + BookPanels * 1024U <= (512U << 10));
    __aicore__ inline bool booked(uint32_t block) const
    {
        return Local == 7 && !Packed && a.bs > 512U && block < BookPanels;
    }
    __aicore__ inline __gm__ uint32_t* returnTag(uint32_t block, uint32_t row) const
    {
        if (!booked(block)) return routes(block) + row;
        // Undo Sender's rotation. The rank-dependent phase is constant
        // within this rank, so it need not be part of the address.
        const uint32_t slot = (row - StripeStep * block) & 31U;
        auto* book = reinterpret_cast<__gm__ uint32_t*>(a.scratch + BookOffset);
        return book + (block >> 2U) * 1024U + slot * 32U + (block & 3U) * 8U + (row >> 5U);
    }
    __aicore__ inline __gm__ Panel* panels() const
    {
        return reinterpret_cast<__gm__ Panel*>(a.scratch);
    }
    __aicore__ inline __gm__ uint32_t* prefix(uint32_t expert) const
    {
        return reinterpret_cast<__gm__ uint32_t*>(a.scratch + 32768) + expert * 64;
    }
    __aicore__ inline __gm__ uint32_t* total() const
    {
        return reinterpret_cast<__gm__ uint32_t*>(a.window + ((epoch & 1U) ? Protocol : Alternate));
    }
    __aicore__ inline __gm__ uint32_t* issued() const
    {
        return total() + 16 * (1 + core);
    }
    __aicore__ inline __gm__ uint32_t* counter(uint32_t slot) const
    {
        const uint32_t group = (slot & 127U) + ((slot >> 9) << 7);
        const uint32_t quarter = (slot >> 7) & 3U;
        const uint32_t arena = (epoch & 1U) ? Lines : AlternateLines;
        return reinterpret_cast<__gm__ uint32_t*>(a.window + arena + 512U * group + 32U * quarter);
    }
    __aicore__ inline __gm__ uint32_t* first(uint32_t phase, uint32_t block) const
    {
        const uint32_t slot = phase < SharedUp ? 4 * block + phase : 4 * Capacity + 3 * block + phase - SharedUp;
        return counter(slot);
    }
    __aicore__ inline __gm__ uint32_t* line(uint32_t phase, uint32_t block) const
    {
        return first(phase, block) + 32U * (core & 3U);
    }
    __aicore__ inline void mark(uint32_t phase, uint32_t block, uint32_t amount = 1) const
    {
        asc_atomic_add(line(phase, block), amount);
    }
    __aicore__ inline bool ready(uint32_t phase, uint32_t block, uint32_t expect) const
    {
        auto* p = first(phase, block);
        const uint32_t a = asc_load_dev(p), b = asc_load_dev(p + 32);
        const uint32_t c = asc_load_dev(p + 64), d = asc_load_dev(p + 96);
        return (a + b) + (c + d) >= expect;
    }
    __aicore__ inline void wait(uint32_t phase, uint32_t block, uint32_t expect) const
    {
        while (!ready(phase, block, expect)) {
            const auto t = asc_get_system_cycle();
            while (asc_get_system_cycle() - t < 64U) {}
        }
        asc_sync_data_barrier(DSB_DDR);
    }
};

// Each locality domain owns half the columns. The cursors count issued
// columns in that domain, even when a particular core skips the final tile.
struct Schedule {
    uint32_t head = 0, up = 0, down = 0, tail = 0;
    uint32_t encoded = 0;
    bool done = false;

    __aicore__ inline bool tryNext(const Flow& f, Tile& out)
    {
        const uint32_t groups = (f.a.bs + 255U) >> 8;
        const uint32_t sharedUp = 9 * groups;
        for (;;) {
            uint32_t base, count, origin, step = 16;
            bool shared, first;
            if (head < sharedUp) {
                shared = first = true;
                count = sharedUp;
                base = head;
                head += step;
                origin = 0;
            } else {
                if (!encoded) {
                    encoded = asc_load_dev(f.total());
                    if (!encoded) return false;
                    asc_sync_data_barrier(DSB_DDR);
                }
                const uint32_t blocks = panelCount(encoded);
                const uint32_t upEnd = blocks * 9U, downEnd = blocks * 10U;
                const bool shortTail = !Packed && Local == 6 && blocks == 6 && groups == 1;
                const uint32_t last = down + 16 < downEnd ? down + 16 : downEnd;
                // Short seven-expert batches release the first down turn
                // after two up turns. Keep two panels in reserve for long
                // waves, including startup, to cover activation backpressure.
                const uint32_t slack = Local == 7 && f.a.bs <= 128 ? 1U : 2U;
                // During drain, a partial final up turn can hold a complete
                // down panel behind its slowest activation. Advance it while
                // at most five down turns are still available to hide FIX.
                const bool drainUp = !Packed && groups >= 4U && blocks >= 16U &&
                                     up + step >= upEnd && down + 5U * step >= downEnd;
                if (up < upEnd && (drainUp || down >= downEnd || up < 9U * (slack + (last + 9U) / 10U))) {
                    first = true;
                    shared = false;
                    count = upEnd;
                    base = up;
                    up += step;
                    origin = sharedUp;
                } else if (down < downEnd) {
                    shared = first = false;
                    count = downEnd;
                    base = down;
                    if (shortTail && down >= 48U) step = 10;
                    down += step;
                    origin = sharedUp + upEnd;
                } else if (tail < groups * 10U) {
                    first = false;
                    shared = true;
                    base = tail;
                    tail += step;
                    origin = sharedUp + upEnd + (shortTail ? 0 : downEnd);
                    count = groups * 10U;
                } else {
                    done = true;
                    return false;
                }
            }
            const uint32_t lane = (f.core - origin) & 15U;
            const uint32_t i = lane + base;
            if (lane >= step || i >= count) continue;
            const uint32_t width = first ? 9 : 10;
            const uint32_t m = i / width;
            const uint32_t n = (f.core >> 4) * width + i % width;
            if (shared) {
                const uint32_t left = f.a.bs - m * 256U;
                out = {m, n, 0, left < 256U ? left : 256U, true, first};
            } else if (Local == 7 && (encoded & InlinePanels)) {
                out = {m, n, m, inlineRows(encoded, m), false, first};
            } else {
                auto* p = f.panels() + m;
                out = {m, n, asc_load_dev(&p->expert), asc_load_dev(&p->rows), false, first};
            }
            return true;
        }
    }

    __aicore__ inline bool next(const Flow& f, Tile& out)
    {
        while (!done) {
            if (tryNext(f, out)) return true;
        }
        return false;
    }
};

enum Event : uint32_t { Metadata, Pull, Push, Finalize, Reduce, SharedG1, SharedG2, G1, G2, WaitG1, WaitG2,
                        Expand, Activate, Lifetime, EventCount };

// The public timer uses an AIC, AIV0, AIV1 triplet per matrix core.
// Keep one interval list per event. The normal launch eliminates all writes.
template<bool Trace>
struct Clock {
    __gm__ int64_t* data;
    uint32_t lane;
    uint32_t slots[EventCount]{};
    int64_t begin[EventCount]{};
    uint32_t panel[EventCount]{};

    __aicore__ inline void start(uint32_t event, uint32_t block = 0, uint32_t column = 0)
    {
        if constexpr (Trace) {
            panel[event] = block;
            begin[event] = asc_get_system_cycle();
        }
    }
    __aicore__ inline void stop(uint32_t event)
    {
        if constexpr (Trace) {
            using namespace AscendTimer;
            const auto end = static_cast<int64_t>(asc_get_system_cycle());
            constexpr uint32_t types[] = {0, AIV_DISPATCH_ISSUE, AIV_COMBINE_ISSUE, AIV_COMBINE_WAIT, 0,
                AIC_SHARED_GMM1, AIC_SHARED_GMM2, AIC_GMM1_ISSUE, AIC_GMM2_ISSUE, AIC_GMM1_WAIT,
                AIC_GMM2_WAIT, AIV_GMM1_PROLOGUE, AIV_SWIGLU_ISSUE, 0};
            uint32_t slot = KERNEL_TIMING;
            if (event == Metadata) slot = AIV_ROUTE_MASK;
            else if (event == Reduce) slot = AIV_UNPERMUTE;
            else if (event != Lifetime) {
                if (slots[event] == MAX_DYNAMIC_ITER) return;
                const uint32_t type = types[event];
                slot = FIXED_TIMING_COUNT + type * MAX_DYNAMIC_ITER + slots[event]++;
                asc_store_dev(data + N_TIMING_COUNTER + lane * DYNAMIC_ITER_PER_CORE_ALIGN + type,
                              static_cast<int64_t>(slots[event]));
            }
            auto* p = data + lane * N_TIMING_COUNTER_PER_CORE_ALIGN + 2 * slot;
            asc_store_dev(p, begin[event]);
            asc_store_dev(p + 1, end);
            asc_store_dev(data + WAVE_ID_OFFSET + lane * WAVE_ID_PER_CORE_ALIGN + slot,
                          static_cast<int64_t>(panel[event]));
        }
    }
};
}  // namespace NativeWave::LL
