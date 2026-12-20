// EP64 peer queue transport for Wave. C310 SIMT/MTE primitives adapted from
// DeepEP's LL implementation (Copyright (c) 2026 DeepSeek, MIT, see LICENSE).
#pragma once

#include "plan.hpp"
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>

namespace NativeWave::LL {
namespace routing {

constexpr uint32_t Threads = 512;
constexpr uint32_t IndexBits = Dynamic ? 14U : 13U;
constexpr uint32_t Mask = (1U << IndexBits) - 1U;
constexpr uint32_t RankPitch = Dynamic ? Window::MaxLocal : 8U;
static_assert(Window::Rows * Window::Routes <= Mask && Window::Peers == 64);
static_assert(Dynamic || Local == 6 || Local == 7);
static_assert(!Dynamic || Window::Rows * Window::MaxRoutes - 1U <= Mask);

// One aligned 64-bit report per expert in the control gap after the CTP
// counters. All experts publish on every launch, even when empty.
constexpr uint32_t Reports = Window::Statistics + 8192;
constexpr uint32_t CountMask = 0x00ffffffU;
// One local scratch line of 64 tickets per expert. In the single-row
// case the receiver already owns the complete head payload in registers.
constexpr uint32_t Singles = Reports + 128U;
constexpr uint32_t SingleMode = 10U;
static_assert(Singles + 7U * 64U * sizeof(uint64_t) <= Protocol);
// Coalesce a whole source/expert directory and its first routes into a
// single 64-byte sector. The length is exact for counts 0..1024. The
// unsigned generation includes a presence bit. Each slot is cleared
// on consumption, even for zero-length expert segments.
constexpr uint32_t HeadPage = Window::Peers * 8 * sizeof(uint64_t);
constexpr uint32_t Heads = Window::Input - 2 * HeadPage;
static_assert(Window::Records + 2 * Window::RecordPage <= Heads);
static_assert(Window::Rows < (1U << 11));
constexpr __aicore__ __attribute__((always_inline)) uint32_t headTag(uint32_t epoch)
{
    return (0x80U | (epoch & 127U)) << 24;
}
static_assert(Reports + 64 <= Protocol && Window::Peers * Window::Rows <= CountMask);

// Each panel enumerates the same peers in a different order. Both strides
// are odd, so the map is bijective modulo 64. The seven-expert layout
// rotates one host on each step to spread incomplete source stripes.
constexpr __aicore__ __attribute__((always_inline)) uint32_t source(uint32_t rank, uint32_t expert, uint32_t i)
{
    if constexpr (Local == 7) return (rank + 5U * expert + 7U * i) & 63U;
    return (rank + 13U * expert + 9U * i) & 63U;
}

// Both consumers use this exact partition: prefix-only lookahead and
// full schedule construction. Only the last interval may end off a 16.
constexpr __aicore__ __attribute__((always_inline)) uint32_t cut(uint32_t n, uint32_t panels, uint32_t index)
{
    if (!index) return 0;
    if (index == panels) return n;
    const uint32_t units = (n + 15) >> 4;
    return ((units * index + panels - 1) / panels) << 4;
}

// Both directory and row tickets carry the generation. Consumers erase
// used entries before releasing the bank, including across a tag wrap.
constexpr __aicore__ __attribute__((always_inline)) uint32_t ticket(uint32_t epoch)
{
    return 0x80000000U | ((epoch << IndexBits) & 0x7fffffffU);
}

// Lay out a peer's first 16 records for all experts together. A peer owns a
// fixed 7-expert region even if the preceding call used another expert count.
constexpr __aicore__ __attribute__((always_inline)) uint32_t address(uint32_t peer, uint32_t expert, uint32_t ordinal)
{
    return (peer * Window::Rows + (ordinal & ~15U)) * (Dynamic ? MaxLocal : 7U) + expert * 16 + (ordinal & 15U);
}

__aicore__ inline __gm__ uint64_t* list(__gm__ uint8_t* base, uint32_t epoch)
{
    return reinterpret_cast<__gm__ uint64_t*>(base + Window::Records + (epoch & 1) * Window::RecordPage);
}

// Bind four destinations to each of the first sixteen publishers when
// a sender has at most one token per core. A single warp can post the
// directory for up to eight local experts. No barrier includes the other
// sixteen cores. They enter expansion as soon as the directory is ready.
// Longer queues use two destinations to keep their full capacity in UB.
// The exclusive owner of an expert
// keeps even a maximally skewed list in UB, without a GM overflow pass.
// The first Experts cores each assemble one incoming prefix. Only core
// zero collects the counts and writes the contiguous panel directory.
template <uint32_t Experts, bool Grouped>
__simt_vf__ __aicore__ __launch_bounds__(Threads) void exchange(__gm__ int32_t* ids, __gm__ uint32_t* gates,
                                                                __gm__ uint64_t* peers, __gm__ uint8_t* window,
                                                                __gm__ uint32_t* prefix, __gm__ Panel* panels,
                                                                __gm__ int32_t* counts, __gm__ uint32_t* total,
                                                                uint32_t items, uint32_t rank, uint32_t core,
                                                                uint32_t epoch, uint32_t localExperts)
{
    constexpr uint32_t Fanout = Grouped ? 4U : 2U;
    constexpr uint32_t Owned = Fanout * MaxLocal;
    static_assert(Window::Peers / Fanout >= MaxLocal);
    static_assert(!Grouped || Owned <= 64U);
    const uint32_t local = Dynamic ? localExperts : MaxLocal;
    const uint32_t buckets = Fanout * local;
    constexpr uint32_t Pitch = (Grouped ? 32U : Window::Rows) + 1U;  // stagger simultaneous inserts into empty lists
    alignas(32) __ubuf__ uint32_t length[Owned];
    alignas(32) __ubuf__ uint32_t queue[Owned * Pitch];
    alignas(32) __ubuf__ uint64_t destinations[Fanout];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid / 32, lane = tid % 32;
    const uint32_t page = Window::Directory + (epoch & 1) * Window::CountPage;
    const uint32_t generation = ticket(epoch);
    const bool small = !Dynamic && items <= Window::Peers * Window::Routes;
    const bool headsEnabled = Experts == 7 || small;

    if (tid < Fanout) destinations[tid] = peers[core * Fanout + tid];
    if (tid < buckets) length[tid] = 0;
    asc_syncthreads();
    for (uint32_t flat = tid; flat < items; flat += Threads) {
        const uint32_t bucket = static_cast<uint32_t>(ids[flat]) - core * buckets;
        if (bucket < buckets) {
            // Each token visits any one expert at most once.
            const uint32_t i = asc_atomic_add(length + bucket, 1U);
            queue[Pitch * bucket + i] = flat;
        }
    }
    asc_syncthreads();

    // Publish zeroes too. A directory entry admits only the row count;
    // the corresponding gate and flat index arrive together in a 64-bit store.
    if (tid < buckets) {
        auto* target = reinterpret_cast<__gm__ uint8_t*>(destinations[tid / local]);
        const uint32_t index = rank * RankPitch + tid % local;
        if (headsEnabled) {
            auto* entry = reinterpret_cast<__gm__ uint64_t*>(target + Heads + (epoch & 1U) * HeadPage);
            const uint32_t n = length[tid];
            uint64_t header = headTag(epoch) | (n << 13);
            if (n) {
                const uint32_t flat = queue[Pitch * tid];
                header |= (uint64_t(gates[flat]) << 32) | flat;
            }
            asc_stcg(entry + index, header);
        } else {
            auto* dst = reinterpret_cast<__gm__ uint32_t*>(target + page);
            asc_stcg(dst + index, generation | length[tid]);
        }
    }
    if (core < local) asc_syncthreads();
    // One warp can own multiple buckets. Emit headers for all buckets
    // before polling any incoming rank, including when local exceeds 8.
    for (uint32_t id = warp; id < buckets; id += Threads / 32U) {
        auto* target = reinterpret_cast<__gm__ uint8_t*>(destinations[id / local]);
        auto* records = reinterpret_cast<__gm__ uint64_t*>(target + Window::Records + (epoch & 1) * Window::RecordPage);
        for (uint32_t i = lane + uint32_t(headsEnabled); i < length[id]; i += 32) {
            const uint32_t flat = queue[Pitch * id + i];
            const uint64_t value = (static_cast<uint64_t>(gates[flat]) << 32) | generation | flat;
            asc_stcg(records + address(rank, id % local, i), value);
        }
    }
    if (core >= local) return;

    // One receiver per local expert. Its warp has posted any outbound rows it owns.
    auto* reports = reinterpret_cast<__gm__ uint64_t*>(window + Reports);
    if (warp == Threads / 32 - 1) {
        auto* incoming = reinterpret_cast<__gm__ volatile uint32_t*>(window + page);
        uint32_t sum = 0, width = 0, mismatch = 0;
        if (small) {
            // Two independent 32-peer scans share one register. A half
            // contains at most 32 * 1024 rows, even with maximal routing skew.
            auto* heads = reinterpret_cast<__gm__ volatile uint64_t*>(
                window + Heads + (epoch & 1U) * HeadPage);
            const uint32_t peer = source(rank, core, lane);
            auto* left = heads + 8U * peer + core;
            auto* right = heads + 8U * (peer ^ 32U) + core;
            const uint32_t tag = headTag(epoch);
            uint64_t a = *left, b = *right;
            while ((static_cast<uint32_t>(a) & 0xff000000U) != tag) a = *left;
            while ((static_cast<uint32_t>(b) & 0xff000000U) != tag) b = *right;
            const uint32_t x = (static_cast<uint32_t>(a) >> 13) & 2047U;
            const uint32_t y = (static_cast<uint32_t>(b) >> 13) & 2047U;
            const uint32_t many = asc_reduce_add(uint32_t((x | y) > 1U));
            uint32_t scan = x | (y << 16);
#pragma unroll
            for (uint32_t offset = 1; offset < 32; offset <<= 1) {
                const uint32_t v = asc_shfl_up(scan, offset);
                if (lane >= offset) scan += v;
            }
            const uint32_t totals = asc_shfl(scan, 31);
            const uint32_t lo = scan & 65535U;
            const uint32_t hi = (totals & 65535U) + (scan >> 16);
            sum = (totals & 65535U) + (totals >> 16);
            if (!many) {
                // The dense tickets preserve all nonempty records. Retire
                // both headers here, including empty sources and tag wrap.
                *left = 0;
                *right = 0;
                auto* dst = reinterpret_cast<__gm__ uint64_t*>(window + Singles) + core * 64U;
                constexpr uint64_t keep = 0xffffffff00001fffULL;
                if (x) asc_stcg(dst + lo - 1U, (a & keep) | (uint64_t(peer) << 16));
                if (y) asc_stcg(dst + hi - 1U, (b & keep) | (uint64_t(peer ^ 32U) << 16));
            } else {
                // Unknown or mixed segments retain the ordinary directory.
                // Nonempty headers still belong to their first row's pull.
                if (!x) *left = 0;
                if (!y) *right = 0;
                asc_stcg(prefix + core * 64U + lane, lo);
                asc_stcg(prefix + core * 64U + lane + 32U, hi);
            }
            mismatch = many;
        } else {
            for (uint32_t half = 0; half < 64; half += 32) {
                // Rotate physical ranks by destination to distribute first-panel
                // traffic. The fast map and the prefix use the same logical rank.
                const uint32_t index = half + lane;
                const uint32_t slot = source(rank, core, index) * RankPitch + core;
                uint32_t row;
                uint64_t header = 0;
                if (headsEnabled) {
                    auto* first = reinterpret_cast<__gm__ volatile uint64_t*>(
                        window + Heads + (epoch & 1U) * HeadPage) + slot;
                    do {
                        header = *first;
                        row = static_cast<uint32_t>(header);
                    } while ((row & 0xff000000U) != headTag(epoch));
                    row = (row >> 13) & 2047U;
                    if (!row) *first = 0;
                } else {
                    auto* src = incoming + slot;
                    do {
                        row = *src;
                    } while ((row & ~Mask) != generation);
                    *src = 0;
                    row &= Mask;
                }
                if (!half) width = asc_shfl(row, 0);
                // Three independent six-bit fields. A lane disagrees if either
                // of its two sources differs. No field can sum to more than 32.
                mismatch |= uint32_t(row != width);
                mismatch |= uint32_t(row != (1U ^ (lane & 1U))) << 6;
                mismatch |= uint32_t(row != (lane & 1U)) << 12;
#pragma unroll
                for (uint32_t offset = 1; offset < 32; offset <<= 1) {
                    const uint32_t left = asc_shfl_up(row, offset);
                    if (lane >= offset) row += left;
                }
                row += sum;
                asc_stcg(prefix + core * 64 + index, row);
                sum = asc_shfl(row, 31);
            }
        }
        const uint32_t errors = small ? mismatch : asc_reduce_add(mismatch);
        if (!lane && counts) counts[core] = static_cast<int32_t>(sum);
        asc_threadfence();
        uint32_t word = 0;
        if (!lane) {
            // 0 = arbitrary prefix, 1..5 = log2(width)+1, 8 and 9 =
            // one row on every even or odd logical source respectively.
            uint32_t mode = 0;
            if (small) {
                if (!errors && sum) mode = SingleMode;
            } else if (!(errors & 63U)) {
                if (width && width <= 16 && !(width & (width - 1))) {
                    mode =
                        1 + uint32_t(width >= 2) + uint32_t(width >= 4) + uint32_t(width >= 8) + uint32_t(width == 16);
                }
            } else if (!(errors & (63U << 6))) {
                mode = 8;
            } else if (!((errors >> 12) & 63U)) {
                mode = 9;
            }
            word = (mode << 24) | sum;
            asc_stcg(reports + core, (static_cast<uint64_t>(epoch) << 32) | word);
        }

        // The coordinator is one warp. Each lane below Experts owns the
        // complete panel interval of one expert. No CTA-wide rendezvous
        // with the record producers is necessary; rows have their own tags.
        if (core != 0) return;
        if (lane && lane < local) {
            auto* other = reinterpret_cast<__gm__ volatile uint64_t*>(reports + lane);
            uint64_t report;
            do {
                report = *other;
            } while (static_cast<uint32_t>(report >> 32) != epoch);
            word = static_cast<uint32_t>(report);
        }
        const uint32_t n = word & CountMask;
        const uint32_t mode = word >> 24;
        if constexpr (!Dynamic) {
            if (small) {
                // SingleMode proves 1..64 rows and exactly one panel.
                // Reduce all rejections above the disjoint seven deltas.
                const uint32_t base = asc_shfl(n, 0) - 1U;
                const uint32_t delta = n - base;
                const bool ok = mode == SingleMode && delta < 4U;
                const uint32_t field = ok ? (delta << (2U * (lane & 7U))) : (1U << 14);
                const uint32_t packed = asc_reduce_add(lane < Experts ? field : 0U);
                if (!(packed >> 14)) {
                    // All seven reports already fence their dense tickets.
                    // No public panel table or mode summary is consumed.
                    asc_threadfence();
                    if (!lane) asc_stcg(total, InlinePanels | (base << 25) | (packed << 11) | (Experts + 1U));
                    return;
                }
            }
        }
        const uint32_t count = (n + 255) >> 8;
        uint32_t end = count;
#pragma unroll
        for (uint32_t offset = 1; offset < MaxLocal; offset *= 2) {
            const uint32_t left = asc_shfl_up(end, offset);
            if (lane >= offset) end += left;
        }

        if constexpr (!Dynamic) {
            // One nibble per expert. The top nibble counts exceptions to the
            // compact plan. Every count must be equal and every mapping proven.
            const uint32_t height = asc_shfl(n, 0);
            const uint32_t reject = lane < Experts && (!mode || mode == SingleMode || n != height);
            const uint32_t summary = asc_reduce_add((mode << (4 * (lane & 7))) | (reject << 28));
            if (!lane) asc_stcg(reports + 7, (static_cast<uint64_t>(epoch) << 32) | summary);
        }

        // Ordinary decode takes one store group per expert. A skewed
        // expert can still span all 256 of its possible panels.
        for (uint32_t j = 0; j < count; ++j) {
            auto* panel = panels + (end - count) + j;
            const uint32_t begin = cut(n, count, j);
            asc_stcg(&panel->expert, lane);
            asc_stcg(&panel->first, begin);
            asc_stcg(&panel->rows, cut(n, count, j + 1) - begin);
        }
        asc_threadfence();
        const uint32_t all = asc_shfl(end, local - 1U);
        if (!lane) asc_stcg(total, all + 1U);
    }
}

}  // namespace routing

template <bool Trace>
__aicore__ inline void publish(const Flow& f, Clock<Trace>& clock)
{
    const auto& a = f.a;
    clock.start(Metadata);
    // A single shared M panel owns lanes 0..8 in each 16-core group.
    // Leave its FIX destinations available while the receivers poll counts.
    const uint32_t owner = Packed && a.bs <= 256 ? (f.core + 23U) & 31U : f.core;
    if (f.locals() <= 8U && a.bs <= 32U) {
        if (f.core >= Window::Peers / 4U) {
            clock.stop(Metadata);
            return;
        }
        asc_vf_call<routing::exchange<Local, true>>(
            dim3(routing::Threads, 1, 1), a.ids, reinterpret_cast<__gm__ uint32_t*>(a.gates), a.peers, a.window,
            f.prefix(0), f.panels(), a.counts, f.total(), a.bs * f.routesN(), a.rank, owner & 15U, f.epoch, f.locals());
    } else {
        asc_vf_call<routing::exchange<Local, false>>(
            dim3(routing::Threads, 1, 1), a.ids, reinterpret_cast<__gm__ uint32_t*>(a.gates), a.peers, a.window,
            f.prefix(0), f.panels(), a.counts, f.total(), a.bs * f.routesN(), a.rank, owner, f.epoch, f.locals());
    }
    fence<PIPE_V, PIPE_S>(0);
    // Both A8 expand() and A4 lower() reach Schedule::next, which
    // acquires total() before reading any panel. Shared tasks require
    // no routing metadata, so allow the caller to prime its queues now.
    clock.stop(Metadata);
}

struct Puller {
    static constexpr uint32_t Stages = Dynamic ? 2U : 4U;
    static constexpr uint32_t MaxWidth = (Dynamic ? Window::MaxWidth : Window::Width) / Flow::Packing;
    static constexpr uint32_t MaxScale = (Dynamic ? Window::MaxWidth : Window::Width) / 32;
    static constexpr uint32_t Data = 132U << 10;
    static constexpr uint32_t Scale = Data + Stages * MaxWidth;
    static constexpr uint32_t Bases = Scale + Stages * MaxScale;
    static constexpr uint32_t Ends = Bases + 64 * sizeof(uint64_t);
    static constexpr uint32_t Delta = Ends + MaxLocal * 64 * sizeof(uint32_t);
    static constexpr uint32_t Directory = Delta + 32;
    static constexpr uint32_t Page = 512;
    static_assert(sizeof(Panel) == 12 && Directory + Page * sizeof(Panel) <= (164U << 10));

    bool done = false, compact = false;
    uint32_t modes = 0, split = 0;
    uint32_t blocks = 0, block = 0, stage = 0;
    uint32_t first = 0, expert = 0, cursor = 0, limit = 0;
    uint32_t peer = 0, begin = 0, end = 0, mode = 0;

    template <typename T>
    __aicore__ static inline __ubuf__ T* ub(uint32_t offset)
    {
        return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(offset));
    }

    __aicore__ inline void init(const Flow& f)
    {
        // Prime the address cache while sub0 is still counting routes.
        asc_copy_gm2ub_align(ub<uint8_t>(Bases), reinterpret_cast<__gm__ uint8_t*>(f.a.peers), 1, 512, 0, 0, false,
                             asc_load_l2_cache_mode::NOTALLOC_KEEP, 512, 512);
        for (uint32_t i = 0; i < 8; ++i) ub<uint32_t>(Delta)[i] = i == 0;
        fence<PIPE_S, PIPE_MTE3>(2);
        for (uint32_t i = 0; i < Stages; ++i) signal<PIPE_MTE3, PIPE_MTE2>(i);
    }

    // Cache the page with the prefixes to keep scalar GM loads out of
    // the issue loop. Only extreme expert skew requires another page.
    __aicore__ inline void readPage(const Flow& f)
    {
        const uint32_t base = block - block % Page;
        const uint32_t left = blocks - base;
        const uint32_t bytes = ((left < Page ? left : Page) * sizeof(Panel) + 31U) & ~31U;
        asc_copy_gm2ub_align(ub<uint8_t>(Directory), reinterpret_cast<__gm__ uint8_t*>(f.panels() + base), 1, bytes, 0,
                             0, false, asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, bytes);
    }

    __aicore__ inline __gm__ uint64_t* reports(const Flow& f) const
    {
        return reinterpret_cast<__gm__ uint64_t*>(f.a.window + routing::Reports);
    }

    // An expert's report covers its whole source prefix, not the arrival
    // of the payloads. Resolve only the first two panels in schedule order
    // until total() is visible. Never speculate past an unpublished count.
    __aicore__ inline bool prime(const Flow& f, uint32_t& rows)
    {
        if (Dynamic || block >= 2) return false;
        uint32_t index = block;
        for (uint32_t e = 0; e < Local; ++e) {
            const uint64_t word = asc_load_dev(reports(f) + e);
            if (static_cast<uint32_t>(word >> 32) != f.epoch) return false;
            const uint32_t shape = static_cast<uint32_t>(word);
            const uint32_t count = shape & routing::CountMask;
            const uint32_t size = (count + 255) >> 8;
            if (index >= size) {
                index -= size;
                continue;
            }
            expert = e;
            mode = shape >> 24;
            first = routing::cut(count, size, index);
            rows = routing::cut(count, size, index + 1) - first;
            if (mode == routing::SingleMode) asc_sync_data_barrier(DSB_DDR);
            if (!mode) {
                asc_sync_data_barrier(DSB_DDR);
                fence<PIPE_S, PIPE_MTE2>(2);
                asc_copy_gm2ub_align(ub<uint32_t>(Ends) + e * 64, f.prefix(e), 1, 256, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, 256, 256);
            }
            // Also cover the asynchronous address-table copy from init().
            if (!block || !mode) fence<PIPE_MTE2, PIPE_S>(2);
            return true;
        }
        return false;
    }

    // Snapshot the remainder only between complete panels. An early panel
    // keeps its cursor and UB prefix even if total() appears mid-transfer.
    __aicore__ inline bool acquire(const Flow& f, uint32_t size)
    {
        asc_sync_data_barrier(DSB_DDR);
        if (!Dynamic && (size & InlinePanels)) {
            blocks = panelCount(size);
            compact = true;
            modes = size;
            // prime() fences the address copy on its first successful pull.
            if (!block) fence<PIPE_MTE2, PIPE_S>(2);
            return true;
        }
        if constexpr (Dynamic) {
            // No compact prefix is assumed. Acquire all source counts
            // after total(), then cache the first page of actual panels.
            blocks = panelCount(size);
            done = block == blocks;
            if (!done) {
                fence<PIPE_S, PIPE_MTE2>(2);
                const uint32_t bytes = f.locals() * 64U * sizeof(uint32_t);
                asc_copy_gm2ub_align(ub<uint32_t>(Ends), f.prefix(0), 1, bytes, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, bytes);
                readPage(f);
            }
            fence<PIPE_MTE2, PIPE_S>(2);
            return true;
        }
        // The first two panels may already have used the four-row stripe
        // mapping. Do not switch them back to grouped rows on a stale read.
        const uint64_t summary = asc_load_dev(reports(f) + 7);
        if (static_cast<uint32_t>(summary >> 32) != f.epoch) return false;
        modes = static_cast<uint32_t>(summary);
        blocks = panelCount(size);
        done = block == blocks;
        if (!done) {
            if (modes && !(modes >> 28)) {
                // The verified expert heights can only be 32,64,128,256,
                // 512 or 1024. Reconstruct only the private pull cursor;
                // the full public tables remain available for the cube.
                const uint32_t shape = modes & 15U;
                const uint32_t shift = shape == 5 ? 2 : shape == 4 ? 1 : 0;
                if (blocks == (Local << shift)) {
                    compact = true;
                    split = shift;
                    if (!block) fence<PIPE_MTE2, PIPE_S>(2);
                    return true;
                }
            }
            fence<PIPE_S, PIPE_MTE2>(2);
            constexpr uint32_t bytes = Local * 64 * sizeof(uint32_t);
            constexpr uint32_t singles = Local == 7 ? 0x0aaaaaaaU : 0x00aaaaaaU;
            if ((modes & 0x0fffffffU) != singles) {
                asc_copy_gm2ub_align(ub<uint32_t>(Ends), f.prefix(0), 1, bytes, 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, bytes);
            }
            readPage(f);
        }
        fence<PIPE_MTE2, PIPE_S>(2);
        return true;
    }

    __aicore__ inline uint32_t openPanel(const Flow& f)
    {
        if (compact) {
            if (!Dynamic && (modes & InlinePanels)) {
                first = 0;
                expert = block;
                mode = routing::SingleMode;
                return inlineRows(modes, block);
            }
            expert = block >> split;
            mode = Dynamic ? 0U : (modes >> (4 * expert)) & 15U;
            first = (block - (expert << split)) * 256;
            return mode >= 8 ? 32U : mode >= 3 ? 256U : 32U << mode;
        }
        if (block && block % Page == 0) {
            fence<PIPE_S, PIPE_MTE2>(2);
            readPage(f);
            fence<PIPE_MTE2, PIPE_S>(2);
        }
        auto* panel = ub<volatile uint32_t>(Directory) + 3 * (block % Page);
        expert = panel[0];
        first = panel[1];
        mode = Dynamic ? 0U : (modes >> (4 * expert)) & 15U;
        return panel[2];
    }

    // A worker owns a contiguous interval of at most eight rows. An exact
    // profile avoids all prefix probes; otherwise upper_bound skips holes.
    __aicore__ inline void locate(const Flow& f)
    {
        uint32_t i = 0;
        if (mode >= 8) {
            i = 2 * cursor + (mode & 1);
            begin = cursor;
            end = cursor + 1;
        } else if (mode >= 4) {
            // Four rows per peer in each panel. Widths 8 and 16 span two
            // and four panels. Every panel covers all 64 source ranks.
            i = (cursor & 255U) >> 2;
            begin = (cursor & ~3U) - ((cursor >> 8) << 2);
            end = (cursor | 3U) + 1;
        } else if (mode) {
            const uint32_t shift = mode - 1;
            i = cursor >> shift;
            begin = i << shift;
            end = begin + (1U << shift);
        } else {
            auto* p = ub<volatile uint32_t>(Ends) + expert * 64;
#pragma unroll
            for (uint32_t stride = 32; stride; stride >>= 1) {
                if (p[i + stride - 1] <= cursor) i += stride;
            }
            begin = i ? p[i - 1] : 0;
            end = p[i];
        }
        peer = routing::source(f.a.rank, expert, i);
    }

    __aicore__ inline void transfer(const Flow& f, uint32_t row, uint32_t token, uint32_t n, uint32_t pitch)
    {
        const uint32_t Width = f.inputBytes(), SF = f.width() / 32U;
        const uint32_t sfStride = (SF + 31U) & ~31U;
        auto* input = reinterpret_cast<__gm__ uint8_t*>(ub<volatile uint64_t>(Bases)[peer]) + Window::Input;
        auto* data = ub<uint8_t>(Data) + Width * stage;
        auto* scale = ub<uint8_t>(Scale) + sfStride * stage;
        constexpr auto load = asc_load_l2_cache_mode::NOTALLOC_KEEP;
        constexpr auto store = static_cast<asc_store_l2_cache_mode>(12);  // shared, write-through
        waitFlag<PIPE_MTE3, PIPE_MTE2>(stage);
        if (n == 2) waitFlag<PIPE_MTE3, PIPE_MTE2>(stage + 1);
        asc_copy_gm2ub_align(data, input + token * Width, n, Width, 0, 0, false, load, pitch * Width, Width);
        asc_copy_gm2ub_align(scale, input + Window::Rows * Width + token * SF, n, SF, 0, 0, false, load, pitch * SF,
                             sfStride);
        fence<PIPE_MTE2, PIPE_MTE3>(stage);
        asc_copy_ub2gm_align(f.input(false, true, block) + row * Width, data, n, Width, store, Width, Width);
        asc_copy_ub2gm_align(f.scales(false, true, block) + row * SF, scale, n, SF, store, SF, sfStride);
        signal<PIPE_MTE3, PIPE_MTE2>(stage);
        if (n == 2) signal<PIPE_MTE3, PIPE_MTE2>(stage + 1);
        stage = (stage + n) & (Stages - 1);
    }

    __aicore__ inline void save(const Flow& f, uint32_t row, uint64_t record)
    {
        const uint32_t flat = static_cast<uint32_t>(record) & routing::Mask;
        auto* weights = reinterpret_cast<__gm__ uint32_t*>(f.weights(block));
        asc_store_dev(weights + row, static_cast<uint32_t>(record >> 32));
        asc_store_dev(f.returnTag(block, row), (peer << 16) | flat);
    }

    __aicore__ inline bool issue(const Flow& f, uint32_t stop)
    {
        if constexpr (!Dynamic) {
            if (mode == routing::SingleMode) {
                // The report's release fence covers this dense local copy.
                // The receiving warp has already cleared both headers.
                auto* tickets = reinterpret_cast<__gm__ uint64_t*>(f.a.window + routing::Singles);
                const uint64_t value = asc_load_dev(tickets + expert * 64U + cursor);
                peer = (static_cast<uint32_t>(value) >> 16) & 63U;
                const uint32_t token = (static_cast<uint32_t>(value) & routing::Mask) / f.routesN();
                transfer(f, cursor, token, 1, 1);
                save(f, cursor, value);
                ++cursor;
                return true;
            }
        }
        if (cursor >= end) locate(f);
        auto* table = routing::list(f.a.window, f.epoch);
        const uint32_t ordinal = cursor - begin;
        auto* ptr = table + routing::address(peer, expert, ordinal);
        const uint32_t tag = routing::ticket(f.epoch);
        auto* item = ptr;
        const bool useHead = Local == 7 || (!Dynamic && f.a.bs <= Window::Peers);
        if (useHead) {
            if (!ordinal) item = reinterpret_cast<__gm__ uint64_t*>(
                f.a.window + routing::Heads + (f.epoch & 1U) * routing::HeadPage) + peer * 8 + expert;
        }
        uint64_t a = asc_load_dev(item);
        // A nonempty segment is only made visible by reading its header.
        // Later slots carry independent full-length generation tags.
        if ((!useHead || ordinal) && (static_cast<uint32_t>(a) & ~routing::Mask) != tag) return false;
        uint32_t token = (static_cast<uint32_t>(a) & routing::Mask) / f.routesN();

        // Probe once. Both rows belong to the same peer and expert, so
        // a descending pair can travel as one ascending DMA. Swap the
        // entire ticket: payload, routing weight and return tag stay paired.
        uint32_t n = 1, pitch = 1;
        uint64_t b = 0;
        if (cursor + 1 < stop && cursor + 1 < end && stage + 1 < Stages && (ordinal & 15U) != 15U) {
            b = asc_load_dev(ptr + 1);
            const uint32_t next = (static_cast<uint32_t>(b) & routing::Mask) / f.routesN();
            const uint32_t distance = next < token ? token - next : next - token;
            if ((static_cast<uint32_t>(b) & ~routing::Mask) == tag && distance && distance <= 128) {
                if (next < token) {
                    const uint64_t tmp = a;
                    a = b;
                    b = tmp;
                    token = next;
                }
                n = 2;
                pitch = distance;
            }
        }
        const uint32_t row = cursor - first;
        transfer(f, row, token, n, pitch);
        save(f, row, a);
        asc_store_dev(item, uint64_t{0});
        if (n == 2) {
            save(f, row + 1, b);
            asc_store_dev(ptr + 1, uint64_t{0});
        }
        cursor += n;
        return true;
    }

    __aicore__ inline void release(const Flow& f)
    {
        // Scalar stores retire here. Queue the progress increment on MTE3
        // itself, ordered after both payloads but off the scalar critical path.
        asc_sync_data_barrier(DSB_DDR);
        asc_sync_pipe(PIPE_MTE3);
        asc_set_atomic_add_int32();
        asc_copy_ub2gm_align(f.line(Pulled, block), ub<uint32_t>(Delta), 1, 32,
                             asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, 32, 32);
        asc_set_atomic_none();
        done = ++block == blocks;
    }

    // At long M each subcore can pull entire panels in turn. Their
    // 32 owner intervals, including the short tails, never overlap.
    __aicore__ static inline bool striped(const Flow& f)
    {
        return Packed && f.a.bs * f.routesN() > 3U * 256U * f.locals();
    }

    template <bool Trace>
    __aicore__ inline bool step(const Flow& f, Clock<Trace>& clock, bool lower = false)
    {
        if (done) return false;
        if (cursor == limit) {
            uint32_t rows = 0;
            if (!blocks && !(f.a.bs <= 256 && block < 2 && prime(f, rows))) {
                const uint32_t encoded = asc_load_dev(f.total());
                if (encoded) {
                    if (!acquire(f, encoded)) return false;
                    if (done) return true;
                } else if (f.a.bs <= 256 || !prime(f, rows)) {
                    return false;
                }
            }
            if (blocks) rows = openPanel(f);
            // Both cursors must acquire the directory and cross its page
            // boundaries, but only one may consume a panel's route tickets.
            // Sub1 owns panel zero even if sub0 is still publishing counts.
            const bool toLower = striped(f) && rows > 128U && (block & 1U);
            if (toLower != lower) {
                done = ++block == blocks;
                return true;
            }
            cursor = first + ((rows * f.core) >> 5);
            limit = first + ((rows * (f.core + 1)) >> 5);
            end = 0;
            // floor(rows * c / 32) advances exactly rows times for
            // M<32. There is no dependency to publish for an empty range.
            if (cursor == limit) {
                done = ++block == blocks;
                return true;
            }
            clock.start(Pull, block, limit - cursor);
        }
        const uint32_t before = cursor;
        const uint32_t stop = cursor + Stages < limit ? cursor + Stages : limit;
        while (cursor < stop && issue(f, stop)) {
        }
        if (cursor != limit) return before != cursor;
        // Each nonempty interval releases once after its final row.
        release(f);
        clock.stop(Pull);
        return true;
    }

    __aicore__ inline void finish(const Flow&)
    {
        for (uint32_t i = 0; i < Stages; ++i) waitFlag<PIPE_MTE3, PIPE_MTE2>(i);
        fence<PIPE_MTE3, PIPE_S>(2);
    }
};

}  // namespace NativeWave::LL
