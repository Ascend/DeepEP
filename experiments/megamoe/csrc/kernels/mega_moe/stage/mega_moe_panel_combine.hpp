// Row-striped panel return pipeline. The C310 queue format and
// segment sentinel protocol follow the DeepEP LL study (DeepSeek 2026,
// MIT, see ../LICENSE.DeepSeek). The two result banks must start filled with 0xff.
#pragma once
#include "../common/mega_moe_panel_schedule.hpp"
#include <type_traits>
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"

namespace MegaMoePanel {
namespace striped {
using Lane = MegaMoeUrma::DirectUrmaLane;
constexpr uint32_t Segment = 512U;
constexpr uint32_t Marker = 32U;
constexpr uint32_t Cores = Window::MatrixCores;
constexpr uint32_t Workers = 2U * Cores;
constexpr uint32_t MaxRow = Window::MaxWidth * sizeof(bfloat16_t);
constexpr uint32_t MaxRoutes = Window::MaxRoutes;
constexpr uint32_t Burst = 32U;
constexpr uint32_t Page = PullLayout::Page;
constexpr uint32_t CopyArea = PullLayout::endOffset(Packed);
constexpr uint32_t Batch = 223U << 10;
constexpr uint32_t Panels = Batch + (Burst + 1U) * Lane::kWqeBytes;
constexpr uint32_t Tags = PanelUbBytes - 256U * sizeof(uint32_t);
constexpr uint32_t Cache = Window::Ready + 65536U;
constexpr uint32_t CacheStride = 8192U;
static_assert(MaxRow % Segment == 0);
static_assert(Cache + Cores * CacheStride <= Window::Statistics);
static_assert(Panels % 32U == 0U && Page * sizeof(Panel) % 32U == 0U);
static_assert(Panels + Page * sizeof(Panel) <= Tags);

template <class T>
__aicore__ inline __ubuf__ T* ub(uint32_t bytes)
{
    return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(bytes));
}

__aicore__ inline uint32_t bytesPerRow(const Flow& f)
{
    return f.width() * sizeof(bfloat16_t);
}

static_assert(Window::ResultState >= Window::Ready + Cores * 64U);
static_assert(Window::ResultState + 2U * Cores * 64U <= Cache);

template <class T>
__aicore__ inline void load(__ubuf__ T* dst, __gm__ T* src, uint32_t bytes)
{
    asc_copy_gm2ub_align(dst, src, 1U, bytes, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, bytes);
}

// Within a plane the SQ belongs to the issuing core. Each CTP write
// selects its own destination endpoint and memory protection token.
// For the eight mapped peers the only field used is the local alias.
struct Address {
    uint64_t base, target, eidLo, eidHi, key;
};
constexpr uint32_t MapBytes = Window::Peers * sizeof(Address);
// Four DMA events are free after the activation and dispatch lanes.
constexpr uint32_t Map = Batch - MapBytes;
static_assert(CopyArea + PullLayout::Payload <= Map && 2U * MaxRow <= PullLayout::Payload);
static_assert(MapBytes % 32U == 0U && Map + MapBytes <= Batch && 64U + MapBytes <= CacheStride);

struct Transmitter {
    Lane queue;
    uint32_t checkpoint = 0, staged = 0, limit = 0;

    __aicore__ inline void build(const Flow& f, uint32_t plane)
    {
        auto* handles = reinterpret_cast<__gm__ uint64_t*>(f.a.channels) + plane * f.a.world;
        for (uint32_t peer = 0; peer < f.a.world; ++peer) {
            auto* dst = ub<Address>(Map) + peer;
            if ((peer >> 3U) == (f.a.rank >> 3U)) {
                dst->base = asc_load_dev(f.a.peers + peer);
                dst->target = dst->eidLo = dst->eidHi = dst->key = 0;
                continue;
            }
            auto* channel = reinterpret_cast<__gm__ AscendC::ChannelEntity*>(asc_load_dev(handles + peer));
            const auto path = channel->sqContextAddr[AscendC::HCOMM_URMA_DEFAULT_QP_IDX].contextInfo.ubJfs;
            const auto region = channel->remoteBufferAddr[0].bufferInfo.rma;
            const auto access = region.protectionInfo.memInfo.ub;
            dst->base = region.addr;
            dst->key = access.tokenValue;
            dst->target =
                uint64_t(path.tpID & 0xffffffU) | (1ULL << 24U) | (uint64_t(access.tokenId & 0xfffffU) << 32U);
            uint64_t lo = 0U, hi = 0U;
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) {
                lo |= uint64_t(path.remoteEID[i]) << (8 * i);
                hi |= uint64_t(path.remoteEID[8 + i]) << (8 * i);
            }
            dst->eidLo = lo;
            dst->eidHi = hi;
        }
    }

    __aicore__ inline void init(const Flow& f)
    {
        // Each plane has one SQ per remote rank. Compact the 3:1 stripes
        // into unique indices on that plane, skipping this host. Unassigned
        // AIVs use symmetric MTE aliases for every row, including remote rows.
        if (f.a.world <= 8U || (Cores == 28U && f.a.channels == 1U)) return;
        const uint32_t lane = (f.core + (f.a.rank >> 3U)) % Cores;
        const uint32_t plane = uint32_t((lane & 3U) == 3U);
        const uint32_t slot = plane ? (lane >> 2U) : (lane >> 2U) * 3U + (lane & 3U);
        if (slot >= f.a.world - 8U) return;
        const uint32_t owner = slot < (f.a.rank & ~7U) ? slot : slot + 8U;
        const uint32_t bytes = f.a.world * sizeof(Address);
        auto* cache = f.a.window + Cache + f.core * CacheStride;
        auto* tag = reinterpret_cast<__gm__ uint64_t*>(cache);
        // A registered uint64_t handle table can be reused by plans
        // selecting different planes. Include the plane in its free low bit.
        const uint64_t key = f.a.channels | plane;
        const bool hot = asc_load_dev(tag) == key;
        if (hot) {
            load(ub<uint8_t>(Map), cache + 64U, bytes);
            signal<PIPE_MTE2, PIPE_S>(4);
        }
        // Only immutable destination data is cached. The hardware channel
        // cursors, including the wrap phase, always come from this launch.
        queue.Init(f.a.channels, owner, plane, f.a.world);
        // Two batches, a fenced NOP and four guard entries must fit without wrapping into live work.
        const uint32_t fit = queue.sqDepth > 6U ? (queue.sqDepth - 6U) / 2U : 0U;
        limit = fit < Burst ? fit : Burst;
        if (!limit || queue.sqDepth > 65536U || (queue.sqDepth & (queue.sqDepth - 1U)) || queue.cqDepth < 2U ||
            (queue.cqDepth & (queue.cqDepth - 1U)) || queue.completed != queue.completions ||
            queue.startHead != queue.head) {
            aclshmemi_kernel_abort("LL: incompatible or busy striped CTP queue %u\n", owner);
        }
        checkpoint = queue.head;
        if (hot) {
            waitFlag<PIPE_MTE2, PIPE_S>(4);
        } else {
            build(f, plane);
            fence<PIPE_S, PIPE_MTE3>(5);
            asc_copy_ub2gm_align(cache + 64U, ub<uint8_t>(Map), 1U, bytes, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 bytes, bytes);
            fence<PIPE_MTE3, PIPE_S>(5);
            asc_sync_data_barrier(DSB_DDR);
            asc_store_dev(tag, key);
        }
    }

    __aicore__ inline bool usesQueue(uint32_t rank, uint32_t peer) const
    {
        return limit && (peer >> 3U) != (rank >> 3U);
    }

    // One outstanding checkpoint at a time. Its saved monotonic head
    // excludes all later unsignaled writes even across a ring wrap.
    template <bool Wait>
    __aicore__ inline void poll()
    {
        if (!limit || queue.completed == queue.completions) return;
        const uint32_t slot = queue.completed & (queue.cqDepth - 1U);
        auto* cqe = reinterpret_cast<__gm__ uint32_t*>(queue.cqVa + uint64_t(slot) * queue.cqeBytes);
        const uint32_t phase = (queue.completed & queue.cqDepth) ? 0U : 4U;
        uint32_t state;
        do {
            state = asc_load_dev(cqe);
            if ((state & 4U) == phase) break;
            if constexpr (!Wait) return;
        } while (true);
        if (state >> 16U) {
            aclshmemi_kernel_abort("LL: striped CQE failed, header 0x%x\n", state);
            return;
        }
        queue.startHead = checkpoint;
        ++queue.completed;
        asc_store_dev(queue.sqTailPtr, checkpoint);
        asc_store_dev(queue.cqTailPtr, queue.completed);
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(queue.cqDoorbell), queue.completed & 0x00ffffffU);
    }

    __aicore__ inline uint64_t position() const
    {
        const uint32_t seq = queue.head + staged;
        return uint64_t(seq & (queue.sqDepth - 1U)) | ((seq & queue.sqDepth) ? 0ULL : (1ULL << 31U));
    }

    __aicore__ inline void transfer(uint32_t dst, uint32_t src, uint32_t entries)
    {
        const uint32_t bytes = entries * Lane::kWqeBytes;
        auto* to = reinterpret_cast<__gm__ uint8_t*>(queue.sqVa + dst * Lane::kWqeBytes);
        auto* from = ub<uint8_t>(Batch + src * Lane::kWqeBytes);
        asc_copy_ub2gm_align(to, from, 1U, bytes, static_cast<asc_store_l2_cache_mode>(12), bytes, bytes);
    }

    __aicore__ inline void closeBatch()
    {
        constexpr uint64_t flags = Lane::kFlagOdrSo | Lane::kFlagFence | Lane::kFlagCqe;
        if (queue.head == checkpoint && staged) {
            auto* last = ub<uint64_t>(Batch + (staged - 1U) * Lane::kWqeBytes);
            last[0] = (last[0] & ~(7ULL << 16U)) | flags;
        } else {
            // A C310 fenced NOP covers earlier doorbells too. It never
            // touches a payload or requires a dummy remote destination.
            auto* nop = ub<uint64_t>(Batch + staged * Lane::kWqeBytes);
            nop[0] = (0x11ULL << 40U) | position() | flags;
#pragma unroll
            for (uint32_t i = 1; i < 8; ++i) nop[i] = 0;
            ++staged;
        }
    }

    __aicore__ inline void flush(bool final)
    {
        if (!limit || (!staged && (!final || queue.head == checkpoint))) return;
        // Any open prefix must leave one more full batch, one NOP
        // and the four transport guard entries before its next checkpoint.
        const bool close = final || (queue.head - checkpoint) + staged + limit + 5U >= queue.sqDepth;
        if (close) closeBatch();
        if (close || (queue.head - queue.startHead) + staged + 4U >= queue.sqDepth) poll<true>();
        const uint32_t pos = queue.head & (queue.sqDepth - 1U);
        const uint32_t span = queue.sqDepth - pos;
        const uint32_t first = staged < span ? staged : span;
        fence<PIPE_S, PIPE_MTE3>(5);
        transfer(pos, 0U, first);
        if (staged > first) transfer(0U, first, staged - first);
        fence<PIPE_MTE3, PIPE_S>(5);
        queue.head += staged;
        staged = 0;
        if (close) {
            checkpoint = queue.head;
            ++queue.completions;
            asc_store_dev(queue.cqHeadPtr, queue.completions);
        }
        asc_store_dev(queue.sqHeadPtr, queue.head);
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(queue.sqDoorbell), queue.head);
    }

    __aicore__ inline void write(__ubuf__ Address* dest, uint32_t offset, __gm__ bfloat16_t* src, uint32_t bytes)
    {
        // Keep the last descriptor patchable until another row is ready.
        if (staged == limit) flush(false);
        auto* w = ub<uint64_t>(Batch + staged * Lane::kWqeBytes);
        w[0] = Lane::kWriteHeaderBase | Lane::kFlagOdrRo | position();
        w[1] = dest->target;
        w[2] = dest->eidLo;
        w[3] = dest->eidHi;
        w[4] = dest->key;
        w[5] = dest->base + offset;
        w[6] = bytes;
        w[7] = reinterpret_cast<uint64_t>(src);
        ++staged;
    }
};
}  // namespace striped

struct Sender {
    striped::Transmitter tx;
    uint32_t block = 0, blocks = 0, rows = 0, cursor = 0;
    uint32_t sent = 0, copied = 0, trigger = 0;
    uint32_t tagsThrough = 0, copySlots = 0;
    bool done = false, loaded = false;

    __aicore__ inline void init(const Flow& f)
    {
        const uint32_t work = f.a.bs * f.routesN();
        const uint32_t stripe = f.locals() * striped::Cores;
        // Flush on a stalled G2 in proportion to the expected rows
        // per sender and local expert. The SQ capacity remains authoritative.
        trigger = work <= 4U * stripe ? 1U : (work <= 8U * stripe ? 4U : striped::Burst / 2U);
        // Narrow rows can keep four local writes in flight. The physical
        // UB span ends before the endpoint map for every supported width.
        copySlots = 4U * striped::bytesPerRow(f) <= striped::Map - striped::CopyArea ? 4U : 2U;
        tx.init(f);
    }

    __aicore__ inline void page(const Flow& f)
    {
        const uint32_t n = blocks - block < striped::Page ? blocks - block : striped::Page;
        fence<PIPE_S, PIPE_MTE2>(4);
        striped::load(striped::ub<uint8_t>(striped::Panels), reinterpret_cast<__gm__ uint8_t*>(f.panels() + block),
                      (n * sizeof(Panel) + 31U) & ~31U);
        fence<PIPE_MTE2, PIPE_S>(4);
    }

    __aicore__ inline void loadTags(const Flow& f, uint32_t count)
    {
        if (f.booked(block)) {
            // Only look ahead at immutable route tags. Every payload
            // still requires its own Down before entering the SQ.
            const bool fetch = block >= tagsThrough;
            const bool group = fetch && !(block & 3U) && block + 4U <= blocks && f.ready(Pulled, block + 1U, 32U) &&
                               f.ready(Pulled, block + 2U, 32U) && f.ready(Pulled, block + 3U, 32U);
            asc_sync_data_barrier(DSB_DDR);
            if (!fetch) return;
            const uint32_t n = group ? 4U : 1U;
            auto* packet = striped::ub<uint32_t>(striped::Tags) + (block & 3U) * 8U;
            fence<PIPE_S, PIPE_MTE2>(5);
            striped::load(packet, f.returnTag(block, cursor), n * 32U);
            fence<PIPE_MTE2, PIPE_S>(5);
            tagsThrough = block + n;
            return;
        }
        asc_sync_data_barrier(DSB_DDR);
        if (count > 96U) {
            fence<PIPE_S, PIPE_MTE2>(5);
            striped::load(striped::ub<uint32_t>(striped::Tags), f.routes(block), (count * 4U + 31U) & ~31U);
            fence<PIPE_MTE2, PIPE_S>(5);
        }
    }

    // The preceding panel has released Down. Check the final tag only
    // when its producer has also released Pulled. Share the acquisition
    // barrier with loadTags; a miss never waits for the next panel.
    __aicore__ inline bool acquireShortTail(const Flow& f, uint32_t count, uint32_t lastRows)
    {
        const uint32_t next = (cursor + Flow::StripeStep) % striped::Cores;
        const bool single = next < lastRows && next + striped::Cores >= lastRows;
        const bool valid = single && f.ready(Pulled, block + 1U, lastRows < striped::Cores ? lastRows : striped::Cores);
        loadTags(f, count);
        if (next >= lastRows) return true;
        if (!valid) return false;
        const uint32_t peer = asc_load_dev(f.returnTag(block + 1U, next)) >> 16U;
        return !tx.usesQueue(f.a.rank, peer);
    }

    __aicore__ inline uint32_t tagAt(const Flow& f) const
    {
        auto* tags = striped::ub<volatile uint32_t>(striped::Tags);
        if (f.booked(block)) return tags[(block & 3U) * 8U + (cursor >> 5U)];
        return rows > 96U ? tags[cursor] : asc_load_dev(f.routes(block) + cursor);
    }

    __aicore__ inline void copy(__gm__ bfloat16_t* dst, __gm__ bfloat16_t* src, uint32_t bytes)
    {
        const uint32_t slot = copied & (copySlots - 1U);
        const uint32_t event = slot + 4U;
        auto* row = striped::ub<bfloat16_t>(striped::CopyArea + slot * bytes);
        if (copied++ >= copySlots) waitFlag<PIPE_MTE3, PIPE_MTE2>(event);
        striped::load(row, src, bytes);
        fence<PIPE_MTE2, PIPE_MTE3>(event);
        asc_copy_ub2gm_align(dst, row, 1U, bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
        signal<PIPE_MTE3, PIPE_MTE2>(event);
    }

    template <bool Trace>
    __aicore__ inline bool step(const Flow& f, Clock<Trace>& clock, bool contested)
    {
        if (done) return false;
        if (!loaded) {
            const uint32_t encoded = asc_load_dev(f.total());
            if (!encoded) return false;
            asc_sync_data_barrier(DSB_DDR);
            blocks = panelCount(encoded);
            if (blocks) page(f);
            loaded = true;
        }
        if (block < blocks) {
            bool seal = false;
            if (!rows) {
                auto* p = striped::ub<volatile Panel>(striped::Panels) + (block % striped::Page);
                // Rotate the partial stripe independently of route order.
                const uint32_t phase = (f.a.rank >> 1) + 2U * (f.a.rank >> 3) + 3U;
                cursor = (f.core + Flow::StripeStep * block + striped::Cores - phase % striped::Cores) % striped::Cores;
                const uint32_t count = panelRows(p[0]);
                if (cursor < count) {
                    if (!f.ready(Down, block, f.downCols())) {
                        if (tx.staged >= trigger) {
                            tx.flush(false);
                            return true;
                        }
                        tx.poll<false>();
                        return false;
                    }
                    // Only look forward within a resident directory page.
                    // A short penultimate stripe retires in this service turn.
                    if (block + 2U == blocks && count <= 2U * striped::Cores &&
                        block % striped::Page + 1U < striped::Page) {
                        seal = acquireShortTail(f, count, panelRows(p[1]));
                    } else {
                        loadTags(f, count);
                    }
                }
                rows = count;
            }
            if (cursor < rows) {
                clock.start(Push, block, cursor);
                // Yield after one row when pull or FIX is active. A sealed
                // penultimate stripe has at most two rows and must finish here.
                const uint32_t bound = cursor + (contested && !seal ? 1U : 4U) * striped::Cores;
                for (; cursor < rows && cursor < bound; cursor += striped::Cores) {
                    const uint32_t tag = tagAt(f);
                    const uint32_t peer = tag >> 16U;
                    const uint32_t bytes = striped::bytesPerRow(f);
                    const uint32_t offset = f.resultBank() + (tag & 0xffffU) * bytes;
                    auto* src = f.output(false, block) + cursor * f.width();
                    auto* dst = striped::ub<striped::Address>(striped::Map) + peer;
                    if (!tx.usesQueue(f.a.rank, peer)) {
                        const uint64_t base = tx.limit ? dst->base : asc_load_dev(f.a.peers + peer);
                        copy(reinterpret_cast<__gm__ bfloat16_t*>(base + offset), src, bytes);
                    } else {
                        // Shared CTP registrations start at Results, while
                        // local peer pointers still address the private prefix.
                        tx.write(dst, offset - f.a.resultsOffset, src, bytes);
                        ++sent;
                    }
                }
                clock.stop(Push);
                if (cursor < rows) return true;
            }
            // No CTP rows remain. The final MTE still needs its Down,
            // and the ordinary final flush is a no-op after this checkpoint.
            if (seal) {
                tx.flush(true);
            } else if (tx.staged && block + 1U < blocks) {
                // Keep the next owner stripe together. Submit before the
                // next pull burst instead of stalling halfway through it.
                constexpr uint32_t stripe = 256U / striped::Cores;
                if (tx.staged + stripe > tx.limit) tx.flush(false);
            }
            rows = 0;
            if (++block < blocks) {
                if (!(block % striped::Page)) page(f);
                return true;
            }
        }
        clock.start(Finalize);
        tx.flush(true);
        for (uint32_t i = 0; i < copySlots && i < copied; ++i) waitFlag<PIPE_MTE3, PIPE_MTE2>(4U + i);
        fence<PIPE_MTE3, PIPE_S>(4);
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(f.a.window + Window::Statistics + f.core * 64U), sent);
        asc_sync_data_barrier(DSB_DDR);
        done = true;
        clock.stop(Finalize);
        return true;
    }

    __aicore__ inline void finish(const Flow&)
    {
        tx.poll<true>();
        asc_sync_data_barrier(DSB_DDR);
    }
};

namespace striped {
constexpr uint32_t MaxDepth = 3U;
constexpr uint32_t State = 256;
constexpr uint32_t Fill = 512;
constexpr uint32_t Start = 4096;
constexpr uint32_t Samples = 216U << 10;
constexpr uint32_t MaxTokens = (Window::Rows + Workers - 1U) / Workers;
// Keep per-frame weights live until that frame's vector consumer retires.
// The remaining space before Start holds one strided ID batch per owner.
constexpr uint32_t Weights = Fill + Marker;
constexpr uint32_t RouteBytes = MaxRoutes * sizeof(uint32_t);
constexpr uint32_t Ids = Weights + MaxDepth * RouteBytes;
static_assert(State + MaxDepth * Marker <= Fill && RouteBytes % Marker == 0);
static_assert(Ids + MaxTokens * RouteBytes <= Start && MaxRoutes <= 32U);
static_assert(Start + (208U << 10) <= Samples && Samples + MaxTokens * MaxRoutes * Marker <= PanelUbBytes);
static_assert(Window::Ready + Cores * 64U <= Cache && MaxRoutes * Window::Rows * (MaxRow / Segment) / Cores < 65536U);

// No rank can send the next contents of this inactive bank until it sees
// our next invocation's count. Every AIV0 (including idle ones) rearms a
// stripe of the previous extent before this invocation retires locally.
// Equal BS across ranks can still change between calls. Keep the two
// lengths at distinct addresses: a load and store of the same word can
// expose the new length to only some cores, leaving gaps between stripes.
__aicore__ inline void rearm(const Flow& f)
{
    uint32_t length, stride;
    if (f.a.bankStride) {
        // Previous H, top-k and BS may all differ. Divide the previous
        // extent into complete segments, never round it to this view's rows.
        length = f.previousResult / Segment;
        stride = Segment;
    } else {
        auto* ready = reinterpret_cast<__gm__ uint32_t*>(f.a.window + Window::Ready + f.core * 64U);
        const uint32_t active = f.epoch & 1U;
        length = asc_load_dev(ready + (active ^ 1U));
        asc_store_dev(ready + active, f.a.bs);
        stride = f.routesN() * bytesPerRow(f);
    }
    const uint32_t begin = length * f.core / Cores;
    const uint32_t end = length * (f.core + 1U) / Cores;
    if (begin == end) return;
    auto* stamp = ub<uint64_t>(Fill);
#pragma unroll
    for (uint32_t i = 0; i < Marker / sizeof(uint64_t); ++i) stamp[i] = ~uint64_t{0};
    auto* dst = f.a.window + f.resultBank(1U) + begin * stride + Segment - Marker;
    uint32_t n = (end - begin) * (stride / Segment);
    fence<PIPE_S, PIPE_MTE3>(5);
    // The largest legal frame spans more segments than a single
    // 12-bit burst count can describe over an owner's token stripe.
    constexpr uint32_t batch = 4095U;
    while (n > batch) {
        asc_copy_ub2gm_align(dst, ub<uint8_t>(Fill), batch, Marker, asc_store_l2_cache_mode::NOTALLOC_CLEAN, Segment,
                             0U);
        dst += batch * Segment;
        n -= batch;
    }
    asc_copy_ub2gm_align(dst, ub<uint8_t>(Fill), n, Marker, asc_store_l2_cache_mode::NOTALLOC_CLEAN, Segment, 0U);
}

template <bool Weighted>
__simd_callee__ inline void addRow(vector_float& left, vector_float& right, vector_bfloat16_t& row,
                                   vector_bfloat16_t& zero, vector_bool wide, float weight = 1.0F)
{
    vector_float l, h;
    asc_intlv(reinterpret_cast<vector_bfloat16_t&>(l), reinterpret_cast<vector_bfloat16_t&>(h), zero, row);
    if constexpr (Weighted) {
        asc_mul_scalar(l, l, weight, wide);
        asc_mul_scalar(h, h, weight, wide);
    }
    asc_add(left, left, l, wide);
    asc_add(right, right, h, wide);
}

// A masked slot has no producer. Exclude its marker and payload from
// both the speculative reduction and all later readiness probes.
template <bool Masked>
__simd_callee__ inline void loadRoute(vector_bfloat16_t& value, __ubuf__ bfloat16_t* src, uint32_t masked,
                                      uint32_t slot)
{
    if (Masked && (masked & (1U << slot))) {
        asc_duplicate_scalar(value, 0);
    } else {
        asc_loadalign(value, src);
    }
}

// Accumulate the ordered FP32 sum of the routed BF16 rows, then
// the optional shared row. C310 delivers 512-byte segments. The second vector in
// every segment includes its protected 32-byte marker. Inputs are finite,
// so the reserved 0xffff BF16 NaN cannot arise from a valid routed row.
template <bool Preweight, bool Masked>
__simd_vf__ inline void combine(__ubuf__ bfloat16_t* rows, __ubuf__ uint16_t* status, __ubuf__ float* routeWeights,
                                uint32_t width, uint32_t routed, uint32_t shared, uint32_t masked)
{
    constexpr uint32_t V = Segment / (2U * sizeof(bfloat16_t));
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto wide = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero;
    vector_uint16_t even, odd;
    asc_duplicate_scalar(zero, 0);
    asc_duplicate_scalar(even, uint16_t{0});
    asc_duplicate_scalar(odd, uint16_t{0});
    auto* output = rows;
    for (uint32_t col = 0; col < width; col += 2U * V) {
#pragma unroll
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t x = col + half * V;
            vector_float left, right;
            vector_bfloat16_t first;
            loadRoute<Masked>(first, rows + x, masked, 0U);
            if (half) asc_max(even, even, reinterpret_cast<vector_uint16_t&>(first), all);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(left), reinterpret_cast<vector_bfloat16_t&>(right), zero,
                      first);
            if constexpr (!Preweight) {
                asc_mul_scalar(left, left, routeWeights[0], wide);
                asc_mul_scalar(right, right, routeWeights[0], wide);
            }
            // Split only the marker dependency. The two adds still retire in route order.
            for (uint32_t r = 1; r + 1U < routed; r += 2U) {
                vector_bfloat16_t a, b;
                loadRoute<Masked>(a, rows + r * width + x, masked, r);
                loadRoute<Masked>(b, rows + (r + 1U) * width + x, masked, r + 1U);
                if (half) {
                    asc_max(odd, odd, reinterpret_cast<vector_uint16_t&>(a), all);
                    asc_max(even, even, reinterpret_cast<vector_uint16_t&>(b), all);
                }
                addRow<!Preweight>(left, right, a, zero, wide, Preweight ? 1.0F : routeWeights[r]);
                addRow<!Preweight>(left, right, b, zero, wide, Preweight ? 1.0F : routeWeights[r + 1U]);
            }
            if (!(routed & 1U)) {
                vector_bfloat16_t last;
                loadRoute<Masked>(last, rows + (routed - 1U) * width + x, masked, routed - 1U);
                if (half) asc_max(odd, odd, reinterpret_cast<vector_uint16_t&>(last), all);
                addRow<!Preweight>(left, right, last, zero, wide, Preweight ? 1.0F : routeWeights[routed - 1U]);
            }
            if (shared) {
                vector_bfloat16_t val;
                asc_loadalign(val, rows + routed * width + x);
                addRow<false>(left, right, val, zero, wide);
            }
            vector_bfloat16_t a, b, out, unused;
            asc_float2bfloat16_rn(a, left, wide, ASC_POSITION_EVEN);
            asc_float2bfloat16_rn(b, right, wide, ASC_POSITION_EVEN);
            asc_deintlv(out, unused, a, b);
            asc_storealign_postupdate(output, out, V, all);
        }
    }
    asc_max(even, even, odd, all);
    asc_reduce_max(even, even, all);
    asc_storealign_1st(status, even, 0);
}

__aicore__ inline uint32_t lowest(uint32_t bits)
{
    return static_cast<uint32_t>(asc_ffz(~uint64_t(bits)));
}

__aicore__ inline __gm__ uint8_t* input(const Flow& f, uint32_t token)
{
    return f.a.window + f.resultBank() + token * f.routesN() * bytesPerRow(f);
}

// One AIV owns tokens first, first + Workers, ... . Load only their real
// IDs once. Reuse the first word of each private UB row for its mask.
__aicore__ inline void prepareMasks(const Flow& f, uint32_t first)
{
    if (first >= f.a.bs) return;
    const uint32_t n = 1U + (f.a.bs - first - 1U) / Workers;
    const uint32_t bytes = f.routesN() * sizeof(int32_t);
    asc_copy_gm2ub_align(ub<int32_t>(Ids), f.a.ids + first * f.routesN(), n, bytes, 0U, 0U, false,
                         asc_load_l2_cache_mode::NOTALLOC_KEEP, Workers * bytes, RouteBytes);
    fence<PIPE_MTE2, PIPE_S>(7);
    for (uint32_t i = 0; i < n; ++i) {
        auto* ids = ub<volatile int32_t>(Ids + i * RouteBytes);
        uint32_t masked = 0;
        for (uint32_t r = 0; r < f.routesN(); ++r) {
            if (ids[r] == -1) masked |= 1U << r;
        }
        ids[0] = static_cast<int32_t>(masked);
    }
}

template <bool Masked>
__aicore__ inline uint32_t routeMask(uint32_t i)
{
    if constexpr (Masked) return *ub<volatile uint32_t>(Ids + i * RouteBytes);
    return 0U;
}

// A failed speculative read is only retried once all routed row tails have
// arrived. These small samples suppress traffic; the full VF check still
// decides whether the result is allowed to reach GM.
template <bool Masked>
__aicore__ inline uint32_t resample(const Flow& f, uint32_t first, uint32_t blocked)
{
    const uint32_t routes = f.routesN(), bytes = bytesPerRow(f);
    fence<PIPE_S, PIPE_MTE2>(7);
    for (uint32_t bits = blocked; bits; bits &= bits - 1U) {
        const uint32_t i = lowest(bits);
        auto* tail = input(f, first + i * Workers) + bytes - Marker;
        auto* slot = ub<uint8_t>(Samples + i * routes * Marker);
        asc_copy_gm2ub_align(slot, tail, routes, Marker, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes,
                             Marker);
    }
    fence<PIPE_MTE2, PIPE_S>(7);
    uint32_t ready = 0;
    for (uint32_t bits = blocked; bits; bits &= bits - 1U) {
        const uint32_t i = lowest(bits);
        auto* sample = ub<volatile uint64_t>(Samples + i * routes * Marker);
        const uint32_t masked = routeMask<Masked>(i);
        uint32_t r = 0;
        while (r < routes && ((masked & (1U << r)) || sample[4U * r + 3U] != ~uint64_t{0})) ++r;
        if (r == routes) ready |= 1U << i;
    }
    return ready;
}

struct Frames {
    uint32_t head = 0, tail = 0, count = 0;
    uint32_t indices[MaxDepth]{};
    uint32_t depth = 1, stride = 0;

    // Fit complete routed and shared rows below the sentinel samples.
    // A single-token owner uses slot zero and needs no ring setup.
    __aicore__ inline void configure(const Flow& f)
    {
        stride = bytesPerRow(f) * (f.routesN() + f.sharedN());
        depth = 3U * stride <= Samples - Start ? 3U : (2U * stride <= Samples - Start ? 2U : 1U);
    }

    template <bool Preweight, bool Masked>
    __aicore__ inline void launch(const Flow& f, uint32_t first, uint32_t i)
    {
        const uint32_t token = first + i * Workers;
        const uint32_t id = 4U + tail;
        auto* tile = ub<bfloat16_t>(Start + tail * stride);
        waitFlag<PIPE_MTE3, PIPE_MTE2>(id);
        const uint32_t bytes = bytesPerRow(f);
        auto* payload = reinterpret_cast<__gm__ bfloat16_t*>(input(f, token));
        asc_copy_gm2ub_align(tile, payload, f.routesN(), bytes, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_KEEP,
                             bytes, bytes);
        if (f.sharedN()) {
            load(tile + f.routesN() * f.width(), f.output(true, token / 256U) + (token % 256U) * f.width(), bytes);
        }
        auto* routeWeights = ub<float>(Weights + tail * RouteBytes);
        if constexpr (!Preweight) {
            asc_copy_gm2ub_align(routeWeights, f.a.gates + token * f.routesN(), 1U, f.routesN() * sizeof(float), 0U, 0U,
                                 false, asc_load_l2_cache_mode::NOTALLOC_KEEP, f.routesN() * sizeof(float), RouteBytes);
        }
        fence<PIPE_MTE2, PIPE_V>(id);
        combine<Preweight, Masked>(tile, ub<uint16_t>(State + tail * Marker), routeWeights, f.width(), f.routesN(),
                                   f.sharedN(), routeMask<Masked>(i));
        signal<PIPE_V, PIPE_MTE3>(id);
        signal<PIPE_V, PIPE_S>(id);
        indices[tail] = i;
        tail = tail + 1U == depth ? 0U : tail + 1U;
        ++count;
    }

    // Return the logical token bit only if a new snapshot is required.
    __aicore__ inline uint32_t retire(const Flow& f, uint32_t first)
    {
        const uint32_t id = 4U + head;
        const uint32_t i = indices[head];
        waitFlag<PIPE_V, PIPE_S>(id);
        waitFlag<PIPE_V, PIPE_MTE3>(id);
        const bool retry = *ub<volatile uint16_t>(State + head * Marker) == 0xffffU;
        if (!retry) {
            auto* output = f.a.y + (first + i * Workers) * f.width();
            const uint32_t bytes = bytesPerRow(f);
            asc_copy_ub2gm_align(output, ub<bfloat16_t>(Start + head * stride), 1U, bytes,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
        }
        signal<PIPE_MTE3, PIPE_MTE2>(id);
        head = head + 1U == depth ? 0U : head + 1U;
        --count;
        return retry ? (1U << i) : 0U;
    }
};
}  // namespace striped

template <bool Trace, bool Preweight, bool Masked, class Tail>
__aicore__ inline void reduceRoutes(const Flow& f, Clock<Trace>& clock, uint32_t sub, Tail* tail)
{
    const uint32_t first = 2U * f.core + sub;
    if constexpr (Masked) striped::prepareMasks(f, first);
    if (f.a.bs <= striped::Workers) {
        // At most one token per owner, even when the local expert loads
        // are skewed. The last Sender and FIX handoff still belong to
        // service(), including for cores without an output token.
        if (!sub) striped::rearm(f);
        if (first >= f.a.bs) return;
        clock.start(Reduce, first, 1U);
        if (f.sharedN()) {
            while (!f.ready(SharedDown, 0, f.downCols())) {
                if constexpr (!std::is_void_v<Tail>) {
                    if (!tail->tasks.done && tail->issued(f)) tail->acknowledgeDown(f);
                }
            }
            asc_sync_data_barrier(DSB_DDR);
        }
        signal<PIPE_MTE3, PIPE_MTE2>(4);
        for (;;) {
            striped::Frames token{};
            token.launch<Preweight, Masked>(f, first, 0);
            if (!token.retire(f, first)) break;
            // A sample only decides when to retry. Every contributing
            // 512-byte segment is rechecked by the vector reduction.
            while (!striped::resample<Masked>(f, first, 1U)) {
            }
        }
        waitFlag<PIPE_MTE3, PIPE_MTE2>(4);
        fence<PIPE_MTE3, PIPE_S>(4);
        asc_sync_data_barrier(DSB_DDR);
        clock.stop(Reduce);
        return;
    }
    striped::Frames frames{};
    frames.configure(f);
#pragma unroll
    for (uint32_t s = 0; s < striped::MaxDepth; ++s)
        if (s < frames.depth) signal<PIPE_MTE3, PIPE_MTE2>(4U + s);
    if (!sub) striped::rearm(f);

    const uint32_t n = first < f.a.bs ? 1U + (f.a.bs - first - 1U) / striped::Workers : 0U;
    if (n) clock.start(Reduce, first, n);
    uint32_t pending = (1U << n) - 1U, blocked = 0U, shared = f.sharedN() ? 0U : ~0U, delay = 32U;
    uint32_t admitted = ~0U, recovery = 0;
    while (pending || blocked || frames.count) {
        if constexpr (!std::is_void_v<Tail>) {
            if (!tail->tasks.done && tail->issued(f)) tail->acknowledgeDown(f);
        }
        if (pending & ~shared) {
            // At stride 56 a group of four can cross a 256-row panel boundary.
            if constexpr (striped::Workers != 64U) {
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t panel = (first + i * striped::Workers) / 256U;
                    if (!(shared & (1U << i)) && f.ready(SharedDown, panel, f.downCols())) shared |= 1U << i;
                }
            } else
                for (uint32_t i = 0; i < n; i += 4U) {
                    if (!(shared & (1U << i)) && f.ready(SharedDown, i / 4U, f.downCols())) shared |= 15U << i;
                }
        }
        uint32_t ready = pending & shared & admitted;
        while (frames.count < frames.depth && ready) {
            const uint32_t i = striped::lowest(ready);
            frames.launch<Preweight, Masked>(f, first, i);
            pending &= ~(1U << i);
            ready &= ready - 1U;
        }
        if (frames.count) {
            const uint32_t missed = frames.retire(f, first);
            if (missed) {
                // Drain outstanding frames and probe the remaining row tails
                // together. A failed token always needs a positive probe.
                blocked |= missed;
                admitted = 0;
                recovery = frames.depth;
            } else {
                delay = 32U;
                if (recovery && --recovery == 0) admitted = ~0U;
            }
            continue;
        }
        const uint32_t probe = blocked | (pending & shared);
        if (probe) {
            const uint32_t arrived = striped::resample<Masked>(f, first, probe);
            blocked &= ~arrived;
            pending |= arrived;
            admitted |= arrived;
            if (arrived) continue;
        }
        const auto start = asc_get_system_cycle();
        while (asc_get_system_cycle() - start < delay) {
        }
        if (delay < 256U) delay *= 2U;
    }
#pragma unroll
    for (uint32_t s = 0; s < striped::MaxDepth; ++s)
        if (s < frames.depth) waitFlag<PIPE_MTE3, PIPE_MTE2>(4U + s);
    fence<PIPE_MTE3, PIPE_S>(4);
    asc_sync_data_barrier(DSB_DDR);
    if (n) clock.stop(Reduce);
}

// Choose once per AIV, before the retry loop. The mask flag is local and
// refreshed on every launch, including graph replay with different IDs.
template <bool Trace, bool Preweight, bool Variable, class Tail = void>
__aicore__ inline void reduce(const Flow& f, Clock<Trace>& clock, uint32_t sub, uint32_t encoded, Tail* tail = nullptr)
{
    if constexpr (Variable) {
        if (hasMaskedRoutes(encoded)) {
            reduceRoutes<Trace, Preweight, true>(f, clock, sub, tail);
            return;
        }
    }
    reduceRoutes<Trace, Preweight, false>(f, clock, sub, tail);
}
}  // namespace MegaMoePanel
