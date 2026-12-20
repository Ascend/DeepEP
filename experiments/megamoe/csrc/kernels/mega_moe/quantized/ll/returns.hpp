// EP64 Wave row-striped return pipeline. The C310 queue format and
// segment sentinel protocol follow the DeepEP LL study (DeepSeek 2026,
// MIT, see LICENSE). The two result banks must start filled with 0xff.
#pragma once
#include "plan.hpp"
#include <type_traits>
#include "../common/mega_moe_peer_policy.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"

namespace NativeWave::LL {
namespace striped {
using Lane = MegaMoeUrma::DirectUrmaLane;
constexpr uint32_t Width = Window::Width;
constexpr uint32_t Routes = Window::Routes;
constexpr uint32_t Row = Width * sizeof(bfloat16_t);
constexpr uint32_t Segment = 512U;
constexpr uint32_t Marker = 32U;
constexpr uint32_t Cores = 32U;
constexpr uint32_t Keep = Dynamic ? 2U : 4U;
constexpr uint32_t MaxRow = Dynamic ? Window::MaxWidth * sizeof(bfloat16_t) : Row;
constexpr uint32_t MaxRoutes = Dynamic ? Window::MaxRoutes : Routes;
constexpr uint32_t Burst = 32U;
constexpr uint32_t Page = 256U;
constexpr uint32_t CopyArea = 172U << 10;
constexpr uint32_t Map = CopyArea + Keep * MaxRow;
constexpr uint32_t Batch = 216U << 10;
constexpr uint32_t Panels = 220U << 10;
constexpr uint32_t Tags = 223U << 10;
constexpr uint32_t Cache = Window::Ready + 65536U;
constexpr uint32_t CacheStride = 8192U;
static_assert(Window::Peers == 64U && Width == 5120U && Routes == 6U && Row % Segment == 0);
static_assert(Window::BankBytes == Window::Rows * Routes * Row);
static_assert(Cache + Cores * CacheStride <= Window::Statistics);
static_assert(Batch + (Burst + 1U) * Lane::kWqeBytes <= Panels);
static_assert(Panels + Page * sizeof(Panel) <= Tags && Tags + 256U * sizeof(uint32_t) <= (228U << 10));

template<class T>
__aicore__ inline __ubuf__ T* ub(uint32_t bytes)
{
    return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(bytes));
}

__aicore__ inline uint32_t bytesPerRow(const Flow& f)
{
    return f.width() * sizeof(bfloat16_t);
}

__aicore__ inline uint32_t bank(const Flow& f, uint32_t epoch)
{
    if constexpr (Dynamic) return Window::Results + (epoch & 1U) * Window::bankBytes(f.width(), f.routesN());
    return Window::Results + (epoch & 1U) * Window::BankBytes;
}

template<class T>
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
static_assert(MapBytes % 32U == 0U && Map + MapBytes <= Batch && 64U + MapBytes <= CacheStride);

struct Transmitter {
    Lane queue;
    uint32_t checkpoint = 0, staged = 0, limit = 0;

    __aicore__ inline void build(const Flow& f, uint32_t plane)
    {
        auto* handles = reinterpret_cast<__gm__ uint64_t*>(f.a.channels) + plane * Window::Peers;
        for (uint32_t peer = 0; peer < Window::Peers; ++peer) {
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
            dst->target = uint64_t(path.tpID & 0xffffffU) | (1ULL << 24U) |
                          (uint64_t(access.tokenId & 0xfffffU) << 32U);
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
        // Keep the same SQ for all panels. In the seven-expert layout,
        // adjacent groups of four owners cover the 3:1 bandwidth split.
        const uint32_t plane = Local == 7 ? uint32_t(((f.core + (f.a.rank >> 3)) & 3U) == 3U)
                                          : MegaMoeOptimizedImpl::ReturnPlane(f.a.rank, f.core);
        const uint32_t owner = (f.core + (f.a.rank & 56U) + 8U) & 63U;
        auto* cache = f.a.window + Cache + f.core * CacheStride;
        auto* tag = reinterpret_cast<__gm__ uint64_t*>(cache);
        // A registered uint64_t handle table can be reused by plans
        // selecting different planes. Include the plane in its free low bit.
        const uint64_t key = f.a.channels | plane;
        const bool hot = asc_load_dev(tag) == key;
        if (hot) {
            load(ub<uint8_t>(Map), cache + 64U, MapBytes);
            signal<PIPE_MTE2, PIPE_S>(4);
        }
        // Only immutable destination data is cached. The hardware channel
        // cursors, including the wrap phase, always come from this launch.
        queue.Init(f.a.channels, owner, plane, Window::Peers);
        const uint32_t fit = MegaMoeOptimizedImpl::ReturnBatchRows(f.a.bs, queue.sqDepth);
        limit = fit < Burst ? fit : Burst;
        if (!limit || queue.sqDepth > 65536U || (queue.sqDepth & (queue.sqDepth - 1U)) ||
            queue.cqDepth < 2U || (queue.cqDepth & (queue.cqDepth - 1U)) ||
            queue.completed != queue.completions || queue.startHead != queue.head) {
            aclshmemi_kernel_abort("LL: incompatible or busy striped CTP queue %u\n", owner);
        }
        checkpoint = queue.head;
        if (hot) {
            waitFlag<PIPE_MTE2, PIPE_S>(4);
        } else {
            build(f, plane);
            fence<PIPE_S, PIPE_MTE3>(5);
            asc_copy_ub2gm_align(cache + 64U, ub<uint8_t>(Map), 1U, MapBytes,
                                 asc_store_l2_cache_mode::NORMAL_LAST_VICTIM, MapBytes, MapBytes);
            fence<PIPE_MTE3, PIPE_S>(5);
            asc_sync_data_barrier(DSB_DDR);
            asc_store_dev(tag, key);
        }
    }

    // One outstanding checkpoint at a time. Its saved monotonic head
    // excludes all later unsignaled writes even across a ring wrap.
    template<bool Wait>
    __aicore__ inline void poll()
    {
        if (queue.completed == queue.completions) return;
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
        if (!staged && (!final || queue.head == checkpoint)) return;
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
    uint32_t sent = 0, local = 0, trigger = 0;
    uint32_t tagsThrough = 0;
    bool done = false;
    uint32_t loaded = 0;

    __aicore__ inline void init(const Flow& f)
    {
        // A single short row should already be on the wire when its
        // owner waits for the next G2. The fenced tail stays unchanged.
        const uint32_t work = f.a.bs * f.routesN();
        const uint32_t stripe = f.locals() * striped::Cores;
        trigger = work < stripe ? 1U : (work <= 2U * stripe ? 2U : (work <= 8U * stripe ? 4U : 12U));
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
            const bool group = fetch && !(block & 3U) && block + 4U <= blocks &&
                               f.ready(Pulled, block + 1U, 32U) && f.ready(Pulled, block + 2U, 32U) &&
                               f.ready(Pulled, block + 3U, 32U);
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
        const uint32_t next = (cursor + Flow::StripeStep) & 31U;
        const bool single = next < lastRows && next + striped::Cores >= lastRows;
        const bool valid = single && f.ready(Pulled, block + 1U, lastRows < 32U ? lastRows : 32U);
        loadTags(f, count);
        if (next >= lastRows) return true;
        if (!valid) return false;
        const uint32_t peer = asc_load_dev(f.returnTag(block + 1U, next)) >> 16U;
        return (peer >> 3U) == (f.a.rank >> 3U);
    }

    __aicore__ inline uint32_t tagAt(const Flow& f) const
    {
        auto* tags = striped::ub<volatile uint32_t>(striped::Tags);
        if (f.booked(block)) return tags[(block & 3U) * 8U + (cursor >> 5U)];
        return rows > 96U ? tags[cursor] : asc_load_dev(f.routes(block) + cursor);
    }

    __aicore__ inline void copy(__gm__ bfloat16_t* dst, __gm__ bfloat16_t* src, uint32_t bytes)
    {
        const uint32_t slot = local % striped::Keep;
        const uint32_t event = slot + 4U;
        auto* row = striped::ub<bfloat16_t>(striped::CopyArea + slot * striped::MaxRow);
        if (local++ >= striped::Keep) waitFlag<PIPE_MTE3, PIPE_MTE2>(event);
        striped::load(row, src, bytes);
        fence<PIPE_MTE2, PIPE_MTE3>(event);
        asc_copy_ub2gm_align(dst, row, 1U, bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
        signal<PIPE_MTE3, PIPE_MTE2>(event);
    }

    template<bool Trace>
    __aicore__ inline bool step(const Flow& f, Clock<Trace>& clock)
    {
        if (done) return false;
        if (!loaded) {
            const uint32_t encoded = asc_load_dev(f.total());
            if (!encoded) return false;
            asc_sync_data_barrier(DSB_DDR);
            blocks = panelCount(encoded);
            if (blocks && !(!Dynamic && (encoded & InlinePanels))) page(f);
            loaded = encoded;
        }
        if (block < blocks) {
            bool seal = false;
            if (!rows) {
                auto* p = striped::ub<volatile uint32_t>(striped::Panels) + 3U * (block % striped::Page);
                // Rotate the partial stripe independently of route order.
                if constexpr (Local == 7) {
                    // Dephase traffic across the local host and the remote
                    // ingress ports. Translation preserves exact row ownership.
                    const uint32_t phase = (f.a.rank >> 1) + 2U * (f.a.rank >> 3) + 3U;
                    cursor = (f.core + Flow::StripeStep * block - phase) & 31U;
                } else {
                    cursor = (f.core + Flow::StripeStep * block) & 31U;
                }
                const uint32_t count = !Dynamic && (loaded & InlinePanels) ? inlineRows(loaded, block) : p[2];
                if (cursor < count) {
                    if (!f.ready(Down, block, f.downCols())) {
                        if (tx.staged >= trigger) tx.flush(false);
                        else tx.poll<false>();
                        return false;
                    }
                    // Only look forward within a resident directory page.
                    // A short penultimate stripe retires in this service turn.
                    if (block + 2U == blocks && count <= 2U * striped::Cores &&
                        block % striped::Page + 1U < striped::Page) {
                        const uint32_t lastRows = !Dynamic && (loaded & InlinePanels) ?
                                                  inlineRows(loaded, block + 1U) : p[5];
                        seal = acquireShortTail(f, count, lastRows);
                    } else {
                        loadTags(f, count);
                    }
                }
                rows = count;
            }
            if (cursor < rows) {
                clock.start(Push, block, cursor);
                // Bound the service quantum so AIC can keep retiring FIX.
                const uint32_t bound = cursor + 4U * striped::Cores;
                for (; cursor < rows && cursor < bound; cursor += striped::Cores) {
                    const uint32_t tag = tagAt(f);
                    const uint32_t peer = tag >> 16U;
                    const uint32_t bytes = striped::bytesPerRow(f);
                    const uint32_t offset = striped::bank(f, f.epoch) + (tag & 0xffffU) * bytes;
                    auto* src = f.output(false, block) + cursor * f.width();
                    auto* dst = striped::ub<striped::Address>(striped::Map) + peer;
                    if ((peer >> 3U) == (f.a.rank >> 3U)) {
                        copy(reinterpret_cast<__gm__ bfloat16_t*>(dst->base + offset), src, bytes);
                    } else {
                        tx.write(dst, offset, src, bytes);
                        ++sent;
                    }
                }
                clock.stop(Push);
                if (cursor < rows) return true;
            }
            // No remote rows remain. The final MTE still needs its Down,
            // and the ordinary final flush is a no-op after this checkpoint.
            if (seal) tx.flush(true);
            rows = 0;
            if (++block < blocks) {
                if (!(block % striped::Page)) page(f);
                return true;
            }
        }
        clock.start(Finalize);
        tx.flush(true);
        for (uint32_t i = 0; i < striped::Keep && i < local; ++i) waitFlag<PIPE_MTE3, PIPE_MTE2>(4U + i);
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
constexpr uint32_t Depth = Dynamic ? 1U : 3U;
constexpr uint32_t State = 256;
constexpr uint32_t Fill = 512;
constexpr uint32_t Start = 4096;
constexpr uint32_t Frame = Dynamic ? (208U << 10) : (Routes + 1U) * Row;
constexpr uint32_t Samples = 216U << 10;
constexpr uint32_t MaxTokens = Window::Rows / Window::Peers;
static_assert(State + Depth * Marker <= Fill && Fill + Marker <= Start);
static_assert(Start + Depth * Frame <= Samples && Samples + MaxTokens * MaxRoutes * Marker <= (228U << 10));
static_assert(Window::Ready + Cores * 64U <= Cache && MaxRoutes * Window::Rows * (MaxRow / Segment) / Cores < 65536U);

// No rank can send the next contents of this inactive bank until it sees
// our next invocation's count. Every AIV0 (including idle ones) rearms a
// stripe of the previous extent before this invocation retires locally.
__aicore__ inline void rearm(const Flow& f)
{
    auto* prev = reinterpret_cast<__gm__ uint32_t*>(f.a.window + Window::Ready + f.core * 64U);
    const uint32_t length = asc_load_dev(prev);
    asc_store_dev(prev, f.a.bs);
    const uint32_t begin = length * f.core / Cores;
    const uint32_t end = length * (f.core + 1U) / Cores;
    if (begin == end) return;
    auto* stamp = ub<uint64_t>(Fill);
#pragma unroll
    for (uint32_t i = 0; i < Marker / sizeof(uint64_t); ++i) stamp[i] = ~uint64_t{0};
    const uint32_t stride = f.routesN() * bytesPerRow(f);
    auto* dst = f.a.window + bank(f, f.epoch ^ 1U) + begin * stride + Segment - Marker;
    uint32_t n = (end - begin) * (stride / Segment);
    fence<PIPE_S, PIPE_MTE3>(5);
    if constexpr (Dynamic) {
        // The largest legal frame spans more segments than a single
        // 12-bit burst count can describe over an owner's token stripe.
        constexpr uint32_t batch = 4095U;
        while (n > batch) {
            asc_copy_ub2gm_align(dst, ub<uint8_t>(Fill), batch, Marker,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, Segment, 0U);
            dst += batch * Segment;
            n -= batch;
        }
    }
    asc_copy_ub2gm_align(dst, ub<uint8_t>(Fill), n, Marker, asc_store_l2_cache_mode::NOTALLOC_CLEAN, Segment, 0U);
}

// Accumulate the ordered FP32 sum of the preweighted BF16 routes, then
// the optional shared row. C310 delivers 512-byte segments. The second vector in
// every segment includes its protected 32-byte marker. Inputs are finite,
// so the reserved 0xffff BF16 NaN cannot arise from a valid routed row.
__simd_vf__ inline void combine(__ubuf__ bfloat16_t* rows, __ubuf__ uint16_t* status,
                                uint32_t hidden, uint32_t topk, uint32_t shared)
{
    constexpr uint32_t V = Segment / (2U * sizeof(bfloat16_t));
    const uint32_t width = Dynamic ? hidden : Width;
    const uint32_t routed = Dynamic ? topk : Routes;
    const uint32_t total = Dynamic ? topk + shared : Routes + 1U;
    const auto all = asc_create_mask_b16(PAT_ALL);
    const auto wide = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero;
    vector_uint16_t maximum;
    asc_duplicate_scalar(zero, 0);
    asc_duplicate_scalar(maximum, uint16_t{0});
    auto* output = rows;
    for (uint32_t col = 0; col < width; col += 2U * V) {
#pragma unroll
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t x = col + half * V;
            vector_float left, right;
            vector_bfloat16_t first;
            asc_loadalign(first, rows + x);
            if (half) asc_max(maximum, maximum, reinterpret_cast<vector_uint16_t&>(first), all);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(left),
                      reinterpret_cast<vector_bfloat16_t&>(right), zero, first);
#if DEEPEP_LL_LOCAL != 0
#pragma unroll
#endif
            for (uint32_t r = 1; r < total; ++r) {
                vector_bfloat16_t val;
                asc_loadalign(val, rows + r * width + x);
                if (half && r < routed) asc_max(maximum, maximum, reinterpret_cast<vector_uint16_t&>(val), all);
                vector_float l, h;
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(l), reinterpret_cast<vector_bfloat16_t&>(h), zero, val);
                asc_add(left, left, l, wide);
                asc_add(right, right, h, wide);
            }
            vector_bfloat16_t a, b, out, unused;
            asc_float2bfloat16_rn(a, left, wide, ASC_POSITION_EVEN);
            asc_float2bfloat16_rn(b, right, wide, ASC_POSITION_EVEN);
            asc_deintlv(out, unused, a, b);
            asc_storealign_postupdate(output, out, V, all);
        }
    }
    asc_reduce_max(maximum, maximum, all);
    asc_storealign_1st(status, maximum, 0);
}

__aicore__ inline uint32_t lowest(uint32_t bits)
{
    return static_cast<uint32_t>(asc_ffz(~uint64_t(bits)));
}

__aicore__ inline __gm__ uint8_t* input(const Flow& f, uint32_t token)
{
    return f.a.window + bank(f, f.epoch) + token * f.routesN() * bytesPerRow(f);
}

// A failed speculative read is only retried once all routed row tails have
// arrived. These small samples suppress traffic; the full VF check still
// decides whether the result is allowed to reach GM.
__aicore__ inline uint32_t resample(const Flow& f, uint32_t first, uint32_t blocked)
{
    const uint32_t routes = f.routesN(), bytes = bytesPerRow(f);
    fence<PIPE_S, PIPE_MTE2>(7);
    for (uint32_t bits = blocked; bits; bits &= bits - 1U) {
        const uint32_t i = lowest(bits);
        auto* tail = input(f, first + i * Window::Peers) + bytes - Marker;
        auto* slot = ub<uint8_t>(Samples + i * routes * Marker);
        asc_copy_gm2ub_align(slot, tail, routes, Marker, 0U, 0U, false,
                             asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, Marker);
    }
    fence<PIPE_MTE2, PIPE_S>(7);
    uint32_t ready = 0;
    for (uint32_t bits = blocked; bits; bits &= bits - 1U) {
        const uint32_t i = lowest(bits);
        auto* sample = ub<volatile uint64_t>(Samples + i * routes * Marker);
        uint32_t r = 0;
        while (r < routes && sample[4U * r + 3U] != ~uint64_t{0}) ++r;
        if (r == routes) ready |= 1U << i;
    }
    return ready;
}

struct Frames {
    uint32_t head = 0, tail = 0, count = 0;
    uint32_t indices[Depth]{};

    __aicore__ inline void launch(const Flow& f, uint32_t first, uint32_t i)
    {
        const uint32_t token = first + i * Window::Peers;
        const uint32_t id = 4U + tail;
        auto* tile = ub<bfloat16_t>(Start + tail * Frame);
        waitFlag<PIPE_MTE3, PIPE_MTE2>(id);
        const uint32_t bytes = bytesPerRow(f);
        auto* payload = reinterpret_cast<__gm__ bfloat16_t*>(input(f, token));
        if constexpr (Dynamic) {
            asc_copy_gm2ub_align(tile, payload, f.routesN(), bytes, 0U, 0U, false,
                                 asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, bytes);
        } else {
            load(tile, payload, Routes * Row);
        }
        if (f.sharedN()) {
            load(tile + f.routesN() * f.width(), f.output(true, token / 256U) + (token % 256U) * f.width(), bytes);
        }
        fence<PIPE_MTE2, PIPE_V>(id);
        combine(tile, ub<uint16_t>(State + tail * Marker), f.width(), f.routesN(), f.sharedN());
        signal<PIPE_V, PIPE_MTE3>(id);
        signal<PIPE_V, PIPE_S>(id);
        indices[tail] = i;
        tail = tail + 1U == Depth ? 0U : tail + 1U;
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
            auto* output = f.a.y + (first + i * Window::Peers) * f.width();
            const uint32_t bytes = bytesPerRow(f);
            asc_copy_ub2gm_align(output, ub<bfloat16_t>(Start + head * Frame), 1U, bytes,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
        }
        signal<PIPE_MTE3, PIPE_MTE2>(id);
        head = head + 1U == Depth ? 0U : head + 1U;
        --count;
        return retry ? (1U << i) : 0U;
    }
};
}  // namespace striped

template<bool Trace, class Tail = void>
__aicore__ inline void reduce(const Flow& f, Clock<Trace>& clock, uint32_t sub, Tail* tail = nullptr)
{
    const uint32_t first = 2U * f.core + sub;
    if (f.a.bs <= Window::Peers) {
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
            token.launch(f, first, 0);
            if (!token.retire(f, first)) break;
            // A sample only decides when to retry. Every contributing
            // 512-byte segment is rechecked by the vector reduction.
            while (!striped::resample(f, first, 1U)) {}
        }
        waitFlag<PIPE_MTE3, PIPE_MTE2>(4);
        fence<PIPE_MTE3, PIPE_S>(4);
        asc_sync_data_barrier(DSB_DDR);
        clock.stop(Reduce);
        return;
    }
#pragma unroll
    for (uint32_t s = 0; s < striped::Depth; ++s) signal<PIPE_MTE3, PIPE_MTE2>(4U + s);
    if (!sub) striped::rearm(f);

    const uint32_t n = first < f.a.bs ? 1U + (f.a.bs - first - 1U) / Window::Peers : 0U;
    if (n) clock.start(Reduce, first, n);
    striped::Frames frames{};
    uint32_t pending = (1U << n) - 1U, blocked = 0U, shared = f.sharedN() ? 0U : ~0U, delay = 32U;
    while (pending || blocked || frames.count) {
        if constexpr (!std::is_void_v<Tail>) {
            if (!tail->tasks.done && tail->issued(f)) tail->acknowledgeDown(f);
        }
        if (pending & ~shared) {
            // Four tokens at stride 64 always share a GMM2 panel.
            for (uint32_t i = 0; i < n; i += 4U) {
                if (!(shared & (1U << i)) && f.ready(SharedDown, i / 4U, f.downCols())) shared |= 15U << i;
            }
        }
        while (frames.count < striped::Depth && (pending & shared)) {
            const uint32_t i = striped::lowest(pending & shared);
            frames.launch(f, first, i);
            pending &= ~(1U << i);
        }
        if (frames.count) {
            const uint32_t missed = frames.retire(f, first);
            blocked |= missed;
            if (!missed) delay = 32U;
            continue;
        }
        if (blocked) {
            const uint32_t arrived = striped::resample(f, first, blocked);
            blocked &= ~arrived;
            pending |= arrived;
            if (arrived) continue;
        }
        const auto start = asc_get_system_cycle();
        while (asc_get_system_cycle() - start < delay) {}
        if (delay < 256U) delay *= 2U;
    }
#pragma unroll
    for (uint32_t s = 0; s < striped::Depth; ++s) waitFlag<PIPE_MTE3, PIPE_MTE2>(4U + s);
    fence<PIPE_MTE3, PIPE_S>(4);
    asc_sync_data_barrier(DSB_DDR);
    if (n) clock.stop(Reduce);
}
}  // namespace NativeWave::LL
