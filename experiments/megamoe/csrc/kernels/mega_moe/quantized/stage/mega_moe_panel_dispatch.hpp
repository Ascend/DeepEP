// Peer queue transport for Wave. C310 SIMT/MTE primitives adapted from
// DeepEP's LL implementation (Copyright (c) 2026 DeepSeek, MIT, see ../LICENSE.DeepSeek).
#pragma once

#include "../common/mega_moe_panel_schedule.hpp"
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>

namespace MegaMoePanel {
namespace routing {

constexpr uint32_t Threads = 512;
constexpr uint32_t Owners = Window::MatrixCores;
constexpr uint32_t Buckets = (Window::MaxExperts + Owners - 1U) / Owners;
constexpr uint32_t IndexBits = 14U;
constexpr uint32_t Mask = (1U << IndexBits) - 1U;
static_assert(Window::Rows * Window::MaxRoutes - 1U <= Mask);
static_assert(Window::MaxExperts * sizeof(uint32_t) <= Window::CountPage);
static_assert(Window::MaxExperts * Window::Rows * sizeof(uint64_t) <= Window::RecordPage);

// One epoch and row count per local expert, also published for empty experts.
constexpr uint32_t Reports = Window::Statistics + 8192;
static_assert(Reports + MaxLocal * sizeof(uint64_t) <= Protocol);

// Both prefix construction and lookup must enumerate the same permutation.
// The stride of nine rotates hosts on an eight-rank mesh. Use a unit stride
// if nine would revisit a source before the permutation is complete.
constexpr __aicore__ __attribute__((always_inline)) uint32_t source(uint32_t rank, uint32_t expert, uint32_t i,
                                                                  uint32_t world)
{
    const uint32_t step = world % 3U ? 9U : 1U;
    return (rank + 13U * expert + step * i) % world;
}

// A small batch fits a count, a flat slot and the complete FP32 gate
// into one store. The high tag bit distinguishes a live empty list from
// a retired head. A consumer always clears its slot before bank reuse.
constexpr uint32_t CountBits = 7U;
constexpr uint32_t HeadMask = ~((1U << (IndexBits + CountBits)) - 1U);
static_assert(Window::VectorCores < (1U << CountBits));

constexpr __aicore__ __attribute__((always_inline)) uint32_t headTag(uint32_t epoch)
{
    return 0x80000000U | (epoch << (IndexBits + CountBits));
}

constexpr __aicore__ __attribute__((always_inline)) uint32_t headOffset(uint32_t epoch)
{
    return Window::Heads + (epoch & 1U) * Window::HeadPage;
}

// Split one expert evenly into M256 panels. Interior cuts align to M16.
constexpr __aicore__ __attribute__((always_inline)) uint32_t cut(uint32_t n, uint32_t panels, uint32_t index)
{
    if (!index) return 0;
    if (index == panels) return n;
    const uint32_t units = (n + 15U) >> 4;
    return ((units * index + panels - 1U) / panels) << 4;
}

// Both directory and row tickets carry the generation. Consumers erase
// used entries before releasing the bank, including across a tag wrap.
constexpr __aicore__ __attribute__((always_inline)) uint32_t ticket(uint32_t epoch)
{
    return 0x80000000U | ((epoch << IndexBits) & 0x7fffffffU);
}

// A source owns one list per local expert. Group the first sixteen entries
// of those lists together. Each page has space for world * local lists.
constexpr __aicore__ __attribute__((always_inline)) uint32_t address(uint32_t peer, uint32_t expert,
                                                                     uint32_t ordinal, uint32_t local)
{
    return (peer * Window::Rows + (ordinal & ~15U)) * local + expert * 16U + (ordinal & 15U);
}

__aicore__ inline __gm__ uint64_t* list(__gm__ uint8_t* base, uint32_t epoch)
{
    return reinterpret_cast<__gm__ uint64_t*>(base + Window::Records + (epoch & 1U) * Window::RecordPage);
}

// Partition the global expert IDs across publishers. The segment for one
// publisher may cross rank boundaries or cover part of a large local shard.
template <bool Short>
__simt_vf__ __aicore__ __launch_bounds__(Threads) void exchange(__gm__ int32_t* ids, __gm__ uint32_t* gates,
                                                                __gm__ uint64_t* peers, __gm__ uint8_t* window,
                                                                __gm__ uint32_t* prefix, __gm__ Panel* panels,
                                                                __gm__ int32_t* counts, __gm__ uint32_t* total,
                                                                uint32_t items, uint32_t rank, uint32_t core,
                                                                uint32_t epoch, uint32_t local, uint32_t world)
{
    constexpr uint32_t Pitch = (Short ? Window::VectorCores : Window::Rows) + 1U;
    constexpr uint32_t MaxBuckets = Buckets;
    static_assert(MaxBuckets <= Threads && MaxBuckets * Owners >= Window::MaxExperts);
    const uint32_t experts = world * local;
    // Use half of the AIV0 lanes when their queues can hold every list
    // and one SIMT pass sees all slots. Other lanes can start expanding B.
    const bool group = Short && items <= Threads && experts <= (Owners / 2) * Buckets && local <= Owners / 2;
    const uint32_t writers = group ? Owners / 2 : Owners;
    const uint32_t span = (experts + writers - 1U) / writers;
    const uint32_t base = core * span;
    const uint32_t left = base < experts ? experts - base : 0U;
    const uint32_t buckets = left < span ? left : span;
    if (!buckets && core >= local) return;

    alignas(32) __ubuf__ uint32_t length[MaxBuckets];
    alignas(32) __ubuf__ uint32_t queue[MaxBuckets * Pitch];
    alignas(32) __ubuf__ uint64_t destinations[MaxBuckets];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid / 32U, lane = tid % 32U;
    const uint32_t page = Window::Directory + (epoch & 1U) * Window::CountPage;
    const uint32_t generation = ticket(epoch);
    if (tid < buckets) {
        destinations[tid] = peers[(base + tid) / local];
        length[tid] = 0;
    }
    asc_syncthreads();
    for (uint32_t flat = tid; flat < items; flat += Threads) {
        const uint32_t bucket = static_cast<uint32_t>(ids[flat]) - base;
        if (bucket < buckets) {
            // The routing contract permits at most one visit per token per expert.
            const uint32_t i = asc_atomic_add(length + bucket, 1U);
            queue[Pitch * bucket + i] = flat;
        }
    }
    asc_syncthreads();

    // Post every count (including zero) before the receiving warp can poll.
    // Each independent row ticket binds the weight and token slot atomically.
    if (tid < buckets) {
        auto* target = reinterpret_cast<__gm__ uint8_t*>(destinations[tid]);
        const uint32_t index = rank * local + (base + tid) % local;
        if constexpr (Short) {
            const uint32_t n = length[tid];
            uint64_t head = headTag(epoch) | (n << IndexBits);
            if (n) {
                const uint32_t flat = queue[Pitch * tid];
                head |= (static_cast<uint64_t>(gates[flat]) << 32) | flat;
            }
            auto* dst = reinterpret_cast<__gm__ uint64_t*>(target + headOffset(epoch));
            asc_stcg(dst + index, head);
        } else {
            auto* dst = reinterpret_cast<__gm__ uint32_t*>(target + page);
            asc_stcg(dst + index, generation | length[tid]);
        }
    }
    if (core < local) asc_syncthreads();
    for (uint32_t id = warp; id < buckets; id += Threads / 32U) {
        auto* target = reinterpret_cast<__gm__ uint8_t*>(destinations[id]);
        auto* records = reinterpret_cast<__gm__ uint64_t*>(target + Window::Records + (epoch & 1U) * Window::RecordPage);
        const uint32_t expert = (base + id) % local;
        for (uint32_t i = lane + uint32_t(Short); i < length[id]; i += 32U) {
            const uint32_t flat = queue[Pitch * id + i];
            const uint64_t value = (static_cast<uint64_t>(gates[flat]) << 32) | generation | flat;
            asc_stcg(records + address(rank, expert, i, local), value);
        }
    }
    if (core >= local || warp != Threads / 32U - 1U) return;

    auto* reports = reinterpret_cast<__gm__ uint64_t*>(window + Reports);
    auto* incoming = reinterpret_cast<__gm__ volatile uint32_t*>(window + page);
    const uint32_t stride = (world + 7U) & ~7U;
    for (uint32_t expert = core; expert < local; expert += Owners) {
        uint32_t sum = 0;
        for (uint32_t first = 0; first < world; first += 32U) {
            const uint32_t i = first + lane;
            uint32_t row = 0;
            // Inactive lanes contribute zero to the scan and never touch a peer.
            if (i < world) {
                const uint32_t index = source(rank, expert, i, world) * local + expert;
                if constexpr (Short) {
                    auto* head = reinterpret_cast<__gm__ volatile uint64_t*>(window + headOffset(epoch)) + index;
                    do {
                        row = static_cast<uint32_t>(*head);
                    } while ((row & HeadMask) != headTag(epoch));
                    row = (row & ~HeadMask) >> IndexBits;
                    if (!row) *head = 0;  // The puller retires nonempty heads.
                } else {
                    auto* count = incoming + index;
                    do {
                        row = *count;
                    } while ((row & ~Mask) != generation);
                    *count = 0;
                    row &= Mask;
                }
            }
#pragma unroll
            for (uint32_t offset = 1; offset < 32U; offset <<= 1) {
                const uint32_t prev = asc_shfl_up(row, offset);
                if (lane >= offset) row += prev;
            }
            row += sum;
            if (i < stride) asc_stcg(prefix + expert * stride + i, row);
            sum = asc_shfl(row, 31);
        }
        if (!lane && counts) counts[expert] = static_cast<int32_t>(sum);
        asc_threadfence();
        if (!lane) asc_stcg(reports + expert, (static_cast<uint64_t>(epoch) << 32) | sum);
    }
    if (core) return;

    // All local reports owned by core zero are ready before it starts to
    // wait on the other cores. Carry the panel count across groups of 32.
    uint32_t written = 0;
    auto* ready = reinterpret_cast<__gm__ volatile uint64_t*>(reports);
    for (uint32_t first = 0; first < local; first += 32U) {
        const uint32_t expert = first + lane;
        uint32_t n = 0;
        if (expert < local) {
            uint64_t report;
            do {
                report = ready[expert];
            } while (static_cast<uint32_t>(report >> 32) != epoch);
            n = static_cast<uint32_t>(report);
        }
        const uint32_t count = (n + 255U) >> 8;
        uint32_t end = count;
#pragma unroll
        for (uint32_t offset = 1; offset < 32U; offset <<= 1) {
            const uint32_t prev = asc_shfl_up(end, offset);
            if (lane >= offset) end += prev;
        }
        for (uint32_t j = 0; j < count; ++j) {
            auto* panel = panels + written + (end - count) + j;
            const uint32_t begin = cut(n, count, j);
            asc_stcg(&panel->expert, expert);
            asc_stcg(&panel->first, begin);
            asc_stcg(&panel->rows, cut(n, count, j + 1U) - begin);
        }
        written += asc_shfl(end, 31);
    }
    asc_threadfence();
    if (!lane) asc_stcg(total, written + 1U);
}

}  // namespace routing

template <bool Short, bool Trace>
__aicore__ inline void publish(const Flow& f, Clock<Trace>& clock)
{
    const auto& a = f.a;
    clock.start(Metadata);
    // Leave the first shared G1 consumers available while receivers poll counts.
    const uint32_t shift = Packed && f.sharedN() && a.bs <= 256U ? f.upCols() / 2U : 0U;
    const uint32_t owner = (f.core + routing::Owners - shift) & (routing::Owners - 1U);
    asc_vf_call<routing::exchange<Short>>(
        dim3(routing::Threads, 1, 1), a.ids, reinterpret_cast<__gm__ uint32_t*>(a.gates), a.peers, a.window,
        f.prefix(0), f.panels(), a.counts, f.total(), a.bs * f.routesN(), a.rank, owner, f.epoch, f.locals(), a.world);
    fence<PIPE_V, PIPE_S>(0);
    clock.stop(Metadata);
}

struct Puller {
    static constexpr uint32_t Stages = 2U;
    static constexpr uint32_t MaxWidth = Window::MaxWidth / Flow::Packing;
    static constexpr uint32_t MaxScale = Window::MaxWidth / 32;
    static constexpr uint32_t Data = 132U << 10;
    static constexpr uint32_t Scale = Data + Stages * MaxWidth;
    static constexpr uint32_t Bases = Scale + Stages * MaxScale;
    static constexpr uint32_t Ends = Bases + Window::Peers * sizeof(uint64_t);
    // Each expert prefix is rounded to a whole 32-byte DMA record.
    static constexpr uint32_t Delta = Ends + (Window::MaxExperts + 7U * MaxLocal) * sizeof(uint32_t);
    static constexpr uint32_t Directory = Delta + 32;
    static constexpr uint32_t Page = 256U;
    static_assert(sizeof(Panel) == 12 && Directory + Page * sizeof(Panel) <= (164U << 10));

    bool done = false;
    uint32_t blocks = 0, block = 0, stage = 0;
    uint32_t first = 0, expert = 0, cursor = 0, limit = 0;
    uint32_t peer = 0, begin = 0, end = 0;

    template <typename T>
    __aicore__ static inline __ubuf__ T* ub(uint32_t offset)
    {
        return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(offset));
    }

    __aicore__ inline void init(const Flow& f)
    {
        // Prime the address cache while sub0 is still counting routes.
        const uint32_t bytes = f.a.world * sizeof(uint64_t);
        asc_copy_gm2ub_align(ub<uint8_t>(Bases), reinterpret_cast<__gm__ uint8_t*>(f.a.peers), 1, bytes, 0, 0, false,
                             asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, Window::Peers * sizeof(uint64_t));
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

    __aicore__ inline void acquire(const Flow& f, uint32_t size)
    {
        asc_sync_data_barrier(DSB_DDR);
        blocks = panelCount(size);
        done = !blocks;
        if (!done) {
            fence<PIPE_S, PIPE_MTE2>(2);
            const uint32_t bytes = f.locals() * ((f.a.world + 7U) & ~7U) * sizeof(uint32_t);
            asc_copy_gm2ub_align(ub<uint32_t>(Ends), f.prefix(0), 1, bytes, 0, 0, false,
                                 asc_load_l2_cache_mode::NOTALLOC_KEEP, bytes, bytes);
            readPage(f);
        }
        // Also order the address-table prefetch when the rank receives no rows.
        fence<PIPE_MTE2, PIPE_S>(2);
    }

    __aicore__ inline uint32_t openPanel(const Flow& f)
    {
        if (block && block % Page == 0) {
            fence<PIPE_S, PIPE_MTE2>(2);
            readPage(f);
            fence<PIPE_MTE2, PIPE_S>(2);
        }
        auto* panel = ub<volatile uint32_t>(Directory) + 3 * (block % Page);
        expert = panel[0];
        first = panel[1];
        return panel[2];
    }

    // Find the first source whose inclusive row count exceeds the cursor.
    // Empty experts never have panels. Padding is not part of the search.
    __aicore__ inline void locate(const Flow& f)
    {
        const uint32_t world = f.a.world;
        auto* p = ub<volatile uint32_t>(Ends) + expert * ((world + 7U) & ~7U);
        uint32_t i = 0;
#pragma unroll
        for (uint32_t stride = Window::Peers / 2U; stride; stride >>= 1) {
            if (i + stride < world && p[i + stride - 1U] <= cursor) i += stride;
        }
        begin = i ? p[i - 1U] : 0U;
        end = p[i];
        peer = routing::source(f.a.rank, expert, i, world);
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
        if (cursor >= end) locate(f);
        auto* table = routing::list(f.a.window, f.epoch);
        const uint32_t ordinal = cursor - begin;
        const bool head = Window::singleOwner(f.a.bs) && !ordinal;
        auto* heads = reinterpret_cast<__gm__ uint64_t*>(f.a.window + routing::headOffset(f.epoch));
        auto* ptr = head ? heads + peer * f.locals() + expert
                         : table + routing::address(peer, expert, ordinal, f.locals());
        const uint32_t tag = routing::ticket(f.epoch);
        uint64_t a = asc_load_dev(ptr);
        if (head ? (static_cast<uint32_t>(a) & routing::HeadMask) != routing::headTag(f.epoch)
                 : (static_cast<uint32_t>(a) & ~routing::Mask) != tag) return false;
        uint32_t token = (static_cast<uint32_t>(a) & routing::Mask) / f.routesN();

        // Probe once. Both rows belong to the same peer and expert, so
        // a descending pair can travel as one ascending DMA. Swap the
        // entire ticket: payload, routing weight and return tag stay paired.
        uint32_t n = 1, pitch = 1;
        uint64_t b = 0;
        if (!head && cursor + 1 < stop && cursor + 1 < end && stage + 1 < Stages && (ordinal & 15U) != 15U) {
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
        asc_store_dev(ptr, uint64_t{0});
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
            if (!blocks) {
                const uint32_t encoded = asc_load_dev(f.total());
                if (!encoded) return false;
                acquire(f, encoded);
                if (done) return true;
            }
            const uint32_t rows = openPanel(f);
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

}  // namespace MegaMoePanel
