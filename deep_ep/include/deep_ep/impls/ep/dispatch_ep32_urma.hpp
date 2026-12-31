#pragma once

#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <simt_api/device_atomic_functions.h>
#include <simt_api/device_sync_functions.h>
#include <simt_api/device_warp_functions.h>
#include <device/gm2gm/engine/shmem_device_udma.h>
#include <deep_ep/layout/ep/ep32_roce_protocol.hpp>

namespace deep_ep::ep32_roce {
inline constexpr aclshmemx_udma_op_config_t deferRo{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};

__simt_vf__ __launch_bounds__(32) inline void FillGeneration(__ubuf__ uint32_t* words, uint32_t blocks, uint32_t epoch)
{
    const uint32_t i = threadIdx.x;
    if (i >= blocks) return;
    auto* f = words + i * 128U + 120U;
    f[0] = i ? 0x3f800000U : 0x3fc00000U;
    f[1] = 0x3f800000U;
    f[2] = GenerationWord(epoch);
    f[3] = f[2] ^ 0x80000000U;
    f[4] = GenerationWord(epoch >> 16U);
    f[5] = f[4] ^ 0x80000000U;
    f[6] = f[7] = 0x40400000U;
}

// Every bit names an original (token,K) entry. A warp compacts the
// first twelve hits directly into the unused bytes of each Count record.
// A dense expert instead exports its full bitmap, never a truncated list.
template <bool Wire>
__simt_vf__ __launch_bounds__(256) inline void CountHits(__ubuf__ const int32_t* ids, __ubuf__ uint32_t* masks,
                                                         __ubuf__ uint32_t* records, uint32_t entries, uint32_t first,
                                                         uint32_t bins)
{
    const uint32_t i = threadIdx.x, lane = i & 31U;
    for (uint32_t w = i; w <= bins * 32U; w += 256U) masks[w] = 0U;
    asc_syncthreads();
    for (uint32_t k = i; k < entries; k += 256U) {
        const uint32_t e = uint32_t(ids[k]) - first;
        if (e < bins) asc_atomic_or(masks + e * 32U + (k >> 5U), 1U << (k & 31U));
    }
    asc_syncthreads();
    for (uint32_t e = i >> 5U; e < bins; e += 8U) {
        uint32_t bits = masks[e * 32U + lane];
        const uint32_t n = __popc(bits);
        uint32_t end = n;
#pragma unroll
        for (uint32_t step = 1U; step < 32U; step *= 2U) {
            const uint32_t left = asc_shfl_up(end, step, 32);
            if (lane >= step) end += left;
        }
        auto* record = records + (Wire ? e + e / 15U : e) * 8U;
        const uint32_t total = asc_shfl(end, 31, 32);
        if (!lane) {
            record[0] = 0x3f800000U;
            record[1] = frameTag | total;
            if (total > inlineHits) asc_atomic_or(masks + bins * 32U, total > 512U ? 2U : 1U);
        }
        if (total <= inlineHits) {
            auto* hit = reinterpret_cast<__ubuf__ uint16_t*>(record + 2U);
            for (uint32_t j = end - n; bits; ++j, bits &= bits - 1U)
                hit[j] = lane * 32U + __popc((bits & (0U - bits)) - 1U);
        }
    }
}

template <uint32_t Blocks>
__simt_vf__ __launch_bounds__(32) inline void Arrived(__ubuf__ uint32_t* flags, uint32_t n, uint32_t epoch)
{
    // Four lanes per record. Never infer payload arrival from the last frame.
    const uint32_t i = threadIdx.x, row = i >> 2U;
    bool pending = row >= n;
    if (!pending) {
        for (uint32_t b = i & 3U; b < Blocks; b += 4U) {
            const auto* f = flags + (row * Blocks + b) * 8U;
            pending |= !CurrentStripe(f[2], f[4], epoch);
        }
    }
    uint32_t mask = asc_ballot(pending);
    // Fold four lanes per token into a compact readiness bitmap. Independent
    // rows can pass a missing frame without changing their destination.
    mask |= mask >> 2U;
    mask |= mask >> 1U;
    const uint32_t ready = asc_ballot(i < 8U && !(mask & (1U << (i * 4U))));
    if (!i) flags[0] = ready;
}

// One warp handles up to 16 independent rows. Shared images are
// immutable. Require both epoch halves in every 512-byte frame, including
// local prepack and paired RDMA sources. Never reset a shared image.
template <uint32_t Blocks>
__simt_vf__ __launch_bounds__(32) inline void ProbeImages(__ubuf__ const uint32_t* flags, __ubuf__ float* sums,
                                                          __ubuf__ const uint32_t* positions,
                                                          __ubuf__ const uint32_t* snapshot, uint32_t rows,
                                                          uint32_t epoch, bool mixed)
{
    const uint32_t i = threadIdx.x, row = i >> 1U;
    const bool image = row < rows && (!mixed || IsFrame(positions[snapshot[row]]));
    bool bad = false;
    if (image) {
#pragma unroll
        for (uint32_t j = 0U; j < (Blocks + 1U) / 2U; ++j) {
            const uint32_t b = j * 2U + (i & 1U);
            if (b >= Blocks) continue;
            const auto* f = flags + (row * Blocks + b) * 8U;
            bad |= !CurrentStripe(f[2], f[4], epoch);
        }
    }
    const uint32_t pending = asc_ballot(bad);
    const bool active = i < rows;
    const bool tag = active && (!mixed || IsFrame(positions[snapshot[i]]));
    const float value = active && !tag ? sums[i * 8U] : 0.0f;
    const bool keep = tag ? !(pending & (3U << (2U * (i & 15U)))) : value < 0.0f || value == float(Blocks * 8U) + 0.5f;
    const uint32_t ready = asc_ballot(keep || value == float(Blocks * 8U));
    const uint32_t shared = asc_ballot(keep);
    auto* dst = reinterpret_cast<__ubuf__ uint32_t*>(sums);
    if (tag) sums[i * 8U] = 0.0f;
    if (ready & (1U << i)) dst[8U * __popc((ready >> i) >> 1U) + 3U] = i;
    if (!i) {
        dst[1] = ready;
        dst[2] = shared;
    }
}

// Sixteen flags share one ballot. Negative sums refer to an already
// complete local packet. Keep the original sums for reference resolution.
__simt_vf__ __launch_bounds__(32) inline void ReadyRows(__ubuf__ float* sums, uint32_t rows, uint32_t blocks)
{
    const uint32_t i = threadIdx.x;
    const float value = i < rows ? sums[i * 8U] : 0.0f;
    const bool shared = value == float(blocks * 8U) + 0.5f || value < 0.0f;
    const uint32_t ready = asc_ballot(shared || value == float(blocks * 8U));
    const uint32_t keep = asc_ballot(shared);
    auto* dst = reinterpret_cast<__ubuf__ uint32_t*>(sums);
    // Leave each row's sum intact for indirect loads. Use padding in the
    // same 32-byte slot to compact ready positions in descending order.
    if (ready & (1U << i)) dst[8U * __popc((ready >> i) >> 1U) + 3U] = i;
    if (!i) {
        dst[1] = ready;
        dst[2] = keep;
    }
}

// A warp partitions two consecutive 32-route chunks. Each lane keeps
// the prefix of its destination, so duplicates retain source-slot order.
template <uint32_t Step, uint32_t Index, uint32_t Local, uint32_t Capacity>
__simt_vf__ __launch_bounds__(32) inline void CompactRoutes(__ubuf__ const uint32_t* headers, __ubuf__ uint32_t* list,
                                                            __ubuf__ uint32_t* counts, uint32_t group, uint32_t source,
                                                            uint32_t start, uint32_t n, uint32_t selected)
{
    const uint32_t lane = threadIdx.x;
    uint32_t running = 0U;
    for (uint32_t base = 0; base < 64U; base += 32U) {
        const uint32_t row = (base + lane) >> 3U, k = lane & 7U;
        auto* hdr = headers + row * Step;
        const bool valid = row < n && (selected & (1U << row)) && (!Index || k < hdr[5]);
        const uint32_t entry = valid ? hdr[Index ? Index + k * 2U : k] : UINT32_MAX;
        const bool present = entry != UINT32_MAX;
        const uint32_t expert = entry & 65535U, peer = expert / Local;
        const bool keep = present && (peer >> 3U) == group;
        uint32_t mask = asc_ballot(keep);
        for (uint32_t bit = 1U; bit < 8U; bit <<= 1U) {
            const uint32_t set = asc_ballot(peer & bit);
            mask &= lane & bit ? set : ~set;
        }
        // Keep the lowest valid K per destination for shared packets.
        // A single physical delivery fans out to all local expert ordinals.
        const uint32_t merge = asc_ballot(keep && (!Index || hdr[7]));
        uint32_t seen = mask;
        seen |= (seen << 1U) & 0xfefefefeU;
        seen |= (seen << 2U) & 0xfcfcfcfcU;
        seen |= (seen << 4U) & 0xf0f0f0f0U;
        mask &= ~(merge & (seen << 1U) & 0xfefefefeU);
        const uint32_t p = peer & 7U;
        const uint32_t matching = asc_shfl(mask, int32_t(p), 32);
        const uint32_t prefix = asc_shfl(running, int32_t(p), 32);
        if (keep && (matching & (1U << lane))) {
            const uint32_t region = ((source + peer) & 31U) * Local + expert % Local;
            const uint32_t slot = region * Capacity + (entry >> 16U);
            list[p * 64U + prefix + __popc(matching & ((1U << lane) - 1U))] = (slot << 9U) | (start + row);
        }
        running += __popc(mask);
    }
    if (lane < 8U) counts[lane] = running;
}

// Build the route image while the first quantization input is in flight.
// A lane owns one original K slot. The prefix histogram stops at the core
// boundary, so duplicates inside this slice must be counted in input order.
template <uint32_t Local, bool SlotPlanes, bool Frame = false>
__simt_vf__ __launch_bounds__(256) inline void RouteHeaders(__ubuf__ const int32_t* ids,
                                                            __ubuf__ const uint16_t* prefix,
                                                            __ubuf__ const float* weights, __ubuf__ float* saved,
                                                            __ubuf__ uint32_t* masks, __ubuf__ uint32_t* records,
                                                            uint32_t rank, uint32_t first, uint32_t n,
                                                            __ubuf__ uint32_t* directory, uint32_t epoch)
{
    const uint32_t i = threadIdx.x, t = i >> 3U, k = i & 7U, shift = i & 24U;
    const uint32_t expert = t < n ? uint32_t(ids[i]) : UINT32_MAX;
    const bool ok = expert < 32U * Local;
    const uint32_t mask = (asc_ballot(ok) >> shift) & 255U;
    uint32_t groups = 0;
    for (uint32_t g = 0; g < 4U; ++g)
        if (asc_ballot(ok && expert / (8U * Local) == g) & (255U << shift)) groups |= 1U << g;
    // Prefix within this warp uses ballots, including holes in the K mask.
    // Prior warps are visited a bit plane at a time instead of comparing
    // each lane with every preceding ID.
    uint32_t before = 0U;
    const uint32_t lane = i & 31U;
    if constexpr (!Frame)
        for (uint32_t base = 0; base <= i - lane && (i - lane) < n * 8U; base += 32U) {
            const uint32_t id = base == i - lane ? expert : uint32_t(ids[base + lane]);
            uint32_t same = asc_ballot(id < 32U * Local);
            for (uint32_t bit = 1U; bit < 32U * Local; bit <<= 1U) {
                const uint32_t ones = asc_ballot(id & bit);
                same &= (expert & bit) ? ones : ~ones;
            }
            before += __popc(same & (base == i - lane ? (1U << lane) - 1U : UINT32_MAX));
        }
    uint32_t dest = ok ? 1U << (expert / Local) : 0U, repeats = 0U;
    for (uint32_t d = 1; d <= 4U; d <<= 1U) {
        const uint32_t next = asc_shfl(dest, int32_t(lane ^ d), 32);
        if constexpr (!Frame) repeats |= asc_shfl(repeats, int32_t(lane ^ d), 32) | (dest & next);
        dest |= next;
    }
    // Five bit planes map a destination rank directly to original K slots.
    // They fit in the unused slot word and the high byte of the K mask.
    uint32_t low = 0U, high = 0U;
    if constexpr (SlotPlanes) {
        const uint32_t target = expert / Local;
        if constexpr (!Frame)
            for (uint32_t b = 0U; b < 4U; ++b) low |= ((asc_ballot(target & (1U << b)) >> shift) & 255U) << (8U * b);
        high = ((asc_ballot(target & 16U) >> shift) & 255U) << 8U;
    }
    if (t >= n) return;
    auto* row = records + t * 32U;
    if (!k) {
        row[0] = rank;
        row[1] = first + t;
        row[2] = Frame ? dest : low;
        row[3] = uint32_t(EpServerDedupTokenType::Direct);
        row[4] = groups;
        row[5] = __popc(mask);
        row[6] = mask | high;
        row[7] = SlotPlanes ? repeats : 0U;
        masks[t] = mask;
    }
    saved[i] = ok ? weights[i] : 0.0f;
    const uint32_t entry = __popc(mask & ((1U << k) - 1U));
    uint32_t key = UINT32_MAX;
    if (ok) {
        const uint32_t pos = Frame ? 0U : prefix[(expert / 64U) * 128U + expert % 64U + 1U] + before;
        key = expert | (pos << 16U);
        row[8U + entry * 2U] = key;
        reinterpret_cast<__ubuf__ float*>(row)[9U + entry * 2U] = weights[i];
    }
    if (!Frame && directory) {
        directory[i] = key;
        if (i < 8U) directory[n * 8U + i] = i ? ~epoch : epoch;
    }
    if constexpr (SlotPlanes) {
        if ((Frame || !directory) && !t) row[24U + k] = k ? ~epoch : epoch;
    }
    if (k >= __popc(mask)) row[8U + k * 2U] = row[9U + k * 2U] = 0U;
}

// Scatter the precomputed header directly into its two wire fields.
__simd_vf__ inline void SetRoute(__ubuf__ uint32_t* header, __ubuf__ uint32_t* index, __ubuf__ uint32_t* row)
{
    vector_uint32_t meta, routes;
    asc_loadalign(meta, row);
    asc_loadalign(routes, row + 8U);
    uint32_t head = 8U, count = 16U;
    asc_storealign(header, meta, asc_update_mask_b32(head));
    asc_storealign(index, routes, asc_update_mask_b32(count));
}

// The prepack, received stripe and mirror images stay immutable until the
// owning AIV drains its queues. Each target expert reads the same packet.
// The destination slot identifies which route in the packet belongs to it.
template <class Layout, class Context>
struct Fanout {
    using L = typename Layout::layout_t;
    static constexpr auto data = L::kData;
    static constexpr auto plan = Layout::kPrepack;
    static constexpr uint32_t stride = uint32_t(data.tokenStride);
    static constexpr uint32_t capacity = Layout::kNumMaxTokensPerRank;
    static constexpr uint32_t localExperts = L::kNumLocalExperts;
    static constexpr uint32_t batch = 8U;
    static constexpr uint32_t depth = 8U;
    static constexpr uint32_t descriptors = 64U * 8U * sizeof(uint32_t) + 32U;
    static constexpr uint32_t indexOffset = data.relayReadIndexWireOffset - data.headerWireOffset;
    static constexpr uint32_t metaBytes = DispatchDedupAlign(indexOffset + Layout::kNumTopk * 8U, 32U);
    static constexpr bool supported = Layout::kNumTopk == 8U && Layout::kNumVecCores >= 40 &&
                                      Layout::kSenderLanes >= 2 &&
                                      data.packedPayloadBytes >= descriptors + 2U * depth * metaBytes;

    Context& ctx;
    __ubuf__ Layout* ub;
    uint32_t used = 0U;

    __aicore__ inline void Submit(uint32_t peer, __gm__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes,
                                  aclshmemx_submit_state_t& state, bool final, bool marker = false)
    {
        auto* scratch = ub->buffers.sender.hidden[1];
        const uint32_t qp = ctx.core.index;
        if (!final) {
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, deferRo>(dst, src, scratch, bytes, peer, qp, EVENT_ID5,
                                                                   aclshmemx_defer_t(state));
        } else {
            if (marker)
                aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                    dst, src, scratch, bytes, peer, qp, EVENT_ID5, aclshmemx_submit_t(state));
            else
                aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_RO>(
                    dst, src, scratch, bytes, peer, qp, EVENT_ID5, aclshmemx_submit_t(state));
            used |= 1U << peer;
        }
    }

    // Keep the same QP0 owner and eight-row limit as the original gather.
    // The EP16 SDK extension translates dst and owns queue credits and wrap.
    __aicore__ inline void Gather(uint32_t peer, __gm__ uint8_t* dst, __gm__ uint8_t* src,
                                  __ubuf__ const uint32_t* list, uint32_t count)
    {
        constexpr uint32_t header = ACLSHMEMX_UDMA_PREPARED_HEADER_BYTES;
        constexpr uint32_t entry = ACLSHMEMX_UDMA_PREPARED_SGE_BYTES;
        constexpr uint32_t block = ACLSHMEMX_UDMA_PREPARED_BB_BYTES;
        static_assert(batch <= 8U && header == 48U && entry == 16U && block == 64U);
        auto* scratch = ub->buffers.sender.hidden[1];
        aclshmemx_udma_qp_context_t queue;
        aclshmemx_udma_qp_prepare_put(queue, scratch, dst, peer, ctx.core.index);
        auto* words = reinterpret_cast<__ubuf__ uint64_t*>(scratch);
        words[1] = (words[1] & ~(255ULL << 24U)) | (uint64_t(count) << 24U);
        auto* segments = reinterpret_cast<__ubuf__ uint64_t*>(scratch + header);
        for (uint32_t j = 0; j < count; ++j) {
            segments[2U * j] = stride;
            segments[2U * j + 1U] = reinterpret_cast<uint64_t>(src + (list[j] & 511U) * stride);
        }
        const uint32_t blocks = (header + count * entry + block - 1U) / block;
        aclshmemx_udma_qp_submit_put_batch(queue, scratch, blocks, EVENT_ID5, true, 0U);
        used |= 1U << peer;
    }

    // Up to 8 requests per public submit. The packet's existing 512-byte
    // markers cover every block, so expert rows do not need another ready.
    __aicore__ inline void Send(uint32_t peer, __gm__ uint8_t* src, __ubuf__ const uint32_t* list, uint32_t n)
    {
        aclshmemx_submit_state_t state{};
        auto* dst = comm::RemoteAddress(ctx.view, peer, ctx.window_offset + data.dispatchOffset);
        for (uint32_t i = 0U; i < n;) {
            const uint32_t start = i, desc = list[i++];
            while (i < n && list[i] == list[i - 1U] + 513U) ++i;
            // Close any pending batch before a non-deferred gather. Keep
            // ordinary contiguous writes and their batches on all other SQs.
            if (ctx.core.index == 0U && i < n && (list[i] >> 9U) == (list[i - 1U] >> 9U) + 1U) {
                do {
                    ++i;
                } while (i < n && (list[i] >> 9U) == (list[i - 1U] >> 9U) + 1U);
                Gather(peer, dst + uint64_t(desc >> 9U) * stride, src, list + start, i - start);
                continue;
            }
            bool lastInBatch = i == n;
            if (!ctx.core.index && i + 1U < n && (list[i + 1U] >> 9U) == (list[i] >> 9U) + 1U) lastInBatch = true;
            Submit(peer, dst + uint64_t(desc >> 9U) * stride, src + (desc & 511U) * stride, (i - start) * stride, state,
                   lastInBatch);
        }
    }

    // Reuse the immutable paired TX/RX stripe and its existing ready record.
    // The receiver expands only matching routes from each original header.
    __aicore__ inline void Mirror(__gm__ uint8_t* src, uint64_t image, uint64_t done, uint32_t qp, bool paired,
                                  Stripe stripe)
    {
        const uint32_t peer = ctx.view.rank ^ 8U;
        const uint64_t base = ctx.window_offset;
        const uint64_t off = uint64_t(stripe.begin) * stride;
        const uint32_t rows = stripe.end - stripe.begin;
        auto* local = ctx.view.local_ptr() + base;
        auto* ready = local + (paired ? plan.done + uint64_t(qp) * 512U : plan.mirror - uint64_t(qps - qp) * 512U);
        aclshmemx_submit_state_t state{};
        Submit(peer, comm::RemoteAddress(ctx.view, peer, base + image + off), src + off, rows * stride, state, false);
        Submit(peer, comm::RemoteAddress(ctx.view, peer, base + done), ready, 32U, state, true, true);
    }

    __aicore__ inline void Load(__gm__ uint8_t* src, uint32_t pos, uint32_t n, uint32_t lane)
    {
        // Only fetch the header and the route directory. UDMA already reads
        // the payload from GM. The H4096 K8 slice is 96 B instead of 4608 B.
        auto* buf = ub->buffers.sender.hidden[0] + descriptors + lane * depth * metaBytes;
        asc_copy_gm2ub_align(buf, src + pos * stride + data.headerWireOffset, n, metaBytes, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, stride, metaBytes);
        asc_sync_notify(PIPE_MTE2, PIPE_V, event_t(lane));
    }

    __aicore__ inline void Serve(__gm__ uint8_t* src, __ubuf__ uint32_t* list, __ubuf__ uint32_t* sizes, uint32_t pos,
                                 uint32_t& selfSlot, uint32_t& busy)
    {
        const uint32_t rank = ctx.view.rank;
        auto* local = ctx.view.local_ptr() + ctx.window_offset;
        // Skip empty bins. Serve a single batch before revisiting any
        // busy peer, keeping the compacted slot order within the queue.
        const uint32_t start = 1U + ((ctx.core.index + pos / depth) % 7U);
        uint32_t active = 0U;
        for (uint32_t i = 0U; i < 7U; ++i) {
            const uint32_t p = (rank + 1U + ((start - 1U + i) % 7U)) & 7U;
            const uint32_t total = sizes[p];
            if (!total) continue;
            Send((rank & ~7U) | p, src, list + p * 64U, math::min<uint32_t>(batch, total));
            if (total > batch) active |= 1U << p;
        }
        for (uint32_t j = batch; active; j += batch) {
            for (uint32_t todo = active; todo; todo &= todo - 1U) {
                const uint32_t p = __builtin_ctz(todo), left = sizes[p] - j;
                Send((rank & ~7U) | p, src, list + p * 64U + j, math::min<uint32_t>(batch, left));
                if (left <= batch) active &= ~(1U << p);
            }
        }
        const uint32_t total = sizes[rank & 7U];
        auto* own = list + (rank & 7U) * 64U;
        for (uint32_t j = 0U; j < total; selfSlot ^= 1U) {
            const uint32_t token = own[j] & 511U;
            auto* row = ub->buffers.sender.wire + selfSlot * stride;
            const auto event = event_t(selfSlot);
            if (busy & (1U << selfSlot)) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event);
            asc_copy_gm2ub_align(row, src + token * stride, 1U, stride, 0U, 0U, false,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, stride, stride);
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, event);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, event);
            do {
                const uint32_t slot = own[j++] >> 9U;
                asc_copy_ub2gm_align(local + data.dispatchOffset + uint64_t(slot) * stride, row, 1U, stride,
                                     asc_store_l2_cache_mode::NOTALLOC_CLEAN, stride, stride);
            } while (j < total && (own[j] & 511U) == token);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event);
            busy |= 1U << selfSlot;
        }
    }

    // The paired card can forward a record as soon as all its frames
    // arrive. Its mirror uses the same test. The original 8 data QPs are
    // unchanged and each QP still sends a single contiguous payload.
    __aicore__ inline void Snapshot(__ubuf__ uint8_t* flags, __gm__ uint8_t* src, uint32_t rows, uint32_t lane)
    {
        asc_copy_gm2ub_align(flags, src + 480U, rows * data.blockCount, 32U, 0U, 0U, false,
                             asc_load_l2_cache_mode::NOTALLOC_CLEAN, 512U, 32U);
        asc_sync_notify(PIPE_MTE2, PIPE_V, event_t(lane));
    }

    __aicore__ inline void Stream(uint32_t role, uint32_t source, uint32_t qp, Stripe stripe, uint64_t input,
                                  uint64_t image, uint64_t done)
    {
        const uint32_t rank = ctx.view.rank, peer = rank ^ 8U;
        const uint64_t base = ctx.window_offset;
        auto* local = ctx.view.local_ptr() + base;
        auto* src = local + input;
        const uint32_t rows = stripe.end - stripe.begin;
        const uint32_t at = stripe.begin * 32U;
        auto* keys = local + (role == 2U ? plan.routeRx : plan.routeMirror) + at;
        auto* arena = ub->buffers.sender.hidden[0];
        auto* list = reinterpret_cast<__ubuf__ uint32_t*>(arena);
        auto* sizes = list + 8U * 64U;
        auto* routes = ub->buffers.sender.wire + 4U * stride;
        auto* flags = ub->buffers.sender.wire + 2U * stride;
        asc_copy_gm2ub_align(routes, keys, 1U, rows * 32U, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             rows * 32U, rows * 32U);
        if (role == 2U) {
            aclshmemx_submit_state_t state{};
            Submit(peer, comm::RemoteAddress(ctx.view, peer, base + plan.routeMirror + at), keys, rows * 32U, state,
                   false);
            Submit(peer, comm::RemoteAddress(ctx.view, peer, base + done), local + plan.done + qp * 512U, 32U, state,
                   true, true);
        }
        uint32_t busy = 0U, selfSlot = 0U;
        const uint32_t tiles = (rows + depth - 1U) / depth;
        uint32_t pending[8];
        for (uint32_t tile = 0; tile < tiles; ++tile)
            pending[tile] = (1U << math::min<uint32_t>(depth, rows - tile * depth)) - 1U;
        uint32_t active = (1U << tiles) - 1U, tile = 0U, bank = 0U;
        constexpr uint32_t snapBytes = depth * data.blockCount * 32U;
        Snapshot(flags, src + stripe.begin * stride, math::min<uint32_t>(depth, rows), bank);
        while (active) {
            const uint32_t pos = stripe.begin + tile * depth;
            const uint32_t limit = math::min<uint32_t>(depth, stripe.end - pos);
            asc_sync_wait(PIPE_MTE2, PIPE_V, event_t(bank));
            auto* snapshot = reinterpret_cast<__ubuf__ uint32_t*>(flags + bank * snapBytes);
            asc_vf_call<Arrived<data.blockCount>>(dim3(32), snapshot, limit, ctx.magic);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            const uint32_t ready = pending[tile] & snapshot[0];
            pending[tile] ^= ready;
            if (!pending[tile]) active &= ~(1U << tile);
            if (active) {
                const uint32_t after = active & (UINT32_MAX << (tile + 1U));
                tile = __builtin_ctz(after ? after : active);
                bank ^= 1U;
                const uint32_t next = stripe.begin + tile * depth;
                Snapshot(flags + bank * snapBytes, src + next * stride, math::min<uint32_t>(depth, stripe.end - next),
                         bank);
            }
            if (!ready) continue;
            asc_vf_call<CompactRoutes<8U, 0U, localExperts, capacity>>(
                dim3(32), reinterpret_cast<__ubuf__ const uint32_t*>(routes) + (pos - stripe.begin) * 8U, list, sizes,
                rank >> 3U, source, pos, limit, ready);
            if (role == 2U) {
                aclshmemx_submit_state_t state{};
                for (uint32_t todo = ready; todo;) {
                    const uint32_t start = __builtin_ctz(todo);
                    const uint32_t n = __builtin_ctz(~(todo >> start));
                    todo &= ~(((1U << n) - 1U) << start);
                    const uint64_t off = uint64_t(pos + start) * stride;
                    Submit(peer, comm::RemoteAddress(ctx.view, peer, base + image + off), src + off, n * stride, state,
                           !todo);
                }
            }
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            Serve(src, list, sizes, pos, selfSlot, busy);
        }
        for (uint32_t i = 0; i < 2U; ++i)
            if (busy & (1U << i)) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(i));
    }

    __aicore__ inline void Expand(uint32_t role, uint32_t source, uint32_t qp, Stripe stripe, uint64_t input,
                                  uint64_t image, uint64_t done)
    {
        const uint32_t rank = ctx.view.rank;
        auto* local = ctx.view.local_ptr() + ctx.window_offset;
        auto* src = local + input;
        auto* arena = ub->buffers.sender.hidden[0];
        auto* list = reinterpret_cast<__ubuf__ uint32_t*>(arena);
        auto* sizes = list + 8U * 64U;
        uint32_t lane = 0U, busy = 0U, selfSlot = 0U;
        Load(src, stripe.begin, math::min<uint32_t>(depth, stripe.end - stripe.begin), lane);
        if (!(role & 1U)) {
            Stripe tail = stripe;
            if (Layout::kStreamPaired && role == 0U && ctx.num_tokens >= 128U) {
                tail.begin += PhaseEnd(stripe.end - stripe.begin, phases - 1U);
            }
            Mirror(src, image, done, qp, role == 2U, tail);
        }
        for (uint32_t pos = stripe.begin; pos < stripe.end; pos += depth, lane ^= 1U) {
            const uint32_t n = math::min<uint32_t>(depth, stripe.end - pos);
            const uint32_t next = pos + n, other = lane ^ 1U;
            if (next < stripe.end) {
                Load(src, next, math::min<uint32_t>(depth, stripe.end - next), other);
            }
            asc_sync_wait(PIPE_MTE2, PIPE_V, event_t(lane));
            auto* hdr = reinterpret_cast<__ubuf__ const uint32_t*>(arena + descriptors + lane * depth * metaBytes);
            asc_vf_call<CompactRoutes<metaBytes / 4U, indexOffset / 4U, localExperts, capacity>>(
                dim3(32), hdr, list, sizes, rank >> 3U, source, pos, n, 255U);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            Serve(src, list, sizes, pos, selfSlot, busy);
        }
        for (uint32_t i = 0; i < 2U; ++i)
            if (busy & (1U << i)) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(i));
    }

    __aicore__ inline void Drain()
    {
        while (used) {
            const uint32_t peer = uint32_t(__builtin_ctz(used));
            aclshmemx_udma_qp_quiet(peer, ctx.core.index);
            used &= used - 1U;
        }
    }
};
}  // namespace deep_ep::ep32_roce
