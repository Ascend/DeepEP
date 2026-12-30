#pragma once

#include "kernels/dispatch/dispatch_device_trace.h"
#include "kernels/dispatch/dispatch_diagnostics.h"
#include "kernels/dispatch/dispatch_scale_pack.h"

#include "kernels/dispatch/udma_dispatch_sender.h"
#include "kernels/dispatch/channel_metadata.h"
#include "common/platform.h"
#include "common/types.h"
#include "simt_api/device_sync_functions.h"

namespace ascend_deepep::udma {
// Separate list windows from the sender's in-flight WQE staging region.
constexpr uint32_t kListsOffset = kDispatchSenderBytes;
static_assert(platform::kMaxNumAiv <= 64, "packed scale producer mask must fit uint64_t");
static_assert(kListsOffset + kMaxPeers * kTileTokens * sizeof(int32_t) <= platform::kKernelUbBytes);
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)

struct DispatchPrefixCache {
    AscendC::LocalTensor<int32_t> rank_row;
    AscendC::LocalTensor<int32_t> channel_rows;
    uint32_t channel_stride;
    bool first_rank;

    __aicore__ uint32_t RankBase(uint32_t peer)
    {
        return first_rank ? 0U : uint32_t(rank_row.GetValue(peer));
    }
    __aicore__ uint32_t First(uint32_t p, uint32_t ch)
    {
        return ch ? uint32_t(channel_rows.GetValue(p * channel_stride + ch - 1U)) : 0U;
    }
    __aicore__ uint32_t End(uint32_t p, uint32_t ch)
    {
        return uint32_t(channel_rows.GetValue(p * channel_stride + ch));
    }
};

template <class Resource, class Sender>
__aicore__ inline DispatchPrefixCache LoadDispatchPrefixes(Resource& resource, Sender& sender,
    GM_ADDR rank_prefix, GM_ADDR channel_prefix, const DispatchTilingData& td, uint32_t offset)
{
    DispatchPrefixCache cache{
        resource.template GetBufferByByte<int32_t>(offset),
        resource.template GetBufferByByte<int32_t>(offset + DispatchPrefixRowStride(td.world_size) * sizeof(int32_t)),
        DispatchPrefixRowStride(td.num_channels), td.rank == 0};
    if (!sender.Count()) return cache;
    AscendC::GlobalTensor<int32_t> ranks, channels;
    ranks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rank_prefix));
    channels.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(channel_prefix));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
    const AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    if (td.rank) {
        AscendC::DataCopyPad(cache.rank_row, ranks[uint64_t(td.rank - 1U) * td.world_size],
            AscendC::DataCopyExtParams{1, td.world_size * uint32_t(sizeof(int32_t)), 0, 0, 0}, pad);
    }
    for (uint32_t p = 0; p < sender.Count(); ++p) {
        AscendC::DataCopyPad(cache.channel_rows[p * cache.channel_stride],
            channels[uint64_t(sender.Rank(p)) * td.num_channels],
            AscendC::DataCopyExtParams{1, td.num_channels * uint32_t(sizeof(int32_t)), 0, 0, 0}, pad);
    }
    // One completion fence for all prefix loads. There are no later writers
    // until metadata finishes; post-submit local work may then reuse this UB.
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
    return cache;
}

template <class Sender, class Trace>
struct SubmitDispatchChannelMetadata {
    Sender& sender;
    Trace& trace;
    const DispatchTilingData& td;
    uint64_t plan_base;
    DispatchPrefixCache& prefixes;
    GM_ADDR workspace;
    uint32_t plan_stride;
    uint64_t submit_cycles = 0;

    __aicore__ void PutTopk(uint32_t p, uint64_t slot, uint64_t row, uint32_t count)
    {
        const uint32_t index_bytes = td.num_topk * uint32_t(sizeof(topk_idx_t));
        const uint32_t weight_bytes = td.num_topk * uint32_t(sizeof(float));
        // Split grouped spans at the SHMEM PUT limit before narrowing the byte count.
        const uint32_t width = !td.omit_topk_output && index_bytes > weight_bytes ? index_bytes : weight_bytes;
        while (count) {
            const uint32_t rows = uint64_t(count) * width <= kDispatchMaxPutBytes ?
                count : kDispatchMaxPutBytes / width;
            if (!td.omit_topk_output) {
                const uint64_t topk_source = td.packed_channel_indices + slot * index_bytes;
                if (td.metadata_direct_output)
                    sender.PutChannelOutput(p, kOutputTopkWord, row, topk_source, rows);
                else
                    sender.PutChannelField(p, workspace, td.topk_idx_buffer_offset + row * index_bytes,
                                           topk_source, rows * index_bytes);
            }
            if (td.has_topk_weights) {
                const uint64_t source = td.packed_channel_weights + slot * weight_bytes;
                if (td.metadata_direct_output)
                    sender.PutChannelOutput(p, kOutputWeightWord, row, source, rows);
                else
                    sender.PutChannelField(p, workspace, td.topk_weights_buffer_offset + row * weight_bytes,
                                           source, rows * weight_bytes);
            }
            count -= rows;
            slot += rows;
            row += rows;
        }
    }

    __aicore__ void operator()(uint32_t ch, bool has_rows, DispatchChannelRange range)
    {
        // A single worker flushes every eight channels. Dual workers each
        // submit their own half, including a group ending in empty channels.
        const bool single = td.udma_workers_per_peer == 1U;
        const bool submit_topk = ch + 1U == range.end || (single && (ch + 1U) % kChannelMetadataGroupSize == 0);
        const bool send_src = NeedsDispatchSourceIndices(td.cached_mode, td.combine_plan);
        if (!submit_topk && (!has_rows || !send_src)) return;
        const uint32_t begin = single ? ch - ch % kChannelMetadataGroupSize : range.begin;
        const uint64_t started = trace.Now();
        for (uint32_t p = 0; p < sender.Count(); ++p) {
            const uint32_t peer = sender.Rank(p);
            const uint32_t rank_base = prefixes.RankBase(peer);
            const uint32_t end = prefixes.End(p, ch);
            const uint64_t peer_slot = uint64_t(peer) * td.num_channels * plan_stride;
            // Only indexed Fresh reads src_idx from this channel's original plan.
            const uint32_t channel_first = send_src ? prefixes.First(p, ch) : 0U;
            if (send_src && has_rows && end != channel_first) {
                const uint64_t slot = peer_slot + uint64_t(ch) * plan_stride;
                const uint64_t source = plan_base + slot * sizeof(int32_t);
                const uint64_t row = uint64_t(rank_base) + channel_first;
                if (td.metadata_direct_output)
                    sender.PutChannelOutput(p, kOutputSrcWord, row, source, end - channel_first);
                else
                    sender.PutChannelField(p, workspace, td.src_idx_buffer_offset + row * sizeof(int32_t),
                                           source, (end - channel_first) * uint32_t(sizeof(int32_t)));
            }
            if (!submit_topk) continue;
            const uint32_t first = prefixes.First(p, begin);
            if (end == first) continue;
            const uint64_t slot = peer_slot + first;
            PutTopk(p, slot, uint64_t(rank_base) + first, end - first);
        }
        // Flush descriptors only. All staging remains immutable through the final Quiet.
        if (submit_topk) sender.FlushMetadata();
        submit_cycles += trace.Now() - started;
    }
};

// Each helper clears its own cache-isolated flag before Begin and publishes
// one after its packed scale writes drain. Sender flags are never consumed.
template <class Resource>
__aicore__ inline void StorePackedScaleReady(Resource& resource, const DispatchTilingData& td,
    uint32_t core, uint64_t value)
{
    auto scratch = resource.template GetBufferByByte<uint64_t>(0);
    scratch.SetValue(0, value);
    AscendC::GlobalTensor<uint64_t> flag;
    flag.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(td.packed_scale_ready + uint64_t(core) * 512U));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID4);
    AscendC::DataCopyExtParams copy{1, 8U, 0, 0, 0};
    AscendC::DataCopyPad(flag, scratch, copy);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
}

// PackDispatchPeerScalesVf assigns task (peer * channels + ch) to task % helpers.
// The sender reads the already resident UB prefixes. Empty channels contribute
// no rows, and overlapping producer sets across peers need only one poll each.
template <class Sender>
__aicore__ inline uint64_t PackedScaleProducerMask(Sender& sender, DispatchPrefixCache& prefixes,
    uint32_t channels, uint32_t begin, uint32_t end, uint32_t helpers)
{
    // The host enables helpers only for a nonempty suffix of at most 64 AIVs.
    const uint64_t all = UINT64_MAX >> (64U - helpers);
    uint64_t mask = 0;
    for (uint32_t p = 0; p < sender.Count(); ++p) {
        uint32_t previous = prefixes.First(p, begin);
        uint32_t producer = (sender.Rank(p) * channels + begin) % helpers;
        for (uint32_t ch = begin; ch < end; ++ch) {
            const uint32_t last = prefixes.End(p, ch);
            if (last != previous) {
                mask |= uint64_t{1} << producer;
                if (mask == all) return mask;
            }
            previous = last;
            if (++producer == helpers) producer = 0;
        }
    }
    return mask;
}

__aicore__ inline void WaitPackedScaleReady(const DispatchTilingData& td, uint32_t core,
                                           uint32_t first, uint64_t mask)
{
    const uint64_t started = static_cast<uint64_t>(AscendC::GetSystemCycle());
    for (uint32_t producer = first; mask; ++producer, mask >>= 1U) {
        if (!(mask & 1U)) continue;
        auto* address = reinterpret_cast<__gm__ uint64_t*>(td.packed_scale_ready + uint64_t(producer) * 512U);
        AscendC::GlobalTensor<uint64_t> flag;
        flag.SetGlobalBuffer(address);
        while (true) {
            dcci_cacheline(reinterpret_cast<__gm__ uint8_t*>(address));
            const uint64_t value = flag.GetValue(0);
            if (value == 1U) break;
            const uint64_t elapsed = static_cast<uint64_t>(AscendC::GetSystemCycle()) - started;
            if (elapsed >= td.npu_timeout_cycles) {
                AscendC::printf(
                    "[CLOS_SCALE_TIMEOUT] op=dispatch stage=scale_ready rank=%u aiv_core_idx=%u "
                    "producer_aiv_core_idx=%u instance_id=%u cached=%u expected=1 observed=%llu "
                    "elapsed_us=%llu timeout_s=%u\n",
                    td.rank, core, producer, td.instance_id, td.cached_mode, static_cast<unsigned long long>(value),
                    static_cast<unsigned long long>(elapsed / kNpuSystemCyclesPerUs),
                    static_cast<uint32_t>(td.npu_timeout_cycles / kNpuSystemCyclesPerSecond));
                trap(); return;
            }
        }
    }
}

struct NoDispatchOverlapWork {
    __aicore__ void BeforePublish(uint32_t) {}
    __aicore__ void operator()(uint32_t) {}
};

template <uint32_t Capacity, class Sender, class Trace>
__aicore__ inline void DispatchPeerPayload(Sender& sender, DispatchPrefixCache& prefixes,
    AscendC::LocalTensor<int32_t>& lists, AscendC::GlobalTensor<int32_t>& plan_gm,
    const DispatchTilingData& td, uint32_t core, uint32_t plan_stride, Trace& trace)
{
    trace.Set(DispatchDeviceTrace::PayloadPeers, sender.Count());
    trace.Set(DispatchDeviceTrace::WholeChannel, td.whole_channel);
#if DEEPEP_CLOS_DEBUG
    const uint32_t channel_tokens = (td.num_tokens + td.num_channels - 1U) / td.num_channels;
#endif
    const uint32_t scale_bytes = td.num_scales * td.scale_element_bytes;
    const uint32_t fields = td.has_x_scales && scale_bytes && !td.packed_peer_scales ? 2U : 1U;
    // Lanes own disjoint existing notify channels; destination row order is unchanged.
    for (uint32_t ch = core % td.udma_workers_per_peer; sender.Count() && ch < td.num_channels; ch += td.udma_workers_per_peer) {
#if DEEPEP_CLOS_DEBUG
        const uint32_t begin = ch * channel_tokens < td.num_tokens ? ch * channel_tokens : td.num_tokens;
        const uint32_t end = begin + channel_tokens < td.num_tokens ? begin + channel_tokens : td.num_tokens;
#endif
        uint32_t row[Capacity]{}, total[Capacity]{};
        uint64_t plan_base[Capacity]{};
        uint32_t max_rows = 0;
        for (uint32_t p = 0; p < sender.Count(); ++p) {
            const uint32_t peer = sender.Rank(p);
            plan_base[p] = (uint64_t(peer) * td.num_channels + ch) * plan_stride;
            const uint32_t previous = prefixes.First(p, ch);
            const uint32_t last = prefixes.End(p, ch);
            const uint32_t base = prefixes.RankBase(peer);
#if DEEPEP_CLOS_DEBUG
            if (!ValidDispatchChannel(begin, end, previous, last, base, td.num_max_tokens_per_rank)) {
                DEEPEP_TRAP_LOG("[CLOS_DISPATCH] stage=send_prefix rank=%u core=%u peer=%u channel=%u "
                                "begin=%u end=%u previous=%u last=%u base=%u capacity=%u\n",
                                td.rank, core, peer, ch, begin, end, previous, last, base, td.num_max_tokens_per_rank);
                trap();
                return;
            }
#endif
            total[p] = last - previous;
            if (total[p] > max_rows) max_rows = total[p];
            row[p] = base + previous;
        }
        // Each index covers one row, including both WQEs for unpacked FP8.
        // All legal visits divide kTileTokens * fields, so dense peers reach
        // the same UB boundary together and share a single refill fence.
        for (uint32_t first = 0; first < max_rows; first += kTileTokens) {
            uint32_t counts[Capacity]{}, cursor[Capacity]{}, field[Capacity]{}, remaining = 0;
            const uint64_t list_started = trace.Now();
            trace.Count(DispatchDeviceTrace::ListWindows);
            // Pending WQEs may still point at the previous window or channel.
            sender.PreserveIndices();
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
            for (uint32_t p = 0; p < sender.Count(); ++p) {
                if (first >= total[p]) continue;
                const uint32_t left = total[p] - first;
                const uint32_t load = left < kTileTokens ? left : kTileTokens;
                AscendC::DataCopyPad(
                    lists[p * kTileTokens], plan_gm[plan_base[p] + first],
                    AscendC::DataCopyExtParams{1, load * uint32_t(sizeof(int32_t)), 0, 0, 0},
                    AscendC::DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                counts[p] = load;
                remaining += load;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
            trace.Add(DispatchDeviceTrace::ListCycles, list_started);
            while (remaining) {
                for (uint32_t p = 0; p < sender.Count(); ++p) {
                    uint32_t visit = td.udma_wqes_per_visit;
                    if (cursor[p] < counts[p]) sender.BeginVisit(p);
                    while (visit && cursor[p] < counts[p]) {
                        const uint32_t available = (counts[p] - cursor[p]) * fields - field[p];
                        trace.Count(DispatchDeviceTrace::PutRowsCalls);
                        const uint32_t request = available < visit ? available : visit;
                        const uint32_t count = sender.PutRowsUb(p,
                            reinterpret_cast<const __ubuf__ int32_t*>(lists.GetPhyAddr()) +
                                p * kTileTokens + cursor[p], row[p], field[p], request);
                        const uint32_t rows = (field[p] + count) / fields;
                        field[p] = (field[p] + count) % fields;
                        cursor[p] += rows;
                        row[p] += rows;
                        remaining -= rows;
                        visit -= count;
                    }
                }
            }
        }
    }
}

// Scale and TopK use the same contiguous worker ranges. Each worker still
// publishes its own marker after both fields and its interleaved Payload.
template <class Sender>
__aicore__ inline void DispatchPeerScales(
    Sender& sender, DispatchPrefixCache& prefixes, const DispatchTilingData& td, uint32_t core,
    const __gm__ uint32_t* scales, __gm__ uint32_t* packed, const __gm__ int32_t* plan,
    const __ubuf__ int32_t* channel_rows, __ubuf__ uint32_t* batch, uint32_t plan_stride)
{
    if (!sender.Count()) return;
    const uint32_t workers = td.udma_workers_per_peer;
    const auto range = DispatchWorkerChannels(td.num_channels, workers, core);
    const uint32_t begin = range.begin, end = range.end;
    if (td.packed_scale_ready) {
        const uint32_t first = MetadataFirst(td.world_size, td.udma_peers_per_worker, td.block_dim,
            td.udma_peer_order, td.udma_ranks_per_group, workers);
        const uint64_t mask = PackedScaleProducerMask(sender, prefixes, td.num_channels, begin, end,
                                                       td.block_dim - first);
        if (mask) WaitPackedScaleReady(td, core, first, mask);
    } else {
        // Flush has retired all Payload index readers. Reuse the list window
        // for two words per active peer, without growing live sender UB.
        uint32_t count = 0;
        for (uint32_t p = 0; p < sender.Count(); ++p) {
            if (prefixes.First(p, begin) == prefixes.End(p, end - 1U)) continue;
            batch[2U * count] = sender.Rank(p);
            batch[2U * count + 1U] = p * prefixes.channel_stride;
            ++count;
        }
        if (!count) return;
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
        asc_vf_call<PackDispatchScaleBatchVf>(dim3(kDispatchScalePackThreads), scales, packed, plan,
            channel_rows, batch, count, td.rank, td.num_channels, plan_stride, td.num_tokens, td.num_scales,
            td.scale_token_stride, td.scale_hidden_stride, begin, end, td.scale_gather_uint2);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
    }
    const uint32_t row_bytes = td.num_scales * td.scale_element_bytes;
    for (uint32_t p = 0; p < sender.Count(); ++p) {
        uint32_t first = prefixes.First(p, begin);
        const uint32_t last = prefixes.End(p, end - 1U);
        if (last == first) continue;
        const uint32_t peer = sender.Rank(p);
        if (first > last || last > td.num_tokens) {
            DEEPEP_TRAP_LOG("[CLOS_DISPATCH] stage=scale_range rank=%u peer=%u first=%u last=%u tokens=%u\n",
                            td.rank, peer, first, last, td.num_tokens);
            trap();
            return;
        }
        const uint32_t base = prefixes.RankBase(peer);
        while (first < last) {
            const uint32_t remaining = last - first;
            const uint32_t rows = uint64_t(remaining) * row_bytes <= kDispatchMaxPutBytes ?
                remaining : kDispatchMaxPutBytes / row_bytes;
            sender.PutPackedScales(p, first, rows, base);
            first += rows;
        }
    }
}

template <uint32_t Capacity, uint32_t Qps, class Resource, class Trace, class PostSubmit = NoDispatchOverlapWork>
__aicore__ inline void DispatchRemoteImpl(
    Resource& resource, GM_ADDR x, GM_ADDR scales, GM_ADDR plan, GM_ADDR rank_prefix, GM_ADDR channel_prefix,
    GM_ADDR workspace, const DispatchTilingData& td, uint32_t core, uint32_t cores, Trace& trace, PostSubmit post_submit = PostSubmit())
{
    constexpr uint32_t sender_bytes = kHeadersOffset + Capacity * Qps * (2U * kWqeBytes + kOutputRecordBytes) + 32 + kDispatchSavedIndexBytes;
    static_assert(sender_bytes + Capacity * kTileTokens * sizeof(int32_t) <= platform::kKernelUbBytes);
    auto wq = resource.template GetBufferByByte<uint8_t>(0);
    auto lists = resource.template GetBufferByByte<int32_t>(sender_bytes);
    DispatchSenderT<Capacity, Qps, Trace> sender(td, core, wq, workspace, x, scales);
    sender.SetTrace(&trace);
    AscendC::GlobalTensor<int32_t> plan_gm;
    plan_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(plan));
    auto prefixes = LoadDispatchPrefixes(resource, sender, rank_prefix, channel_prefix, td,
        DispatchLiveSendUbBytes(Capacity, Qps));
    const uint32_t channel_tokens = (td.num_tokens + td.num_channels - 1) / td.num_channels;
    const uint32_t plan_stride = (channel_tokens + 7U) / 8U * 8U;
    DispatchPeerPayload<Capacity>(sender, prefixes, lists, plan_gm, td, core, plan_stride, trace);
    if (td.packed_peer_scales) {
        // Both builders reuse the same UB: drain payload requests first.
        sender.Flush();
        DispatchPeerScales(sender, prefixes, td, core, reinterpret_cast<const __gm__ uint32_t*>(scales),
            reinterpret_cast<__gm__ uint32_t*>(td.packed_peer_scales), reinterpret_cast<const __gm__ int32_t*>(plan),
            reinterpret_cast<const __ubuf__ int32_t*>(prefixes.channel_rows.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(lists.GetPhyAddr()), plan_stride);
        // Drain even for unweighted cached dispatch, which has no TopK stage.
        sender.FlushMetadata();
    }
    if (td.channel_metadata) {
        // Each worker packs and submits only its own dense prefix range.
        // Neither worker depends on the other worker's Payload progress.
        sender.Flush();
        const uint64_t pack_started = trace.Now();
        SubmitDispatchChannelMetadata<decltype(sender), Trace> submit{
            sender, trace, td, reinterpret_cast<uint64_t>(plan), prefixes, workspace, plan_stride};
        ascend_deepep::PackRemoteChannelMetadata<Capacity>(resource, sender, plan, prefixes.channel_rows,
            prefixes.channel_stride, td, core,
            DispatchMetadataScratchOffset(Capacity, Qps, td.world_size, td.num_channels), submit);
        trace.Accumulate(Trace::TopkCycles, trace.Now() - pack_started - submit.submit_cycles);
    }
    // Submit the short tail before same-core SIMT metadata. Neither this callback
    // nor the local work below may overwrite live sender headers/descriptors.
    sender.Flush();
    trace.Mark(DispatchDeviceTrace::PayloadQueued);
    constexpr uint32_t self_offset = DispatchLiveSendUbBytes(Capacity, Qps);
    static_assert(self_offset == sender_bytes + Capacity * kTileTokens * sizeof(int32_t));
    // Prefixes have no remaining readers. Local work can reuse their region
    // without reducing the existing self-copy tile size.
    post_submit.BeforePublish(self_offset);
    sender.Publish(workspace, td.udma_completion_signal_offset, td.rank, core % td.udma_workers_per_peer);
    trace.Mark(DispatchDeviceTrace::Published);
    post_submit(self_offset);
    trace.Mark(DispatchDeviceTrace::IncomingBegin);
    WaitIncoming<true>(workspace, td, core, cores, td.udma_workers_per_peer * Qps);
    trace.Mark(DispatchDeviceTrace::IncomingDone);
    sender.Quiet();
    trace.Mark(DispatchDeviceTrace::QuietDone);
    // Default SO markers cover payload only; channel_metadata also covers the
    // UDMA metadata above. Keep the collective for default SIMT metadata and
    // for self-copy on every path before outputs or workspace are consumed.
    aclshmemx_sync_vec_all();
    trace.Mark(DispatchDeviceTrace::SyncDone);
}
template <class Resource, class Trace, class PostSubmit = NoDispatchOverlapWork>
__aicore__ inline void DispatchRemote(
    Resource& r, GM_ADDR x, GM_ADDR scales, GM_ADDR plan, GM_ADDR rp, GM_ADDR cp,
    GM_ADDR workspace, const DispatchTilingData& td, uint32_t core, uint32_t cores, Trace& trace, PostSubmit post_submit = PostSubmit())
{
    if (td.udma_qps_per_worker == 2) {
        if (td.udma_peers_per_worker > kMidRankPeers)
            DispatchRemoteImpl<kLargeRankPeers, 2>(
                r, x, scales, plan, rp, cp, workspace, td, core, cores, trace, post_submit);
        else if (td.udma_peers_per_worker > kMaxPeers)
            DispatchRemoteImpl<kMidRankPeers, 2>(r, x, scales, plan, rp, cp, workspace, td, core, cores, trace, post_submit);
        else
            DispatchRemoteImpl<kMaxPeers, 2>(r, x, scales, plan, rp, cp, workspace, td, core, cores, trace, post_submit);
    } else if (td.udma_peers_per_worker > kLargeRankPeers)
        DispatchRemoteImpl<kMaxRankPeers, 1>(
            r, x, scales, plan, rp, cp, workspace, td, core, cores, trace, post_submit);
    else if (td.udma_peers_per_worker > kMidRankPeers)
        DispatchRemoteImpl<kLargeRankPeers, 1>(
            r, x, scales, plan, rp, cp, workspace, td, core, cores, trace, post_submit);
    else if (td.udma_peers_per_worker > kMaxPeers)
        DispatchRemoteImpl<kMidRankPeers, 1>(r, x, scales, plan, rp, cp, workspace, td, core, cores, trace, post_submit);
    else
        DispatchRemoteImpl<kMaxPeers, 1>(r, x, scales, plan, rp, cp, workspace, td, core, cores, trace, post_submit);
}
#endif
} // namespace ascend_deepep::udma
