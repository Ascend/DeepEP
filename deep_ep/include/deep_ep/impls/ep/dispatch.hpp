// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>
#include <cstddef>

#include <kernel_operator.h>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <simt_api/device_warp_functions.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_reduce.h>
#include <c_api/reg_compute/gather/ub_gather.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/reg_compute/store/storealign.h>
#ifdef DEEPEP_LL_RDMA
#include <shmem.h>
#endif

#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/common/ub.hpp>
#include <deep_ep/comm/transport.hpp>
#include <deep_ep/layout/ep/token.hpp>
#include <deep_ep/layout/ep/ep32_roce_protocol.hpp>
#include <deep_ep/layout/ep/workspace.hpp>
#include <deep_ep/layout/ep/diagnostics.hpp>
#include <deep_ep/comm/device_profile.hpp>
#include <kernels/common/ep_packet_receive_layout.h>
#include <kernels/common/core_context.h>
#include <kernels/common/ep_server_order.h>

// Public SHMEM headers: MTE performs UB -> peer symmetric GM on PIPE_MTE3.
// Completion is tracked by the caller's existing MTE3 events before UB reuse.
// No SHMEM global barrier is inserted into per-rank, uneven packet loops.
#include <device/gm2gm/engine/shmem_device_mte.h>
#include <device/gm2gm/engine/shmem_device_udma.h>
#include <device/ub2gm/engine/shmem_device_mte.h>
#ifdef DEEPEP_EP32_UDMA
#include <deep_ep/impls/ep/dispatch_ep32_urma.hpp>
#endif

namespace deep_ep {
namespace PacketReceiveLayout = DispatchDedup::PacketReceiveLayout;
using comm::TransportView;
// Each core owns one local 512B magic slot. Retire its 32B scratch before Counts uses UB0.
__aicore__ inline uint32_t RotateDispatchServerDedupMagic(__gm__ uint8_t* local, uint32_t core)
{
    auto* state = reinterpret_cast<__ubuf__ uint32_t*>(uint64_t(0U));
    auto* slot = local + uint64_t(core) * kEpServerDedupMagicStride;
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(state), reinterpret_cast<__gm__ uint8_t*>(slot), 1U, 32U,
                         0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const uint32_t bank = state[0] ? 0U : 1U;
    state[0] = bank;
#ifdef DEEPEP_EP32_UDMA
    const uint32_t magic = ep32_roce::NextEpoch(state[1], bank);
    state[1] = magic;
#else
    const uint32_t magic = bank;
#endif
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(slot), reinterpret_cast<__ubuf__ uint8_t*>(state), 1U, 32U,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return magic;
}

__aicore__ inline uint32_t RotateDispatchServerDedupMagic(const TransportView& view, uint32_t core)
{
    return RotateDispatchServerDedupMagic(view.local_ptr(), core);
}

__aicore__ inline uint32_t ServerDedupWireOffset(uint32_t logical)
{
    return logical + logical / 480U * 32U;
}
class ServerDedupPacketTail {
public:
    __aicore__ inline ServerDedupPacketTail(__ubuf__ uint8_t* wire, uint32_t header, uint32_t index)
        : header_(reinterpret_cast<__ubuf__ uint32_t*>(wire + header)),
          index_(reinterpret_cast<__ubuf__ uint32_t*>(wire + index))
    {
    }
    __aicore__ inline __ubuf__ uint32_t* get_header_ptr() const
    {
        return header_;
    }
    __aicore__ inline __ubuf__ uint32_t* get_read_index_ptr() const
    {
        return index_;
    }
    __aicore__ inline __ubuf__ uint32_t* get_entry_ptr(uint32_t index) const
    {
        return index_ + (index + 1U) * 2U;
    }

private:
    __ubuf__ uint32_t *header_, *index_;
};
__aicore__ inline void ReadServerDedupFlags(__gm__ uint8_t* slot, uint32_t blocks, __ubuf__ float* flags,
                                            bool uncached = false)
{
    asc_copy_gm2ub_align(
        reinterpret_cast<__ubuf__ uint8_t*>(flags), reinterpret_cast<__gm__ uint8_t*>(slot + 480U), blocks, 32U, 0U, 0U,
        false, (uncached ? asc_load_l2_cache_mode::NOTALLOC_CLEAN : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM), 512U,
        32U);
}
__aicore__ inline void WriteServerDedupPayloadRange(__gm__ uint8_t* output, __ubuf__ uint8_t* wire, uint32_t logical,
                                                    uint32_t bytes)
{
    uint32_t written = 0U;
    const uint32_t within = logical % 480U;
    if (within && bytes) {
        const uint32_t available = 480U - within, head = bytes < available ? bytes : available;
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(output),
                             reinterpret_cast<__ubuf__ uint8_t*>(wire + ServerDedupWireOffset(logical)), 1U, head,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, head, math::align(head, 32U));
        logical += head;
        bytes -= head;
        written += head;
    }
    const uint32_t full = bytes / 480U;
    if (full) {
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(output + written),
                             reinterpret_cast<__ubuf__ uint8_t*>(wire + ServerDedupWireOffset(logical)), full, 480U,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 480U, 512U);
        logical += full * 480U;
        bytes -= full * 480U;
        written += full * 480U;
    }
    if (bytes)
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(output + written),
                             reinterpret_cast<__ubuf__ uint8_t*>(wire + ServerDedupWireOffset(logical)), 1U, bytes,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, math::align(bytes, 32U));
}
__aicore__ inline uint32_t BuildServerDedupMetadata(__ubuf__ uint32_t* type, __ubuf__ uint32_t* destination,
                                                    ServerDedupPacketTail tail, uint32_t slot, uint32_t capacity,
                                                    uint32_t localExperts, uint32_t rank)
{
    auto* header = tail.get_header_ptr();
    const uint32_t role = header[3U];
    type[0] = role;
    if (role == uint32_t(EpServerDedupTokenType::Terminal)) {
        destination[0] = slot;
        destination[1] = UINT32_MAX;
        destination[2] = UINT32_MAX;
        // FIRST_HOP packets carry the owner and inbox base. Only a matching tag
        // exposes the new columns, so older packets keep the legacy sentinel.
        if (header[6U] == kEpServerDedupPutRouteTag) {
            // Dispatch physical slots are capacity-M partitions while the PUT
            // inbox is B-based and capacity >= B. Decode the row's expert and q
            // with M, then match the packed member key. Column zero keeps the
            // physical Dispatch slot independently of the B-based PUT address.
            const uint32_t q = slot % capacity;
            const uint32_t localExpert = (slot / capacity) % localExperts;
            const uint32_t key = (rank * localExperts + localExpert) | (q << 16U);
            const uint32_t members = tail.get_read_index_ptr()[0U];
            for (uint32_t m = 0; m < members; ++m) {
                if (tail.get_entry_ptr(m)[0U] != key) continue;
                destination[1] = header[4U];
                destination[2] = header[5U] + m + 1U;
                break;
            }
        }
    } else {
        for (uint32_t i = 0; i < 3U; ++i) destination[i] = header[i];
    }
    return role;
}
__aicore__ inline void PrepareServerDedupForward(ServerDedupPacketTail tail)
{
    tail.get_header_ptr()[3U] = static_cast<uint32_t>(EpServerDedupTokenType::Terminal);
}

// A receiver owns every stride-th output row. Search the immutable
// inclusive prefix independently, including runs of empty experts.
template <uint32_t Experts, uint32_t Capacity, uint32_t Stride>
__simt_callee__ inline void MapReceiveSlot(__ubuf__ const int32_t* prefix, __ubuf__ uint32_t* slots,
                                           __ubuf__ uint32_t* pending, uint32_t rank, uint32_t receiver, uint32_t i)
{
    const uint32_t row = receiver + i * Stride;
    uint32_t lo = 0, hi = Experts;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1U;
        if (uint32_t(prefix[mid]) <= row)
            lo = mid + 1U;
        else
            hi = mid;
    }
    const uint32_t previous = lo ? uint32_t(prefix[lo - 1U]) : 0U;
    const uint32_t region = ((lo + rank) & 31U) * (Experts / 32U) + (lo >> 5U);
    slots[i] = region * Capacity + row - previous;
    pending[i] = i;
}

template <uint32_t Experts, uint32_t Capacity, uint32_t Stride>
__simt_vf__ __launch_bounds__(256) inline void MapReceiveRows(__ubuf__ const int32_t* prefix, __ubuf__ uint32_t* slots,
                                                              __ubuf__ uint32_t* pending, uint32_t rank,
                                                              uint32_t receiver, uint32_t n)
{
    for (uint32_t i = threadIdx.x; i < n; i += 256U)
        MapReceiveSlot<Experts, Capacity, Stride>(prefix, slots, pending, rank, receiver, i);
}

// Stable physical slot positions and a compact pending list.
// The caller supplies the complete, ready prefix in localExpert/source order.
// Both tables remain in UB until this core has finished clearing its slots.
class ServerDedupReceiveTasks {
public:
    // The caller supplies the complete, ready prefix in localExpert/source order
    // plus the two static capacity-sized tables from the receiver UB section.
    template <class Layout>
    __aicore__ inline void build(__ubuf__ int32_t* prefix, uint32_t rank, uint32_t ranks, uint32_t experts, uint32_t bs,
                                 uint32_t receiver, __ubuf__ uint32_t* token_pos, __ubuf__ uint32_t* pending_idx,
                                 uint32_t recv_cores)
    {
        const uint32_t total = static_cast<uint32_t>(prefix[experts - 1U]);
        // 交错分配：receiver 核拥有全局行号 {receiver, receiver+recv_cores, ...}。
        // 这样每个核同时拿到早到源与晚到源的 token，relay 转发量也随 token 摊平，
        // 不会再整段继承单个源的到达时刻；输出行由首行和步长直接还原。
        bind(receiver, recv_cores, receiver < total ? (total - 1U - receiver) / recv_cores + 1U : 0U, token_pos,
             pending_idx);
        if (count_ == 0U) return;

        if constexpr (Layout::kLocalPrefix) {
            // The scan warp has already mapped one output per lane.
            if (total <= 32U * recv_cores) return;
        }
        if constexpr (Layout::kEp32RankPrepack) {
            if (count_ > 4U) {
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_vf_call<
                    MapReceiveRows<Layout::kNumExperts, Layout::kNumMaxTokensPerRank, Layout::kNumVecCores / 2U>>(
                    dim3(256), prefix, token_pos, pending_idx, rank, receiver, count_);
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
                return;
            }
        }
        const uint32_t local_experts = experts / ranks;
        uint32_t record = 0U;
        // 行号递增，二分只需在剩余 record 区间内进行；小批量下约 1µs。
        for (uint32_t j = 0; j < count_; ++j) {
            const uint32_t row = begin_ + j * stride_;
            uint32_t low = record, high = experts;
            while (low < high) {
                const uint32_t middle = low + (high - low) / 2U;
                if (static_cast<uint32_t>(prefix[middle]) <= row)
                    low = middle + 1U;
                else
                    high = middle;
            }
            record = low;
            const uint32_t previous = record == 0U ? 0U : static_cast<uint32_t>(prefix[record - 1U]);
            const uint32_t source = record % ranks;
            const uint32_t local_expert = record / ranks;
            const uint32_t region = ((source + rank) % ranks) * local_experts + local_expert;
            token_pos_[j] = region * bs + row - previous;
            pending_idx_[j] = j;
        }
    }

    __aicore__ inline void bind(uint32_t first, uint32_t stride, uint32_t count, __ubuf__ uint32_t* slots,
                                __ubuf__ uint32_t* pending)
    {
        begin_ = first;
        stride_ = stride;
        count_ = pending_count_ = count;
        token_pos_ = slots;
        pending_idx_ = pending;
    }
    __aicore__ inline uint32_t get_begin() const
    {
        return begin_;
    }
    // 本核拥有的全局行号步长；输出行 = get_begin() + j * get_stride()。
    __aicore__ inline uint32_t get_stride() const
    {
        return stride_;
    }
    __aicore__ inline uint32_t get_count() const
    {
        return count_;
    }
    __aicore__ inline uint32_t get_pending_count() const
    {
        return pending_count_;
    }
    __aicore__ inline uint32_t get_position(uint32_t j) const
    {
        return token_pos_[j];
    }
    __aicore__ inline uint32_t get_pending_index(uint32_t p) const
    {
        return pending_idx_[p];
    }

    // Call only after every required write for get_pending_index(p) has been issued.
    // Recheck p after removal; output row and cleanup ownership still use j.
    __aicore__ inline void remove_pending(uint32_t p)
    {
        --pending_count_;
        pending_idx_[p] = pending_idx_[pending_count_];
    }

private:
    uint32_t begin_ = 0U, stride_ = 1U, count_ = 0U, pending_count_ = 0U;
    __ubuf__ uint32_t *token_pos_ = nullptr, *pending_idx_ = nullptr;
};

/**
 *  for (int i = 0; i < num_i32_elems; ++ i)
 *      if (offset <= data[i] and data[i] < offset + num_bins)
 *          acc[data[i] - offset + 1] ++;
 */
__simd_callee__ inline void ExpertHistogram(__ubuf__ int32_t* data, vector_uint16_t& count_vec, int num_i32_elems,
                                            int offset, int num_bins)
{
    static constexpr int kNumIdsPerVector = sizeof(vector_int32_t) / sizeof(int32_t);
    vector_bool mask_b16 = asc_create_mask_b16(PAT_ALL);
    vector_int32_t value_vec;
    asc_duplicate_scalar(count_vec, static_cast<uint16_t>(0), mask_b16);

    uint32_t remaining = static_cast<uint32_t>(num_i32_elems);
    for (int elem_offset = 0; elem_offset < num_i32_elems; elem_offset += kNumIdsPerVector) {
        uint32_t active_bytes = remaining * static_cast<uint32_t>(sizeof(int32_t));
        const vector_bool mask_b32 = asc_update_mask_b32(remaining);
        asc_loadalign(value_vec, data + elem_offset);
        asc_max_scalar(value_vec, value_vec, offset - 1, mask_b32);
        asc_min_scalar(value_vec, value_vec, offset + num_bins, mask_b32);
        asc_add_scalar(value_vec, value_vec, 1 - offset, mask_b32);

        const vector_bool mask_b8 = asc_update_mask_b8(active_bytes);
        asc_frequency_histogram_bin0(count_vec, (vector_uint8_t&)value_vec, mask_b8);
    }
}

__simd_vf__ void histogram_accumulate_u16(__ubuf__ int32_t* data, __ubuf__ uint16_t* acc, const int num_i32_elems,
                                          const int offset, const int num_bins)
{
    vector_uint16_t counts;
    ExpertHistogram(data, counts, num_i32_elems, offset, num_bins);
    asc_storealign(acc, counts, asc_create_mask_b16(PAT_ALL));
}

// At most ceil(1024 / 8)=128 logical records per receiver and world>=32.
// Direct counts can change layout at each 16-source host boundary. A
// 128-record partition starting mid-host needs at most nine contiguous runs.
constexpr uint32_t kLlCountReadMaxRuns = 9U;
struct LlCountReadRun {
    uint64_t recordOffset = 0, commitOffset = 0;
    uint32_t first = 0, records = 0;  // first is relative to this receiver's UB
};
struct LlCountReadPlan {
    LlCountReadRun runs[kLlCountReadMaxRuns]{};
    uint32_t size = 0;
    uint32_t sourceStrideBlocks = 0;  // gap in 32B units, excluding the copied block
    uint32_t expectedFlagSum = 0;
};
__aicore__ __forceinline__ bool BuildCountReadPlan(uint32_t experts, uint32_t world, uint32_t countCores,
                                                   uint32_t destination, uint32_t first, uint32_t count,
                                                   LlCountReadPlan& out, bool directRanks = false)
{
    out.size = 0;
    out.expectedFlagSum = 0;
    if (world < 32U || world > 256U || experts < world || experts > 1024U || experts % world || !countCores ||
        countCores > kEpServerDedupMaxVecCores || destination >= world || first > experts || count > experts - first ||
        count > 128U)
        return false;
    out.sourceStrideBlocks = (experts / world) * 16U - 1U;
    for (uint32_t consumed = 0; consumed < count;) {
        if (out.size == kLlCountReadMaxRuns) return false;
        const uint32_t logical = first + consumed;
        const uint32_t source = logical % world;
        const uint32_t available = directRanks ? kNumRanksPerHost - source % kNumRanksPerHost : world - source;
        const uint32_t length = count - consumed < available ? count - consumed : available;
        const auto frame = CountFrame(experts, world, countCores, destination, source, logical / world, directRanks);
        out.runs[out.size++] = {frame.recordOffset, frame.commitOffset, consumed, length};
        out.expectedFlagSum += length * frame.flagWords;
        consumed += length;
    }
    return true;
}

// Issue only; caller retains its existing MTE2->Vector->Scalar wait chain.
// Source-major frames are strided across source ranks. Each expert row becomes
// one DMA while the UB snapshot remains in the original expert-major order.
__aicore__ inline void ReadCountFrames(__ubuf__ uint32_t* snapshot, __gm__ uint8_t* state, const LlCountReadPlan& plan,
                                       bool body)
{
    for (uint32_t i = 0; i < plan.size; ++i) {
        const auto& run = plan.runs[i];
        const uint64_t offset = body ? run.recordOffset : run.commitOffset;
        count_ub::Load(snapshot + run.first * 8U, state + offset, 32U, run.records,
                       uint64_t(plan.sourceStrideBlocks) * 32U);
    }
}

struct LlCountAssignment {
    uint32_t first, end, remoteRank, alignedRecords, remoteRecords;
};
__aicore__ __forceinline__ uint32_t CountRemotePeer(uint32_t rank, uint32_t world, uint32_t task)
{
    // Compact remote-rank enumeration skips this source's physical host.
    const uint32_t hostFirst = rank / kNumRanksPerHost * kNumRanksPerHost;
    return task < world - kNumRanksPerHost ? (task < hostFirst ? task : task + kNumRanksPerHost) : world;
}
__aicore__ __forceinline__ LlCountAssignment CountAssignment(uint32_t rank, uint32_t world, uint32_t experts,
                                                             uint32_t cores, uint32_t core, bool allCore,
                                                             bool directRanks)
{
    const uint32_t countCores = allCore ? cores : cores / 2U;
    uint32_t first = 0U, end = 0U;
    if (allCore || core >= cores / 2U) {
        const uint32_t worker = allCore ? core : core - cores / 2U;
        const uint32_t base = experts / countCores, extra = experts % countCores;
        first = worker * base + (worker < extra ? worker : extra);
        end = first + base + (worker < extra ? 1U : 0U);
    }
    if (directRanks) {
        const uint32_t hostExperts = kNumRanksPerHost * (experts / world);
        const uint32_t hostFirst = (rank / kNumRanksPerHost) * hostExperts;
        const uint32_t hostEnd = hostFirst + hostExperts;
        first = first < hostFirst ? hostFirst : first;
        end = end > hostEnd ? hostEnd : end;
        if (end < first) end = first;
    }
    const uint32_t records = end > first ? (experts + countCores - 1U) / countCores : 0U;
    const uint32_t remote = directRanks ? CountRemotePeer(rank, world, core) : world;
    const uint32_t remoteRecords = remote < world ? (experts / world + 1U + 7U) / 8U * 8U : 0U;
    return {first, end, remote, (records + 7U) / 8U * 8U, remoteRecords};
}

// A non-dedup core can own flat routes without owning a token-weight slice.
// If total routes are fewer than sender cores, only the first routeCount cores
// own routes; otherwise every sender owns at least one.
__aicore__ __forceinline__ bool LlSenderHasWork(bool dedup, uint32_t tokenCount, uint32_t routeCount, uint32_t core)
{
    return tokenCount != 0U || (!dedup && core < routeCount);
}

// Cache one token in the existing input queue (plain or prequantized).
// Packet tails are mutable, so a cache hit must retire the prior Vector pack
// read before Scalar changes that tail. A miss retains the original queue
// dependencies. No packet lane is used as cached storage.
class LlSenderInputReuse {
    uint32_t token_ = 0;
    bool valid_ = false;

public:
    template <class Operations>
    __aicore__ __forceinline__ void prepare(uint32_t token, Operations& operations)
    {
        if (valid_ && token == token_) {
            operations.wait_packed_read();
            return;
        }
        if (valid_) operations.release_input();
        operations.load_input(token);
        token_ = token;
        valid_ = true;
    }
    template <class Operations>
    __aicore__ __forceinline__ void finish(Operations& operations)
    {
        if (valid_) operations.release_input();
        valid_ = false;
    }
};

// Rotate an existing permutation; never change route ownership or destination.
// For a scheduled entry ordinal<count. count==0 has no entries; handle it
// defensively as well. Only one modulo is needed because ordinal+offset<2*count.
__aicore__ __forceinline__ uint32_t LlSendStaggerOrdinal(uint32_t count, uint32_t phase, uint32_t ordinal)
{
    if (count <= 1U) return 0U;
    const uint32_t index = ordinal + phase % count;
    return index < count ? index : index - count;
}

// Only rotate the current token's first-hop tasks. Expert selection is owned
// by the sender's topology policy; this function never changes that selection.
__aicore__ __forceinline__ uint32_t LlFirstHopOrder(uint32_t count, uint32_t rankInGroup, uint32_t core, uint32_t token,
                                                    uint32_t ordinal)
{
    return LlSendStaggerOrdinal(count, rankInGroup + core + token, ordinal);
}

// Each source card/core enters the existing target-group permutation at a
// different point. Preserve the large-domain half-interleaving policy.
__aicore__ __forceinline__ uint32_t LlDirectGroupOrder(uint32_t groups, uint32_t ownGroup, uint32_t rankInGroup,
                                                       uint32_t core, uint32_t ordinal, bool remoteFirst = false)
{
    if (remoteFirst && groups > 1U) {
        // Post RDMA before local copies so a singleton remote DIRECT is not
        // delayed by a long local group. Rotate only the remote permutation.
        // Remove ownGroup from the original order; keep its half-interleaving.
        if (ordinal == groups - 1U) return ownGroup;
        const uint32_t split = groups / 2U;
        const uint32_t ownLength = ownGroup < split ? split : groups - split;
        const uint32_t ownOrdinal = groups < 16U ? 0U : (ownLength > split ? groups - 1U : 2U * (ownLength - 1U));
        uint32_t remoteOrdinal = LlSendStaggerOrdinal(groups - 1U, rankInGroup + core, ordinal);
        if (remoteOrdinal >= ownOrdinal) ++remoteOrdinal;
        return EpServerOrder::ServerDedupDispatchDirectOrder(groups, ownGroup, remoteOrdinal);
    }
    return EpServerOrder::ServerDedupDispatchDirectOrder(groups, ownGroup,
                                                         LlSendStaggerOrdinal(groups, rankInGroup + core, ordinal));
}

// Each target physical host contains four consecutive
// full-mesh groups of four ranks. Count actual expert deliveries, not distinct
// cards: each relay carries one equal-sized token for its target expert.
// Two scalar words suffice for K<=32; no UB array, route rescan or cross-core work.
class LlFullMeshFirstHop {
    uint32_t counts_ = 0U;
    uint32_t first_ = 0U;

public:
    __aicore__ __forceinline__ void Add(uint32_t destinationRank, uint32_t k)
    {
        const uint32_t shift = ((destinationRank & 15U) >> 2U) * 8U;
        counts_ += 1U << shift;
        if (((first_ >> shift) & 255U) == 0U) first_ |= (k + 1U) << shift;
    }
    __aicore__ __forceinline__ uint32_t FirstK() const
    {
        uint32_t bestCount = 0U, bestK = 32U;
        for (uint32_t group = 0U; group < 4U; ++group) {
            const uint32_t shift = group * 8U;
            const uint32_t count = (counts_ >> shift) & 255U;
            if (!count) continue;
            const uint32_t k = ((first_ >> shift) & 255U) - 1U;
            if (count > bestCount || (count == bestCount && k < bestK)) {
                bestCount = count;
                bestK = k;
            }
        }
        return bestCount ? bestK : 0U;
    }
};

// Classify supplies a mask for exactly one target host. Select independently
// for each mask; a single token-wide firstK is invalid with multiple hosts.
// Masks are disjoint, so each grouped route is loaded at most once here.
__aicore__ __forceinline__ uint32_t LlRelayMemberMask(uint32_t mask, uint32_t firstK)
{
    return mask & ~(1U << firstK);
}

using namespace count_ub;

__simd_vf__ inline void count_init_records_vf(__ubuf__ uint32_t* records, uint32_t clear_words, uint32_t ready_records)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t index = asc_arange(0), lane, sevens;
    asc_duplicate_scalar(sevens, int32_t(7), all);
    asc_and(lane, index, sevens, all);
    const auto first = asc_eq_scalar(lane, 0, all);
    const uint32_t ready_words = ready_records * 8U;
    const uint32_t words = clear_words > ready_words ? clear_words : ready_words;
    vector_uint32_t values, position;
    for (uint32_t offset = 0U; offset < words; offset += 64U) {
        asc_add_scalar(position, reinterpret_cast<vector_uint32_t&>(index), offset, all);
        const auto ready = asc_and(first, asc_lt_scalar(position, ready_words, all), all);
        const auto active = asc_or(asc_lt_scalar(position, clear_words, all), ready, all);
        asc_duplicate_scalar(values, 0U, all);
        asc_duplicate_scalar_merge(values, 0x3f800000U, ready);
        asc_storealign(records + offset, values, active);
    }
}

template <bool Floating, bool KeepCounts = false>
__simd_vf__ inline void count_gather_sum_vf(__ubuf__ uint32_t* out, __ubuf__ uint32_t* records, uint32_t count,
                                            int32_t word, __ubuf__ uint32_t* counts = nullptr)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t one_word = 1U;
    const auto one = asc_update_mask_b32(one_word);
    vector_int32_t index = asc_arange(0);
    asc_mul_scalar(index, index, 8, all);
    asc_add_scalar(index, index, word, all);
    vector_uint32_t total;
    asc_duplicate_scalar(total, 0U, all);
    for (uint32_t offset = 0U, remaining = count; offset < count; offset += 64U) {
        const auto active = asc_update_mask_b32(remaining);
        vector_uint32_t input = asc_gather(records + offset * 8U, reinterpret_cast<vector_uint32_t&>(index), active),
                        part;
        if constexpr (KeepCounts) {
            vector_int32_t next;
            asc_add_scalar(next, index, 1, all);
            const auto values = asc_gather(records + offset * 8U, reinterpret_cast<vector_uint32_t&>(next), active);
            asc_storealign(counts + offset, values, active);
        }
        if constexpr (Floating) {
            asc_reduce_sum(reinterpret_cast<vector_float&>(part), reinterpret_cast<vector_float&>(input), active);
            asc_add(reinterpret_cast<vector_float&>(total), reinterpret_cast<vector_float&>(total),
                    reinterpret_cast<vector_float&>(part), one);
        } else {
            asc_reduce_sum(part, input, active);
            asc_add(total, total, part, one);
        }
    }
    asc_storealign(out, total, one);
}

// Shared Smooth INT8 quantizes each BF16 source token once per sender core with
// the same bit-exact arithmetic as the EP16 Group4 path.
__simd_vf__ inline void DispatchSmoothComputeProducts(__ubuf__ float* maximum, __ubuf__ float* products,
                                                      __ubuf__ bfloat16_t* token, __ubuf__ float* smooth,
                                                      uint32_t count)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_float total;
    asc_duplicate_scalar(total, 0.0f, all);
    for (uint32_t offset = 0U; offset < count; offset += 64U) {
        uint32_t remaining = count - offset;
        const auto active = asc_update_mask_b32(remaining);
        vector_bfloat16_t source;
        vector_float input, coeff, product, absolute;
        asc_loadalign_unpack(source, token + offset);
        asc_bfloat162float(input, source, active, ASC_POSITION_EVEN);
        asc_loadalign(coeff, smooth + offset);
        asc_mul(product, input, coeff, active);
        asc_storealign(products + offset, product, active);
        asc_duplicate_scalar(absolute, 0.0f, all);
        asc_abs(absolute, product, active);
        // Zero tail values cannot discard a maximum from an earlier block.
        asc_max(total, total, absolute, all);
    }
    vector_float reduced;
    asc_reduce_max(reduced, total, all);
    uint32_t one = 1U;
    asc_storealign(maximum, reduced, asc_update_mask_b32(one));
}

__simd_callee__ inline void QuantizeRow(__ubuf__ int8_t* output, __ubuf__ float* products, float alpha, uint32_t count)
{
    const auto halves = asc_create_mask_b16(PAT_ALL);
    for (uint32_t offset = 0U; offset < count; offset += 64U) {
        uint32_t remaining = count - offset;
        const auto active = asc_update_mask_b32(remaining);
        uint32_t lanes = count - offset < 64U ? count - offset : 64U;
        const auto packed = asc_update_mask_b16(lanes);
        vector_float values;
        vector_int32_t rounded;
        vector_half fp16;
        vector_int8_t int8;
        vector_uint16_t packed_values;
        asc_loadalign(values, products + offset);
        asc_mul_scalar(values, values, alpha, active);
        asc_float2int32_rn_sat(rounded, values, active);
        asc_int322float_rn(values, rounded, active);
        asc_mul_scalar(values, values, 1.0f / 131072.0f, active);
        asc_mul_scalar(values, values, 1.0f, active);
        asc_mul_scalar(values, values, 131072.0f, active);
        asc_float2half_rn(fp16, values, active, ASC_POSITION_EVEN);
        asc_half2int8_rz_sat(int8, fp16, halves, ASC_POSITION_EVEN);
        asc_pack_to_low(packed_values, reinterpret_cast<vector_uint32_t&>(int8));
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(output + offset), packed_values, packed);
    }
}
__simd_vf__ inline void DispatchSmoothQuantize(__ubuf__ int8_t* output, __ubuf__ float* products, float alpha,
                                               uint32_t count)
{
    QuantizeRow(output, products, alpha, count);
}
__simd_vf__ inline void DispatchSmoothQuantizePair(__ubuf__ int8_t* x, __ubuf__ int8_t* y, __ubuf__ float* a,
                                                   __ubuf__ float* b, float alpha, float beta, uint32_t count)
{
    QuantizeRow(x, a, alpha, count);
    QuantizeRow(y, b, beta, count);
}

// -------------------------------------------------------------------------------
// Static UB maps (DeepEP-Ascend shape):
//   DispatchUBLayout               pure state/scratch, typed arrays, no getters;
//   DispatchUBLayoutWithBuffer     adds the count-frame prefix and the buffers.
// Every region is sized from the per-rank capacity, so lanes, stages and the
// admitted footprint are compile-time facts of this specialization.
// ---------------------------------------------------------------------------
template <uint32_t kNumRanks, uint32_t kNumMaxTokensPerRank, uint32_t kNumHiddenElems, uint32_t kNumTopk,
          uint32_t kNumExperts, uint32_t kNumVecCores, uint32_t kNumRanksPerGroup, bool kDedup, bool kRdma,
          bool kPrequantized, bool kSmoothInt8>
struct alignas(kNumUbAlignmentBytes) DispatchUBLayout {
    static constexpr bool kDedupMode = kDedup;
    static constexpr bool kSmoothInt8Mode = kSmoothInt8;
    // Shape-derived axes. Only num_tokens stays a runtime argument.
    static constexpr EpServerDedupInputMode kInputMode =
        kSmoothInt8 ? EpServerDedupInputMode::SmoothInt8
                    : (kPrequantized ? EpServerDedupInputMode::PrequantizedFp8Packs : EpServerDedupInputMode::Plain16);
    static constexpr EpServerDedupDataLayout kData =
        DispatchServerDedupDataLayout(kNumMaxTokensPerRank, kNumHiddenElems, kNumTopk, kNumExperts, kInputMode);
    static constexpr EpServerDedupCountLayout kCountLayout = DispatchServerDedupCountLayout(kNumExperts, kNumVecCores);

    static constexpr int kNumMaxRoutes = int(kNumMaxTokensPerRank * kNumTopk);
    static constexpr int kNumSendCores = int(kNumVecCores / 2U);
    static constexpr int kNumRecvCores = int(kNumVecCores / 2U);
    static constexpr int kNumLocalExperts = int(kNumExperts / kNumRanks);
    static constexpr int kNumGroups = int(kNumRanks / kNumRanksPerGroup);
    static constexpr int kNumPerCoreTokens = math::ceil_div(int(kNumMaxTokensPerRank), kNumSendCores);
    static constexpr int kNumCapacityRows =
        int(kNumRanks) * int(kNumMaxTokensPerRank) * math::min(int(kNumTopk), kNumLocalExperts);
    // Count participation is shape-derived: small batches use every core.
    static constexpr bool kUseAllCoreCount = kNumMaxTokensPerRank < kEpServerDedupAllCoreCountBsThreshold;
    static constexpr int kNumCountCores = kUseAllCoreCount ? int(kNumVecCores) : int(kNumVecCores / 2U);
    static constexpr int kNumCountRecords = math::ceil_div(int(kNumExperts), kNumCountCores);
    static constexpr bool kPackedFrames = kRdma && int(kNumRanks) > int(kNumRanksPerHost);
    static constexpr bool kDirectRanks = kRdma && int(kNumRanks) > int(kNumRanksPerHost);
    static constexpr int kNumRemoteRecords = kDirectRanks ? math::align(kNumLocalExperts + 1, 8) : 0;
    // Local count records are the only region MTE3 still reads into payload.
    static constexpr int kCountTxBytes = kPackedFrames ? int(CountWireBytes(uint32_t(kNumCountRecords)))
                                                       : math::align(kNumCountRecords, 8) * kNumUbAlignmentBytes;
    static constexpr int kNumRouteBytes = math::align(kNumMaxRoutes * 4, 256);
    static constexpr int kNumCountWorkBytes = math::max(kNumRouteBytes, kNumRemoteRecords* kNumUbAlignmentBytes);
    static constexpr int kNumServerBytes = math::max(math::align(kNumGroups * 4, 32), 64);
    static constexpr int kNumFirstHopMasks = math::max(0, math::min(kNumGroups - 1, int(kNumTopk) / 2));
    static constexpr int kNumBlocks = int(kData.blockCount);
    // Receiver tables follow the admitted row capacity, not the arrival count.
    static constexpr int kNumTaskRows = math::ceil_div(kNumCapacityRows, kNumRecvCores);
    static constexpr int kNumPrefixBytes = math::align(int(kNumExperts) * 4, 32);
    static constexpr int kNumTaskBytes = math::align(kNumTaskRows * 4, 32);
    static constexpr int kNumCountSnapshotBytes = math::align(kNumCountRecords * 32, 256) + 256;
    static constexpr int kNumSumSlotBytes = math::align(kNumRecvCores * 32, 256);
    static constexpr int kNumReadyBytes = math::align(kNumRecvCores * 32 + 256, 256);
    static constexpr int kNumProbeBatch = 16;
    static constexpr int kNumFlagsBytes = kNumProbeBatch * kNumBlocks * 32 + 256;
    static constexpr int kNumSumsBytes = kNumProbeBatch * 32;
    // Shared Smooth INT8 keeps one FP32 [H] table, a BF16 token staging row,
    // FP32 product scratch and a scalar reduction slot per sender core.
    static constexpr int kSmoothTableWords =
        kSmoothInt8 ? int(DispatchDedupAlign(uint64_t(kNumHiddenElems) * 4U, 256U) / 4U) : 8;
    static constexpr int kSmoothTokenBytes =
        kSmoothInt8 ? int(DispatchDedupAlign(uint64_t(kNumHiddenElems) * 2U, 256U)) : 32;

    // Count stage: routes stay shared with the sender's route image. Every
    // sub-buffer starts on a UB alignment boundary so MTE and vector accesses
    // keep their 32B granularity.
    struct alignas(kNumUbAlignmentBytes) CountState {
        alignas(kNumUbAlignmentBytes) uint16_t histogram[kNumRouteBytes / 2];
        alignas(kNumUbAlignmentBytes) uint8_t work[kNumCountWorkBytes];
        alignas(kNumUbAlignmentBytes) uint32_t scalar[32];
        alignas(kNumUbAlignmentBytes) uint32_t snapshot[kNumCountSnapshotBytes / 4];
        alignas(kNumUbAlignmentBytes) uint32_t dense[int(kNumExperts)];
        alignas(kNumUbAlignmentBytes) uint32_t sum_slot[kNumSumSlotBytes / 4];
        alignas(kNumUbAlignmentBytes) uint32_t sum_snapshot[kNumSumSlotBytes / 4];
        alignas(kNumUbAlignmentBytes) uint32_t sum_dense[kNumRecvCores];
        alignas(kNumUbAlignmentBytes) uint32_t ready[kNumReadyBytes / 4];
        alignas(kNumUbAlignmentBytes) uint32_t clean[kNumRecvCores * 8];
        alignas(kNumUbAlignmentBytes) int32_t prefix[int(kNumExperts)];
        alignas(kNumUbAlignmentBytes) int64_t expert_counts[kNumLocalExperts];
    };
    // Sender stage. Token-slice arrays are capacity-sized (per-core maximum).
    struct alignas(kNumUbAlignmentBytes) SenderState {
        alignas(kNumUbAlignmentBytes) uint32_t qdst[kNumMaxRoutes];
        alignas(kNumUbAlignmentBytes) float route_weights[kNumPerCoreTokens * int(kNumTopk)];
        alignas(kNumUbAlignmentBytes) float source_weights[kNumPerCoreTokens * int(kNumTopk)];
        alignas(kNumUbAlignmentBytes) uint32_t source_masks[kNumPerCoreTokens];
        alignas(kNumUbAlignmentBytes) uint32_t direct_tasks[kNumPerCoreTokens * int(kNumTopk) * 4];
        alignas(kNumUbAlignmentBytes) uint32_t server_state[kNumServerBytes / 4];
        alignas(kNumUbAlignmentBytes) uint32_t firsthop_masks[kNumFirstHopMasks];
        alignas(kNumUbAlignmentBytes) float smooth[kSmoothTableWords];
        alignas(kNumUbAlignmentBytes) float smooth_products[kSmoothTableWords];
        alignas(kNumUbAlignmentBytes) uint8_t smooth_token[kSmoothTokenBytes];
        alignas(kNumUbAlignmentBytes) float smooth_max[8];
    };
    // Receiver stage. Probe tables live in the receiver buffer overlay so a
    // sender core never reserves them.
    struct alignas(kNumUbAlignmentBytes) ReceiverState {
        alignas(kNumUbAlignmentBytes) int32_t prefix[kNumPrefixBytes / 4];
        alignas(kNumUbAlignmentBytes) uint32_t task_pos[kNumTaskBytes / 4];
        alignas(kNumUbAlignmentBytes) uint32_t pending_idx[kNumTaskBytes / 4];
    };
    struct alignas(kNumUbAlignmentBytes) ReceiverProbe {
        alignas(kNumUbAlignmentBytes) float flags[kNumFlagsBytes / 4];
        alignas(kNumUbAlignmentBytes) float sums[kNumSumsBytes / 4];
        alignas(kNumUbAlignmentBytes) uint32_t snapshot[kNumProbeBatch];
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        alignas(kNumUbAlignmentBytes) uint8_t trace[profile::kPacketTraceCapacity * 32U];
#endif
    };

    int32_t routes[kNumMaxRoutes];
    // Sender and receiver run on disjoint cores; overlay their scratch, and the
    // count scratch, so the admitted footprint keeps the previous lane count.
    alignas(kNumUbAlignmentBytes) union {
        CountState count;
        SenderState sender;
        ReceiverState receiver;
    } phases;
};

template <uint32_t kRanks, uint32_t kTokens, uint32_t kHidden, uint32_t kTopk, uint32_t kExperts, uint32_t kVecCores,
          uint32_t kUbBytes, uint32_t kRanksPerGroup, bool kPrequantized, bool kSmoothInt8, bool kDedup, bool kRdma>
struct alignas(kNumUbAlignmentBytes) DispatchUBLayoutWithBuffer {
    // Axes re-exported for the phase classes, which template on this map.
    static constexpr uint32_t kNumRanks = kRanks;
    static constexpr uint32_t kNumMaxTokensPerRank = kTokens;
    static constexpr uint32_t kNumHiddenElems = kHidden;
    static constexpr uint32_t kNumTopk = kTopk;
    static constexpr uint32_t kNumExperts = kExperts;
    static constexpr uint32_t kNumVecCores = kVecCores;
    static constexpr uint32_t kNumUbBytes = kUbBytes;
    static constexpr uint32_t kNumRanksPerGroup = kRanksPerGroup;
    static constexpr bool kPrequantizedMode = kPrequantized;
    static constexpr bool kSmoothInt8Mode = kSmoothInt8;
    static constexpr bool kDedupMode = kDedup;
    static constexpr bool kRdmaMode = kRdma;
    using layout_t = DispatchUBLayout<kRanks, kTokens, kHidden, kTopk, kExperts, kVecCores, kRanksPerGroup, kDedup,
                                      kRdma, kPrequantized, kSmoothInt8>;
    // For EP32 the intra-host group is eight cards, while the relay peer is
    // the same card on the other host, sixteen ranks away.
    static constexpr bool kEp32TwoByEight = kRdma && kDedup && int(kRanks) == 32 && int(kRanksPerGroup) == 8;
    static constexpr EpServerDedupDataLayout kRelayData = layout_t::kData;
    // Separate TX and RX arenas: both paired cards may send concurrently.
    static constexpr uint32_t kEp32Qps = ep32_roce::qps;
    static constexpr uint32_t kPrepackWorkers = kVecCores > kEp32Qps ? kVecCores - kEp32Qps : 0U;
    static constexpr auto kPrepack = ep32_roce::PlanPrepack(kRelayData, kTokens, kPrepackWorkers);
    static constexpr uint64_t kPrepackWireOffset = kPrepack.tx;
    static constexpr uint64_t kPrepackReadyOffset = kPrepack.ready;
#ifdef DEEPEP_LL_NO_COMM
    static constexpr bool kEp32RankPrepack = false;
#else
    static constexpr bool kEp32RankPrepack = kEp32TwoByEight && kSmoothInt8;
#endif
    EP_STATIC_ASSERT(!kEp32RankPrepack || kPrepack.end <= kEpServerDedupWindowUsableBytes,
                     "EP32 prepack exceeds the symmetric window");
    static constexpr int kCountTxBytes = layout_t::kCountTxBytes;
    // One warp keeps a contiguous slice per lane in registers. Receiver 0
    // reuses the retired count TX allocation for the public expert totals.
    static constexpr bool kLocalPrefix = kEp32RankPrepack && kExperts % 32U == 0 && kExperts <= 1024U &&
                                         layout_t::kNumLocalExperts * sizeof(int64_t) <= kCountTxBytes;
    static constexpr bool kPrefetchPrefix = kLocalPrefix && layout_t::kNumRouteBytes >= layout_t::kNumPrefixBytes;
    static constexpr int kPayloadBytes = int(layout_t::kData.packedPayloadBytes);
    static constexpr int kTokenStride = int(layout_t::kData.tokenStride);
    // Receiver lanes carry the metadata tail right after the packet.
    static constexpr int kLaneStride = kTokenStride + 64;
    // Ping-pong the input while preparing the next quantized packet.
    static constexpr int kNumInputStages = 2;
    static constexpr int kRdmaStageSlots = kRdma ? int(rdma::kCoreBytes) / kTokenStride : 0;
    static constexpr int kRdmaWorkspaceBytes =
        kRdma ? (kRdmaStageSlots + 1) * int(comm::DispatchRdmaBatch::kWorkspaceBytes) : 0;
    // Payload and receive phases use the same UB at disjoint times.
    static constexpr int kProbeBytes = layout_t::kNumFlagsBytes + layout_t::kNumSumsBytes +
                                       layout_t::kNumProbeBatch * int(sizeof(uint32_t))
#ifdef DEEPEP_LL_REFERENCE_PROFILE
                                       + int(profile::kPacketTraceCapacity) * 32
#endif
        ;
    static constexpr int kSenderStageBytes = kNumInputStages * kPayloadBytes + kRdmaWorkspaceBytes;
    static constexpr int kSenderFixedBytes = kCountTxBytes + int(sizeof(layout_t)) + kSenderStageBytes;
    static constexpr int kReceiverFixedBytes = kCountTxBytes + int(sizeof(layout_t)) + kProbeBytes;
    static constexpr int kSenderLanes = math::min<int>(8, (int(kNumUbBytes) - kSenderFixedBytes) / kTokenStride);
    static constexpr int kReceiverLanes = math::min<int>(8, (int(kNumUbBytes) - kReceiverFixedBytes) / kLaneStride);
    EP_STATIC_ASSERT(kSenderLanes > 0, "Insufficient UB for dispatch sender lanes");
    EP_STATIC_ASSERT(kReceiverLanes > 0, "Insufficient UB for dispatch receiver lanes");
#ifdef DEEPEP_EP32_UDMA
    static constexpr bool kStreamPaired =
        kEp32RankPrepack && kNumHiddenElems % 64 == 0 && kNumTopk == 8 && kNumHiddenElems <= layout_t::kNumMaxRoutes &&
        kRelayData.blockCount <= 32 &&
        kPayloadBytes >=
            2080U + 16U * DispatchDedupAlign(kRelayData.relayReadIndexWireOffset - kRelayData.headerWireOffset + 64U,
                                             32U) &&
        kSenderLanes * kTokenStride >= 2U * kTokenStride + 4U * kNumHiddenElems + 384U && kVecCores == 56 &&
        kTokens >= 128 && layout_t::kNumPerCoreTokens <= 32 && kSenderLanes >= 6 &&
        uint64_t(kNumExperts) * kNumMaxTokensPerRank <= (1U << 21U) && ((kNumExperts + 63) / 64) * 256 <= kPayloadBytes;
#else
    static constexpr bool kStreamPaired = false;
#endif
    // Long sources send two adjacent histograms per SQ. Short sources
    // send one raw directory to the same peers' histogram workers.
    static constexpr uint32_t kPairCountBytes = 2U * layout_t::kNumLocalExperts * 32U;
    static constexpr bool kPairCount =
        kStreamPaired && kPairCountBytes + 256U <= layout_t::kNumCountWorkBytes &&
        kPairCountBytes + 64U <= kSenderLanes * kTokenStride &&
        kPrepack.end + 2U * kEp32Qps * kPairCountBytes <= kRelayData.relayOffset + kRelayData.relayBytes;
    // Both local counts and paired fanout arrive as aligned 32 B MTE
    // records. Each record carries its own valid word beside the count.
    static constexpr bool kRecordCounts = kPairCount && kLocalPrefix;
    // Four local experts per publishing warp, with a separate count record for each source.
    static constexpr bool kShardPrefix =
        kRecordCounts && kExperts % 128U == 0U && layout_t::kNumCountWorkBytes >= 128U * 32U;
    static constexpr uint64_t kFrames = DispatchDedupAlign(kPrepack.end + 2U * kEp32Qps * kPairCountBytes, 512U);
    static constexpr uint64_t kHitMasks = kFrames + 32ULL * ep32_roce::shortRows * kTokenStride;
    static constexpr uint64_t kRowMap = kHitMasks + kExperts * 128ULL;
    static constexpr uint32_t kGroupBytes = 128U * kTokens * sizeof(uint32_t);
    // Keep short publications in one unused prefix replica. The original
    // per-group length slots and mixed-source fallback remain disjoint.
    static constexpr uint64_t kGroupTickets =
        DispatchDedupAlign(layout_t::kCountLayout.prefixOffset + 2ULL * layout_t::kCountLayout.prefixStride, 512U) -
        layout_t::kCountLayout.prefixOffset;
    static constexpr bool kSharedFrames =
        kShardPrefix && kSmoothInt8 && kTokens == 512U &&
        kGroupTickets + layout_t::kCountLayout.prefixStride <=
            uint64_t(layout_t::kNumRecvCores) * layout_t::kCountLayout.prefixStride &&
        kExperts <= 1024U &&
        kRowMap + uint64_t(kExperts / 128U) * kGroupBytes <= kRelayData.relayOffset + kRelayData.relayBytes;
    // The sender owns this choice. Other ranks can use different formats in the same call.
    static constexpr __aicore__ inline bool SharedFrames(uint32_t n)
    {
        return kSharedFrames && n > 32U && n <= ep32_roce::shortRows;
    }
    static constexpr __aicore__ inline bool DirectStripe(uint32_t n)
    {
        return kPairCount && n <= ep32_roce::shortRows;
    }
    EP_STATIC_ASSERT(!kRdma || kTokenStride <= int(rdma::kCoreBytes), "Packet exceeds RDMA staging core bytes");
    EP_STATIC_ASSERT(kSenderFixedBytes + kSenderLanes * kTokenStride <= int(kNumUbBytes),
                     "Dispatch sender UB exceeds capacity");
    EP_STATIC_ASSERT(kReceiverFixedBytes + kReceiverLanes * kLaneStride <= int(kNumUbBytes),
                     "Dispatch receiver UB exceeds capacity");

    alignas(kNumUbAlignmentBytes) uint8_t count_tx[kCountTxBytes];
    alignas(kNumUbAlignmentBytes) layout_t workspace;
    // EP32 prepack retires sender UB before a receiver reuses the overlay.
    alignas(kNumUbAlignmentBytes) union {
        struct {
            uint8_t wire[kSenderLanes * kTokenStride];
            uint8_t hidden[kNumInputStages][kPayloadBytes];
            uint8_t rdma_ws[kRdmaWorkspaceBytes];
        } sender;
        struct {
            uint8_t wire[kReceiverLanes * kLaneStride];
            alignas(kNumUbAlignmentBytes) typename layout_t::ReceiverProbe probe;
        } receiver;
    } buffers;
};

struct DispatchContext {
    TransportView view{};
    __gm__ uint8_t* x = nullptr;
    __gm__ uint8_t* expert_ids = nullptr;
    __gm__ uint8_t* expert_scales = nullptr;
    __gm__ uint8_t* expand_x = nullptr;
    __gm__ uint8_t* dynamic_scales = nullptr;
    __gm__ uint8_t* expert_token_nums = nullptr;
    __gm__ uint8_t* send_counts = nullptr;
    __gm__ uint8_t* token_type = nullptr;
    __gm__ uint8_t* destination_index = nullptr;
    __gm__ uint8_t* relay_read_index = nullptr;
    __gm__ uint8_t* source_mask = nullptr;
    __gm__ uint8_t* source_weights = nullptr;
    __gm__ uint8_t* input_scales = nullptr;
    profile::DeviceProfile* profile = nullptr;
    comm::CountRetirement retirement;
    uint32_t num_tokens = 0U;
    uint64_t window_offset = 0U;
    uint32_t magic = 0U;
    bool routes_loaded = false;
    CoreContext core{};
};

// 仅 EP16 特化编译专用的协议实现和设备依赖。
#ifdef DEEPEP_EP16_DISPATCH
}  // namespace deep_ep

#include <deep_ep/impls/ep/dispatch_ep16.hpp>
namespace deep_ep {
#endif

// Count-only runtime state: per-core split plus the local control bases.
// All count arrays are members of the static UB map (phases.count).
struct CountPhaseState {
    uint64_t state_offset = 0U;
    uint64_t original_overflow_mode = 0U;
    uint32_t start_status_index = 0U, end_status_index = 0U, status_per_core = 0U;
    uint32_t active_cum_sum_cores = 0U;
    __gm__ uint8_t* state_gm = nullptr;
    __gm__ uint8_t* recv_cnt_workspace_gm = nullptr;
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    bool count_remote = false;
#endif
};

// 摘要：绑定本轮控制区，保存并调整 CTRL[60]，供整数位模式的 FP32 归约使用。
template <class Layout>
__aicore__ inline void count_stage_begin(DispatchContext& ctx, CountPhaseState& st)
{
    using layout_t = typename Layout::layout_t;
    ctx.retirement.Init(ctx.view);
    st.state_offset = ctx.window_offset + layout_t::kCountLayout.cntOffset;
    // 计数记录与 cumsum 槽位都由本机 L2 可达的写者更新（远端 RDMA 与同机 MTE3），
    // 读侧保持默认缓存视图才能立即看到新值；绕过 L2 会读到尚未回写的 HBM，
    // 表现为 ready 轮询多等十几微秒。
    __gm__ uint8_t* local = ctx.view.local_ptr() + st.state_offset;
    st.state_gm = local;
    // Local scans need immutable counts until the last receiver loads them.
    // Only the final inclusive scan is exposed through send_counts.
    st.recv_cnt_workspace_gm = Layout::kEp32RankPrepack && !Layout::kLocalPrefix
                                   ? ctx.send_counts
                                   : local + layout_t::kCountLayout.prefixOffset;
    // Memory's count reductions add integer bit patterns as FP32 subnormals.
    st.original_overflow_mode = uint64_t(asc_get_ctrl()) & (1ULL << 60U);
    asc_set_ctrl(uint64_t(asc_get_ctrl()) & ~(1ULL << 60U));
}

// 摘要：将连续区间均分到各核，余数优先分配给前面的核，返回半开区间及长度。
__aicore__ inline void count_split_to_core(uint32_t total, uint32_t cores, uint32_t core, uint32_t& start,
                                           uint32_t& end, uint32_t& count)
{
    const uint32_t base = total / cores;
    const uint32_t remainder = total % cores;
    count = base + (core < remainder ? 1U : 0U);
    start = core * base + (core < remainder ? core : remainder);
    end = start + count;
}

// 本机专家区间与跨机远端 rank 共用：清零对齐槽、批量打 ready，再用一次硬件直方图回填 count。
// 跨机帧同时初始化尾 ready 记录；本机 wire 初始化所有数据及 Flag 块。
template <class Layout>
__aicore__ inline void count_slots(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st,
                                   __ubuf__ uint32_t* records, uint32_t first, uint32_t bins, bool wire,
                                   bool remoteTail)
{
    constexpr uint32_t UB_ALIGN_DATA_COUNT = 8U;
    profile::DeviceProfile* const profile_ = ctx.profile;
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (profile_) {
        if (st.count_remote)
            profile_->CountBoundary<12>();
        else
            profile_->CountBoundary<13>();
        profile_->CompleteCountCall(st.count_remote, bins);
    }
    if (profile_ && profile_->CountNeedsCalibration()) {
        const uint64_t c0 = profile_->CountClock(), c1 = profile_->CountClock();
        uint64_t emptyWait = 0U;
        if constexpr (profile::kCountComputeMode == 2U) {
            // MTE2_V submits a Vector dependency. Retire it before measuring an
            // idle V_S so the calibration cannot include the initial route DMA.
            Sync<PIPE_V, PIPE_S>();
            const uint64_t e0 = profile_->Clock();
            Sync<PIPE_V, PIPE_S>();
            emptyWait = profile_->Clock() - e0;
        }
        profile_->CountCalibration(c1 - c0, emptyWait);
    }
    const uint64_t t0 = profile_ ? profile_->CountClock() : 0U;
#endif
    const uint32_t slots = (bins + (remoteTail ? 1U : 0U) + 7U) / 8U * 8U;
    count_init_records_vf(records, wire ? CountWireBytes(bins) / sizeof(int32_t) : slots * UB_ALIGN_DATA_COUNT, slots);
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if constexpr (profile::kCountComputeMode == 2U) {
        if (profile_ && profile_->Enabled()) Sync<PIPE_V, PIPE_S>();
    }
    const uint64_t t1 = profile_ ? profile_->CountClock() : 0U;
    if (profile_) {
        if (st.count_remote)
            profile_->CountBoundary<3>();
        else
            profile_->CountBoundary<7>();
    }
#endif
    histogram_accumulate_u16(ub->workspace.routes, ub->workspace.phases.count.histogram,
                             static_cast<int>(ctx.num_tokens * uint32_t(Layout::kNumTopk)), static_cast<int>(first),
                             static_cast<int>(bins));
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    const uint64_t t2 = profile_ ? profile_->CountClock() : 0U;
    if (profile_) {
        if (st.count_remote)
            profile_->CountBoundary<4>();
        else
            profile_->CountBoundary<8>();
    }
#endif
    Sync<PIPE_V, PIPE_S>();
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    const uint64_t t3 = profile_ ? profile_->CountClock() : 0U;
    if (profile_) {
        if (st.count_remote)
            profile_->CountBoundary<5>();
        else
            profile_->CountBoundary<9>();
    }
#endif
    for (uint32_t i = 0; i < bins; ++i) {
        const uint32_t count = uint32_t(ub->workspace.phases.count.histogram[i + 1U]);
        if constexpr (Layout::kEp32TwoByEight) {
            // Fixed per-source/expert M slots. Oversubscribed duplicate routes
            // cannot be represented without changing the public handle ABI.
            if (count > Layout::kNumMaxTokensPerRank) {
                trap();
                return;
            }
        }
        records[i * UB_ALIGN_DATA_COUNT + 1U] = count;
    }
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (profile_) {
        if (st.count_remote)
            profile_->CountBoundary<6>();
        else
            profile_->CountBoundary<10>();
        profile_->CountSections(st.count_remote, bins, t0, t1, t2, t3, profile_->CountClock());
    }
#endif
    (void)st;
}

template <bool WithCommit>
__aicore__ inline void count_pack_local_wire(DispatchContext& ctx, __ubuf__ uint32_t* records, uint32_t count)
{
    constexpr uint32_t UB_ALIGN_DATA_COUNT = 8U;
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    profile::DeviceProfile* const profile_ = ctx.profile;
    const uint64_t wirePackBegin = profile_ ? profile_->PublishClock() : 0U;
    if (profile_) profile_->CountBoundary<13>();
#endif
    // Reverse order preserves dense sources while inserting one 32B flag per
    // fifteen records. Every destination reads this same image without edits.
    for (uint32_t i = count; i > kLlCountWireRecords;) {
        --i;
        const uint32_t value = records[i * UB_ALIGN_DATA_COUNT + 1U];
        const uint32_t target = CountWireRecordOffset(i) / sizeof(int32_t);
        records[target] = 0x3f800000U;
        records[target + 1U] = value;
    }
    if constexpr (WithCommit) {
        for (uint32_t block = 0; block < CountWireBytes(count); block += kLlCountWireBlockBytes)
            for (uint32_t word = 0; word < UB_ALIGN_DATA_COUNT; ++word)
                records[(block + kLlCountWireFlagOffset) / sizeof(int32_t) + word] = 0x3f800000U;
    }
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (profile_) {
        profile_->CountBoundary<16, true>();
        profile_->CompletePublishAdd<17>(1U);
        profile_->CountWirePack(profile_->PublishClock() - wirePackBegin);
    }
#endif
    (void)ctx;
}

// 摘要：将专家计数按目标 rank 分组，写到远端“本地专家 × 来源 rank”的 32B 记录槽。
template <class Layout>
__aicore__ inline void count_send_expert_range(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st,
                                               uint32_t start, uint32_t end)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t epWorldSize_ = Layout::kNumRanks;
    constexpr uint32_t rscvStatusNum_ = Layout::kNumExperts;
    constexpr uint32_t moeExpertNumPerRank_ = uint32_t(layout_t::kNumLocalExperts);
    constexpr uint32_t aivUsedCumSum_ = uint32_t(layout_t::kNumRecvCores);
    constexpr bool useAllCoreCount_ = layout_t::kUseAllCoreCount;
    constexpr bool packedFrames_ = layout_t::kPackedFrames;
    constexpr bool directRanks_ = layout_t::kDirectRanks;
    const TransportView& view_ = ctx.view;
    profile::DeviceProfile* const profile_ = ctx.profile;
    const uint32_t epRankId_ = view_.rank;
    const uint32_t coreNum_ = ctx.core.count;
    const uint64_t stateOffset_ = st.state_offset;
    __ubuf__ uint32_t* const records_ = reinterpret_cast<__ubuf__ uint32_t*>(ub->count_tx);
    __ubuf__ uint32_t* const work_ = reinterpret_cast<__ubuf__ uint32_t*>(ub->workspace.phases.count.work);

    for (uint32_t expert = start; expert < end;) {
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        const uint64_t planBegin = profile_ ? profile_->PublishClock() : 0U;
        if (profile_) profile_->CountBoundary<13>();
#endif
        const uint32_t dst = expert / moeExpertNumPerRank_;
        const uint32_t localExpert = expert % moeExpertNumPerRank_;
        const uint32_t count =
            end - expert < moeExpertNumPerRank_ - localExpert ? end - expert : moeExpertNumPerRank_ - localExpert;
        const uint64_t offset = (uint64_t(localExpert) * epWorldSize_ + epRankId_) * kEpServerDedupCountGmStride;
        if (packedFrames_) {
            const auto frame = CountFrame(rscvStatusNum_, epWorldSize_, useAllCoreCount_ ? coreNum_ : aivUsedCumSum_,
                                          dst, epRankId_, localExpert, directRanks_);
            if (frame.firstExpert != localExpert || frame.records != count) {
                trap();
                return;
            }
#ifdef DEEPEP_LL_REFERENCE_PROFILE
            const uint64_t planEnd = profile_ ? profile_->PublishClock() : 0U;
            if (profile_) profile_->CountBoundary<13, true>();
#endif
            comm::CountFrame(view_, dst, stateOffset_ + frame.frameOffset,
                             reinterpret_cast<__ubuf__ uint8_t*>(records_) + frame.sourceOffset, frame.wireBytes, count
#ifdef DEEPEP_LL_REFERENCE_PROFILE
                             ,
                             profile_
#endif
            );
#ifdef DEEPEP_LL_REFERENCE_PROFILE
            if (profile_) profile_->PublishAdd<13>(planEnd - planBegin);
#endif
            expert += count;
            continue;
        }
        comm::Records(view_, dst, stateOffset_ + offset,
                      reinterpret_cast<__ubuf__ uint8_t*>(records_) + (expert - start) * kNumUbAlignmentBytes, count,
                      epWorldSize_ * kEpServerDedupCountGmStride, true, reinterpret_cast<__ubuf__ uint8_t*>(work_));
        expert += count;
    }
}

// Both the local and paired directories use this exact ordering of hits.
template <bool Wire, class Layout>
__aicore__ inline void frame_counts(DispatchContext& ctx, __ubuf__ Layout* ub, __ubuf__ uint32_t* records,
                                    uint32_t source, uint32_t first, uint32_t bins, uint32_t entries)
{
#ifdef DEEPEP_EP32_UDMA
    constexpr uint32_t local = Layout::layout_t::kNumLocalExperts;
    auto* masks = reinterpret_cast<__ubuf__ uint32_t*>(ub->workspace.phases.count.work);
    asc_vf_call<ep32_roce::CountHits<Wire>>(dim3(256), ub->workspace.routes, masks, records, entries, first, bins);
    Sync<PIPE_V, PIPE_S>();
    const uint32_t spill = masks[bins * 32U];
    if (!spill) return;
    if (spill & 2U) {
        trap();
        return;
    }
    // Only the exceptional slice sends a bitmap. Count is its release.
    Sync<PIPE_S, PIPE_MTE3>();
    for (uint32_t j = 0U; j < bins;) {
        const uint32_t peer = (first + j) / local, e = (first + j) % local;
        const uint32_t take = math::min<uint32_t>(local - e, bins - j);
        auto* dst = ctx.view.peer_ptr(peer) + ctx.window_offset + Layout::kHitMasks;
        Store(dst + (source * local + e) * 128U, masks + j * 32U, take * 128U);
        j += take;
    }
    // Local Count publishers reuse work for the next MTE2 inbox. A
    // barrier on MTE3 alone cannot stop that load overwriting the bitmap.
    // The paired path already retires its stores after sending both counts.
    if constexpr (Wire)
        Sync<PIPE_MTE3, PIPE_S>();
    else
        asc_sync_pipe(PIPE_MTE3);
#endif
}

// 摘要：统计完整原始路由的专家计数并异步发往专家所属 rank，同时保留仍被 MTE3 使用的记录 UB。
template <class Layout>
__aicore__ inline void count_send(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t epWorldSize_ = Layout::kNumRanks;
    constexpr uint32_t rscvStatusNum_ = Layout::kNumExperts;
    constexpr uint32_t moeExpertNumPerRank_ = uint32_t(layout_t::kNumLocalExperts);
    constexpr uint32_t aivUsedCumSum_ = uint32_t(layout_t::kNumRecvCores);
    constexpr bool useAllCoreCount_ = layout_t::kUseAllCoreCount;
    constexpr bool packedFrames_ = layout_t::kPackedFrames;
    constexpr bool directRanks_ = layout_t::kDirectRanks;
    const TransportView& view_ = ctx.view;
    profile::DeviceProfile* const profile_ = ctx.profile;
    const uint32_t epRankId_ = view_.rank;
    const uint32_t aivId_ = ctx.core.index;
    const uint32_t coreNum_ = ctx.core.count;
    const uint32_t expertIdsCnt_ = ctx.num_tokens * uint32_t(Layout::kNumTopk);
    const uint64_t stateOffset_ = st.state_offset;
    const uint64_t countWindow_ = ctx.window_offset;
    comm::CountRetirement& retirement_ = ctx.retirement;
    __ubuf__ uint32_t* const records_ = reinterpret_cast<__ubuf__ uint32_t*>(ub->count_tx);
    __ubuf__ int32_t* const routes_ = ub->workspace.routes;
    __ubuf__ uint16_t* const histogram_ = ub->workspace.phases.count.histogram;
    __ubuf__ uint32_t* const work_ = reinterpret_cast<__ubuf__ uint32_t*>(ub->workspace.phases.count.work);

#ifdef DEEPEP_LL_REFERENCE_PROFILE
    const uint64_t routeBegin = profile_ ? profile_->CountClock() : 0U;
#endif
    // Same-host work keeps the original expert split. Each physical core owns
    // remote rank tasks core, core+coreNum, ... independent of the BS threshold.
    const uint32_t cores = useAllCoreCount_ ? coreNum_ : aivUsedCumSum_;
    const auto assignment =
        CountAssignment(epRankId_, epWorldSize_, rscvStatusNum_, coreNum_, aivId_, useAllCoreCount_, directRanks_);
    const uint32_t start = assignment.first, end = assignment.end, count = end - start;
    const bool paired = Layout::kPairCount && view_.ranks_per_host == kNumRanksPerHost;
    const bool shortDirectory = paired && Layout::DirectStripe(ctx.num_tokens);
    const bool remoteOwner = shortDirectory
                                 ? aivId_ == ep32_roce::DirectoryOwner(ctx.num_tokens, Layout::kPrepackWorkers)
                                 : (paired ? aivId_ < Layout::kEp32Qps : assignment.remoteRank < epWorldSize_);
    // Only local records stay reserved into payload. MTE3_S retires the remote
    // UB frame copy; its isolated GM source survives independently until CQ retirement.
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (profile_) profile_->CountBoundary<1>();
#endif
    if (count == 0U && !remoteOwner) return;

    // 3. 完整 bs×topK 路由搬入静态 routes，直方图/工作区来自静态 map。
    if (!ctx.routes_loaded) Load(routes_, ctx.expert_ids, expertIdsCnt_ * sizeof(int32_t));
    if constexpr (Layout::kEp32RankPrepack) ctx.routes_loaded = true;
    Sync<PIPE_MTE2, PIPE_V>();
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (profile_) profile_->CountBoundary<2>();
    if (profile_) profile_->CountRoute(profile_->CountClock() - routeBegin);
#endif
    // Short sources send their complete K directory once, independently
    // of the quantizers. Its ordered length record releases all eight
    // destination-side histogram workers, including empty stripes.
    if (remoteOwner && shortDirectory) {
#ifdef DEEPEP_LL_RDMA
        constexpr auto plan = Layout::kPrepack;
        const uint32_t peer = epRankId_ ^ 16U, bytes = ctx.num_tokens * 32U;
        auto* base = view_.local_ptr() + countWindow_;
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(histogram_);
        work_[0] = ctx.magic;
        work_[1] = ctx.num_tokens;
        work_[2] = ~ctx.magic;
        Sync<PIPE_S, PIPE_MTE3>();
        Sync<PIPE_MTE2, PIPE_MTE3>();
        // One aligned WRITE. As on the return path, the last 512 B
        // packet publishes the ticket after all preceding packets.
        const uint32_t wireBytes = (bytes + 32U + 511U) & ~511U;
        auto* end = base + plan.routeMirror;
        count_ub::Store(end - 32U, reinterpret_cast<__ubuf__ uint8_t*>(work_), 32U, 1U, 0U, true);
        if (bytes)
            count_ub::Store(end - 32U - bytes, reinterpret_cast<__ubuf__ uint8_t*>(routes_), bytes, 1U, 0U, true);
        auto* dst = comm::RemoteAddress(view_, peer, countWindow_ + plan.done + 32U - wireBytes);
        Sync<PIPE_MTE3, PIPE_S>();
        comm::Put(view_, peer, dst, end - wireBytes, wireBytes, scratch);
        Sync<PIPE_S, PIPE_V>();
#endif
    } else if (remoteOwner && paired) {
        const uint32_t peer = epRankId_ ^ 16U;
        const uint32_t first = ((peer & 16U) + 2U * aivId_) * moeExpertNumPerRank_;
        count_slots(ctx, ub, st, work_, first, 2U * moeExpertNumPerRank_, false, false);
        constexpr uint32_t bytes = Layout::kPairCountBytes;
        const uint64_t off = countWindow_ + Layout::kPrepack.end + aivId_ * bytes;
        auto* tx = view_.local_ptr() + off;
        Sync<PIPE_S, PIPE_MTE3>();
        count_ub::Store(tx, reinterpret_cast<__ubuf__ uint8_t*>(work_), bytes, 1U, 0U, true);
        Sync<PIPE_MTE3, PIPE_S>();
        comm::Put(view_, peer, comm::RemoteAddress(view_, peer, off + Layout::kEp32Qps * bytes), tx, bytes,
                  reinterpret_cast<__ubuf__ uint8_t*>(histogram_));
        Sync<PIPE_S, PIPE_V>();
    } else if (remoteOwner) {
        auto remoteFrame = work_;
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        uint32_t firstFrameIssued = 0U;
#endif
        for (uint32_t task = aivId_; task < epWorldSize_ - kNumRanksPerHost; task += coreNum_) {
            const uint32_t destination = CountRemotePeer(epRankId_, epWorldSize_, task);
            const uint32_t first = destination * moeExpertNumPerRank_;
#ifdef DEEPEP_LL_REFERENCE_PROFILE
            st.count_remote = true;
#endif
            count_slots(ctx, ub, st, remoteFrame, first, moeExpertNumPerRank_, false, true);
#ifdef DEEPEP_LL_REFERENCE_PROFILE
            if (profile_) profile_->CountBoundary<12>();
            const uint64_t publishBegin = profile_ ? profile_->CountClock() : 0U;
            const uint64_t p0 = profile_ ? profile_->PublishClock() : 0U;
#endif
            Sync<PIPE_S, PIPE_MTE3>();
#ifdef DEEPEP_LL_REFERENCE_PROFILE
            const uint64_t p1 = profile_ ? profile_->PublishClock() : 0U;
            if (profile_) profile_->CountBoundary<2, true>();
#endif
            const auto frame = CountFrame(rscvStatusNum_, epWorldSize_, cores, destination, epRankId_, 0U, true);
#ifdef DEEPEP_LL_REFERENCE_PROFILE
            const uint64_t p2 = profile_ ? profile_->PublishClock() : 0U;
            if (profile_) profile_->CountBoundary<3, true>();
#endif
            comm::DirectCountFrame(view_, destination, stateOffset_ + frame.frameOffset,
                                   reinterpret_cast<__ubuf__ uint8_t*>(remoteFrame), moeExpertNumPerRank_,
                                   reinterpret_cast<__ubuf__ uint8_t*>(histogram_), countWindow_
#ifdef DEEPEP_LL_REFERENCE_PROFILE
                                   ,
                                   profile_
#endif
            );
#ifdef DEEPEP_LL_REFERENCE_PROFILE
            const uint64_t p3 = profile_ ? profile_->PublishClock() : 0U;
#endif
            retirement_.Posted(task);
#ifdef DEEPEP_LL_REFERENCE_PROFILE
            if (profile_) {
                profile_->CountBoundary<9, true>();
                profile_->CompletePublishAdd<1>(1U);
                const uint64_t p4 = profile_->PublishClock();
                profile_->PublishAdd<1>(1U);
                profile_->PublishAdd<2>(p1 - p0);
                profile_->PublishAdd<3>(p2 - p1);
                profile_->PublishAdd<9>(p4 - p3);
                profile_->CountPublish(true, profile_->CountClock() - publishBegin);
                if (!firstFrameIssued) {
                    profile_->Mark<44>();
                    firstFrameIssued = 1U;
                }  // w44: send_count_first_frame_issued
                // Only the last frame of this core's stride gets a clock so the
                // per-frame post cost is not inflated by repeated scalar stores.
                if (task + coreNum_ >= epWorldSize_ - kNumRanksPerHost)
                    profile_->Mark<45>();  // w45: send_count_last_frame_issued
            }
#endif
            // Source GM slots are disjoint. Acquire the SDK's retired UB scratch
            // before the next Vector pass; no network completion wait here.
#ifdef DEEPEP_LL_REFERENCE_PROFILE
            const uint64_t postSVBegin = profile_ ? profile_->CountClock() : 0U;
            if (profile_) profile_->CountBoundary<12>();
#endif
            Sync<PIPE_S, PIPE_V>();
#ifdef DEEPEP_LL_REFERENCE_PROFILE
            if (profile_) {
                profile_->CountBoundary<11>();
                profile_->CountPostSV(profile_->CountClock() - postSVBegin);
            }
#endif
        }
    }

    // 4. 本机专家区间统一走硬件直方图；零计数专家也发布 ready=1 和 count=0，避免对端永久等待。
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    st.count_remote = false;
#endif
    if (count && Layout::SharedFrames(ctx.num_tokens)) {
        frame_counts<true>(ctx, ub, records_, epRankId_, start, count, expertIdsCnt_);
    } else if (count) {
        count_slots(ctx, ub, st, records_, start, count, packedFrames_, false);
        if (packedFrames_) count_pack_local_wire<!Layout::kRecordCounts>(ctx, records_, count);
    }

    // 5. Scalar 填好的记录通过 MTE3 写到目标专家所属 rank。
    // 此处仅下发，不全量等待：records_ 保持不变，而筛选临时 UB 可以交给后续阶段。
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    const uint64_t localPublishBegin = profile_ ? profile_->CountClock() : 0U;
    const uint64_t l0 = count && profile_ ? profile_->PublishClock() : 0U;
    if (profile_) profile_->CountBoundary<13>();
#endif
    Sync<PIPE_S, PIPE_MTE3>();
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    const uint64_t l1 = count && profile_ ? profile_->PublishClock() : 0U;
    if (profile_) profile_->CountBoundary<12, true>();
#endif
    if (count) count_send_expert_range(ctx, ub, st, start, end);
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (count && profile_) {
        profile_->CompletePublishAdd<10>(1U);
        profile_->PublishAdd<10>(1U);
        profile_->PublishAdd<12>(l1 - l0);
        profile_->CountPublish(false, profile_->CountClock() - localPublishBegin);
    }
#endif
    // Only records_ is still read by MTE3. V_S retired the shared scratch.
    // Keep CTRL[60] cleared for the subsequent sender phase.
}

// 摘要：清除本核已收取记录的 ready 标记，保留计数字段，为后续窗口复用做准备。
template <class Layout>
__aicore__ inline void count_clear_dispatch_status(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t epWorldSize_ = Layout::kNumRanks;
    constexpr uint32_t rscvStatusNum_ = Layout::kNumExperts;
    constexpr uint32_t aivUsedCumSum_ = uint32_t(layout_t::kNumRecvCores);
    constexpr bool useAllCoreCount_ = layout_t::kUseAllCoreCount;
    constexpr bool packedFrames_ = layout_t::kPackedFrames;
    constexpr bool directRanks_ = layout_t::kDirectRanks;
    const uint32_t epRankId_ = ctx.view.rank;
    const uint32_t coreNum_ = ctx.core.count;
    const uint32_t startStatusIndex_ = st.start_status_index, endStatusIndex_ = st.end_status_index;
    const uint32_t recStatusNumPerCore_ = st.status_per_core;
    __gm__ uint8_t* const stateGM_ = st.state_gm;
    __ubuf__ uint32_t* const snapshot_ = ub->workspace.phases.count.snapshot;

    if constexpr (Layout::kLocalPrefix) {
        // All count fragments are now in the prefix workspace. Reclaim by
        // physical source, so a remote body and its commit cost one copy.
        constexpr uint32_t chunk = layout_t::kNumCountSnapshotBytes;
        constexpr uint32_t local = rscvStatusNum_ / epWorldSize_;
        Fill(snapshot_, 0U, chunk / sizeof(uint32_t));
        Sync<PIPE_V, PIPE_MTE3>();
        for (uint32_t src = ctx.core.index - aivUsedCumSum_; src < epWorldSize_; src += aivUsedCumSum_) {
            for (uint32_t k = 0; k < local;) {
                const auto frame =
                    CountFrame(rscvStatusNum_, epWorldSize_, useAllCoreCount_ ? coreNum_ : aivUsedCumSum_, epRankId_,
                               src, k, directRanks_);
                for (uint32_t off = 0; off < frame.wireBytes; off += chunk) {
                    const uint32_t left = frame.wireBytes - off;
                    Store(stateGM_ + frame.frameOffset + off, snapshot_, left < chunk ? left : chunk);
                }
                k += frame.records;
            }
        }
        return;
    }
    if (packedFrames_) {
        // Called only after GetCumSum has observed every receiver's snapshot.
        // Exactly the owner of a frame's first logical record clears its wire.
        auto zero = snapshot_;
        Fill(zero, 0U, kLlCountWireBlockBytes / sizeof(float));
        Sync<PIPE_V, PIPE_MTE3>();
        for (uint32_t logical = startStatusIndex_; logical < endStatusIndex_; ++logical) {
            const uint32_t expert = logical / epWorldSize_, source = logical % epWorldSize_;
            const auto frame = CountFrame(rscvStatusNum_, epWorldSize_, useAllCoreCount_ ? coreNum_ : aivUsedCumSum_,
                                          epRankId_, source, expert, directRanks_);
            // Remote frames retain dense-record cleanup. Local copies include
            // neighbouring source records, so reclaim their entire wire too:
            // a later shape may put a remote commit at any old record boundary.
            if (frame.flagWords == 1U) Store(stateGM_ + frame.recordOffset, zero, 32U);
            if (expert == frame.firstExpert) {
                if (frame.flagWords == 1U)
                    Store(stateGM_ + frame.commitOffset, zero, 32U);
                else
                    for (uint32_t block = 0; block < frame.wireBytes; block += kLlCountWireBlockBytes)
                        Store(stateGM_ + frame.frameOffset + block, zero, kLlCountWireBlockBytes);
            }
        }
        return;
    }
    Sync<PIPE_S, PIPE_V>();
    RecordReady(snapshot_, 0U, math::align(recStatusNumPerCore_, 8U));
    Sync<PIPE_V, PIPE_MTE3>();
    Store(stateGM_ + startStatusIndex_ * kEpServerDedupCountGmStride, snapshot_, 32U, recStatusNumPerCore_,
          kEpServerDedupCountGmStride - 32U);
    // The snapshot is no longer modified after this issue. Its DMA can overlap
    // cumsum; the caller retires all count-stage writes before receiver Reset.
}

// 摘要：提取计数字段，计算本片累计前缀，并向其他接收核发布本片总数。
template <class Layout>
__aicore__ inline void count_gather_recv_sum(DispatchContext&, __ubuf__ Layout* ub, CountPhaseState& st);

// 摘要：将本核片段总数和就绪标记写入本 rank 的紧凑记分板；空片段也必须发布。
template <class Layout>
__aicore__ inline void count_publish_recv_sum(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st,
                                              uint32_t sumOfRecvCnt)
{
    constexpr uint32_t UB_ALIGN = uint32_t(kNumUbAlignmentBytes);
    constexpr uint32_t UB_ALIGN_DATA_COUNT = 8U;
    using layout_t = typename Layout::layout_t;
    const uint32_t aivId_ = ctx.core.index;
    const uint32_t aivUsedAllToAll_ = uint32_t(layout_t::kNumRecvCores);
    __gm__ uint8_t* const stateGM_ = st.state_gm;
    __ubuf__ uint32_t* const sumSlot_ = ub->workspace.phases.count.sum_slot;

    uint32_t newAivId = aivId_ - aivUsedAllToAll_;

    // Compact scoreboard: one writer-owned 32B slot per receiver core, so
    // consumers read a single contiguous burst instead of a transposed row.
    for (uint32_t i = 0; i < UB_ALIGN_DATA_COUNT; ++i) sumSlot_[i] = 0U;
    sumSlot_[0] = sumOfRecvCnt;
    sumSlot_[1] = 0x3f800000U;
    Sync<PIPE_S, PIPE_MTE3>();
    Store(stateGM_ + layout_t::kCountLayout.cumsumOffset + newAivId * UB_ALIGN, sumSlot_, UB_ALIGN);
    // sumSlot_ stays immutable until CalRecvAndSetFlag reuses it. Polling
    // incoming sums must not wait here for this core's outgoing cnt.
}

// 摘要：等待所有接收核总数就绪，求本核之前各片段之和；槽位回收在后续屏障后执行。
template <class Layout>
__aicore__ inline uint32_t count_get_cumsum(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st,
                                            uint32_t newAivId)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t UB_ALIGN = uint32_t(kNumUbAlignmentBytes);
    const uint32_t activeCumSumCores_ = st.active_cum_sum_cores;
    __gm__ uint8_t* const stateGM_ = st.state_gm;
    __ubuf__ uint32_t* const scalar_ = ub->workspace.phases.count.scalar;
    __ubuf__ uint32_t* const sumSnapshot_ = ub->workspace.phases.count.sum_snapshot;

    uint32_t offset = 0;
    // Subtotals are contiguous 32B slots, so one burst covers every active core.
    Sync<PIPE_S, PIPE_V>();

    while (true) {
        Load(sumSnapshot_, stateGM_ + layout_t::kCountLayout.cumsumOffset, activeCumSumCores_ * UB_ALIGN);
        Sync<PIPE_MTE2, PIPE_V>();
        count_gather_sum_vf<true>(scalar_ + 8U, sumSnapshot_, activeCumSumCores_, 1);
        Sync<PIPE_V, PIPE_S>();
        if (*reinterpret_cast<__ubuf__ float*>(scalar_ + 8U) == float(activeCumSumCores_)) break;
    }
    if (newAivId != 0U) {
        Sync<PIPE_S, PIPE_V>();
        count_gather_sum_vf<false>(scalar_ + 8U, sumSnapshot_, newAivId, 0);
        Sync<PIPE_V, PIPE_S>();
        offset = scalar_[8U];
    }

    // The subtotal slots are reclaimed after WaitCumSumFlag, when every receiver
    // has already consumed them; no per-consumer column clear remains here.
    return offset;
}

// 摘要：等待所有接收核的前缀写出标记到齐，并清除本核对应的标记行。
template <class Layout>
__aicore__ inline void count_wait_cumsum_flag(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t UB_ALIGN = uint32_t(kNumUbAlignmentBytes);
    constexpr uint32_t UB_ALIGN_DATA_COUNT = 8U;
    const uint32_t aivId_ = ctx.core.index;
    const uint32_t aivUsedAllToAll_ = uint32_t(layout_t::kNumRecvCores);
    const uint32_t aivUsedCumSum_ = uint32_t(layout_t::kNumRecvCores);
    const uint32_t activeCumSumCores_ = st.active_cum_sum_cores;
    __gm__ uint8_t* const stateGM_ = st.state_gm;
    __ubuf__ uint32_t* const scalar_ = ub->workspace.phases.count.scalar;
    __ubuf__ uint32_t* const ready_ = ub->workspace.phases.count.ready;
    __ubuf__ uint32_t* const clean_ = ub->workspace.phases.count.clean;

    const uint32_t targetFlag = activeCumSumCores_ * UB_ALIGN_DATA_COUNT;
    const uint32_t newAivId = aivId_ - aivUsedAllToAll_;
    uint32_t cumSumFlagOffset = layout_t::kCountLayout.cumsumFlagOffset + newAivId * aivUsedCumSum_ * UB_ALIGN;

    while (true) {
        Load(ready_, stateGM_ + cumSumFlagOffset, activeCumSumCores_ * UB_ALIGN);
        Sync<PIPE_MTE2, PIPE_V>();
        Sum<false>(scalar_, ready_, targetFlag);
        Sync<PIPE_V, PIPE_S>();
        if (scalar_[0] == targetFlag) break;
    }
    Fill(clean_, 0U, targetFlag);
    Sync<PIPE_S, PIPE_MTE3>();

    Sync<PIPE_V, PIPE_MTE3>();
    Store(stateGM_ + cumSumFlagOffset, clean_, activeCumSumCores_ * UB_ALIGN);

    // This barrier opens only after every receiver has completed GetCumSum, so
    // each publisher may reclaim its own subtotal slot. The next use of this
    // bank then starts from zeros without an extra epoch tag.
    if (!Layout::kLocalPrefix && newAivId < activeCumSumCores_) {
        Store(stateGM_ + layout_t::kCountLayout.cumsumOffset + newAivId * UB_ALIGN,
              clean_ + newAivId * UB_ALIGN_DATA_COUNT, UB_ALIGN);
    }
}

// 摘要：轮询本片所有来源计数的 ready 标记；到齐后提取计数、发布片段总数并清除 ready。
template <class Layout>
__aicore__ inline void count_wait_dispatch(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t UB_ALIGN = uint32_t(kNumUbAlignmentBytes);
    constexpr uint32_t UB_ALIGN_DATA_COUNT = 8U;
    constexpr uint32_t epWorldSize_ = Layout::kNumRanks;
    constexpr uint32_t rscvStatusNum_ = Layout::kNumExperts;
    constexpr uint32_t aivUsedCumSum_ = uint32_t(layout_t::kNumRecvCores);
    constexpr bool useAllCoreCount_ = layout_t::kUseAllCoreCount;
    constexpr bool packedFrames_ = layout_t::kPackedFrames;
    constexpr bool directRanks_ = layout_t::kDirectRanks;
    const uint32_t epRankId_ = ctx.view.rank;
    const uint32_t coreNum_ = ctx.core.count;
    const uint32_t startStatusIndex_ = st.start_status_index;
    const uint32_t recStatusNumPerCore_ = st.status_per_core;
    profile::DeviceProfile* const profile_ = ctx.profile;
    __gm__ uint8_t* const stateGM_ = st.state_gm;
    __ubuf__ uint32_t* const scalar_ = ub->workspace.phases.count.scalar;
    __ubuf__ uint32_t* const snapshot_ = ub->workspace.phases.count.snapshot;

    float compareTarget = static_cast<float>(1.0) * recStatusNumPerCore_;
    float sumOfFlag = static_cast<float>(-1.0);
    LlCountReadPlan readPlan;
    if (packedFrames_ &&
        !BuildCountReadPlan(rscvStatusNum_, epWorldSize_, useAllCoreCount_ ? coreNum_ : aivUsedCumSum_, epRankId_,
                            startStatusIndex_, recStatusNumPerCore_, readPlan, directRanks_)) {
        trap();
        return;
    }
    if (packedFrames_ && !Layout::kRecordCounts) {
        compareTarget = static_cast<float>(readPlan.expectedFlagSum);
    }

    Sync<PIPE_S, PIPE_V>();
    if (profile_) profile_->Mark<24>();  // w24: count_ready_poll_begin
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    uint32_t firstReadySeen = 0U, firstIterDone = 0U;
#endif
    while (sumOfFlag != compareTarget) {
        if (packedFrames_) {
            ReadCountFrames(snapshot_, stateGM_, readPlan, Layout::kRecordCounts);
        } else
            Load(snapshot_, stateGM_ + startStatusIndex_ * kEpServerDedupCountGmStride, UB_ALIGN, recStatusNumPerCore_,
                 kEpServerDedupCountGmStride - UB_ALIGN);
        Sync<PIPE_MTE2, PIPE_V>();
        if constexpr (Layout::kRecordCounts) {
            // Word 0 is exactly 1.0f even for an empty expert. Word 1 is
            // the integer count from that same record, never part of the sum.
            count_gather_sum_vf<true, true>(scalar_ + 8U, snapshot_, recStatusNumPerCore_, 0,
                                            ub->workspace.phases.count.dense);
        } else if (packedFrames_) {
            Sum<true>(scalar_ + 8U, snapshot_, recStatusNumPerCore_ * UB_ALIGN_DATA_COUNT);
        } else {
            count_gather_sum_vf<true>(scalar_ + 8U, snapshot_, recStatusNumPerCore_, 0);
        }
        Sync<PIPE_V, PIPE_S>();
        sumOfFlag = *reinterpret_cast<__ubuf__ float*>(scalar_ + 8U);
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        if (profile_) {
            // Partial arrival plus the first full poll iteration separate "count
            // data is late on the fabric" from "one scan is expensive".
            if (!firstReadySeen && sumOfFlag != 0.0f) {
                profile_->Mark<46>();
                firstReadySeen = 1U;
            }  // w46: recv_count_first_ready
            if (!firstIterDone) {
                profile_->Mark<47>();
                firstIterDone = 1U;
            }  // w47: recv_count_poll_first_iter_end
        }
#endif
    }
    if (profile_) profile_->Mark<25>();  // w25: count_ready_poll_end_after_V_S

    if constexpr (Layout::kRecordCounts) {
        Sync<PIPE_V, PIPE_MTE3>();
        Store(st.recv_cnt_workspace_gm + startStatusIndex_ * sizeof(uint32_t), ub->workspace.phases.count.dense,
              recStatusNumPerCore_ * sizeof(uint32_t));
        return;
    }
    if (packedFrames_) {
        // Commit acquired: load the actual dense records, preserving the old
        // logical expert/source ordering for prefix sums and Receiver metadata.
        ReadCountFrames(snapshot_, stateGM_, readPlan, true);
        Sync<PIPE_MTE2, PIPE_V>();
    }
    count_gather_recv_sum(ctx, ub, st);
    if (!packedFrames_) count_clear_dispatch_status(ctx, ub, st);
}

template <class Layout>
__aicore__ inline void count_gather_recv_sum(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st)
{
    const uint32_t recStatusNumPerCore_ = st.status_per_core;
    __ubuf__ uint32_t* const dense_ = ub->workspace.phases.count.dense;
    __ubuf__ uint32_t* const snapshot_ = ub->workspace.phases.count.snapshot;

    Sync<PIPE_S, PIPE_V>();
    GatherWords(dense_, snapshot_, recStatusNumPerCore_, 1);
    if constexpr (Layout::kLocalPrefix) {
        Sync<PIPE_V, PIPE_MTE3>();
        Store(st.recv_cnt_workspace_gm + st.start_status_index * sizeof(uint32_t), dense_,
              recStatusNumPerCore_ * sizeof(uint32_t));
        return;
    }
    Sync<PIPE_V, PIPE_S>();

    // Compute the relative prefix while outgoing cnt may still be in flight.
    // Gather preserves integer count bits; no floating-point count arithmetic.
    uint32_t cumulative = 0;
    for (uint32_t i = 0; i < recStatusNumPerCore_; ++i) {
        cumulative += dense_[i];
        dense_[i] = cumulative;
    }
    // The final prefix is already the subtotal; keep its original wire bits.
    count_publish_recv_sum(ctx, ub, st, cumulative);
}

// 摘要：为本片局部前缀加上跨核偏移，写出 sendCountsOut 与共享前缀，再发布完成标记。
template <class Layout>
__aicore__ inline void count_complete_recv_prefix(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t UB_ALIGN = uint32_t(kNumUbAlignmentBytes);
    constexpr uint32_t UB_ALIGN_DATA_COUNT = 8U;
    const uint32_t aivId_ = ctx.core.index;
    const uint32_t aivUsedAllToAll_ = uint32_t(layout_t::kNumRecvCores);
    const uint32_t aivUsedCumSum_ = uint32_t(layout_t::kNumRecvCores);
    const uint32_t recStatusNumPerCore_ = st.status_per_core;
    const uint32_t startStatusIndex_ = st.start_status_index;
    profile::DeviceProfile* const profile_ = ctx.profile;
    __gm__ uint8_t* const stateGM_ = st.state_gm;
    __gm__ uint8_t* const recvCntWorkspaceGM_ = st.recv_cnt_workspace_gm;
    __gm__ uint8_t* const sendCountsOutGM_ = ctx.send_counts;
    __ubuf__ uint32_t* const dense_ = ub->workspace.phases.count.dense;
    __ubuf__ uint32_t* const sumSlot_ = ub->workspace.phases.count.sum_slot;

    if (recStatusNumPerCore_ == 0U) return;
    uint32_t newAivId = aivId_ - aivUsedAllToAll_;
    if (profile_) profile_->Mark<26>();
    if constexpr (!Layout::kLocalPrefix) {
        const uint32_t offset = count_get_cumsum(ctx, ub, st, newAivId);
        if (layout_t::kPackedFrames) count_clear_dispatch_status(ctx, ub, st);
        for (uint32_t i = 0; i < recStatusNumPerCore_; ++i) dense_[i] += offset;
        Sync<PIPE_S, PIPE_MTE3>();
        Store(sendCountsOutGM_ + startStatusIndex_ * sizeof(int32_t), dense_, recStatusNumPerCore_ * sizeof(int32_t));
        if constexpr (!Layout::kEp32RankPrepack)
            Store(recvCntWorkspaceGM_ + startStatusIndex_ * sizeof(int32_t), dense_,
                  recStatusNumPerCore_ * sizeof(int32_t));
        Sync<PIPE_MTE3, PIPE_V>();  // sumSlot_ held the asynchronous subtotal
    }
    if (profile_) profile_->Mark<27>();
    // All fragments must be visible before their ready words. Local scans
    // publish counts here and need no earlier cross-core subtotal exchange.
    Fill(sumSlot_, 1U, math::align(aivUsedCumSum_, 8U) * UB_ALIGN_DATA_COUNT);
    Sync<PIPE_V, PIPE_MTE3>();
    asc_sync_pipe(PIPE_MTE3);

    Store(stateGM_ + layout_t::kCountLayout.cumsumFlagOffset + newAivId * UB_ALIGN, sumSlot_, UB_ALIGN, aivUsedCumSum_,
          (aivUsedCumSum_ - 1U) * UB_ALIGN);
}

// 摘要：将本 rank 的计数记录分给接收核，等待本片计数到齐并计算局部前缀与总数。
template <class Layout>
__aicore__ inline void count_recv(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t rscvStatusNum_ = Layout::kNumExperts;
    constexpr uint32_t aivUsedCumSum_ = uint32_t(layout_t::kNumRecvCores);
    const uint32_t aivId_ = ctx.core.index;
    const uint32_t aivUsedAllToAll_ = aivUsedCumSum_;

    // 接收端控制区共有 localExperts×worldSize（等于 experts）条记录，
    // 按“本地专家 → 来源 rank”排列；每个接收核负责一段连续记录。
    // Each count owns a 512B GM slot, so contiguous ownership can split at any
    // record. Keep all nonempty receivers active and their loads within one record.
    st.active_cum_sum_cores = rscvStatusNum_ < aivUsedCumSum_ ? rscvStatusNum_ : aivUsedCumSum_;
    const uint32_t receiver = aivId_ - aivUsedAllToAll_;
    // Inactive receivers still join prefix readiness in CompleteCumsum.
    if (receiver >= st.active_cum_sum_cores) return;
    count_split_to_core(rscvStatusNum_, aivUsedCumSum_, receiver, st.start_status_index, st.end_status_index,
                        st.status_per_core);
    // Vector publication/cleanup touches complete groups of eight 32B records.
    // Padding is UB-only; matrix strides and participation use actual core counts.
    // 等待本片 ready 到齐后提取 count，并计算局部累计值、发布本片总数。
    // 本阶段不会等待 token payload；即使分到空片段也要发布总数 0，参与后续跨核汇总。
    count_wait_dispatch(ctx, ub, st);
}

// 摘要：等待所有前缀片段就绪，仅首个接收核加载前缀并输出各专家计数。
template <class Layout>
__aicore__ inline void count_complete_cumsum(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t rscvStatusNum_ = Layout::kNumExperts;
    constexpr uint32_t moeExpertNumPerRank_ = uint32_t(layout_t::kNumLocalExperts);
    constexpr uint32_t epWorldSize_ = Layout::kNumRanks;
    const uint32_t aivId_ = ctx.core.index;
    const uint32_t aivUsedAllToAll_ = uint32_t(layout_t::kNumRecvCores);
    profile::DeviceProfile* const profile_ = ctx.profile;
    __gm__ uint8_t* const recvCntWorkspaceGM_ = st.recv_cnt_workspace_gm;
    __gm__ uint8_t* const expertTokenNumsGM_ = ctx.expert_token_nums;

    // Convert the physical AIV index to its receive-group index.
    // All receivers join readiness; only receiver0 needs a count-stage prefix.
    const uint32_t receiver = aivId_ - aivUsedAllToAll_;
    // 各核先写前缀再发完成标记；全部标记到齐后，读取才不会混入未更新片段。
    if (profile_) profile_->Mark<28>();  // w28: prefix_ready_wait_begin
    count_wait_cumsum_flag(ctx, ub, st);
    if (profile_) profile_->Mark<29>();  // w29: prefix_ready_wait_clear_issue_end
    if constexpr (Layout::kLocalPrefix) {
        // The prefix only aliases the retired histogram. Read it on MTE2
        // while MTE3 clears the wire from a separate snapshot buffer.
        if constexpr (Layout::kPrefetchPrefix)
            Load(ub->workspace.phases.receiver.prefix, recvCntWorkspaceGM_, rscvStatusNum_ * sizeof(int32_t));
        // Every receiver has consumed its input frames before publishing.
        if (layout_t::kPackedFrames) count_clear_dispatch_status(ctx, ub, st);
        return;
    }
    // 仅接收组的第 0 核写公开专家计数，避免多核重复写同一输出。
    // 每个专家最后一个来源 rank 的前缀即该专家结束位置，直接输出累计数。
    if (receiver == 0U) {
        auto prefix = ub->workspace.phases.count.prefix;
        Load(prefix, recvCntWorkspaceGM_, rscvStatusNum_ * sizeof(int32_t));
        Sync<PIPE_MTE2, PIPE_S>();
        auto expertCounts = ub->workspace.phases.count.expert_counts;
        // 公开输出是逐专家接收条数（AOT 契约），由相邻专家累计前缀之差得到；
        // 内部前缀与 send_counts 仍保持累计形式。
        int64_t base = 0;
        for (uint32_t expert = 0; expert < moeExpertNumPerRank_; ++expert) {
            const int64_t end = int64_t(prefix[(expert + 1U) * epWorldSize_ - 1U]);
            expertCounts[expert] = end - base;
            base = end;
        }
        Sync<PIPE_S, PIPE_MTE3>();
        Store(expertTokenNumsGM_, expertCounts, moeExpertNumPerRank_ * sizeof(int64_t));
    }
}

// 摘要：等待本核全部流水收尾，并恢复初始化前的 CTRL[60] 设置。
__aicore__ inline void count_finish(const CountPhaseState& st)
{
    asc_sync_pipe(PIPE_ALL);
    asc_set_ctrl((uint64_t(asc_get_ctrl()) & ~(1ULL << 60U)) | st.original_overflow_mode);
}

// -------------------------------------------------------------------------------
// Sender phase. Runtime state is only lane bookkeeping; every array is a member
// of the static UB map.
// -------------------------------------------------------------------------------
struct SenderPhaseState {
    __ubuf__ uint8_t* input[2]{};
    __ubuf__ uint8_t* cached_payload = nullptr;
    __ubuf__ uint8_t* out = nullptr;
    __ubuf__ uint8_t* rdma_workspace = nullptr;
    LlSenderInputReuse input_reuse;
    comm::DispatchRdmaBatch rdma_batch;
    uint32_t input_sequence = 0U, cached_tail_entries = 0U;
    bool has_scratch = false, full_mesh_first_hop = false;
    uint32_t work_count = 0U, start = 0U, count = 0U, packets = 0U, direct_count = 0U;
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    profile::DeviceProfile* packet_profile = nullptr;
#endif
};

template <class Layout, class XType>
struct SenderInputOperations {
    DispatchContext& ctx;
    __ubuf__ Layout* ub;
    SenderPhaseState& st;
    __aicore__ inline void load_input(uint32_t token);
    // The cache is read by V packing. Retire it before either input slot is reused.
    __aicore__ inline void release_input()
    {
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    __aicore__ inline void wait_packed_read()
    {
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    }
};

template <class Layout>
__aicore__ inline uint32_t sender_get_expert_count(__ubuf__ Layout* ub, uint32_t expert, uint32_t index)
{
    if (index == 0U) return 0U;
    ub::RoutePrefixCount(ub->workspace.phases.sender.qdst, ub->workspace.routes, index, int32_t(expert));
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    return ub->workspace.phases.sender.qdst[0];
}

template <class Layout, class XType>
__aicore__ inline void load_smooth_row(DispatchContext& ctx, __ubuf__ Layout* ub, uint32_t token)
{
    constexpr uint32_t bytes = Layout::kNumHiddenElems * uint32_t(sizeof(XType));
    asc_copy_gm2ub_align(ub->workspace.phases.sender.smooth_token, ctx.x + uint64_t(token) * bytes, 1U, bytes, 0U, 0U,
                         false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, math::align(bytes, 32U));
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

template <class Layout, class XType, bool Prefetch = false>
__aicore__ inline void sender_load_token_input(DispatchContext& ctx, __ubuf__ Layout* ub, SenderPhaseState& st,
                                               uint32_t token)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t h_ = Layout::kNumHiddenElems;
    constexpr bool prequantized_ = Layout::kPrequantizedMode;
    constexpr uint32_t inputRowBytes_ = prequantized_ ? h_ : h_ * uint32_t(sizeof(XType));
    constexpr EpServerDedupDataLayout data_ = layout_t::kData;

    auto* input = st.input[st.input_sequence++ % 2U];
    if constexpr (Layout::kSmoothInt8Mode) {
        auto* sender = &ub->workspace.phases.sender;
        auto* token_stage = reinterpret_cast<__ubuf__ bfloat16_t*>(sender->smooth_token);
        if constexpr (!Prefetch) load_smooth_row<Layout, XType>(ctx, ub, token);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        DispatchSmoothComputeProducts(sender->smooth_max, sender->smooth_products, token_stage, sender->smooth, h_);
        if constexpr (Prefetch) {
            // Products no longer reference the input row. Fill the same UB slot
            // for the next token while V quantizes and packs this one.
            if (token + 1U < st.start + st.count) {
                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
                load_smooth_row<Layout, XType>(ctx, ub, token + 1U);
            }
        }
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        const float maximum = sender->smooth_max[0];
        const float alpha = maximum == 0.0f ? 0.0f : 127.0f / maximum;
        const float dequant = maximum == 0.0f ? 0.0f : 1.0f / alpha;
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        // Clear hidden padding and the whole payload tail first; Scalar writes
        // the dequant scale and the packet header/index after Vector completes.
        if (maximum != 0.0f) {
            DispatchSmoothQuantize(reinterpret_cast<__ubuf__ int8_t*>(input), sender->smooth_products, alpha, h_);
            if constexpr (data_.quantCount > h_) ub::FillBytes(input + h_, 0U, uint32_t(data_.quantCount) - h_);
        } else {
            ub::FillBytes(input, 0U, uint32_t(data_.quantCount));
        }
        ub::FillBytes(input + uint32_t(data_.quantCount), 0U,
                      uint32_t(data_.packedPayloadBytes) - uint32_t(data_.quantCount));
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        *reinterpret_cast<__ubuf__ float*>(input + data_.quantCount) = dequant;
        st.cached_tail_entries = 0U;
        st.cached_payload = input;
        return;
    }
    if (prequantized_) {
        const auto padding = LlPlanPrequantPadding(h_, uint32_t(data_.quantCount), uint32_t(data_.scaleBytes),
                                                   uint32_t(data_.packedPayloadBytes));
        ub::FillPrequantPadding(input, padding);
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
        st.cached_tail_entries = 0U;
    }
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(input),
                         reinterpret_cast<__gm__ uint8_t*>(ctx.x + uint64_t(token) * inputRowBytes_), 1U,
                         inputRowBytes_, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, inputRowBytes_,
                         math::align(inputRowBytes_, 32U));
    if (prequantized_)
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(input + data_.quantCount),
                             reinterpret_cast<__gm__ uint8_t*>(ctx.input_scales + uint64_t(token) * data_.scaleBytes),
                             1U, uint32_t(data_.scaleBytes), 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             static_cast<uint32_t>(data_.scaleBytes),
                             math::align(static_cast<uint32_t>(data_.scaleBytes), 32U));
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    st.cached_payload = input;
}

template <class Layout, class XType>
__aicore__ inline void SenderInputOperations<Layout, XType>::load_input(uint32_t token)
{
    sender_load_token_input<Layout, XType>(ctx, ub, st, token);
}

template <class Layout>
__aicore__ inline void sender_fill_tail(DispatchContext& ctx, __ubuf__ Layout* ub, SenderPhaseState& st,
                                        __ubuf__ uint8_t* payload, uint32_t token, uint32_t firstK,
                                        uint32_t destination, uint32_t expert, uint32_t q, uint32_t mask)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t k_ = Layout::kNumTopk;
    constexpr bool prequantized_ = Layout::kPrequantizedMode;
    constexpr bool enableDedup_ = Layout::kDedupMode;
    constexpr EpServerDedupDataLayout data_ = layout_t::kData;
    const uint32_t start_ = st.start;

    auto* header = reinterpret_cast<__ubuf__ uint32_t*>(payload + data_.headerPayloadOffset);
    auto* index = reinterpret_cast<__ubuf__ uint32_t*>(payload + data_.readIndexPayloadOffset);
    header[0] = uint32_t(ctx.view.rank);
    header[1] = token;
    header[2] = firstK;
    header[3] = uint32_t(mask ? EpServerDedupTokenType::FirstHop : EpServerDedupTokenType::Direct);
    // The selected FIRST_HOP owner and its inbox base travel with the packet.
    // TERMINAL receivers resolve their member ordinal from the unchanged member
    // table, so nothing is added per relay member or per forwarded packet.
    // token is still the global token id here, before the core-local rebase.
    if (enableDedup_ && mask) {
        header[4U] = destination;
        header[5U] = uint32_t((uint64_t(ctx.view.rank) * ctx.num_tokens + token) * k_);
        header[6U] = kEpServerDedupPutRouteTag;
    }
    if (!enableDedup_) {
        index[0] = 0U;
        return;
    }
    auto* weights = reinterpret_cast<__ubuf__ float*>(index);
    token -= start_;
    auto* routeWeights_ = ub->workspace.phases.sender.route_weights;
    weights[1] = routeWeights_[token * k_ + firstK];
    uint32_t entries = 0U;
    const uint32_t members = LlRelayMemberMask(mask, firstK);
    for (uint32_t k = 0; members && k < k_; ++k)
        if (members & (1U << k)) {
            const uint32_t routeIndex = (start_ + token) * k_ + k, expert = uint32_t(ub->workspace.routes[routeIndex]);
#ifdef DEEPEP_LL_REFERENCE_PROFILE
            const bool traceQ = st.packet_profile && st.packet_profile->SecondRemote();
            const uint64_t qBegin = traceQ ? st.packet_profile->Clock() : 0U;
#endif
            const uint32_t q = sender_get_expert_count(ub, expert, routeIndex);
#ifdef DEEPEP_LL_REFERENCE_PROFILE
            if (traceQ) st.packet_profile->MemberQ(st.packet_profile->Clock() - qBegin);
#endif
            ++entries;
            index[entries * 2U] = expert | (q << 16U);
            weights[entries * 2U + 1U] = routeWeights_[token * k_ + k];
        }
    if (prequantized_ || Layout::kSmoothInt8Mode) {
        for (uint32_t stale = entries + 1U; stale <= st.cached_tail_entries; ++stale) {
            index[stale * 2U] = 0U;
            index[stale * 2U + 1U] = 0U;
        }
        st.cached_tail_entries = entries;
    }
    index[0] = entries;
}

template <class Layout>
__aicore__ inline uint32_t sender_first_hop(SenderPhaseState& st, __ubuf__ Layout* ub, uint32_t base, uint32_t mask)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t k_ = Layout::kNumTopk;
    constexpr uint32_t localExperts_ = uint32_t(layout_t::kNumLocalExperts);

    LlFullMeshFirstHop mesh;
    for (uint32_t k = 0; k < k_; ++k) {
        if (!(mask & (1U << k))) continue;
        if (!st.full_mesh_first_hop) return k;
        mesh.Add(uint32_t(ub->workspace.routes[base + k]) / localExperts_, k);
    }
    return mesh.FirstK();
}

template <class Layout, class XType>
__aicore__ inline void sender_send_packet(DispatchContext& ctx, __ubuf__ Layout* ub, SenderPhaseState& st,
                                          uint32_t token, uint32_t firstK, uint32_t expert, uint32_t q, uint32_t mask)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t kMaxTokens = Layout::kNumMaxTokensPerRank;
    constexpr uint32_t Group = Layout::kNumRanksPerGroup;
    constexpr uint32_t localExperts_ = uint32_t(layout_t::kNumLocalExperts);
    constexpr uint32_t lanes_ = uint32_t(Layout::kSenderLanes);
    constexpr EpServerDedupDataLayout data_ = layout_t::kData;

    if (expert >= Layout::kNumExperts || q >= kMaxTokens) {
        trap();
        return;
    }
    const uint32_t destination = expert / localExperts_;
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (st.packet_profile)
        st.packet_profile->SendBegin(ctx.view.remote_write(destination),
                                     destination / Group == uint32_t(ctx.view.rank) / Group, token, firstK, expert,
                                     destination);
#endif
    SenderInputOperations<Layout, XType> operations{ctx, ub, st};
    st.input_reuse.prepare(token, operations);
    sender_fill_tail<Layout>(ctx, ub, st, st.cached_payload, token, firstK, destination, expert, q, mask);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    const uint32_t lane = st.packets % lanes_;
    asc_sync_wait(PIPE_MTE3, PIPE_V, event_t(lane));
    auto* out = st.out + lane * data_.tokenStride;
    ub::PackPayload(out, st.cached_payload, uint32_t(data_.blockCount));
    // Publish the layout marker through V too; avoid a simultaneous Scalar store.
    ub::SetPacketMarker(out, mask ? PacketReceiveLayout::kKeepFlags : PacketReceiveLayout::kCompact);
    asc_sync_notify(PIPE_V, PIPE_MTE3, event_t(lane));
    asc_sync_wait(PIPE_V, PIPE_MTE3, event_t(lane));
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    const bool tracePrevious = st.packet_profile && st.packet_profile->SecondRemote() && st.rdma_batch.HasStaged();
    const uint64_t previousBegin = tracePrevious ? st.packet_profile->Clock() : 0U;
#endif
    st.rdma_batch.SubmitPending();
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (tracePrevious) st.packet_profile->PreviousSubmit(st.packet_profile->Clock() - previousBegin);
#endif
    const uint64_t offset = DispatchServerDedupDispatchOffset(data_, ctx.view.rank, destination, expert % localExperts_,
                                                              q, ctx.view.num_ranks, localExperts_, kMaxTokens) +
                            ctx.window_offset;
#ifndef DEEPEP_LL_NO_COMM
    if (ctx.view.remote_write(destination)) {
        st.rdma_batch.Enqueue(destination, offset, out, lanes_ > 1U);
    } else
#endif
        comm::Packet(ctx.view, destination, offset, out, uint32_t(data_.tokenStride), 7U);
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (st.packet_profile) st.packet_profile->GroupSubmitted();
#endif
    asc_sync_notify(PIPE_MTE3, PIPE_V, event_t(lane));
    ++st.packets;
}

template <class Layout>
__aicore__ inline void sender_classify(DispatchContext& ctx, __ubuf__ Layout* ub, SenderPhaseState& st, uint32_t token,
                                       uint32_t& directMask, uint32_t& groups)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t k_ = Layout::kNumTopk;
    constexpr uint32_t Group = Layout::kNumRanksPerGroup;
    constexpr uint32_t localExperts_ = uint32_t(layout_t::kNumLocalExperts);
    const uint32_t start_ = st.start;
    __ubuf__ uint32_t* const serverState_ = ub->workspace.phases.sender.server_state;
    __ubuf__ uint32_t* const firstHopMasks_ = ub->workspace.phases.sender.firsthop_masks;

    uint32_t seen = 0U, grouped = 0U;
    for (uint32_t k = 0; k < k_; ++k) {
        const uint32_t expert = uint32_t(ub->workspace.routes[(start_ + token) * k_ + k]);
        const uint32_t server = expert / localExperts_ / Group, bit = 1U << k, serverBit = 1U << server;
        if (server == uint32_t(ctx.view.rank) / Group)
            directMask |= bit;
        else if (!(seen & serverBit)) {
            seen |= serverBit;
            serverState_[server] = k;
            directMask |= bit;
        } else if (!(grouped & serverBit)) {
            const uint32_t firstBit = 1U << serverState_[server];
            directMask &= ~firstBit;
            firstHopMasks_[groups] = firstBit | bit;
            serverState_[server] = groups++;
            grouped |= serverBit;
        } else {
            const uint32_t index = serverState_[server];
            firstHopMasks_[index] |= bit;
        }
    }
}

template <class Layout, class XType>
__aicore__ inline void sender_send_with_dedup(DispatchContext& ctx, __ubuf__ Layout* ub, SenderPhaseState& st)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t k_ = Layout::kNumTopk;
    constexpr uint32_t Group = Layout::kNumRanksPerGroup;
    constexpr uint32_t localExperts_ = uint32_t(layout_t::kNumLocalExperts);
    const uint32_t start_ = st.start, work_count_ = st.work_count;

    const uint32_t rankInGroup = uint32_t(ctx.view.rank) % Group, sendCore = ctx.core.index;
    __ubuf__ uint32_t* const directTasks_ = ub->workspace.phases.sender.direct_tasks;
    __ubuf__ uint32_t* const sourceMasks_ = ub->workspace.phases.sender.source_masks;
    __ubuf__ uint32_t* const serverState_ = ub->workspace.phases.sender.server_state;
    __ubuf__ uint32_t* const firstHopMasks_ = ub->workspace.phases.sender.firsthop_masks;
    __ubuf__ float* const routeWeights_ = ub->workspace.phases.sender.route_weights;
    __ubuf__ float* const sourceWeights_ = ub->workspace.phases.sender.source_weights;

    for (uint32_t token = 0; token < work_count_; ++token) {
        uint32_t directMask = 0U, firstHopCount = 0U;
        if constexpr (Layout::kEp32TwoByEight) {
            // EP32 handle keeps a DIRECT triple per valid route.
            uint32_t validMask = 0U, remoteMask = 0U;
            for (uint32_t k = 0; k < k_; ++k) {
                const uint32_t expert = uint32_t(ub->workspace.routes[(start_ + token) * k_ + k]);
                if (expert == UINT32_MAX) {
                    sourceWeights_[token * k_ + k] = 0.0f;
                    continue;
                }
                if (expert >= Layout::kNumExperts) {
                    trap();
                    return;
                }
                validMask |= 1U << k;
                const uint32_t destination = expert / localExperts_;
                sourceWeights_[token * k_ + k] = routeWeights_[token * k_ + k];
                if (ctx.view.remote_write(destination))
                    remoteMask |= 1U << k;
                else {
                    directTasks_[st.direct_count * 4U] = token;
                    directTasks_[st.direct_count * 4U + 1U] = k;
                    directTasks_[st.direct_count * 4U + 2U] = expert;
                    ++st.direct_count;
                }
            }
            sourceMasks_[token] = validMask;
            if (remoteMask) {
                for (uint32_t k = 0U; k < k_; ++k)
                    if (remoteMask & (1U << k)) {
                        directTasks_[st.direct_count * 4U] = token;
                        directTasks_[st.direct_count * 4U + 1U] = k;
                        directTasks_[st.direct_count * 4U + 2U] =
                            uint32_t(ub->workspace.routes[(start_ + token) * k_ + k]);
                        ++st.direct_count;
                    }
            }
            continue;
        }
        sender_classify(ctx, ub, st, token, directMask, firstHopCount);
        uint32_t sourceMask = directMask;
        for (uint32_t group = 0; group < firstHopCount; ++group) {
            const uint32_t scheduled = LlFirstHopOrder(firstHopCount, rankInGroup, sendCore, start_ + token, group);
            const uint32_t mask = firstHopMasks_[scheduled];
            const uint32_t firstK = sender_first_hop<Layout>(st, ub, (start_ + token) * k_, mask);
            const uint32_t index = (start_ + token) * k_ + firstK, expert = uint32_t(ub->workspace.routes[index]);
            sender_send_packet<Layout, XType>(ctx, ub, st, start_ + token, firstK, expert,
                                              sender_get_expert_count(ub, expert, index), mask);
            sourceMask |= 1U << firstK;
            sourceWeights_[token * k_ + firstK] = 1.0f;
            // Relay members travel inside this packet. Publish their real
            // weights so the destination's source_weights row has no stale
            // UB left in mask-active slots.
            const uint32_t members = LlRelayMemberMask(mask, firstK);
            for (uint32_t k = 0; members && k < k_; ++k)
                if (members & (1U << k)) sourceWeights_[token * k_ + k] = routeWeights_[token * k_ + k];
        }
        for (uint32_t k = 0; k < k_; ++k)
            if (directMask & (1U << k)) {
                directTasks_[st.direct_count * 4U] = token;
                directTasks_[st.direct_count * 4U + 1U] = k;
                directTasks_[st.direct_count * 4U + 2U] = uint32_t(ub->workspace.routes[(start_ + token) * k_ + k]);
                ++st.direct_count;
            }
        sourceMasks_[token] = sourceMask;
    }
    const uint32_t serverNum = ctx.view.num_ranks / Group, expertsPerServer = localExperts_ * Group;
    const uint32_t ownServer = ctx.view.rank / Group;
    for (uint32_t server = 0; server < serverNum; ++server) serverState_[server] = UINT32_MAX;
    for (uint32_t next = st.direct_count; next; --next) {
        const uint32_t task = next - 1U, server = directTasks_[task * 4U + 2U] / expertsPerServer;
        directTasks_[task * 4U + 3U] = serverState_[server];
        serverState_[server] = task;
    }
    for (uint32_t step = 0; step < serverNum; ++step) {
        const uint32_t server =
            LlDirectGroupOrder(serverNum, ownServer, rankInGroup, sendCore, step, st.full_mesh_first_hop);
        for (uint32_t task = serverState_[server]; task != UINT32_MAX; task = directTasks_[task * 4U + 3U]) {
            const uint32_t expert = directTasks_[task * 4U + 2U], token = directTasks_[task * 4U];
            const uint32_t k = directTasks_[task * 4U + 1U];
            sender_send_packet<Layout, XType>(ctx, ub, st, start_ + token, k, expert,
                                              sender_get_expert_count(ub, expert, (start_ + token) * k_ + k), 0U);
            sourceWeights_[token * k_ + k] = routeWeights_[token * k_ + k];
        }
    }
}

// Two independent reductions share the smooth-vector load. Preserve the
// original per-token maximum, division, rounding and zero-row behavior.
template <uint32_t H>
__simd_vf__ inline void SmoothPairProducts(__ubuf__ float* maxima, __ubuf__ float* first, __ubuf__ float* second,
                                           __ubuf__ bfloat16_t* rows, __ubuf__ float* smooth)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_float m0, m1;
    asc_duplicate_scalar(m0, 0.0f, all);
    asc_duplicate_scalar(m1, 0.0f, all);
    for (uint32_t i = 0U; i < H; i += 64U) {
        vector_float x, y, coeff;
        vector_bfloat16_t a, b;
        asc_loadalign_unpack(a, rows + i);
        asc_loadalign_unpack(b, rows + i + H);
        asc_loadalign(coeff, smooth + i);
        asc_bfloat162float(x, a, all, ASC_POSITION_EVEN);
        asc_bfloat162float(y, b, all, ASC_POSITION_EVEN);
        asc_mul(x, x, coeff, all);
        asc_mul(y, y, coeff, all);
        asc_storealign(first + i, x, all);
        asc_storealign(second + i, y, all);
        asc_abs(x, x, all);
        asc_abs(y, y, all);
        asc_max(m0, m0, x, all);
        asc_max(m1, m1, y, all);
    }
    vector_float a, b;
    asc_reduce_max(a, m0, all);
    asc_reduce_max(b, m1, all);
    uint32_t one = 1U;
    const auto firstLane = asc_update_mask_b32(one);
    asc_storealign(maxima, a, firstLane);
    asc_storealign(maxima + 8U, b, firstLane);
}

template <class Layout>
__aicore__ inline void LoadSmoothPair(DispatchContext& ctx, SenderPhaseState& st, uint32_t token)
{
    constexpr uint32_t bytes = 4U * Layout::kNumHiddenElems;
    asc_copy_gm2ub_align(st.out + 2U * Layout::kTokenStride, ctx.x + uint64_t(token) * (bytes / 2U), 1U, bytes, 0U, 0U,
                         false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, bytes);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

template <class Layout>
__aicore__ inline void QuantizeSmoothPair(DispatchContext& ctx, __ubuf__ Layout* ub, SenderPhaseState& st,
                                          uint32_t token)
{
    constexpr uint32_t h = Layout::kNumHiddenElems;
    constexpr auto data = Layout::kRelayData;
    auto* sender = &ub->workspace.phases.sender;
    auto* rows = reinterpret_cast<__ubuf__ bfloat16_t*>(st.out + 2U * Layout::kTokenStride);
    auto* maxima = reinterpret_cast<__ubuf__ float*>(sender->smooth_token);
    auto* second = reinterpret_cast<__ubuf__ float*>(sender->qdst);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    SmoothPairProducts<h>(maxima, sender->smooth_products, second, rows, sender->smooth);
    if (token + 3U < st.start + st.count) {
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
        LoadSmoothPair<Layout>(ctx, st, token + 2U);
    }
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    const float a = maxima[0], b = maxima[8];
    const float alpha = a == 0.0f ? 0.0f : 127.0f / a;
    const float beta = b == 0.0f ? 0.0f : 127.0f / b;
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    DispatchSmoothQuantizePair(reinterpret_cast<__ubuf__ int8_t*>(st.input[0]),
                               reinterpret_cast<__ubuf__ int8_t*>(st.input[1]), sender->smooth_products, second, alpha,
                               beta, h);
    for (uint32_t i = 0; i < 2U; ++i) ub::FillBytes(st.input[i] + h, 0U, uint32_t(data.packedPayloadBytes) - h);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    *reinterpret_cast<__ubuf__ float*>(st.input[0] + data.quantCount) = a == 0.0f ? 0.0f : 1.0f / alpha;
    *reinterpret_cast<__ubuf__ float*>(st.input[1] + data.quantCount) = b == 0.0f ? 0.0f : 1.0f / beta;
}

// Each phase forms one contiguous PUT. The QP waits only for producers
// with rows in that phase, including an incomplete final stripe.
template <class Layout>
__aicore__ inline void send_ep32_stripe(DispatchContext& ctx, SenderPhaseState& st)
{
    constexpr uint32_t stride = Layout::kTokenStride, qps = Layout::kEp32Qps;
    const uint32_t qp = ctx.core.index, peer = uint32_t(ctx.view.rank) ^ kNumRanksPerHost;
    auto* local = ctx.view.local_ptr() + ctx.window_offset;
    auto* out = st.out;
    auto* words = reinterpret_cast<__ubuf__ uint32_t*>(out);
    const bool direct = Layout::DirectStripe(ctx.num_tokens);
    const auto stripe =
        direct ? ep32_roce::Producer(ctx.num_tokens, qp, qps) : ep32_roce::Partition(ctx.num_tokens, qp);
    if (direct && stripe.begin == stripe.end) {
        return;
    }
    const bool stream = Layout::kStreamPaired && ctx.num_tokens >= 128U && !direct;
    const auto deps = stream ? ep32_roce::Producer(Layout::kPrepackWorkers, qp, qps)
                             : ep32_roce::Producers(stripe, ctx.num_tokens, Layout::kPrepackWorkers);
    const uint32_t n = stripe.end - stripe.begin;
    const uint64_t offset = uint64_t(stripe.begin) * stride;
    const uint32_t bytes = (stripe.end - stripe.begin) * stride;
    const uint64_t done = ctx.window_offset + Layout::kPrepack.done + qp * 512U;
    auto* ready = local + Layout::kPrepack.mirror - (qps - qp) * 512U;
    auto* work = st.rdma_workspace;
    // The compact route image precedes the data on the same physical SQ.
    // Its ordered notification also carries the source length. The receiver
    // consumes the following large write by checking the in-band generation.
    const uint32_t phases = stream ? 1U + ep32_roce::phases : 1U;
    for (uint32_t phase = 0U; phase < phases; ++phase) {
        const bool routes = stream && !phase;
        const uint32_t part = stream && phase ? phase - 1U : 0U;
        const uint32_t before = ep32_roce::PhaseEnd(n, part);
        const uint32_t markers = stream ? math::min<uint32_t>(n - before, ep32_roce::packLanes) : deps.end - deps.begin;
        if (!markers) break;
        auto* flags = local + (routes ? Layout::kPrepack.routeReady : Layout::kPrepackReadyOffset) +
                      uint64_t(deps.begin + part * Layout::kPrepackWorkers) * 32U;
        uint32_t missing;
        do {
            asc_copy_gm2ub_align(out, flags, 1U, markers * 32U, 0U, 0U, false,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, markers * 32U, markers * 32U);
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
            missing = 0U;
            for (uint32_t i = 0; i < markers; ++i)
                missing |= (words[8U * i] ^ ctx.magic) | (words[8U * i + 1U] ^ ~ctx.magic);
        } while (missing);
        if (routes) {
            const uint64_t at = uint64_t(stripe.begin) * 32U;
            const uint32_t size = (stripe.end - stripe.begin) * 32U;
            words[0] = ctx.magic;
            words[1] = ctx.num_tokens;
            words[2] = ~ctx.magic;
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(ready, out, 1U, 32U, asc_store_l2_cache_mode::NOTALLOC_CLEAN, 32U, 32U);
#ifdef DEEPEP_LL_RDMA
            // Producer tickets already cover routeTx. Issue it while
            // the local completion record is still being stored.
            comm::Put(ctx.view, peer,
                      comm::RemoteAddress(ctx.view, peer, ctx.window_offset + Layout::kPrepack.routeRx + at),
                      local + Layout::kPrepack.routeTx + at, size, work);
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
            comm::Put(ctx.view, peer, comm::RemoteAddress(ctx.view, peer, done), ready, 32U, work + 128U);
#endif
        } else if (stream) {
            const uint32_t size = (ep32_roce::PhaseEnd(n, phase) - before) * stride;
            const uint64_t at = offset + uint64_t(before) * stride;
            auto* src = local + Layout::kPrepackWireOffset + at;
            comm::Put(ctx.view, peer, comm::RemoteAddress(ctx.view, peer, ctx.window_offset + Layout::kPrepack.rx + at),
                      src, size, work + 320U + part * 128U);
#ifdef DEEPEP_EP32_UDMA
            // The final phase and SO use the existing fanout owner and drain.
            if (phase < ep32_roce::phases) {
                const uint32_t mirror = uint32_t(ctx.view.rank) ^ 8U;
                aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_RO>(
                    comm::RemoteAddress(ctx.view, mirror, ctx.window_offset + Layout::kPrepack.mirror + at), src,
                    st.input[1], size, mirror, qp, EVENT_ID5);
            }
#endif
        }
    }
    if (bytes && !stream)
        comm::Put(ctx.view, peer, comm::RemoteAddress(ctx.view, peer, ctx.window_offset + Layout::kPrepack.rx + offset),
                  local + Layout::kPrepackWireOffset + offset, bytes, work);
    if (!stream && !direct) {
        words[0] = ctx.magic;
        words[1] = ctx.num_tokens;
        words[2] = ~ctx.magic;
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(ready, out, 1U, 32U, asc_store_l2_cache_mode::NOTALLOC_CLEAN, 32U, 32U);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        comm::Put(ctx.view, peer, comm::RemoteAddress(ctx.view, peer, done), ready, 32U, work + 128U);
    }
}

// All non-QP AIVs prepack disjoint rows before starting their next role.
template <class Layout, class XType>
__aicore__ inline void sender_ep32_rank_prepack(DispatchContext& ctx, __ubuf__ Layout* ub, SenderPhaseState& st)
{
    if constexpr (Layout::kEp32RankPrepack) {
#ifndef DEEPEP_LL_NO_COMM
        using L = typename Layout::layout_t;
        constexpr auto data = L::kData;
        constexpr uint32_t k = Layout::kNumTopk;
        constexpr uint32_t stride = uint32_t(data.tokenStride);
        constexpr uint32_t localExperts = uint32_t(L::kNumLocalExperts);
        auto* local = ctx.view.local_ptr() + ctx.window_offset;
        auto* out = st.out;
        auto* sender = &ub->workspace.phases.sender;
        const uint32_t worker = ep32_roce::PrepackWorker(ctx.core.index, Layout::kPrepackWorkers);
        const bool stream = Layout::kStreamPaired && ctx.num_tokens >= 128U && !Layout::DirectStripe(ctx.num_tokens);
        const uint32_t laneId = worker % ep32_roce::packLanes;
        const auto stripe = ep32_roce::Partition(ctx.num_tokens, worker / ep32_roce::packLanes);
        const uint32_t spanRows = stripe.end - stripe.begin;
        // The paired quantizer owns qdst for its second FP32 product.
        // Use the slack after the two BF16 inputs for immutable route DMA.
        auto* dir = out + (stream ? 2U * stride + 4U * Layout::kNumHiddenElems : 0U);
        auto* ticket = dir + st.count * 32U;
        // Spare wire lanes hold the prefix and the two-row input image.
        constexpr uint32_t bins = 64U, span = 128U;
        constexpr uint32_t segments = (Layout::kNumExperts + bins - 1U) / bins;
        constexpr bool fits = segments * span * sizeof(uint16_t) <= Layout::kPayloadBytes;
        constexpr bool paired = fits && Layout::kNumHiddenElems % 64U == 0U && Layout::kNumHiddenElems >= 32U &&
                                L::kNumMaxRoutes >= Layout::kNumHiddenElems && Layout::kSenderLanes >= 6;
        if constexpr (paired) {
            if (st.count > 1U)
                LoadSmoothPair<Layout>(ctx, st, st.start);
            else
                load_smooth_row<Layout, XType>(ctx, ub, st.start);
        } else {
            load_smooth_row<Layout, XType>(ctx, ub, st.start);
        }
        auto* ordinal = reinterpret_cast<__ubuf__ uint16_t*>(paired ? out + stride : st.input[1]);
        if constexpr (fits) {
            if constexpr (!paired) st.input[1] = st.input[0];
            if (!Layout::SharedFrames(ctx.num_tokens))
                for (uint32_t i = 0U; i < segments; ++i)
                    histogram_accumulate_u16(ub->workspace.routes, ordinal + i * span, int(st.start * k), int(i * bins),
                                             int(bins));
        }
#ifdef DEEPEP_EP32_UDMA
        constexpr bool parallel = paired && k == 8U && L::kNumPerCoreTokens <= 32;
        if constexpr (parallel) {
            asc_sync_pipe(PIPE_V);
            if (Layout::SharedFrames(ctx.num_tokens)) {
                asc_vf_call<ep32_roce::RouteHeaders<localExperts, true, true>>(
                    dim3(256), ub->workspace.routes + st.start * k, ordinal, sender->route_weights,
                    sender->source_weights, sender->source_masks, sender->direct_tasks, uint32_t(ctx.view.rank),
                    st.start, st.count, nullptr, ctx.magic);
            } else {
                asc_vf_call<ep32_roce::RouteHeaders<localExperts, Layout::kStreamPaired>>(
                    dim3(256), ub->workspace.routes + st.start * k, ordinal, sender->route_weights,
                    sender->source_weights, sender->source_masks, sender->direct_tasks, uint32_t(ctx.view.rank),
                    st.start, st.count, stream ? reinterpret_cast<__ubuf__ uint32_t*>(dir) : nullptr, ctx.magic);
            }
            if (stream) {
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
                for (uint32_t phase = 0; phase < ep32_roce::phases; ++phase) {
                    const uint32_t begin = ep32_roce::PhaseLimit(spanRows, phase);
                    if (begin >= st.count) break;
                    const uint32_t end = math::min<uint32_t>(st.count, ep32_roce::PhaseLimit(spanRows, phase + 1U));
                    const uint32_t bytes = (end - begin) * 32U;
                    const uint32_t pos = stripe.begin + ep32_roce::WireStart(spanRows, laneId, phase);
                    asc_copy_ub2gm_align(local + Layout::kPrepack.routeTx + pos * 32U, dir + begin * 32U, 1U, bytes,
                                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, bytes);
                }
                asc_copy_ub2gm_align(local + Layout::kPrepack.routeReady + worker * 32U, ticket, 1U, 32U,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
            }
            // Direct stripes use the same cancellable generation as long
            // stripes. Both carry the keep-flags marker in the first frame.
            if (Layout::kPairCount || stream)
                asc_vf_call<ep32_roce::FillGeneration>(dim3(32), reinterpret_cast<__ubuf__ uint32_t*>(out),
                                                       uint32_t(data.blockCount), ctx.magic);
        }
        if (!Layout::kPairCount && !stream)
#endif
            ub::FillPacketFlags(out, uint32_t(data.blockCount));
        uint32_t phase = 0U;
        uint32_t pos = stream ? stripe.begin + ep32_roce::WireStart(spanRows, laneId, 0U) : st.start;
        uint32_t limit = stream ? ep32_roce::PhaseLimit(spanRows, 1U) : 0U;
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);
        for (uint32_t t = st.start; t < st.start + st.count; ++t) {
            if constexpr (paired) {
                const uint32_t lane = (t - st.start) & 1U;
                if (lane || t + 1U < st.start + st.count) {
                    if (!lane) QuantizeSmoothPair(ctx, ub, st, t);
                    st.cached_payload = st.input[lane];
                } else if (st.count == 1U) {
                    sender_load_token_input<Layout, XType, true>(ctx, ub, st, t);
                } else {
                    sender_load_token_input<Layout, XType>(ctx, ub, st, t);
                }
            } else {
                sender_load_token_input<Layout, XType, true>(ctx, ub, st, t);
            }
#ifdef DEEPEP_EP32_UDMA
            if constexpr (!parallel)
#endif
            {
                auto* hdr = reinterpret_cast<__ubuf__ uint32_t*>(st.cached_payload + data.headerPayloadOffset);
                auto* index = reinterpret_cast<__ubuf__ uint32_t*>(st.cached_payload + data.readIndexPayloadOffset);
                uint32_t mask = 0U, groups = 0U, entries = 0U;
                for (uint32_t j = 0U; j < k; ++j) {
                    const uint32_t expert = uint32_t(ub->workspace.routes[t * k + j]);
                    const uint32_t localIndex = (t - st.start) * k + j;
                    if (expert >= Layout::kNumExperts) {
                        sender->source_weights[localIndex] = 0.0f;
                        continue;
                    }
                    const float weight = sender->route_weights[localIndex];
                    sender->source_weights[localIndex] = weight;
                    mask |= 1U << j;
                    groups |= 1U << (expert / (8U * localExperts));
                    uint32_t pos;
                    if constexpr (fits)
                        pos = ordinal[(expert / bins) * span + expert % bins + 1U]++;
                    else
                        pos = sender_get_expert_count(ub, expert, t * k + j);
                    index[entries * 2U] = ep32_roce::RouteEntry(expert, pos);
                    reinterpret_cast<__ubuf__ float*>(index)[entries * 2U + 1U] = weight;
                    ++entries;
                }
                sender->source_masks[t - st.start] = mask;
                hdr[0] = uint32_t(ctx.view.rank);
                hdr[1] = t;
                hdr[3] = uint32_t(EpServerDedupTokenType::Direct);
                hdr[4] = groups;
                hdr[5] = entries;
                hdr[6] = mask;
                hdr[7] = 0U;
            }
            asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
            ub::PackPayload(out, st.cached_payload, uint32_t(data.blockCount));
#ifdef DEEPEP_EP32_UDMA
            if constexpr (parallel) {
                asc_sync_pipe(PIPE_V);
                ep32_roce::SetRoute(reinterpret_cast<__ubuf__ uint32_t*>(out + data.headerWireOffset),
                                    reinterpret_cast<__ubuf__ uint32_t*>(out + data.relayReadIndexWireOffset),
                                    sender->direct_tasks + (t - st.start) * 32U);
            }
#endif
#ifdef DEEPEP_EP32_UDMA
            if (!Layout::kPairCount && !stream)
#endif
                ub::SetPacketMarker(out, PacketReceiveLayout::kKeepFlags);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm_align(local + Layout::kPrepackWireOffset + uint64_t(pos++) * stride, out, 1U, stride,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, stride, stride);
            // The short producer has already written its ticket in the
            // unused tail of its first route record. Keep the two stores
            // ordered and retire both with the existing metadata writes.
            if (Layout::DirectStripe(ctx.num_tokens) && t + 1U == st.start + st.count) {
                asc_sync_pipe(PIPE_MTE3);
                count_ub::Store(local + Layout::kPrepackReadyOffset + uint64_t(worker) * 32U,
                                sender->direct_tasks + 24U, 32U);
                return;
            }
            if (stream && (t + 1U == st.start + limit || t + 1U == st.start + st.count)) {
                const uint32_t index = phase * Layout::kPrepackWorkers + worker;
                asc_copy_ub2gm_align(local + Layout::kPrepackReadyOffset + index * 32U, ticket, 1U, 32U,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
                if (++phase < ep32_roce::phases) {
                    pos = stripe.begin + ep32_roce::WireStart(spanRows, laneId, phase);
                    limit = ep32_roce::PhaseLimit(spanRows, phase + 1U);
                }
            }
            asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
        if (stream) {
            return;
        }
        auto* words = reinterpret_cast<__ubuf__ uint32_t*>(out);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        words[0] = ctx.magic;
        words[1] = ~ctx.magic;
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(local + Layout::kPrepackReadyOffset + uint64_t(worker) * 32U, out, 1U, 32U,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
#endif
    }
}

// Emit the two destination ranks' padded Count records directly in VF.
// Histogram bin zero absorbs out-of-range IDs and the upper bytes of
// every int32. Real experts occupy bins 1..Bins.
template <uint32_t Bins>
__simd_vf__ inline void PairedCountRecords(__ubuf__ int32_t* ids, uint32_t entries, int32_t first,
                                           __ubuf__ uint32_t* records)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint16_t histogram;
    ExpertHistogram(ids, histogram, entries, first, Bins);
    vector_uint32_t counts, word, index, ready, value, mask;
    asc_unpack_lower(counts, histogram);
    vector_int32_t lanes = asc_arange(0);
    asc_duplicate_scalar(mask, 7U, all);
    asc_and(word, reinterpret_cast<vector_uint32_t&>(lanes), mask, all);
    asc_duplicate_scalar(ready, 0U, all);
    asc_duplicate_scalar_merge(ready, 0x3f800000U, asc_eq_scalar(word, 0U, all));
    asc_shiftright_scalar(index, reinterpret_cast<vector_uint32_t&>(lanes), int16_t(3), all);
    const auto payload = asc_eq_scalar(word, 1U, all);
    for (uint32_t offset = 0U; offset < Bins; offset += 8U) {
        vector_uint32_t src;
        asc_add_scalar(src, index, offset + 1U, all);
        asc_gather(value, counts, src);
        asc_select(value, value, ready, payload);
        uint32_t words = (Bins - offset) * 8U;
        asc_storealign(records + offset * 8U, value, asc_update_mask_b32(words));
    }
}

// The short fanout has already resolved the destination host.
__aicore__ inline void post_local_packet(DispatchContext& ctx, uint32_t peer, uint64_t offset, __ubuf__ uint8_t* data,
                                         uint32_t bytes)
{
    count_ub::Store(ctx.view.peer_ptr(peer) + ctx.window_offset + offset, data, bytes, 1U, 0U, true);
}

// A stripe has four consumers. The two primary consumers (local TX and paired
// RX) mirror a token at most once to the other eight-rank group on this host.
// The valid bitmap covers holes and an entirely empty remote half.
// The source posted both counts on this stripe's SQ before its ordered
// directory (or short-stripe) ticket. Paired readers consume the same
// 32 B record for readiness and data, without a second remote commit.
template <class Layout>
__aicore__ inline void expand_paired_counts(DispatchContext& ctx, __ubuf__ Layout* ub, uint32_t qp, uint32_t count)
{
    auto* wire = ub->buffers.sender.wire;
    using L = typename Layout::layout_t;
    constexpr uint32_t bytes = Layout::kPairCountBytes, half = bytes / 2U;
    const uint32_t source = uint32_t(ctx.view.rank) ^ 16U;
    auto* rx = ctx.view.local_ptr() + ctx.window_offset + Layout::kPrepack.end + (8U + qp) * bytes;
    const uint64_t dst = ctx.window_offset + L::kCountLayout.cntOffset + uint64_t(source) * L::kNumLocalExperts * 512U;
    const uint32_t peer = (uint32_t(ctx.view.rank) & 16U) + 2U * qp;
    auto* a = ctx.view.peer_ptr(peer) + dst;
    auto* b = ctx.view.peer_ptr(peer + 1U) + dst;
    if (Layout::DirectStripe(count)) {
        if (count) {
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->workspace.routes),
                                 ctx.view.local_ptr() + ctx.window_offset + Layout::kPrepack.done - count * 32U, 1U,
                                 count * 32U, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN, count * 32U,
                                 count * 32U);
            Sync<PIPE_MTE2, PIPE_V>();
        }
        constexpr uint32_t bins = 2U * L::kNumLocalExperts;
        const uint32_t entries = count * Layout::kNumTopk;
        auto* records = reinterpret_cast<__ubuf__ uint32_t*>(wire);
        if (Layout::SharedFrames(count)) {
            frame_counts<false>(ctx, ub, records, source, peer * L::kNumLocalExperts, bins, entries);
            Sync<PIPE_S, PIPE_MTE3>();
        } else if (bins <= 56U && entries <= Layout::kNumMaxTokensPerRank) {
            PairedCountRecords<bins>(ub->workspace.routes, entries, peer * L::kNumLocalExperts, records);
            Sync<PIPE_V, PIPE_MTE3>();
        } else {
            CountPhaseState state{};
            const uint32_t local = ctx.num_tokens;
            ctx.num_tokens = count;
            count_slots(ctx, ub, state, records, peer * L::kNumLocalExperts, bins, false, false);
            ctx.num_tokens = local;
            Sync<PIPE_S, PIPE_MTE3>();
        }
    } else {
        asc_copy_gm2ub_align(wire, rx, 1U, bytes, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
        Sync<PIPE_MTE2, PIPE_MTE3>();
    }
    count_ub::Store(a, wire, half, 1U, 0U, true);
    count_ub::Store(b, wire + half, half, 1U, 0U, true);
    if constexpr (!Layout::kRecordCounts) {
        Sync<PIPE_MTE3, PIPE_S>();
        Sync<PIPE_S, PIPE_MTE3>();
        count_ub::Store(a + half, wire, 32U, 1U, 0U, true);
        count_ub::Store(b + half, wire + half, 32U, 1U, 0U, true);
    }
    Sync<PIPE_MTE3, PIPE_MTE2>();
}

// Short direct stripes keep their packets in UB until fanout and fold
// have both consumed them. Only the sparse mirror path has holes in a stripe.
template <uint32_t Local, uint32_t Step, uint32_t Entries, bool Sparse, bool Framed = false>
__simt_vf__ __launch_bounds__(256) inline void StoreFoldRows(__ubuf__ const uint32_t* headers,
                                                             __ubuf__ uint32_t* packet, uint32_t source, uint32_t count,
                                                             uint32_t first, uint32_t rows, uint64_t valid)
{
    const uint32_t i = threadIdx.x, k = i & 7U, shift = i & 24U;
    auto* folds = packet;
    if constexpr (Framed) {
        // One warp fills the entire atomic write, including unused words.
        // Dense stripes use the otherwise unused validity argument for the epoch.
        const uint32_t epoch = uint32_t(valid);
        if (i < 8U) packet[i] = i == 0U ? epoch : i == 1U ? count : i == 2U ? ~epoch : 0U;
        if (rows > 1U)
            for (uint32_t j = 16U + rows * 16U + i; j < 128U; j += 32U) packet[j] = 0U;
        folds += 8U;
    }
    if (i < 8U) folds[i] = i ? 0U : count + 1U;
    for (uint32_t base = 0; base < rows; base += 32U) {
        const uint32_t j = base + (i >> 3U);
        const bool present = j < rows && (!Sparse || ((valid >> j) & 1U));
        const auto* in = headers + j * Step;
        const uint32_t mask = present ? (in[6] & 255U) : 0U;
        const uint32_t t = present ? in[1] : first + j;
        const bool live = mask & (1U << k);
        const uint32_t pos = Entries + 2U * __popc(mask & ((1U << k) - 1U));
        const uint32_t peer = live ? (in[pos] & 65535U) / Local : 0U;
        const uint32_t group = (peer ^ source) >> 3U;
        uint32_t slots = 0U, producers = live ? (peer & 7U) << (3U * k) : 0U;
        for (uint32_t g = 0; g < 4U; ++g) slots |= ((asc_ballot(live && group == g) >> shift) & 255U) << (8U * g);
        for (uint32_t hop = 1U; hop < 8U; hop <<= 1U) producers |= asc_shfl(producers, int32_t((i & 31U) ^ hop), 32);
        if (j < rows) {
            auto* out = folds + 8U + (t - first) * 16U;
            out[k] = live ? in[pos + 1U] : 0U;
            if (k == 0U) out[8] = slots;
            if (k == 1U) out[9] = producers;
            if constexpr (Framed) {
                if (k >= 2U) out[8U + k] = 0U;
            }
        }
    }
}

template <uint32_t Capacity>
__aicore__ inline void write_fold_stripe(__gm__ uint8_t* dst, __ubuf__ uint8_t* rows, uint32_t role, uint32_t qp,
                                         uint32_t count, ep32_roce::Stripe stripe)
{
    if (!qp && !stripe.begin)
        asc_copy_ub2gm_align(dst + role * 32U, rows, 1U, 32U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
    // A group of eight consecutive tokens is either striped across eight
    // short lanes or contiguous in one long lane. Strip the UB padding.
    const uint32_t pitch = count <= 32U ? ep32_roce::FoldPitch(Capacity) : 40U;
    for (uint32_t t = stripe.begin; t < stripe.end;) {
        const uint32_t run = math::min<uint32_t>(8U - (t & 7U), stripe.end - t);
        asc_copy_ub2gm_align(dst + ep32_roce::FoldRow(Capacity, role, count, t), rows + 32U + (t - stripe.begin) * 64U,
                             run, 40U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, pitch, 64U);
        t += run;
    }
}

// At most four tokens per QP. The local partner needs the same weights
// and slot masks, so send the completed rows in the existing ticket slot.
template <class Layout, bool Receive>
__aicore__ inline void share_fold_stripe(DispatchContext& ctx, __ubuf__ Layout* ub, uint32_t role, uint32_t qp,
                                         uint32_t count, ep32_roce::Stripe stripe, uint64_t done)
{
    using L = typename Layout::layout_t;
    const uint32_t n = stripe.end - stripe.begin;
    auto* packet = reinterpret_cast<__ubuf__ uint8_t*>(&ub->workspace.phases);
    auto* rows = packet + 32U;
    if constexpr (Receive) {
        // The preceding ticket poll has already matched the frame epoch.
        auto* src = ctx.view.local_ptr() + ctx.window_offset + done + 32U;
        const uint32_t bytes = 32U + n * 64U;
        asc_copy_gm2ub_align(rows, src, 1U, bytes, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
        Sync<PIPE_MTE2, PIPE_MTE3>();
    } else {
        constexpr auto data = L::kData;
        constexpr uint32_t index = data.relayReadIndexWireOffset - data.headerWireOffset;
        auto* header = ub->buffers.sender.wire + data.headerWireOffset;
        Sync<PIPE_MTE2, PIPE_V>();
        asc_vf_call<StoreFoldRows<L::kNumLocalExperts, data.tokenStride / 4U, index / 4U, false, true>>(
            dim3(32U), reinterpret_cast<__ubuf__ const uint32_t*>(header), reinterpret_cast<__ubuf__ uint32_t*>(packet),
            uint32_t(ctx.view.rank) ^ (role << 3U), count, stripe.begin, n, uint64_t(ctx.magic));
        Sync<PIPE_V, PIPE_MTE3>();
        const uint32_t bytes = n == 1U ? 128U : 512U;
        auto* dst = ctx.view.peer_ptr(ctx.view.rank ^ 8U) + ctx.window_offset + done;
        asc_copy_ub2gm_align(dst, packet, 1U, bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
    }
    write_fold_stripe<Layout::kNumMaxTokensPerRank>(ctx.relay_read_index, rows, role, qp, count, stripe);
}

template <class Layout, bool Resident = false, bool Sparse = false, uint32_t Pitch = Layout::kTokenStride>
__aicore__ inline void save_ep32_folds(DispatchContext& ctx, __ubuf__ Layout* ub, uint64_t input, uint32_t role,
                                       uint32_t qp, uint32_t count, ep32_roce::Stripe stripe, uint64_t valid)
{
    if constexpr (Layout::kNumTopk == 8U) {
        using L = typename Layout::layout_t;
        constexpr auto data = L::kData;
        constexpr uint32_t cap = Layout::kNumMaxTokensPerRank;
        constexpr uint32_t index = data.relayReadIndexWireOffset - data.headerWireOffset;
        constexpr uint32_t meta = index + 64U;
        const uint32_t n = stripe.end - stripe.begin;
        if (!n && qp) return;
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(&ub->workspace.phases);
        auto* headers = Resident ? ub->buffers.sender.wire + data.headerWireOffset : scratch;
        auto* rows = scratch + (Resident ? 0U : n * meta);
        constexpr uint32_t step = Resident ? Pitch : meta;
        if constexpr (!Resident) {
            if (n) {
                auto* src = ctx.view.local_ptr() + ctx.window_offset + input +
                            uint64_t(stripe.begin) * data.tokenStride + data.headerWireOffset;
                asc_copy_gm2ub_align(headers, src, n, meta, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN,
                                     data.tokenStride, meta);
            }
        }
        // The inbound ticket is consumed by the caller. This event is local
        // to the reader and also orders scratch reuse on an empty QP0.
        Sync<PIPE_MTE2, PIPE_V>();
        const uint32_t threads = n > 28U ? 256U : n ? ((n + 3U) >> 2U) * 32U : 32U;
        asc_vf_call<StoreFoldRows<L::kNumLocalExperts, step / 4U, index / 4U, Sparse>>(
            dim3(threads), reinterpret_cast<__ubuf__ const uint32_t*>(headers),
            reinterpret_cast<__ubuf__ uint32_t*>(rows), uint32_t(ctx.view.rank) ^ (role << 3U), count, stripe.begin, n,
            valid);
        Sync<PIPE_V, PIPE_MTE3>();
        write_fold_stripe<cap>(ctx.relay_read_index, rows, role, qp, count, stripe);
        Sync<PIPE_MTE3, PIPE_MTE2>();
    }
}

// Each destination reuses the same immutable frame for all expert hits.
// The source rank and its peer already own the prepacked image.
template <class Layout>
__aicore__ inline void forward_frame(DispatchContext& ctx, __ubuf__ uint8_t* row, uint32_t source, uint32_t token)
{
    constexpr auto data = Layout::layout_t::kData;
    const auto* hdr = reinterpret_cast<__ubuf__ const uint32_t*>(row + data.headerWireOffset);
    const uint32_t rank = ctx.view.rank;
    const uint32_t targets = hdr[2] & (0xffffU << (rank & 16U));
    const uint64_t at = Layout::kFrames + uint64_t(ep32_roce::FrameRow(source, token)) * data.tokenStride;
    for (uint32_t bits = targets & ~(1U << rank); bits; bits &= bits - 1U)
        post_local_packet(ctx, __builtin_ctz(bits), at, row, data.tokenStride);
}

// The tag is on the last packet of a contiguous run in one ordered
// same-rank RoCE write. No other QP can release this run.
__aicore__ inline void await_direct_rows(__ubuf__ uint8_t* sample, __gm__ uint8_t* tail, uint32_t epoch)
{
    const auto* tag = reinterpret_cast<__ubuf__ uint32_t*>(sample);
    for (;;) {
        Sync<PIPE_MTE2, PIPE_S>();
        if (ep32_roce::CurrentStripe(tag[2], tag[4], epoch)) return;
        asc_copy_gm2ub_align(sample, tail, 1U, 32U, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN, 32U, 32U);
    }
}

template <class Layout>
__aicore__ inline void probe_forward_rows(DispatchContext& ctx, __ubuf__ uint8_t* sample, uint32_t localRow,
                                          uint32_t remoteRow, uint32_t limit, bool directory)
{
    constexpr auto plan = Layout::kPrepack;
    constexpr uint32_t stride = Layout::layout_t::kData.tokenStride;
    auto* base = ctx.view.local_ptr() + ctx.window_offset;
    if (localRow < ctx.num_tokens) {
        const auto producer = ep32_roce::Producers({localRow, localRow + 1U}, ctx.num_tokens, Layout::kPrepackWorkers);
        asc_copy_gm2ub_align(sample, base + plan.ready + producer.begin * 32U, 1U, 32U, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
    }
    if (!directory || remoteRow < limit) {
        const uint64_t pos = directory ? plan.rx + (remoteRow + 1U) * stride - 32U : plan.done;
        asc_copy_gm2ub_align(sample + 32U, base + pos, 1U, 32U, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN,
                             32U, 32U);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID4);
}

// Two independent cursors per AIV. The eight SQ owners still submit
// contiguous stripes, but expert fanout is balanced across all senders.
// A local row needs its quantizer ticket. A remote row needs its own
// ordered RoCE tail, never a ticket from a different QP.
template <class Layout>
__aicore__ inline void forward_token_streams(DispatchContext& ctx, __ubuf__ Layout* ub)
{
    using namespace ep32_roce;
    constexpr auto plan = Layout::kPrepack;
    constexpr uint32_t stride = Layout::layout_t::kData.tokenStride;
    constexpr uint32_t step = forwarders;
    const uint32_t lane = ctx.core.index < firstHelper ? ctx.core.index : ctx.core.index - firstHelper + step - helpers;
    constexpr auto uncached = asc_load_l2_cache_mode::NOTALLOC_CLEAN;
    auto* base = ctx.view.local_ptr() + ctx.window_offset;
    auto* slot = ub->buffers.sender.wire;
    auto* sample = slot + 2U * stride;
    auto* tag = reinterpret_cast<__ubuf__ const uint32_t*>(sample);
    // The eight local-fold owners join after publishing their mirrors.
    // Spread reads within each physical QP instead of walking the same
    // late offset through four successive QPs on a single AIV.
    const bool extra = ctx.core.index >= 48U;
    uint32_t a = extra ? ctx.num_tokens : lane, b = extra ? shortRows : lane;
    uint32_t firstB = b, limit = 0U, pitch = step;
    const uint32_t rank = ctx.view.rank;
    bool directory = false;
    probe_forward_rows<Layout>(ctx, sample, a, b, limit, directory);
    do {
        const bool haveLocal = a < ctx.num_tokens;
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID4);
        const bool left = haveLocal && tag[0] == ctx.magic && tag[1] == ~ctx.magic;
        const bool right = directory && b < limit && CurrentStripe(tag[10], tag[12], ctx.magic);
        if (!directory && tag[8] == ctx.magic && tag[10] == ~ctx.magic) {
            directory = true;
            const uint32_t peer = tag[9];
            if (Layout::SharedFrames(peer)) {
                const auto slice = Producer(peer, ctx.core.index % qps, qps);
                pitch = step / qps + 1U;
                b = firstB = slice.begin + (extra ? step / qps : lane / qps);
                limit = slice.end;
            }
        }
        if (left) {
            if (a != lane) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
            asc_copy_gm2ub_align(slot, base + plan.tx + a * stride, 1U, stride, 0U, 0U, false, uncached, stride,
                                 stride);
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        }
        if (right) {
            if (b != firstB) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
            asc_copy_gm2ub_align(slot + stride, base + plan.rx + b * stride, 1U, stride, 0U, 0U, false, uncached,
                                 stride, stride);
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID1);
        }
        // Both current probes have been consumed. Queue the next probe
        // behind payload DMA, before the scalar walk and outbound stores.
        const uint32_t nextA = left ? a + step : a;
        const uint32_t nextB = right ? b + pitch : b;
        if (nextA < ctx.num_tokens || !directory || nextB < limit) {
            probe_forward_rows<Layout>(ctx, sample, nextA, nextB, limit, directory);
        }
        if (left) {
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
            Sync<PIPE_S, PIPE_MTE3>();
            forward_frame<Layout>(ctx, slot, rank, a);
            a = nextA;
            if (a < ctx.num_tokens) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        }
        if (right) {
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID1);
            Sync<PIPE_S, PIPE_MTE3>();
            forward_frame<Layout>(ctx, slot + stride, rank ^ 16U, b);
            b = nextB;
            if (b < limit) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        }
    } while (a < ctx.num_tokens || !directory || b < limit);
    // The next phase reuses the entire wire buffer, including both final rows.
    Sync<PIPE_MTE3, PIPE_MTE2>();
}

template <class Layout>
__aicore__ inline void fanout_short_rows(DispatchContext& ctx, __ubuf__ uint8_t* wire, uint32_t source, uint32_t rows,
                                         uint32_t count)
{
    using L = typename Layout::layout_t;
    constexpr auto data = L::kData;
    constexpr uint32_t stride = data.tokenStride, experts = L::kNumLocalExperts;
    const uint32_t rank = ctx.view.rank;
    if (Layout::SharedFrames(count)) {
        for (uint32_t i = 0; i < rows; ++i) {
            auto* row = wire + i * stride;
            const auto* hdr = reinterpret_cast<__ubuf__ const uint32_t*>(row + data.headerWireOffset);
            forward_frame<Layout>(ctx, row, source, hdr[1]);
        }
        return;
    }
    for (uint32_t i = 0; i < rows; ++i) {
        auto* row = wire + i * stride;
        const auto* hdr = reinterpret_cast<__ubuf__ uint32_t*>(row + data.headerWireOffset);
        const auto* idx = reinterpret_cast<__ubuf__ uint32_t*>(row + data.relayReadIndexWireOffset);
        const uint32_t mask = hdr[6] & 255U, high = hdr[6] >> 8U;
        uint32_t slots = mask & ((rank & 16U) ? high : ~high), sent = 0U;
        for (; slots; slots &= slots - 1U) {
            const uint32_t earlier = (slots & (0U - slots)) - 1U;  // K positions before this hit
            const uint32_t entry = idx[2U * __builtin_popcount(mask & earlier)];
            const uint32_t expert = ep32_roce::RouteExpert(entry), peer = expert / experts;
            if (sent & (1U << peer)) continue;
            sent |= 1U << peer;
            const auto off =
                DispatchServerDedupDispatchOffset(data, source, peer, expert % experts, ep32_roce::RouteOrdinal(entry),
                                                  32U, experts, Layout::kNumMaxTokensPerRank);
            post_local_packet(ctx, peer, off, row, stride);
        }
    }
}

template <class Layout>
__aicore__ inline void mirror_frame_headers(DispatchContext& ctx, __ubuf__ Layout* ub, uint32_t role, uint32_t qp,
                                            uint32_t count, ep32_roce::Stripe stripe, uint64_t input, uint64_t image,
                                            uint64_t done)
{
    constexpr auto data = Layout::layout_t::kData;
    constexpr uint32_t header = data.headerWireOffset;
    constexpr uint32_t meta = data.relayReadIndexWireOffset - header + 64U;
    const uint32_t rows = stripe.end - stripe.begin;
    auto* wire = ub->buffers.sender.wire;
    auto* src = ctx.view.local_ptr() + ctx.window_offset + input;
    auto* dst = ctx.view.peer_ptr(ctx.view.rank ^ 8U) + ctx.window_offset;
    if (role == 0U) {
        const auto producers = ep32_roce::Producers(stripe, count, Layout::kPrepackWorkers);
        const uint32_t n = producers.end - producers.begin;
        const auto* words = reinterpret_cast<__ubuf__ const uint32_t*>(wire);
        uint32_t missing;
        do {
            Load(wire, ctx.view.local_ptr() + ctx.window_offset + Layout::kPrepack.ready + producers.begin * 32U,
                 n * 32U);
            Sync<PIPE_MTE2, PIPE_S>();
            missing = 0U;
            for (uint32_t i = 0; i < n; ++i) missing |= (words[i * 8U] ^ ctx.magic) | (words[i * 8U + 1U] ^ ~ctx.magic);
        } while (missing);
    } else {
        auto* tail = src + uint64_t(stripe.end) * data.tokenStride - 32U;
        asc_copy_gm2ub_align(wire, tail, 1U, 32U, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN, 32U, 32U);
        await_direct_rows(wire, tail, ctx.magic);
    }
    const uint64_t offset = uint64_t(stripe.begin) * data.tokenStride + header;
    auto* ticket = wire + (Layout::kSenderLanes - 1U) * data.tokenStride;
    auto* mark = reinterpret_cast<__ubuf__ uint32_t*>(ticket);
    asc_copy_gm2ub_align(wire + header, src + offset, rows, meta, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN,
                         data.tokenStride, meta);
    mark[0] = ctx.magic;
    mark[1] = count;
    mark[2] = ~ctx.magic;
    Sync<PIPE_MTE2, PIPE_MTE3>();
    asc_copy_ub2gm_align(dst + image + offset, wire + header, rows, meta, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                         data.tokenStride, meta);
    Sync<PIPE_S, PIPE_MTE3>();
    asc_sync_pipe(PIPE_MTE3);
    post_local_packet(ctx, ctx.view.rank ^ 8U, done, ticket, 32U);
    save_ep32_folds<Layout, true, false, meta>(ctx, ub, input, role, qp, count, stripe, ~0ULL);
}

// A stripe owner handles the entire fanout when either endpoint uses the
// ordinary schedule. The source length selects the packet format.
template <class Layout>
__aicore__ inline void short_fanout(DispatchContext& ctx, __ubuf__ Layout* ub, uint32_t role, uint32_t qp,
                                    uint32_t count, ep32_roce::Stripe stripe, uint64_t input, uint64_t image,
                                    uint64_t done, uint32_t early)
{
    using L = typename Layout::layout_t;
    constexpr auto data = L::kData;
    constexpr uint32_t stride = uint32_t(data.tokenStride);
    constexpr uint32_t header = data.headerWireOffset;
    constexpr uint32_t meta = data.relayReadIndexWireOffset - header + 64U;
    const uint32_t rank = ctx.view.rank, other = rank ^ 8U, source = rank ^ (role << 3U);
    auto* src = ctx.view.local_ptr() + ctx.window_offset + input;
    auto* dst = ctx.view.peer_ptr(other) + ctx.window_offset;
    auto* wire = ub->buffers.sender.wire;
    // Reserve a private ticket in the last wire lane. The mirror reads
    // headers only, so its completion does not depend on expert fanout.
    constexpr uint32_t window = Layout::kSenderLanes - 1U;
    auto* ticket = wire + window * stride;
    uint32_t first = stripe.begin;
    do {
        const uint32_t end = math::min<uint32_t>(first + window, stripe.end);
        const uint32_t rows = end - first;
        if (rows) {
            auto* start = src + uint64_t(first) * stride;
            if (early) {
                // Prefix and suffix share one UB window. Only the QP owner
                // observes completion. Poll the suffix while forwarding.
                const uint32_t bytes = early * stride;
                asc_copy_gm2ub_align(wire, start, 1U, bytes, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN,
                                     bytes, bytes);
                Sync<PIPE_MTE2, PIPE_S>();
                auto* tail = start + rows * stride - 32U;
                asc_copy_gm2ub_align(ticket, tail, 1U, 32U, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN, 32U,
                                     32U);
                Sync<PIPE_S, PIPE_MTE3>();
                fanout_short_rows<Layout>(ctx, wire, source, early, count);
                const auto* tag = reinterpret_cast<__ubuf__ uint32_t*>(ticket);
                for (;;) {
                    Sync<PIPE_MTE2, PIPE_S>();
                    if (ep32_roce::CurrentStripe(tag[2], tag[4], ctx.magic)) break;
                    asc_copy_gm2ub_align(ticket, tail, 1U, 32U, 0U, 0U, false, asc_load_l2_cache_mode::NOTALLOC_CLEAN,
                                         32U, 32U);
                }
            }
            const uint32_t bytes = (rows - early) * stride;
            asc_copy_gm2ub_align(wire + early * stride, start + early * stride, 1U, bytes, 0U, 0U, false,
                                 asc_load_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
            Sync<PIPE_MTE2, PIPE_S>();
        }
        if (rows && count <= 32U) {
            share_fold_stripe<Layout, false>(ctx, ub, role, qp, count, stripe, done);
            fanout_short_rows<Layout>(ctx, wire + early * stride, source, rows - early, count);
            Sync<PIPE_MTE3, PIPE_MTE2>();
            return;
        }
        // The suffix probe has retired. Use the spare lane to queue the
        // mirror ticket without stopping Scalar before expert fanout.
        if (end == stripe.end) {
            auto* mark = reinterpret_cast<__ubuf__ uint32_t*>(ticket);
            mark[0] = ctx.magic;
            mark[1] = count;
            mark[2] = ~ctx.magic;
        }
        Sync<PIPE_S, PIPE_MTE3>();
        if (rows)
            asc_copy_ub2gm_align(dst + image + first * stride + header, wire + header, rows, meta,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, stride, stride);
        fanout_short_rows<Layout>(ctx, wire + early * stride, source, rows - early, count);
        if (end == stripe.end) {
            if (rows) asc_sync_pipe(PIPE_MTE3);
            post_local_packet(ctx, other, done, ticket, 32U);
        }
        // Empty stripes publish the length too, with no expert or fold rows.
        if (!rows) {
            Sync<PIPE_MTE3, PIPE_MTE2>();
            break;
        }
        // The fold's V -> MTE3 -> MTE2 chain also retires all outbound
        // packet reads before the next window can overwrite these lanes.
        save_ep32_folds<Layout, true>(ctx, ub, input, role, qp, count, {first, end}, ~0ULL);
        first = end;
    } while (first < stripe.end);
}

template <class Layout>
__aicore__ inline void expand_ep32_stripes(DispatchContext& ctx, __ubuf__ Layout* ub)
{
    using L = typename Layout::layout_t;
    constexpr auto data = L::kData;
    constexpr auto plan = Layout::kPrepack;
    constexpr uint32_t qps = Layout::kEp32Qps, capacity = Layout::kNumMaxTokensPerRank;
    constexpr uint32_t stride = uint32_t(data.tokenStride), localExperts = uint32_t(L::kNumLocalExperts);
    const uint32_t rank = uint32_t(ctx.view.rank);
    auto* local = ctx.view.local_ptr() + ctx.window_offset;
    auto* wire = ub->buffers.sender.wire;
    auto* words = reinterpret_cast<__ubuf__ uint32_t*>(wire);
    constexpr uint32_t senders = Layout::kNumVecCores / 2U;
#ifdef DEEPEP_EP32_UDMA
    // The same SHMEM session already owns AIVs-32 UDMA queues for Combine.
    // Dispatch and Combine are separate kernels. Keep one writer per queue.
    ep32_roce::Fanout<Layout, DispatchContext> fanout{ctx, ub};
    constexpr uint32_t workers =
        decltype(fanout)::supported ? math::min<uint32_t>(senders, Layout::kNumVecCores - 32U) : senders;
#else
    constexpr uint32_t workers = senders;
#endif
    const uint32_t core = ctx.core.index;
    const bool frames = Layout::SharedFrames(ctx.num_tokens);
    if (frames && core < 40U) forward_token_streams(ctx, ub);
    // For shared sources the fold owners take the two primary stripes.
    // Only cores 8..15 may drive the remote long-stripe SQs on uneven inputs.
    const uint32_t first = core >= 48U       ? core - 48U
                           : core >= 40U     ? core - 40U + qps
                           : core < qps      ? core + 3U * qps
                           : core < 3U * qps ? core
                                             : 4U * qps;
    const uint32_t task0 = frames ? first : (core < workers ? core : 4U * qps);
    for (uint32_t task = task0; task < 4U * qps; task += frames ? 4U * qps : workers) {
        const uint32_t qp = task % qps, role = ep32_roce::ExpandRole(task);
        const bool mirror = (role & 1U) != 0U;
        const uint32_t host = role >> 1U, source = rank ^ (role << 3U);
        const uint64_t done = plan.mirrorDone + uint64_t(host * qps + qp) * 512U;
        const uint64_t image = plan.mirror + uint64_t(host) * capacity * stride;
        const uint64_t input = mirror ? image : (host ? plan.rx : plan.tx);
        uint32_t count = ctx.num_tokens;
        uint64_t valid = 0U;
        if (role) {
            const uint64_t at = mirror ? done : plan.done + uint64_t(qp) * 512U;
            // Short sources have one common route ticket on QP0. Long
            // sources retain independent per-QP directory completion.
            const bool joint = Layout::kPairCount && role == 2U && qp != 0U;
            for (;;) {
                asc_copy_gm2ub_align(wire, local + (joint ? plan.done : at), joint ? 2U : 1U, 32U, 0U, 0U, false,
                                     asc_load_l2_cache_mode::NOTALLOC_CLEAN, joint ? qp * 512U : 32U, 32U);
                Sync<PIPE_MTE2, PIPE_S>();
                if (joint && words[8] == ctx.magic && words[10] == ~ctx.magic) {
                    count = words[9];
                    break;
                }
                if (words[0] == ctx.magic && words[2] == ~ctx.magic && (!joint || Layout::DirectStripe(words[1]))) {
                    count = words[1];
                    break;
                }
            }
        }
        const bool direct = Layout::DirectStripe(count);
        if (frames && role == 2U && (core >= 40U) != direct) continue;
        const auto stripe = direct ? ep32_roce::Producer(count, qp, qps) : ep32_roce::Partition(count, qp);
        uint32_t early = 0U;
        if constexpr (Layout::kPairCount) {
            if (frames && !mirror && Layout::SharedFrames(count)) {
                if (host) expand_paired_counts<Layout>(ctx, ub, qp, count);
                mirror_frame_headers(ctx, ub, role, qp, count, stripe, input, image, done);
                if (!host) forward_token_streams(ctx, ub);
                continue;
            }
            if (role == 2U) {
#ifdef DEEPEP_EP32_UDMA
                // One strided probe covers both the midpoint and tail of
                // a single-window stripe. A ready tail keeps the one-load path.
                const uint32_t n = stripe.end - stripe.begin;
                const bool probe = direct && n;
                const uint32_t split = n < Layout::kSenderLanes ? n / 2U : 0U;
                const uint32_t pitch = split ? (n - split) * stride : 32U;
                auto* at = local + input + uint64_t(split ? stripe.begin + split : stripe.end) * stride - 32U;
                auto* sample = wire + Layout::kPairCountBytes;
                if (probe)
                    asc_copy_gm2ub_align(sample, at, split ? 2U : 1U, 32U, 0U, 0U, false,
                                         asc_load_l2_cache_mode::NOTALLOC_CLEAN, pitch, 32U);
#endif
                expand_paired_counts<Layout>(ctx, ub, qp, count);
#ifdef DEEPEP_EP32_UDMA
                if (probe) {
                    const auto* tag = reinterpret_cast<__ubuf__ uint32_t*>(sample);
                    for (;;) {
                        Sync<PIPE_MTE2, PIPE_S>();
                        if (split && ep32_roce::CurrentStripe(tag[10], tag[12], ctx.magic)) break;
                        if (ep32_roce::CurrentStripe(tag[2], tag[4], ctx.magic)) {
                            early = split;
                            break;
                        }
                        asc_copy_gm2ub_align(sample, at, split ? 2U : 1U, 32U, 0U, 0U, false,
                                             asc_load_l2_cache_mode::NOTALLOC_CLEAN, pitch, 32U);
                    }
                }
#endif
            }
        }
        if (direct) {
            if (mirror && count <= 32U && stripe.begin != stripe.end) {
                share_fold_stripe<Layout, true>(ctx, ub, role, qp, count, stripe, done);
                Sync<PIPE_MTE3, PIPE_MTE2>();
            } else if (mirror || stripe.begin == stripe.end) {
                save_ep32_folds<Layout>(ctx, ub, input, role, qp, count, stripe, ~0ULL);
            }
            if (!mirror) short_fanout<Layout>(ctx, ub, role, qp, count, stripe, input, image, done, early);
            continue;
        }
#ifdef DEEPEP_EP32_UDMA
        if constexpr (decltype(fanout)::supported) {
            // Source length arrives in the stripe marker, including uneven batches.
            if constexpr (Layout::kStreamPaired) {
                if (host && count >= 128U) {
                    fanout.Stream(role, source, qp, stripe, input, image, done);
                    save_ep32_folds<Layout>(ctx, ub, input, role, qp, count, stripe, ~0ULL);
                    continue;
                }
            }
            if (count >= 32U) {
                fanout.Expand(role, source, qp, stripe, input, image, done);
                save_ep32_folds<Layout>(ctx, ub, input, role, qp, count, stripe, ~0ULL);
                continue;
            }
        }
#endif
        if (mirror) valid = uint64_t(words[3]) | (uint64_t(words[4]) << 32U);
        save_ep32_folds<Layout, false, true>(ctx, ub, input, role, qp, count, stripe, mirror ? valid : ~0ULL);
        for (uint32_t start = stripe.begin; start < stripe.end; start += Layout::kSenderLanes) {
            const uint32_t batch = math::min<uint32_t>(Layout::kSenderLanes, stripe.end - start);
            if (mirror && !(valid & (((1ULL << batch) - 1ULL) << (start - stripe.begin)))) continue;
            asc_copy_gm2ub_align(wire, local + input + uint64_t(start) * stride, 1U, batch * stride, 0U, 0U, false,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, batch * stride, batch * stride);
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
            for (uint32_t i = 0; i < batch; ++i) {
                const uint32_t token = start + i;
                const uint64_t bit = 1ULL << (token - stripe.begin);
                if (mirror && !(valid & bit)) continue;
                auto* row = wire + i * stride;
                auto* hdr = reinterpret_cast<__ubuf__ uint32_t*>(row + data.headerWireOffset);
                auto* index = reinterpret_cast<__ubuf__ uint32_t*>(row + data.relayReadIndexWireOffset);
                const uint32_t groups = hdr[4], entries = hdr[5];
                uint32_t mask = hdr[6];
                if (!mirror && (groups & (1U << ((rank >> 3U) ^ 1U)))) {
                    const uint64_t dst = ctx.window_offset + image + uint64_t(token) * stride;
                    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
                    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
                    comm::Packet(ctx.view, rank ^ 8U, dst, row, stride, 7U, false);
                    valid |= bit;
                    // The next operation rewrites the original multi-expert header.
                    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
                    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
                }
                if (!(groups & (1U << (rank >> 3U)))) continue;
                reinterpret_cast<__ubuf__ float*>(row)[PacketReceiveLayout::kMarkerOffset / 4U] =
                    PacketReceiveLayout::kCompact;
                bool issued = false;
                for (uint32_t e = 0; e < entries; ++e) {
                    const uint32_t slot = uint32_t(__builtin_ctz(mask));
                    mask &= mask - 1U;
                    const uint32_t entry = index[2U * e], expert = ep32_roce::RouteExpert(entry);
                    const uint32_t peer = expert / localExperts;
                    if ((peer >> 3U) != (rank >> 3U)) continue;
                    const uint64_t dst = ctx.window_offset +
                                         DispatchServerDedupDispatchOffset(data, source, peer, expert % localExperts,
                                                                           ep32_roce::RouteOrdinal(entry),
                                                                           ctx.view.num_ranks, localExperts, capacity);
                    if (issued) {
                        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
                        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
                    }
                    hdr[2] = slot;
                    hdr[4] = peer;
                    index[1] = index[2U * e + 1U];
                    index[0] = 0U;
                    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
                    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
                    comm::Packet(ctx.view, peer, dst, row, stride, 7U, false);
                    issued = true;
                }
            }
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
        if (!mirror) {
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
            words[0] = ctx.magic;
            words[1] = count;
            words[2] = ~ctx.magic;
            words[3] = uint32_t(valid);
            words[4] = uint32_t(valid >> 32U);
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            comm::Packet(ctx.view, rank ^ 8U, ctx.window_offset + done, wire, 32U, 7U, false);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
    }
#ifdef DEEPEP_EP32_UDMA
    fanout.Drain();
#endif
}

template <class Layout, class XType>
__aicore__ inline void sender_send_without_dedup(DispatchContext& ctx, __ubuf__ Layout* ub, SenderPhaseState& st)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t sendCores_ = uint32_t(Layout::kNumVecCores / 2U);
    constexpr uint32_t k_ = Layout::kNumTopk;
    constexpr uint32_t Group = Layout::kNumRanksPerGroup;
    constexpr uint32_t localExperts_ = uint32_t(layout_t::kNumLocalExperts);
    const uint32_t num_tokens_ = ctx.num_tokens;

    const uint32_t total = num_tokens_ * k_, core = ctx.core.index, base = total / sendCores_;
    const uint32_t remainder = total % sendCores_, begin = core * base + (core < remainder ? core : remainder);
    const uint32_t count = base + (core < remainder ? 1U : 0U), serverNum = ctx.view.num_ranks / Group;
    if (serverNum < 16U) {
        for (uint32_t i = begin; i < begin + count; ++i) {
            const uint32_t expert = uint32_t(ub->workspace.routes[i]);
            sender_send_packet<Layout, XType>(ctx, ub, st, i / k_, i % k_, expert,
                                              sender_get_expert_count(ub, expert, i), 0U);
        }
        return;
    }
    const uint32_t expertsPerServer = localExperts_ * Group, ownServer = ctx.view.rank / Group;
    for (uint32_t step = 0; step < serverNum; ++step) {
        const uint32_t server = EpServerOrder::ServerDedupDispatchDirectOrder(serverNum, ownServer, step);
        const uint32_t firstExpert = server * expertsPerServer;
        for (uint32_t i = begin; i < begin + count; ++i) {
            const uint32_t expert = uint32_t(ub->workspace.routes[i]);
            if (expert < firstExpert || expert >= firstExpert + expertsPerServer) continue;
            sender_send_packet<Layout, XType>(ctx, ub, st, i / k_, i % k_, expert,
                                              sender_get_expert_count(ub, expert, i), 0U);
        }
    }
}

template <class Layout, class XType>
__aicore__ inline void send_stage(DispatchContext& ctx, __ubuf__ Layout* ub, SenderPhaseState& st)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t sendCores_ = uint32_t(Layout::kNumVecCores / 2U);
    constexpr uint32_t Group = Layout::kNumRanksPerGroup;
    constexpr uint32_t k_ = Layout::kNumTopk;
    constexpr bool enableDedup_ = Layout::kDedupMode;
    constexpr uint32_t h_ = Layout::kNumHiddenElems;
    constexpr EpServerDedupDataLayout data_ = layout_t::kData;
    constexpr uint32_t lanes_ = uint32_t(Layout::kSenderLanes);
    const TransportView& view_ = ctx.view;
    profile::DeviceProfile* profile = ctx.profile;

    const uint32_t tokens = ctx.num_tokens;
    if constexpr (Layout::kEp32RankPrepack) {
        if (ctx.core.index < Layout::kEp32Qps) {
            st.out = ub->buffers.sender.wire;
            st.rdma_workspace = ub->buffers.sender.rdma_ws;
            st.has_scratch = true;
            st.input[1] = ub->buffers.sender.hidden[1];
            send_ep32_stripe<Layout>(ctx, st);
            return;
        }
        const uint32_t worker = ep32_roce::PrepackWorker(ctx.core.index, Layout::kPrepackWorkers);
        const auto rows = Layout::kStreamPaired && tokens >= 128U && !Layout::DirectStripe(tokens)
                              ? ep32_roce::Quantizer(tokens, worker)
                              : ep32_roce::Producer(tokens, worker, Layout::kPrepackWorkers);
        st.start = rows.begin;
        st.count = rows.end - rows.begin;
        if (!st.count) return;
    } else {
        const uint32_t index = ctx.core.index, base = tokens / sendCores_, remainder = tokens % sendCores_;
        st.count = base + (index < remainder ? 1U : 0U);
        st.start = index * base + (index < remainder ? index : remainder);
    }
    st.work_count = st.count;
    st.full_mesh_first_hop = Group == kNumRanksPerHost && view_.is_rdma();
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    st.packet_profile = profile;
    st.rdma_batch.SetProfile(profile);
#endif
    if (profile && profile->Enabled()) {
        const uint32_t routes = ctx.num_tokens * k_;
        profile->Value<43>(enableDedup_ ? st.count * k_ :  // w43: send_route_count
                               routes / sendCores_ + (ctx.core.index < routes % sendCores_ ? 1U : 0U));
    }
    if constexpr (!Layout::kEp32RankPrepack) {
        if (!LlSenderHasWork(enableDedup_, st.work_count, ctx.num_tokens * k_, ctx.core.index)) return;
    }
    // The count image at UB0 remains owned by MTE3 until count retirement.
    if (view_.is_rdma()) st.rdma_batch.SetCountRetirement(&ctx.retirement);
    st.input[0] = ub->buffers.sender.hidden[0];
    st.input[1] = ub->buffers.sender.hidden[1];
    if (view_.is_rdma()) {
        st.rdma_workspace = ub->buffers.sender.rdma_ws;
        st.rdma_batch.SetWorkspace(st.rdma_workspace);
        if constexpr (!Layout::kEp32RankPrepack) st.rdma_batch.Init(view_, uint32_t(data_.tokenStride));
    }
    st.out = ub->buffers.sender.wire;
    st.has_scratch = true;
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (st.packet_profile) st.packet_profile->SendLanes(lanes_);
#endif
    // Count and sender scratch alias, but the route array lives outside the union.
    if (st.work_count && !ctx.routes_loaded)
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->workspace.routes),
                             reinterpret_cast<__gm__ uint8_t*>(ctx.expert_ids), 1U, ctx.num_tokens * k_ * 4U, 0U, 0U,
                             false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, ctx.num_tokens * k_ * 4U,
                             math::align(ctx.num_tokens * k_ * 4U, 32U));
    if (st.work_count)
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->workspace.phases.sender.route_weights),
                             reinterpret_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ float*>(ctx.expert_scales) +
                                                               uint64_t(st.start) * k_),
                             1U, st.work_count * k_ * 4U, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             st.work_count * k_ * 4U, math::align(st.work_count * k_ * 4U, 32U));
    if constexpr (Layout::kSmoothInt8Mode) {
        if (st.work_count)
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->workspace.phases.sender.smooth),
                                 reinterpret_cast<__gm__ uint8_t*>(ctx.input_scales), 1U, h_ * 4U, 0U, 0U, false,
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, h_ * 4U, math::align(h_ * 4U, 32U));
    }
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if constexpr (Layout::kEp32RankPrepack) {
        sender_ep32_rank_prepack<Layout, XType>(ctx, ub, st);
    } else {
        for (uint32_t lane = 0; lane < lanes_; ++lane) {
            ub::FillPacketFlags(st.out + lane * data_.tokenStride, uint32_t(data_.blockCount));
            asc_sync_notify(PIPE_MTE3, PIPE_V, event_t(lane));
        }
        asc_sync_pipe(PIPE_V);
        if (profile) profile->Mark<38>();  // w38: send_buffers_routes_ready
        if (enableDedup_)
            sender_send_with_dedup<Layout, XType>(ctx, ub, st);
        else
            sender_send_without_dedup<Layout, XType>(ctx, ub, st);
        st.rdma_batch.SubmitPending();
        if (profile) profile->Mark<39>();  // w39: send_packets_issue_end
        SenderInputOperations<Layout, XType> operations{ctx, ub, st};
        st.input_reuse.finish(operations);
        st.rdma_batch.Flush();
        for (uint32_t lane = 0; lane < lanes_; ++lane) asc_sync_wait(PIPE_MTE3, PIPE_V, event_t(lane));
    }
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    if (enableDedup_ && st.work_count)
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ uint32_t*>(ctx.source_mask) + st.start),
            reinterpret_cast<__ubuf__ uint8_t*>(ub->workspace.phases.sender.source_masks), 1U, st.work_count * 4U,
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, st.work_count * 4U, math::align(st.work_count * 4U, 32U));
    if (st.work_count)
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ float*>(ctx.source_weights) +
                                              uint64_t(st.start) * k_),
            reinterpret_cast<__ubuf__ uint8_t*>(enableDedup_ ? ub->workspace.phases.sender.source_weights
                                                             : ub->workspace.phases.sender.route_weights),
            1U, st.work_count * k_ * 4U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, st.work_count * k_ * 4U,
            math::align(st.work_count * k_ * 4U, 32U));
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    if (profile) profile->Mark<40>();  // w40: send_metadata_end_after_MTE3_S
}

// -------------------------------------------------------------------------------
// Receiver phase. Task tables and probe buffers come from the UB map.
// -------------------------------------------------------------------------------
struct ReceiverPhaseState {
    ServerDedupReceiveTasks tasks;
    uint32_t receiver = 0U, lanes = 0U;
    uint32_t frameMode = 0U, bank = 0U, prefetched = 0U;
    bool inlineMap = false;
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    __ubuf__ uint32_t* trace = nullptr;
    bool trace_enabled = false;
    uint32_t trace_capacity = 0U, trace_ready = 0U, trace_processed = 0U, trace_batches = 0U;
    uint32_t first_hop_tokens = 0U, relay_members = 0U, relay_distinct_ranks = 0U;
#endif
};

struct ReceiverProbeResult {
    uint32_t readyMask = 0U, keepFlagsMask = 0U;
};

template <class Layout>
__aicore__ inline __gm__ uint8_t* receiver_slot(DispatchContext& ctx, __ubuf__ Layout* ub, ReceiverPhaseState& st,
                                                uint32_t j)
{
    using layout_t = typename Layout::layout_t;
    constexpr EpServerDedupDataLayout data_ = layout_t::kData;
    const uint32_t position = st.tasks.get_position(j);
    if constexpr (Layout::kSharedFrames) {
        if (ep32_roce::IsFrame(position)) {
            const uint32_t source = (position >> 10U) & 31U, token = (position >> 3U) & 127U;
            const uint32_t owner = source ^ uint32_t(ctx.view.rank);
            const uint64_t base = owner == 0U    ? Layout::kPrepack.tx
                                  : owner == 16U ? Layout::kPrepack.rx
                                                 : Layout::kFrames;
            const uint32_t row = (owner & 15U) ? ep32_roce::FrameRow(source, token) : token;
            return ctx.view.local_ptr() + ctx.window_offset + base + uint64_t(row) * data_.tokenStride;
        }
    }
    return ctx.view.local_ptr() + ctx.window_offset + data_.dispatchOffset + uint64_t(position) * data_.tokenStride;
}

// Reduce the two aligned fragments independently, then add in wire order.
// Each row's first sum word is also needed for indirect (shared) loads.
template <uint32_t Words>
__simd_vf__ inline void ReducePairedMarkers(__ubuf__ float* sums, __ubuf__ float* flags, uint32_t count)
{
    const auto full = asc_create_mask_b32(PAT_ALL);
    uint32_t tailWords = Words - 64U, first = 1U;
    const auto tail = asc_update_mask_b32(tailWords);
    const auto one = asc_update_mask_b32(first);
    for (uint32_t i = 0U; i < count; ++i) {
        vector_float a, b, lo, hi, total;
        asc_loadalign(a, flags + i * Words);
        asc_loadalign(b, flags + i * Words + 64U);
        asc_reduce_sum(lo, a, full);
        asc_reduce_sum(hi, b, tail);
        asc_add(total, lo, hi, one);
        asc_storealign(sums + 8U * i, total, one);
    }
}

template <class Layout>
__aicore__ inline void issue_probe(DispatchContext& ctx, __ubuf__ Layout* ub, ReceiverPhaseState& st, uint32_t start,
                                   uint32_t count)
{
    constexpr uint32_t blocks = Layout::layout_t::kData.blockCount;
    auto& p = ub->buffers.receiver.probe;
    auto* snapshot = p.snapshot + st.bank;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t j = st.tasks.get_pending_index(start + i);
        snapshot[i] = j;
        ReadServerDedupFlags(receiver_slot(ctx, ub, st, j), blocks, p.flags + i * blocks * 8U, ctx.view.is_rdma());
    }
}

template <class Layout>
__aicore__ inline void prefetch_probe(DispatchContext& ctx, __ubuf__ Layout* ub, ReceiverPhaseState& st, uint32_t& scan)
{
    constexpr uint32_t window = Layout::layout_t::kNumProbeBatch / 2U;
    const uint32_t pending = st.tasks.get_pending_count();
    if (!pending) return;
    if (scan >= pending) scan = 0U;
    st.bank ^= window;
    st.prefetched = math::min<uint32_t>(window, pending - scan);
    issue_probe(ctx, ub, st, scan, st.prefetched);
}

template <class Layout>
__aicore__ inline ReceiverProbeResult receiver_probe(DispatchContext& ctx, __ubuf__ Layout* ub, ReceiverPhaseState& st,
                                                     uint32_t start, uint32_t count)
{
    constexpr auto data_ = Layout::layout_t::kData;
    constexpr uint32_t blocks = data_.blockCount;
    auto* flags_ = ub->buffers.receiver.probe.flags;
    auto* sums_ = ub->buffers.receiver.probe.sums;
    if (!st.prefetched) issue_probe(ctx, ub, st, start, count);
    st.prefetched = 0U;
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (st.frameMode != ep32_roce::frameTag) {
        if constexpr (Layout::kStreamPaired && data_.blockCount > 8U && data_.blockCount <= 16U)
            ReducePairedMarkers<data_.blockCount * 8U>(sums_, flags_, count);
        else
            ub::SumPacketFlags(sums_, flags_, count, blocks * 8U);
    }
#ifdef DEEPEP_EP32_UDMA
    if constexpr (Layout::kStreamPaired) {
        if (st.frameMode) {
            const bool mixed = st.frameMode == ep32_roce::mixedTag;
            if (mixed) {
                // Only mixed probes read legacy sums and the Scalar snapshot.
                asc_sync_pipe(PIPE_V);
                Sync<PIPE_S, PIPE_V>();
            }
            asc_vf_call<ep32_roce::ProbeImages<blocks>>(
                dim3(32), reinterpret_cast<__ubuf__ uint32_t*>(flags_), sums_, ub->workspace.phases.receiver.task_pos,
                ub->buffers.receiver.probe.snapshot + st.bank, count, ctx.magic, mixed);
        } else if (count == 1U) {
            // Only slot zero can be ready. Keep the sum for alias loads.
            Sync<PIPE_V, PIPE_S>();
            const float value = sums_[0];
            const bool shared = value == float(blocks * 8U) + 0.5f || value < 0.0f;
            const bool ready = shared || value == float(blocks * 8U);
            if (ready) reinterpret_cast<__ubuf__ uint32_t*>(sums_)[3] = 0U;
            return {uint32_t(ready), uint32_t(shared)};
        } else {
            asc_sync_pipe(PIPE_V);
            asc_vf_call<ep32_roce::ReadyRows>(dim3(32), sums_, count, blocks);
        }
    }
#endif
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    ReceiverProbeResult result;
    if constexpr (Layout::kStreamPaired) {
        const auto* masks = reinterpret_cast<__ubuf__ uint32_t*>(sums_);
        result.readyMask = masks[1];
        result.keepFlagsMask = masks[2];
        return result;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const auto state = PacketReceiveLayout::Decode(sums_[i * 8U], blocks);
        if (state != PacketReceiveLayout::State::Pending) result.readyMask |= 1U << i;
        if (state == PacketReceiveLayout::State::KeepFlags) result.keepFlagsMask |= 1U << i;
    }
    return result;
}

template <class Layout>
__aicore__ inline void receiver_issue_load(DispatchContext& ctx, __ubuf__ Layout* ub, ReceiverPhaseState& st,
                                           uint32_t j, uint32_t lane, bool keepFlags, uint32_t probe)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t laneStride_ = uint32_t(Layout::kLaneStride);
    constexpr EpServerDedupDataLayout data_ = layout_t::kData;
    __ubuf__ uint8_t* const laneBytes_ = ub->buffers.receiver.wire;

    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(lane));
    auto* wire = laneBytes_ + lane * laneStride_;
    auto* slot = receiver_slot(ctx, ub, st, j);
    if constexpr (Layout::kStreamPaired) {
        const float mark = ub->buffers.receiver.probe.sums[probe * 8U];
        if (mark < 0.0f)
            slot = ctx.view.local_ptr() + ctx.window_offset + data_.dispatchOffset +
                   uint64_t((uint32_t(-mark) - 1U) >> 3U) * data_.tokenStride;
    }
    if (keepFlags && !Layout::kEp32RankPrepack)
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t*>(wire), slot, 1U, uint32_t(data_.tokenStride), 0U, 0U, false,
            (ctx.view.is_rdma() ? asc_load_l2_cache_mode::NOTALLOC_CLEAN : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM),
            static_cast<uint32_t>(data_.tokenStride), math::align(static_cast<uint32_t>(data_.tokenStride), 32U));
    else
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t*>(wire), slot, uint32_t(data_.blockCount), 480U, 0U, 0U, false,
            (ctx.view.is_rdma() ? asc_load_l2_cache_mode::NOTALLOC_CLEAN : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM),
            512U, 480U);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, event_t(lane));
    asc_sync_notify(PIPE_MTE2, PIPE_S, event_t(lane));
    if constexpr (Layout::kStreamPaired) {
        // The destination row is known before Scalar decodes its routing metadata.
        if (ctx.num_tokens <= 32U) {
            const uint32_t row = st.tasks.get_begin() + j * st.tasks.get_stride();
            constexpr uint32_t bytes = Layout::kNumHiddenElems;
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, event_t(lane));
            asc_copy_ub2gm_align(ctx.expand_x + uint64_t(row) * bytes, wire, 1U, bytes,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, bytes);
        }
    }
}

#ifdef DEEPEP_LL_REFERENCE_PROFILE
__aicore__ inline void receiver_record_ready(ReceiverPhaseState& st, uint32_t mask, uint32_t count,
                                             __ubuf__ uint32_t* snapshot)
{
    ++st.trace_batches;
    for (uint32_t i = 0; i < count; ++i)
        if (mask & (1U << i)) {
            const uint32_t j = snapshot[i];
            ++st.trace_ready;
            if (j < st.trace_capacity) {
                st.trace[j * 8U] = st.trace_ready;
                st.trace[j * 8U + 1U] = st.trace_batches;
            }
        }
}
#endif

#ifdef DEEPEP_LL_REFERENCE_PROFILE
template <class Layout>
__aicore__ inline void receiver_record_processed(DispatchContext& ctx, __ubuf__ Layout* ub, ReceiverPhaseState& st,
                                                 uint32_t j, __ubuf__ uint8_t* wire, uint32_t headerOffset,
                                                 bool keepFlags)
{
    using layout_t = typename Layout::layout_t;
    constexpr EpServerDedupDataLayout data_ = layout_t::kData;
    if (st.trace_enabled) ++st.trace_processed;
    if (!st.trace_enabled || j >= st.trace_capacity) return;
    auto* record = st.trace + j * 8U;
    auto* header = reinterpret_cast<__ubuf__ uint32_t*>(wire + headerOffset);
    const uint32_t role = header[3U],
                   members =
                       role == uint32_t(EpServerDedupTokenType::FirstHop)
                           ? reinterpret_cast<__ubuf__ uint32_t*>(
                                 wire + (keepFlags ? data_.relayReadIndexWireOffset : data_.readIndexPayloadOffset))[0U]
                           : 0U;
    record[2U] = st.trace_processed;
    record[3U] = header[0U];
    record[4U] = header[1U];
    record[5U] = header[2U];
    record[6U] = role | (members << 8U);
    record[7U] = st.tasks.get_position(j);
}
#endif

template <class Layout>
__aicore__ inline void receiver_consume_loaded(DispatchContext& ctx, __ubuf__ Layout* ub, ReceiverPhaseState& st,
                                               uint32_t j, uint32_t lane, bool keepFlags, uint32_t probe = 0U)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t k_ = Layout::kNumTopk;
    constexpr bool wireFp8_ = Layout::kPrequantizedMode || Layout::kSmoothInt8Mode;
    constexpr uint32_t hiddenBytes_ = wireFp8_ ? Layout::kNumHiddenElems : 2U * Layout::kNumHiddenElems;
    constexpr uint32_t laneStride_ = uint32_t(Layout::kLaneStride);
    constexpr bool dedupMode_ = Layout::kDedupMode;
    constexpr EpServerDedupDataLayout data_ = layout_t::kData;
    __ubuf__ uint8_t* const laneBytes_ = ub->buffers.receiver.wire;
    __gm__ uint8_t* const expandX_ = ctx.expand_x;
    __gm__ uint8_t* const dynamicScales_ = ctx.dynamic_scales;
    __gm__ uint32_t* const tokenType_ = reinterpret_cast<__gm__ uint32_t*>(ctx.token_type);
    __gm__ uint32_t* const destinationIndex_ = reinterpret_cast<__gm__ uint32_t*>(ctx.destination_index);
    __gm__ uint32_t* const relayReadIndex_ = reinterpret_cast<__gm__ uint32_t*>(ctx.relay_read_index);

    asc_sync_wait(PIPE_MTE2, PIPE_S, event_t(lane));
    auto* wire = laneBytes_ + lane * laneStride_;
    const uint32_t row = st.tasks.get_begin() + j * st.tasks.get_stride();
    const bool sharedRow = Layout::kEp32RankPrepack && keepFlags;
    if constexpr (Layout::kEp32RankPrepack) keepFlags = false;  // MTE2 already stripped the flags.
    const uint32_t headerOffset = uint32_t(keepFlags ? data_.headerWireOffset : data_.headerPayloadOffset);
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    receiver_record_processed(ctx, ub, st, j, wire, headerOffset, keepFlags);
#endif
    if (!dedupMode_ && !keepFlags) {
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, event_t(lane));
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(expandX_ + uint64_t(row) * hiddenBytes_),
                             reinterpret_cast<__ubuf__ uint8_t*>(wire), 1U, hiddenBytes_,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, hiddenBytes_,
                             math::align(hiddenBytes_, 32U));
        if (wireFp8_)
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(dynamicScales_ + uint64_t(row) * data_.scaleBytes),
                                 reinterpret_cast<__ubuf__ uint8_t*>(wire + data_.quantCount), 1U,
                                 uint32_t(data_.scaleBytes), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 static_cast<uint32_t>(data_.scaleBytes),
                                 math::align(static_cast<uint32_t>(data_.scaleBytes), 32U));
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(destinationIndex_ + uint64_t(row) * 3U),
                             reinterpret_cast<__ubuf__ uint8_t*>(wire + headerOffset), 1U, 12U,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 12U, 32U);
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event_t(lane));
        return;
    }
    auto* type = reinterpret_cast<__ubuf__ uint32_t*>(wire + data_.tokenStride);
    auto* destination = reinterpret_cast<__ubuf__ uint32_t*>(wire + data_.tokenStride + 32U);
    ServerDedupPacketTail tail(wire, headerOffset,
                               uint32_t(keepFlags ? data_.relayReadIndexWireOffset : data_.readIndexPayloadOffset));
    bool firstHop = false;
    // Repeated destinations carry only a local reference to the leader.
    // Clearing the leader's flags leaves the stripped payload immutable
    // until the bank is retired. No payload copy or cross-core wait.
    uint32_t followers = 0U;
    // The first 256 words clear packet flags. Each live lane has a
    // separate 32-byte-aligned immutable marker for every follower.
    auto* alias = reinterpret_cast<__ubuf__ float*>(ub->workspace.routes) + 256U + lane * 64U;
    if (sharedRow) {
        auto* header = tail.get_header_ptr();
        const uint32_t position = st.tasks.get_position(j);
        type[0] = uint32_t(EpServerDedupTokenType::Direct);
        destination[0] = header[0];
        destination[1] = header[1];
        if constexpr (Layout::kStreamPaired) {
            const float mark = ub->buffers.receiver.probe.sums[probe * 8U];
            if (ep32_roce::IsFrame(position)) {
                destination[2] = position & 7U;
            } else if (mark < 0.0f) {
                destination[2] = (uint32_t(-mark) - 1U) & 7U;
            } else {
                const uint32_t slots = ep32_roce::RankSlots(header[2], header[6], uint32_t(ctx.view.rank));
                destination[2] = uint32_t(__builtin_ctz(slots));
                followers = slots & (slots - 1U);
                for (uint32_t bits = followers; bits; bits &= bits - 1U) {
                    const uint32_t k = __builtin_ctz(bits);
                    alias[8U * k] = -float((position << 3U) + k + 1U);
                }
            }
        } else {
            destination[2] =
                ep32_roce::SharedSlot(tail.get_read_index_ptr(), header[6], position, Layout::kNumMaxTokensPerRank,
                                      layout_t::kNumLocalExperts, uint32_t(ctx.view.rank));
        }
    } else if (dedupMode_)
        firstHop = BuildServerDedupMetadata(type, destination, tail, st.tasks.get_position(j),
                                            Layout::kNumMaxTokensPerRank, uint32_t(layout_t::kNumLocalExperts),
                                            uint32_t(ctx.view.rank)) == uint32_t(EpServerDedupTokenType::FirstHop);
    else
        for (uint32_t i = 0; i < 3U; ++i) destination[i] = tail.get_header_ptr()[i];
    if (firstHop) {
        PrepareServerDedupForward(tail);
        reinterpret_cast<__ubuf__ float*>(wire)[PacketReceiveLayout::kMarkerOffset / 4U] =
            PacketReceiveLayout::kCompact;
    }
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    const bool activationIssued = Layout::kStreamPaired && ctx.num_tokens <= 32U;
    if (!activationIssued) asc_sync_wait(PIPE_MTE2, PIPE_MTE3, event_t(lane));
    if constexpr (Layout::kStreamPaired) {
        for (; followers; followers &= followers - 1U) {
            const uint32_t k = __builtin_ctz(followers);
            const uint32_t ordinal = __builtin_popcount(tail.get_header_ptr()[6] & ((1U << k) - 1U));
            const uint32_t entry = tail.get_read_index_ptr()[2U * ordinal];
            const auto offset = DispatchServerDedupDispatchOffset(
                data_, destination[0], ctx.view.rank, (entry & 65535U) % layout_t::kNumLocalExperts, entry >> 16U, 32U,
                layout_t::kNumLocalExperts, Layout::kNumMaxTokensPerRank);
            asc_copy_ub2gm_align(ctx.view.local_ptr() + ctx.window_offset + offset + 480U,
                                 reinterpret_cast<__ubuf__ uint8_t*>(alias + 8U * k), 1U, 4U,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, 4U, 32U);
        }
    }
    if (keepFlags) {
        WriteServerDedupPayloadRange(expandX_ + uint64_t(row) * hiddenBytes_, wire, 0U, hiddenBytes_);
        if (wireFp8_)
            WriteServerDedupPayloadRange(dynamicScales_ + uint64_t(row) * data_.scaleBytes, wire,
                                         uint32_t(data_.quantCount), uint32_t(data_.scaleBytes));
    } else {
        if (!activationIssued)
            asc_copy_ub2gm_align(expandX_ + uint64_t(row) * hiddenBytes_, reinterpret_cast<__ubuf__ uint8_t*>(wire), 1U,
                                 hiddenBytes_, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, hiddenBytes_,
                                 math::align(hiddenBytes_, 32U));
        if (wireFp8_)
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(dynamicScales_ + uint64_t(row) * data_.scaleBytes),
                                 reinterpret_cast<__ubuf__ uint8_t*>(wire + data_.quantCount), 1U,
                                 uint32_t(data_.scaleBytes), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 static_cast<uint32_t>(data_.scaleBytes),
                                 math::align(static_cast<uint32_t>(data_.scaleBytes), 32U));
    }
    if (dedupMode_)
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(tokenType_ + row),
                             reinterpret_cast<__ubuf__ uint8_t*>(type), 1U, 4U,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 4U, 32U);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(destinationIndex_ + uint64_t(row) * 3U),
                         reinterpret_cast<__ubuf__ uint8_t*>(destination), 1U, 12U,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 12U, 32U);
    if (firstHop) {
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(relayReadIndex_ + uint64_t(row) * k_ * 2U),
                             reinterpret_cast<__ubuf__ uint8_t*>(tail.get_read_index_ptr()), 1U, k_ * 8U,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, k_ * 8U, math::align(k_ * 8U, 32U));
        const uint32_t source = tail.get_header_ptr()[0U], ranks = uint32_t(ctx.view.num_ranks),
                       members = tail.get_read_index_ptr()[0U];
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        ++st.first_hop_tokens;
        st.relay_members += members;
        uint64_t seen[4]{};
        for (uint32_t i = 0; i < members; ++i) {
            const uint32_t peer = (tail.get_entry_ptr(i)[0U] & 0xffffU) / uint32_t(layout_t::kNumLocalExperts),
                           slot = peer >> 6U;
            const uint64_t bit = uint64_t(1) << (peer & 63U);
            if (slot < 4U && !(seen[slot] & bit)) {
                seen[slot] |= bit;
                ++st.relay_distinct_ranks;
            }
        }
#endif
        for (uint32_t i = 0; i < members; ++i) {
            const uint32_t index = tail.get_entry_ptr(i)[0U], expert = index & 0xffffU, q = index >> 16U;
            const uint32_t destinationRank = expert / uint32_t(layout_t::kNumLocalExperts);
            comm::Packet(ctx.view, destinationRank,
                         DispatchServerDedupDispatchOffset(
                             data_, source, destinationRank, expert % uint32_t(layout_t::kNumLocalExperts), q, ranks,
                             uint32_t(layout_t::kNumLocalExperts), Layout::kNumMaxTokensPerRank) +
                             ctx.window_offset,
                         wire, uint32_t(data_.tokenStride), lane);
        }
    }
    if constexpr (Layout::kStreamPaired) {
        // Aliases load only the leader payload, never its flags. Clear
        // just this row while the next lane is already loading.
        if (!ep32_roce::IsFrame(st.tasks.get_position(j)))
            asc_copy_ub2gm_align(receiver_slot(ctx, ub, st, j) + 480U,
                                 reinterpret_cast<__ubuf__ uint8_t*>(ub->workspace.routes), uint32_t(data_.blockCount),
                                 32U, asc_store_l2_cache_mode::NOTALLOC_CLEAN, 512U, 32U);
    }
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event_t(lane));
}

// Pure short rows have no followers or scalar header work. Hand the
// stripped frames straight to MTE3 and reuse lanes only after both stores.
template <class Layout>
__aicore__ inline void emit_frame_batch(DispatchContext& ctx, __ubuf__ Layout* ub, ReceiverPhaseState& st,
                                        __ubuf__ const uint32_t* order, __ubuf__ const uint32_t* snapshot, uint32_t end,
                                        uint32_t n, uint32_t* scan)
{
    constexpr auto data = Layout::layout_t::kData;
    constexpr uint32_t pitch = Layout::kLaneStride, bytes = Layout::kNumHiddenElems;
    constexpr auto normal = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    auto* base = ub->buffers.receiver.wire;
    for (uint32_t lane = 0; lane < n; ++lane) {
        const uint32_t j = snapshot[order[8U * (end - 1U - lane) + 3U]];
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(lane));
        asc_copy_gm2ub_align(base + lane * pitch, receiver_slot(ctx, ub, st, j), data.blockCount, 480U, 0U, 0U, false,
                             asc_load_l2_cache_mode::NOTALLOC_CLEAN, 512U, 480U);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if (scan) prefetch_probe(ctx, ub, st, *scan);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    for (uint32_t lane = 0; lane < n;) {
        const uint32_t index = end - lane - 1U;
        const uint32_t first = snapshot[order[8U * index + 3U]];
        uint32_t run = 1U;
        while (lane + run < n && snapshot[order[8U * (index - run) + 3U]] == first + run) ++run;
        const uint32_t row = st.tasks.get_begin() + first;
        auto* wire = base + lane * pitch;
        asc_copy_ub2gm_align(ctx.expand_x + row * bytes, wire, run, bytes, normal, bytes, pitch);
        asc_copy_ub2gm_align(ctx.dynamic_scales + row * data.scaleBytes, wire + data.quantCount, run, data.scaleBytes,
                             normal, data.scaleBytes, pitch);
        const uint32_t next = lane + run;
        for (; lane < next; ++lane) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event_t(lane));
    }
}

template <class Layout>
__aicore__ inline void receiver_clear_flags(DispatchContext& ctx, __ubuf__ Layout* ub, ReceiverPhaseState& st)
{
    using layout_t = typename Layout::layout_t;
    constexpr EpServerDedupDataLayout data_ = layout_t::kData;
    __ubuf__ float* const flags_ = ub->buffers.receiver.probe.flags;

    ub::FillWords(reinterpret_cast<__ubuf__ uint32_t*>(flags_), 0U, uint32_t(data_.blockCount) * 8U);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (uint32_t j = 0; j < st.tasks.get_count(); ++j)
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(receiver_slot(ctx, ub, st, j) + 480U),
                             reinterpret_cast<__ubuf__ uint8_t*>(flags_), uint32_t(data_.blockCount), 32U,
                             (ctx.view.is_rdma() ? asc_store_l2_cache_mode::NOTALLOC_CLEAN
                                                 : asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM),
                             512U, 32U);
}

#ifdef DEEPEP_LL_REFERENCE_PROFILE
template <class Layout>
__aicore__ inline void receiver_export_packet_trace(DispatchContext&, __ubuf__ Layout*, ReceiverPhaseState& st,
                                                    profile::DeviceProfile* profile)
{
    using layout_t = typename Layout::layout_t;
    if (!profile || !profile->Enabled()) return;
    profile->Detail(96U, st.trace_capacity);
    profile->Detail(97U, st.trace_capacity);
    profile->Detail(98U, st.tasks.get_count());
    profile->Detail(99U, st.trace_ready);
    profile->Detail(100U, st.trace_processed);
    profile->Detail(101U, st.lanes);
    profile->Detail(104U, st.tasks.get_begin());
    profile->Detail(105U, Layout::kNumMaxTokensPerRank);
    profile->Detail(106U, uint32_t(layout_t::kNumLocalExperts));
    profile->Detail(107U, st.tasks.get_count() > st.trace_capacity ? 1U : 0U);
    profile->Detail(102U, profile->Clock());
    if (st.trace_capacity) {
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(profile->PacketLogAddress()),
                             reinterpret_cast<__ubuf__ uint8_t*>(st.trace), 1U, st.trace_capacity * 32U,
                             asc_store_l2_cache_mode::NOTALLOC_CLEAN, st.trace_capacity * 32U,
                             math::align(st.trace_capacity * 32U, 32U));
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
    profile->Detail(103U, profile->Clock());
}
#endif

// Only the publishers scan counts. The relative prefix for each group
// and a generation-tagged total are sufficient for all row owners.
template <bool Poll>
__simt_vf__ __launch_bounds__(32) inline void ScanFourExperts(__ubuf__ uint32_t* relative, __ubuf__ int64_t* totals,
                                                              __ubuf__ uint32_t* ticket, uint32_t epoch,
                                                              bool inlineRows, __ubuf__ const uint32_t* inbox,
                                                              __ubuf__ uint32_t* pending)
{
    const uint32_t lane = threadIdx.x, i = lane * 4U;
    if constexpr (Poll) {
        const auto* flags = inbox + i * 8U;
        const uint32_t missing = asc_ballot((flags[0] & flags[8] & flags[16] & flags[24]) != 0x3f800000U);
        if (!lane) *pending = missing;
        if (missing) return;
    }
    // The source mode is repeated even in zero-count records. All four
    // experts therefore see the same set of shared-frame sources.
    using namespace ep32_roce;
    constexpr uint32_t step = Poll ? 8U : 1U;
    const auto* p = Poll ? inbox + i * step + 1U : relative + i;
    const uint32_t first = p[0], second = p[step], third = p[2U * step], last = p[3U * step];
    const uint32_t sources = asc_ballot(IsFrame(first | second | third | last));
    const uint32_t indexed = Poll ? asc_ballot(!IsFrame(first & second & third & last)) : 1U;
    const uint32_t limit = frameTag | inlineHits;
    const uint32_t denseBins =
        sources ? asc_ballot(first > limit || second > limit || third > limit || last > limit) : 0U;
    const uint32_t a = first & ~frameTag, b = a + (second & ~frameTag);
    const uint32_t c = b + (third & ~frameTag), d = c + (last & ~frameTag);
    uint32_t end = d;
#pragma unroll
    for (uint32_t hop = 1; hop < 32U; hop *= 2U) {
        const uint32_t prev = asc_shfl_up(end, hop, 32);
        if (lane >= hop) end += prev;
    }
    const uint32_t bias = end - d;
    relative[i] = a + bias;
    relative[i + 1U] = b + bias;
    relative[i + 2U] = c + bias;
    relative[i + 3U] = end;
    // The ordinal group ticket has room for five early output positions.
    if (inlineRows && !sources) {
        for (uint32_t row = bias; row < end && row < 5U; ++row) {
            const uint32_t j = (row >= a + bias) + (row >= b + bias) + (row >= c + bias);
            const uint32_t before = !j ? 0U : j == 1U ? a : j == 2U ? b : c;
            ticket[3U + row] = (i + j) | ((row - bias - before) << 7U);
        }
    }
    const uint32_t prior = asc_shfl_up(end, 8, 32);
    if ((lane & 7U) == 7U) totals[lane >> 3U] = end - (lane >= 8U ? prior : 0U);
    if (lane == 31U) {
        ticket[0] = epoch;
        ticket[1] = ~epoch;
        ticket[2] = end | (!sources ? 0U : !indexed ? frameTag : mixedTag);
        if (sources) ticket[3] = denseBins;
    }
}

__simd_vf__ inline void AddPrefixBase(__ubuf__ uint32_t* relative, uint32_t base)
{
    auto all = asc_create_mask_b32(PAT_ALL);
    for (uint32_t i = 0U; i < 128U; i += 64U) {
        vector_uint32_t v;
        asc_loadalign(v, relative + i);
        asc_storealign(relative + i, asc_add_scalar(v, base, all), all);
    }
}

// Each record owns a disjoint interval of the expert-major order.
// No per-row binary search, including when the same expert repeats in K.
template <uint32_t Local, uint32_t Capacity, class Task = uint32_t>
__simt_vf__ __launch_bounds__(128) inline void ExpandHits(__ubuf__ const uint32_t* inbox,
                                                          __ubuf__ const uint32_t* prefix,
                                                          __ubuf__ const uint32_t* masks, __ubuf__ Task* out,
                                                          uint32_t rank, uint32_t group, uint32_t first, uint32_t limit)
{
    using namespace ep32_roce;
    const uint32_t i = threadIdx.x, source = i & 31U;
    const uint32_t start = i ? prefix[i - 1U] : 0U, end = prefix[i];
    if (end <= first || start >= limit || end == start) return;
    const auto* record = inbox + i * 8U;
    uint32_t row = start;
    if (!IsFrame(record[1])) {
        const uint32_t bucket = ((source + rank) & 31U) * Local + group * 4U + i / 32U;
        for (row = start < first ? first : start; row < end && row < limit; ++row)
            out[row - first] = bucket * Capacity + row - start;
    } else if (end - start <= inlineHits) {
        const auto* entries = reinterpret_cast<__ubuf__ const uint16_t*>(record + 2U);
        for (row = start < first ? first : start; row < end && row < limit; ++row)
            out[row - first] = FrameTask(source, entries[row - start]);
    } else {
        for (uint32_t w = 0U; w < 32U && row < limit; ++w) {
            uint32_t bits = masks[i * 32U + w];
            for (; bits && row < limit; ++row, bits &= bits - 1U)
                if (row >= first) out[row - first] = FrameTask(source, w * 32U + __popc((bits & (0U - bits)) - 1U));
        }
    }
}

template <class Layout>
__aicore__ inline void publish_frame_rows(DispatchContext& ctx, __ubuf__ Layout* ub, uint32_t group)
{
    using namespace ep32_roce;
    using L = typename Layout::layout_t;
    auto& c = ub->workspace.phases.count;
    auto* inbox = reinterpret_cast<__ubuf__ uint32_t*>(c.work);
    // MTE2 can poll the group ticket in routes while the warp still
    // reads dense hits. Publishers have retired their sender lanes and
    // cannot load an activation until this same group releases its map.
    auto* masks = reinterpret_cast<__ubuf__ uint32_t*>(ub->buffers.sender.wire);
    auto* out = reinterpret_cast<__ubuf__ uint32_t*>(c.histogram);
    auto* base = ctx.view.local_ptr() + ctx.window_offset;
    constexpr uint32_t local = L::kNumLocalExperts;
    const uint32_t rows = c.sum_slot[2] & ~(frameTag | mixedTag);
    const uint32_t spill = c.sum_slot[3];
    if (spill) {
        for (uint32_t lanes = spill; lanes; lanes &= lanes - 1U) {
            const uint32_t i = __builtin_ctz(lanes) * 4U;
            for (uint32_t j = i; j < i + 4U; ++j) {
                if (inbox[j * 8U + 1U] <= (frameTag | inlineHits)) continue;
                const uint32_t index = (j & 31U) * local + group * 4U + (j >> 5U);
                Load(masks + j * 32U, base + Layout::kHitMasks + index * 128U, 128U);
            }
        }
        Sync<PIPE_MTE2, PIPE_V>();
    }
    if ((c.sum_slot[2] & frameTag) && rows <= inlineRows) {
        auto* compact = reinterpret_cast<__ubuf__ uint16_t*>(c.sum_snapshot + 8U);
        asc_vf_call<ExpandHits<local, Layout::kNumMaxTokensPerRank, uint16_t>>(
            dim3(128), inbox, c.dense, masks, compact, uint32_t(ctx.view.rank), group, 0U, rows);
        return;
    }
    constexpr uint32_t chunk = L::kNumRouteBytes / 4U;
    for (uint32_t first = 0; first < rows; first += chunk) {
        const uint32_t n = math::min<uint32_t>(chunk, rows - first);
        if (first) Sync<PIPE_MTE3, PIPE_V>();
        asc_vf_call<ExpandHits<local, Layout::kNumMaxTokensPerRank>>(dim3(128), inbox, c.dense, masks, out,
                                                                     uint32_t(ctx.view.rank), group, first, first + n);
        Sync<PIPE_V, PIPE_MTE3>();
        Store(base + Layout::kRowMap + group * Layout::kGroupBytes + first * 4U, out, n * 4U);
    }
}

template <class Layout>
__aicore__ inline void publish_count_group(DispatchContext& ctx, __ubuf__ Layout* ub, CountPhaseState& st,
                                           uint32_t group)
{
    using L = typename Layout::layout_t;
    constexpr uint32_t experts = Layout::kNumExperts;
    constexpr uint32_t stride = L::kNumLocalExperts * kEpServerDedupCountGmStride;
    auto& c = ub->workspace.phases.count;
    auto* inbox = reinterpret_cast<__ubuf__ uint32_t*>(c.work);
    // Within either host, physical records for an expert have a fixed
    // source pitch. The two hosts use different packing within that pitch.
    uint32_t pos[8];
#pragma unroll
    for (uint32_t i = 0; i < 8U; ++i)
        pos[i] = CountFrame(experts, 32U, L::kNumCountCores, ctx.view.rank, (i & 1U) * 16U, group * 4U + i / 2U, true)
                     .recordOffset;
    ctx.profile->Mark<24>();
    if (Layout::SharedFrames(ctx.num_tokens)) {
        uint32_t missing = ~0U;
        do {
// Four ballot bits cover one 16-source transfer. Keep all other
// records live in UB, including the inline hit lists.
#pragma unroll
            for (uint32_t i = 0; i < 8U; ++i) {
                if (missing & (15U << (4U * i))) {
                    Load(inbox + i * 128U, st.state_gm + pos[i], 32U, 16U, stride - 32U);
                }
            }
            Sync<PIPE_MTE2, PIPE_V>();
            asc_vf_call<ScanFourExperts<true>>(dim3(32), c.dense, c.expert_counts, c.sum_slot, ctx.magic,
                                               ctx.num_tokens <= 32U, inbox, c.scalar);
            Sync<PIPE_V, PIPE_S>();
            missing = c.scalar[0];
        } while (missing);
    } else {
        do {
#pragma unroll
            for (uint32_t i = 0; i < 8U; ++i) Load(inbox + i * 128U, st.state_gm + pos[i], 32U, 16U, stride - 32U);
            Sync<PIPE_MTE2, PIPE_V>();
            count_gather_sum_vf<true, true>(c.scalar, inbox, 128U, 0, c.dense);
            Sync<PIPE_V, PIPE_S>();
        } while (*reinterpret_cast<__ubuf__ float*>(c.scalar) != 128.0f);
        asc_vf_call<ScanFourExperts<false>>(dim3(32), c.dense, c.expert_counts, c.sum_slot, ctx.magic,
                                            ctx.num_tokens <= 32U, inbox, c.scalar);
        if constexpr (Layout::kSharedFrames) Sync<PIPE_V, PIPE_S>();
    }
    ctx.profile->Mark<25>();
    auto* ticket = c.sum_slot;
    auto* release = st.recv_cnt_workspace_gm + L::kCountLayout.prefixStride + group * 32U;
    uint32_t bytes = 32U;
    if constexpr (Layout::kSharedFrames) {
        if (Layout::SharedFrames(ctx.num_tokens))
            release = st.recv_cnt_workspace_gm + Layout::kGroupTickets + group * 512U;
        const uint32_t mode = ticket[2] & (ep32_roce::frameTag | ep32_roce::mixedTag);
        Sync<PIPE_S, PIPE_MTE3>();
        if (mode) {
            // The relative prefix area is free. Publish the length before
            // expanding hits so no group waits for its predecessor's map.
            auto* lengths = st.recv_cnt_workspace_gm;
            if (mode == ep32_roce::frameTag && group + 1U < experts / 128U) Store(lengths + group * 512U, ticket, 32U);
            publish_frame_rows(ctx, ub, group);
            if (mode == ep32_roce::frameTag) {
                uint32_t begin = 0U;
                if (group) {
                    uint32_t missing;
                    do {
                        Load(c.ready, lengths, 32U, group, 480U);
                        Sync<PIPE_MTE2, PIPE_S>();
                        missing = begin = 0U;
                        for (uint32_t g = 0U; g < group; ++g) {
                            const auto* t = c.ready + 8U * g;
                            missing |= (t[0] ^ ctx.magic) | (t[1] ^ ~ctx.magic);
                            begin += t[2] & ~ep32_roce::frameTag;
                        }
                    } while (missing);
                    Sync<PIPE_S, PIPE_V>();
                    AddPrefixBase(c.dense, begin);
                    Sync<PIPE_V, PIPE_MTE3>();
                }
                Store(ctx.send_counts + group * 512U, c.dense, 512U);
                // Keep the length source immutable through DMA retirement.
                ticket = c.sum_snapshot;
                if ((c.sum_slot[2] & ~ep32_roce::frameTag) <= ep32_roce::inlineRows) bytes = 512U;
                ticket[0] = ctx.magic;
                ticket[1] = ~ctx.magic;
                ticket[2] = c.sum_slot[2];
                ticket[3] = begin;
                Sync<PIPE_S, PIPE_MTE3>();
            }
        } else
            Store(st.recv_cnt_workspace_gm + group * 512U, c.dense, 512U);
    } else {
        Sync<PIPE_V, PIPE_MTE3>();
        Store(st.recv_cnt_workspace_gm + group * 512U, c.dense, 512U);
    }
    // The compact ticket itself is the release. A separate map, when
    // present, must be visible before its 32-byte notification.
    if (bytes == 512U) {
        if (!group) Sync<PIPE_V, PIPE_MTE3>();
    } else
        asc_sync_pipe(PIPE_MTE3);
    Store(release, ticket, bytes);
    Fill(inbox, 0U, 128U * 8U);
    // Readers need the relative prefix, not the caller's per-expert totals.
    Store(ctx.expert_token_nums + group * 32U, c.expert_counts, 32U);
    Sync<PIPE_V, PIPE_MTE3>();
#pragma unroll
    for (uint32_t i = 0; i < 8U; ++i) Store(st.state_gm + pos[i], inbox, 32U, 16U, stride - 32U);
}

template <uint32_t Groups, uint32_t Capacity, uint32_t Stride>
__simt_vf__ __launch_bounds__(256) inline void MapRelativeRows(__ubuf__ const int32_t* prefix,
                                                               __ubuf__ const uint32_t* ends, __ubuf__ uint32_t* slots,
                                                               __ubuf__ uint32_t* pending, uint32_t rank,
                                                               uint32_t receiver, uint32_t n)
{
    for (uint32_t i = threadIdx.x; i < n; i += 256U) {
        const uint32_t row = receiver + i * Stride;
        uint32_t group = 0U;
#pragma unroll
        for (uint32_t j = 0U; j + 1U < Groups; ++j) group += row >= ends[j + 1U];
        const uint32_t local = row - ends[group];
        auto* scan = prefix + group * 128U;
        uint32_t record = 0U;
#pragma unroll
        for (uint32_t step = 64U; step; step >>= 1U)
            if (uint32_t(scan[record + step - 1U]) <= local) record += step;
        const uint32_t previous = record ? uint32_t(scan[record - 1U]) : 0U;
        const uint32_t region = ((record + rank) & 31U) * (4U * Groups) + group * 4U + record / 32U;
        slots[i] = region * Capacity + local - previous;
        pending[i] = i;
    }
}

__simt_vf__ __launch_bounds__(128) inline void GatherTaskRows(__ubuf__ uint32_t* positions, __ubuf__ uint32_t* pending,
                                                              __ubuf__ const uint32_t* padded, uint32_t n,
                                                              uint32_t start)
{
    for (uint32_t i = threadIdx.x; i < n; i += 128U) {
        positions[i] = padded[i * 8U];
        pending[i] = start + i;
    }
}

// MTE2 owns task_pos during a contiguous map load. UB offset zero is
// addressable, so keep the index-only kernel independent of the row map.
__simt_vf__ __launch_bounds__(128) inline void InitPendingRows(__ubuf__ uint32_t* pending, uint32_t n)
{
    for (uint32_t i = threadIdx.x; i < n; i += 128U) pending[i] = i;
}

// In a short-only group the Count task already carries the final triple.
// Materialize both metadata columns before waiting on any activation.
__simt_vf__ __launch_bounds__(64) inline void DecodeFrameRows(__ubuf__ const uint16_t* rows,
                                                              __ubuf__ uint32_t* positions, __ubuf__ uint32_t* pending,
                                                              __ubuf__ uint32_t* meta, uint32_t n)
{
    const uint32_t i = threadIdx.x;
    if (i >= n) return;
    const uint32_t task = rows[i];
    positions[i] = ep32_roce::frameTag | task;
    pending[i] = i;
    meta[8U * i] = task >> 10U;
    meta[8U * i + 1U] = (task >> 3U) & 127U;
    meta[8U * i + 2U] = task & 7U;
    meta[8U * (64U + i)] = uint32_t(EpServerDedupTokenType::Direct);
}

// Each publishing warp owns four experts. When all sources have shared
// images, divide each group's contiguous output among its AIVs. Mixed
// sources retain interleaved row ownership.
template <class Layout>
__aicore__ inline void receive_frame_rows(DispatchContext& ctx, __ubuf__ Layout* ub, ReceiverPhaseState& st,
                                          __gm__ uint8_t* workspace, __ubuf__ const uint32_t* acquired = nullptr)
{
    using namespace ep32_roce;
    using L = typename Layout::layout_t;
    constexpr uint32_t groups = Layout::kNumExperts / 128U;
    constexpr uint32_t mode = frameTag | mixedTag;
    const uint32_t group = st.receiver % groups;
    const uint32_t workers = Layout::SharedFrames(ctx.num_tokens) ? Layout::kNumVecCores : L::kNumRecvCores;
    auto* tickets = reinterpret_cast<__ubuf__ uint32_t*>(ub->workspace.routes);
    auto* ready = workspace + Layout::kGroupTickets;
    auto* maps = ctx.view.local_ptr() + ctx.window_offset + Layout::kRowMap;
    auto& rx = ub->workspace.phases.receiver;
    uint32_t ends[groups + 1U];
    if (!acquired) {
        ctx.profile->Mark<28>();
        do {
            Load(tickets, ready + group * 512U, 512U);
            Sync<PIPE_MTE2, PIPE_S>();
        } while (tickets[0] != ctx.magic || tickets[1] != ~ctx.magic);
        st.frameMode = tickets[2] & mode;
        if (st.frameMode == frameTag) {
            st.inlineMap = (tickets[2] & ~mode) <= inlineRows;
            ends[group] = tickets[3];
            ends[group + 1U] = tickets[3] + (tickets[2] & ~mode);
        } else {
            uint32_t missing;
            do {
                Load(tickets, ready, 32U, groups, 480U);
                Sync<PIPE_MTE2, PIPE_S>();
                missing = 0U;
                for (uint32_t g = 0; g < groups; ++g)
                    missing |= (tickets[8U * g] ^ ctx.magic) | (tickets[8U * g + 1U] ^ ~ctx.magic);
            } while (missing);
            acquired = tickets;
        }
        ctx.profile->Mark<29>();
    } else
        st.frameMode = mixedTag;
    if (st.frameMode == mixedTag) {
        ends[0] = 0U;
        for (uint32_t g = 0; g < groups; ++g) ends[g + 1U] = ends[g] + (acquired[8U * g + 2U] & ~mode);
        if (st.receiver < groups) {
            auto* dense = ub->workspace.phases.count.dense;
            if (group) {
                Sync<PIPE_S, PIPE_V>();
                AddPrefixBase(dense, ends[group]);
                Sync<PIPE_V, PIPE_MTE3>();
            }
            Store(ctx.send_counts + group * 512U, dense, 512U);
        }
    }
    if (st.receiver < groups) Sync<PIPE_MTE3, PIPE_S>();
    if (st.frameMode == frameTag) {
        const uint32_t lanes = (workers + groups - 1U - group) / groups;
        const auto slice = Producer(ends[group + 1U] - ends[group], st.receiver / groups, lanes);
        const uint32_t n = slice.end - slice.begin;
        st.tasks.bind(ends[group] + slice.begin, 1U, n, rx.task_pos, rx.pending_idx);
        if (n && st.inlineMap) {
            auto* meta = tickets + L::kNumRouteBytes / 8U;
            const auto* rows = reinterpret_cast<__ubuf__ const uint16_t*>(tickets + 8U);
            Sync<PIPE_S, PIPE_V>();
            asc_vf_call<DecodeFrameRows>(dim3(64), rows + slice.begin, rx.task_pos, rx.pending_idx, meta, n);
            Sync<PIPE_V, PIPE_MTE3>();
            const uint32_t first = st.tasks.get_begin();
            Store(ctx.destination_index + first * 12U, meta, 12U, n);
            Store(ctx.token_type + first * 4U, meta + 512U, 4U, n);
            Sync<PIPE_V, PIPE_S>();
        } else if (n) {
            Load(rx.task_pos, maps + group * Layout::kGroupBytes + slice.begin * 4U, n * 4U);
            asc_vf_call<InitPendingRows>(dim3(128), rx.pending_idx, n);
            Sync<PIPE_MTE2, PIPE_S>();
            Sync<PIPE_V, PIPE_S>();
        }
    } else {
        const uint32_t r = st.receiver;
        uint32_t n = 0U;
        constexpr uint32_t chunk = L::kNumRouteBytes / 32U;
        for (uint32_t g = 0; g < groups; ++g) {
            uint32_t row = r + n * workers;
            while (row < ends[g + 1U]) {
                const uint32_t count = math::min<uint32_t>(chunk, (ends[g + 1U] - 1U - row) / workers + 1U);
                if (n) Sync<PIPE_V, PIPE_MTE2>();
                Load(tickets, maps + g * Layout::kGroupBytes + (row - ends[g]) * 4U, 4U, count, workers * 4U - 4U);
                Sync<PIPE_MTE2, PIPE_V>();
                asc_vf_call<GatherTaskRows>(dim3(128), rx.task_pos + n, rx.pending_idx + n, tickets, count, n);
                row += count * workers;
                n += count;
            }
        }
        if (n) Sync<PIPE_V, PIPE_S>();
        st.tasks.bind(r, workers, n, rx.task_pos, rx.pending_idx);
    }
    ctx.profile->Mark<30>();
}

template <class Layout>
__aicore__ inline void receive_groups(DispatchContext& ctx, __ubuf__ Layout* ub, ReceiverPhaseState& st,
                                      __gm__ uint8_t* workspace)
{
    using L = typename Layout::layout_t;
    constexpr uint32_t groups = Layout::kNumExperts / 128U, stride = L::kNumRecvCores;
    // Count publishers keep their physical group but take the last
    // output lanes on short inputs, leaving the first rows to free cores.
    const uint32_t publisher = st.receiver;
    const uint32_t r = ctx.num_tokens <= 32U ? publisher + (publisher < groups ? stride : 0U) - groups : publisher;
    auto& c = ub->workspace.phases.count;
    auto* ends = reinterpret_cast<__ubuf__ uint32_t*>(ub->workspace.routes);
    auto* ready = workspace + L::kCountLayout.prefixStride;
    ctx.profile->Mark<28>();
    uint32_t missing;
    do {
        Load(c.ready, ready, groups * 32U);
        Sync<PIPE_MTE2, PIPE_S>();
        missing = 0U;
#pragma unroll
        for (uint32_t g = 0U; g < groups; ++g)
            missing |= (c.ready[8U * g] ^ ctx.magic) | (c.ready[8U * g + 1U] ^ ~ctx.magic);
    } while (missing);
    ctx.profile->Mark<29>();
    if constexpr (Layout::kSharedFrames) {
        if (c.ready[2] & ep32_roce::mixedTag) {
            receive_frame_rows(ctx, ub, st, workspace, c.ready);
            return;
        }
    }
    uint32_t total = 0U, first = 0U;
    ends[0] = 0U;
#pragma unroll
    for (uint32_t g = 0U; g < groups; ++g) {
        total += c.ready[8U * g + 2U];
        first += total <= r;
        ends[g + 1U] = total;
    }
    const uint32_t count = total > r ? (total - r - 1U) / stride + 1U : 0U;
    auto& rx = ub->workspace.phases.receiver;
    st.tasks.bind(r, stride, count, rx.task_pos, rx.pending_idx);
    if (publisher < groups) {
        // The publisher's relative prefix has retired before its ticket.
        // Export its absolute prefix exactly once, including empty groups.
        Sync<PIPE_S, PIPE_V>();
        if (publisher) AddPrefixBase(c.dense, ends[publisher]);
        Sync<PIPE_V, PIPE_MTE3>();
        Store(ctx.send_counts + publisher * 512U, c.dense, 512U);
    }
    const bool inlineRow = ctx.num_tokens <= 32U && count == 1U && r - ends[first] < 5U;
    if (inlineRow) {
        const uint32_t entry = c.ready[8U * first + 3U + r - ends[first]];
        const uint32_t record = entry & 127U;
        const uint32_t slot = ((record + uint32_t(ctx.view.rank)) & 31U) * (4U * groups) + first * 4U + record / 32U;
        ctx.profile->Mark<30>();
        // The pending list can overlap the publisher's in-flight count clears.
        if (publisher < groups) Sync<PIPE_MTE3, PIPE_S>();
        rx.task_pos[0] = slot * Layout::kNumMaxTokensPerRank + (entry >> 7U);
        rx.pending_idx[0] = 0U;
    } else if (count) {
        const uint32_t last = r + (count - 1U) * stride;
        uint32_t limit = groups;
#pragma unroll
        for (uint32_t g = 1U; g < groups; ++g) limit -= ends[g] > last;
        Load(rx.prefix + first * 128U, workspace + first * 512U, (limit - first) * 512U);
        Sync<PIPE_MTE2, PIPE_V>();
        ctx.profile->Mark<30>();
        // task_pos and pending_idx overlay CountState. Retire any public
        // prefix store before the mapping warp can write these tables.
        if (publisher < groups)
            Sync<PIPE_MTE3, PIPE_V>();
        else
            Sync<PIPE_S, PIPE_V>();
        asc_vf_call<MapRelativeRows<groups, Layout::kNumMaxTokensPerRank, stride>>(
            dim3(count <= 32U ? 32U : 256U), rx.prefix, ends, rx.task_pos, rx.pending_idx, uint32_t(ctx.view.rank), r,
            count);
        Sync<PIPE_V, PIPE_S>();
    } else
        ctx.profile->Mark<30>();
}

// One contiguous slice per lane. Integer sums preserve empty bins and
// repeated destinations in the original expert-major, source-minor order.
template <uint32_t Width, uint32_t Capacity, uint32_t Stride>
__simt_vf__ __launch_bounds__(32) inline void ScanReceiveCounts(__ubuf__ int32_t* counts, __ubuf__ int64_t* totals,
                                                                __ubuf__ uint32_t* slots, __ubuf__ uint32_t* pending,
                                                                uint32_t rank, uint32_t receiver)
{
    const uint32_t lane = threadIdx.x, base = lane * Width;
    int32_t sums[Width], carry = 0;
#pragma unroll
    for (uint32_t j = 0; j < Width; ++j) {
        carry += counts[base + j];
        sums[j] = carry;
    }
#pragma unroll
    for (uint32_t d = 1U; d < 32U; d <<= 1U) {
        const int32_t prev = asc_shfl_up(carry, d, 32);
        if (lane >= d) carry += prev;
    }
    const int32_t before = carry - sums[Width - 1U];
#pragma unroll
    for (uint32_t j = 0; j < Width; ++j) counts[base + j] = before + sums[j];
    // A short receive list fits in this warp. The condition is uniform
    // across all lanes, even when peers have different token counts.
    const uint32_t total = asc_shfl(carry, 31, 32);
    const bool map = total <= 32U * Stride;
    if (!receiver || map) {
        asc_syncthreads();
        if (!receiver && lane < Width) totals[lane] = counts[lane * 32U + 31U] - (lane ? counts[lane * 32U - 1U] : 0);
        if (map && receiver + lane * Stride < total)
            MapReceiveSlot<Width * 32U, Capacity, Stride>(counts, slots, pending, rank, receiver, lane);
    }
}

template <class Layout>
__aicore__ inline void recv_stage(DispatchContext& ctx, __ubuf__ Layout* ub, ReceiverPhaseState& st,
                                  __gm__ uint8_t* prefixGM)
{
    using layout_t = typename Layout::layout_t;
    constexpr uint32_t recvCoreNum_ = uint32_t(Layout::kNumVecCores / 2U);
    constexpr uint32_t experts_ = Layout::kNumExperts;
    constexpr uint32_t kProbeBatch = uint32_t(layout_t::kNumProbeBatch);
    constexpr uint32_t kReceiverLanes = uint32_t(Layout::kReceiverLanes);
    constexpr EpServerDedupDataLayout data_ = layout_t::kData;
    const TransportView& view_ = ctx.view;
    profile::DeviceProfile* profile = ctx.profile;
    __ubuf__ int32_t* const prefix_ = ub->workspace.phases.receiver.prefix;
    __ubuf__ float* const flags_ = ub->buffers.receiver.probe.flags;

    // Count UB users are drained; the receiver section reuses that space.
    st.receiver = ctx.core.index < recvCoreNum_ ? ctx.core.index + recvCoreNum_ : ctx.core.index - recvCoreNum_;
    if constexpr (Layout::kShardPrefix) {
        if (Layout::SharedFrames(ctx.num_tokens))
            receive_frame_rows(ctx, ub, st, prefixGM);
        else
            receive_groups(ctx, ub, st, prefixGM);
    } else {
        if constexpr (!Layout::kPrefetchPrefix) count_ub::Load(prefix_, prefixGM, experts_ * sizeof(int32_t));
        if constexpr (Layout::kLocalPrefix) {
            auto* totals = reinterpret_cast<__ubuf__ int64_t*>(ub->count_tx);
            Sync<PIPE_MTE2, PIPE_V>();
            asc_vf_call<ScanReceiveCounts<experts_ / 32U, Layout::kNumMaxTokensPerRank, recvCoreNum_>>(
                dim3(32), prefix_, totals, ub->workspace.phases.receiver.task_pos,
                ub->workspace.phases.receiver.pending_idx, uint32_t(view_.rank), st.receiver);
            if (!st.receiver) {
                Sync<PIPE_V, PIPE_MTE3>();
                count_ub::Store(ctx.send_counts, prefix_, experts_ * sizeof(int32_t));
                count_ub::Store(ctx.expert_token_nums, totals, (experts_ / 32U) * sizeof(int64_t));
            }
            Sync<PIPE_V, PIPE_S>();
        } else {
            Sync<PIPE_MTE2, PIPE_S>();
        }
        if (profile) profile->Mark<30>();  // w30: receive_prefix_loaded_after_MTE2_S
        // Physical source slots are capacity-M partitions. The PUT inbox is B-based,
        // so TERMINAL metadata must decode each row with this same M stride.
        st.tasks.build<Layout>(prefix_, uint32_t(view_.rank), uint32_t(view_.num_ranks), experts_,
                               Layout::kNumMaxTokensPerRank, st.receiver, ub->workspace.phases.receiver.task_pos,
                               ub->workspace.phases.receiver.pending_idx, recvCoreNum_);
    }
    if (profile) {
        profile->Mark<31>();                       // w31: receive_tasks_built
        profile->Value<37>(st.tasks.get_count());  // w37: receive_task_count
    }
    if (!st.tasks.get_count()) {
        if (profile) {
            profile->Value<33>(0U);  // w33: receive_packet_poll_accum_cycles
            profile->Value<34>(0U);  // w34: receive_load_consume_submit_accum_cycles
            profile->Value<41>(0U);  // w41: receive_probe_batch_count
            profile->Value<48>(0U);  // w48: receive_first_hop_tokens
            profile->Value<49>(0U);  // w49: receive_relay_members
        }
        return;
    }
    const uint32_t blocks = uint32_t(data_.blockCount);
    const uint32_t flagsBytes = kProbeBatch * blocks * 32U + 256U;
    if constexpr (Layout::kStreamPaired) {
        auto* words = reinterpret_cast<__ubuf__ uint32_t*>(ub->workspace.routes);
        if (st.frameMode != ep32_roce::frameTag) ub::FillWords(words, 0U, blocks * 8U);
    } else {
        ub::FillBytes(reinterpret_cast<__ubuf__ uint8_t*>(flags_), 0U, flagsBytes);
        Sync<PIPE_V, PIPE_MTE2>();
    }
    st.lanes = kReceiverLanes;
    if (st.lanes > st.tasks.get_count()) st.lanes = st.tasks.get_count();
    if (!st.lanes) {
        trap();
        return;
    }
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (profile && profile->Enabled()) {
        st.trace_enabled = true;
        st.trace_capacity = st.tasks.get_count();
        if (st.trace_capacity > profile::kPacketTraceCapacity) st.trace_capacity = profile::kPacketTraceCapacity;
        st.trace = reinterpret_cast<__ubuf__ uint32_t*>(ub->buffers.receiver.probe.trace);
    }
#endif
    for (uint32_t lane = 0; lane < st.lanes; ++lane) asc_sync_notify(PIPE_MTE3, PIPE_MTE2, event_t(lane));
    uint32_t scan = 0U, issued = 0U, consumed = 0U;
    if (profile) profile->Mark<32>();  // w32: receive_buffers_ready
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    uint64_t pollCycles = 0U, consumeCycles = 0U, batches = 0U;
    const bool referenceEnabled = profile && profile->Enabled();
#endif
    while (st.tasks.get_pending_count()) {
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        const uint64_t pollBegin = referenceEnabled ? profile->Clock() : 0U;
#endif
        auto* snapshot_ = ub->buffers.receiver.probe.snapshot + st.bank;
        ReceiverProbeResult probe;
        uint32_t count;
        do {
            if (scan >= st.tasks.get_pending_count()) scan = 0U;
            const uint32_t remaining = st.tasks.get_pending_count() - scan;
            const uint32_t batch = st.inlineMap ? kProbeBatch / 2U : kProbeBatch;
            count = math::min<uint32_t>(remaining, batch);
            probe = receiver_probe(ctx, ub, st, scan, count);
            if (!probe.readyMask) scan += count;
        } while (!probe.readyMask);
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        const uint64_t pollEnd = referenceEnabled ? profile->Clock() : 0U;
        if (referenceEnabled) {
            if (!batches) profile->Value<42>(pollEnd);  // w42: first_packet_ready
            pollCycles += pollEnd - pollBegin;
            ++batches;
            receiver_record_ready(st, probe.readyMask, count, snapshot_);
        }
#endif
        // Remove from the back so the swapped-in pending task remains valid.
        if constexpr (Layout::kStreamPaired) {
            const auto* compact = reinterpret_cast<__ubuf__ uint32_t*>(ub->buffers.receiver.probe.sums);
            const uint32_t ready = __builtin_popcount(probe.readyMask);
            if (st.inlineMap) {
                for (uint32_t i = 0; i < ready; ++i) st.tasks.remove_pending(scan + compact[8U * i + 3U]);
                for (uint32_t end = ready; end;) {
                    const uint32_t rows = math::min<uint32_t>(st.lanes, end);
                    emit_frame_batch(ctx, ub, st, compact, snapshot_, end, rows, end == rows ? &scan : nullptr);
                    end -= rows;
                }
#ifdef DEEPEP_LL_REFERENCE_PROFILE
                if (referenceEnabled) consumeCycles += profile->Clock() - pollEnd;
#endif
                continue;
            }
            uint32_t loaded = 0U;
            for (uint32_t pos = 0U; pos < ready; ++pos) {
                while (issued - consumed < st.lanes && loaded < ready) {
                    const uint32_t next = compact[8U * loaded++ + 3U];
                    receiver_issue_load(ctx, ub, st, snapshot_[next], issued++ % st.lanes,
                                        (probe.keepFlagsMask & (1U << next)) != 0U, next);
                }
                const uint32_t idx = compact[8U * pos + 3U];
                receiver_consume_loaded(ctx, ub, st, snapshot_[idx], consumed++ % st.lanes,
                                        (probe.keepFlagsMask & (1U << idx)) != 0U, idx);
                st.tasks.remove_pending(scan + idx);
            }
        } else {
            uint32_t loads = probe.readyMask;
            for (uint32_t todo = loads; todo;) {
                const uint32_t index = 31U - uint32_t(__builtin_clz(todo));
                todo ^= 1U << index;
                while (issued - consumed < st.lanes && loads) {
                    const uint32_t nextLoad = 31U - uint32_t(__builtin_clz(loads));
                    loads ^= 1U << nextLoad;
                    receiver_issue_load(ctx, ub, st, snapshot_[nextLoad], issued % st.lanes,
                                        (probe.keepFlagsMask & (1U << nextLoad)) != 0U, nextLoad);
                    ++issued;
                }
                receiver_consume_loaded(ctx, ub, st, snapshot_[index], consumed % st.lanes,
                                        (probe.keepFlagsMask & (1U << index)) != 0U);
                st.tasks.remove_pending(scan + index);
                ++consumed;
            }
        }
#ifdef DEEPEP_LL_REFERENCE_PROFILE
        if (referenceEnabled) consumeCycles += profile->Clock() - pollEnd;
#endif
    }
    for (uint32_t lane = 0; lane < st.lanes; ++lane) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, event_t(lane));
    if constexpr (!Layout::kStreamPaired) receiver_clear_flags(ctx, ub, st);
    if (profile) profile->Mark<35>();  // w35: receive_lane_wait_clear_issue_end
    asc_sync_pipe(PIPE_ALL);
    if (profile) profile->Mark<36>();  // w36: receive_final_PIPE_ALL_end
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (referenceEnabled) {
        profile->Value<33>(pollCycles);               // w33: receive_packet_poll_accum_cycles
        profile->Value<34>(consumeCycles);            // w34: receive_load_consume_submit_accum_cycles
        profile->Value<41>(batches);                  // w41: receive_probe_batch_count
        profile->Value<48>(st.first_hop_tokens);      // w48: receive_first_hop_tokens
        profile->Value<49>(st.relay_members);         // w49: receive_relay_members
        profile->Value<62>(st.relay_distinct_ranks);  // w62: receive_relay_distinct_ranks
    }
#endif
}

// Runtime argument block of the SuperKernel sub-entry. One field per explicit
// kernel parameter and in the same order, so the bind record and the ordinary
// launch share one ABI.
struct DispatchArgs {
    __gm__ uint8_t* x;
    __gm__ uint8_t* expert_ids;
    __gm__ uint8_t* expert_scales;
    __gm__ uint8_t* expand_x_out;
    __gm__ uint8_t* dynamic_scales_out;
    __gm__ uint8_t* expert_token_nums_out;
    __gm__ uint8_t* send_counts_out;
    __gm__ uint8_t* token_type_out;
    __gm__ uint8_t* destination_index_out;
    __gm__ uint8_t* relay_read_index_out;
    __gm__ uint8_t* source_mask_out;
    __gm__ uint8_t* source_weights_out;
    __gm__ uint8_t* input_scales;
    __gm__ uint8_t* peer_ptrs;
    __gm__ uint8_t* rdma_remote_base;
    __gm__ uint8_t* rdma_stage_base;
    __gm__ uint8_t* profile_out;
    int32_t rank_idx;
    int32_t num_tokens;
    int32_t physical_ranks_per_host;
    int32_t backend;
    int32_t stage_block_num;
    int64_t peer_mem_bytes;
};
EP_STATIC_ASSERT(sizeof(DispatchArgs) == 168U, "SuperKernel argument view must match the JIT ABI");
EP_STATIC_ASSERT(offsetof(DispatchArgs, rank_idx) == 136U, "rank slot offset");
EP_STATIC_ASSERT(offsetof(DispatchArgs, num_tokens) == 140U, "token count slot offset");
EP_STATIC_ASSERT(offsetof(DispatchArgs, physical_ranks_per_host) == 144U, "ranks-per-host slot offset");
EP_STATIC_ASSERT(offsetof(DispatchArgs, peer_mem_bytes) == 160U, "peer memory slot offset");

// The static UB maps (DispatchUBLayout / DispatchUBLayoutWithBuffer) are
// defined next to the phase classes above; dispatch_body only instantiates them.

template <uint32_t kNumRanks, uint32_t kNumMaxTokensPerRank, uint32_t kNumHiddenBytes, uint32_t kNumTopk,
          uint32_t kNumExperts, uint32_t kNumVecCores, uint32_t kNumUbBytes, uint32_t kNumRanksPerGroup,
          bool kPrequantized, bool kSmoothInt8, bool kDedup, bool kRdma>
__aicore__ inline void dispatch_body(__gm__ uint8_t* x, __gm__ uint8_t* expert_ids, __gm__ uint8_t* expert_scales,
                                     __gm__ uint8_t* expand_x_out, __gm__ uint8_t* dynamic_scales_out,
                                     __gm__ uint8_t* expert_token_nums_out, __gm__ uint8_t* send_counts_out,
                                     __gm__ uint8_t* token_type_out, __gm__ uint8_t* destination_index_out,
                                     __gm__ uint8_t* relay_read_index_out, __gm__ uint8_t* source_mask_out,
                                     __gm__ uint8_t* source_weights_out, __gm__ uint8_t* input_scales,
                                     __gm__ uint8_t* peer_ptrs, __gm__ uint8_t* rdma_remote_base,
                                     __gm__ uint8_t* rdma_stage_base, __gm__ uint8_t* profile_out,
                                     const int32_t rank_idx, const int32_t num_tokens,
                                     const int32_t physical_ranks_per_host, const int32_t backend,
                                     const int32_t stage_block_num, const int64_t peer_mem_bytes, CoreContext core)
{
#ifdef DEEPEP_EP16_DISPATCH
    if constexpr (Ep16UsesMte(kNumMaxTokensPerRank)) {
        ep16_mte::run_ep16_dispatch<kNumRanks, kNumMaxTokensPerRank, kNumHiddenBytes, kNumTopk, kNumExperts,
                                    kNumVecCores, kNumUbBytes, kPrequantized, kSmoothInt8>(
            x, expert_ids, expert_scales, source_weights_out, expand_x_out, dynamic_scales_out, expert_token_nums_out,
            send_counts_out, destination_index_out, source_mask_out, input_scales, peer_ptrs,
            static_cast<uint32_t>(rank_idx), static_cast<uint32_t>(num_tokens), core.index);
    } else {
        run_ep16_dispatch<kNumRanks, kNumMaxTokensPerRank, kNumHiddenBytes, kNumTopk, kNumExperts, kNumVecCores,
                          kNumUbBytes, kPrequantized, kSmoothInt8>(
            x, expert_ids, expert_scales, source_weights_out, expand_x_out, dynamic_scales_out, expert_token_nums_out,
            send_counts_out, destination_index_out, source_mask_out, input_scales, peer_ptrs,
            static_cast<uint32_t>(rank_idx), static_cast<uint32_t>(num_tokens), core.index);
    }
#else
    TransportView view{};
    view.peer_words = reinterpret_cast<__gm__ const uint64_t*>(peer_ptrs);
    view.rdma_remote_base = rdma_remote_base;
    view.rdma_stage_base = rdma_stage_base;
    view.rank = uint32_t(rank_idx);
    view.num_ranks = kNumRanks;
    view.ranks_per_host = uint32_t(physical_ranks_per_host);
    view.stage_block_num = uint32_t(stage_block_num);
    view.backend = uint32_t(backend);
    view.peer_mem_bytes = uint64_t(peer_mem_bytes);

    EP_DEVICE_ASSERT(view.num_ranks == kNumRanks && view.rank < kNumRanks);
    EP_DEVICE_ASSERT(core.count == kNumVecCores && core.index < kNumVecCores);
    // Empty input must be routed outside LL: its capacity-sized layout is valid
    // but no row exists to price or move.
    EP_DEVICE_ASSERT(num_tokens > 0 && uint32_t(num_tokens) <= kNumMaxTokensPerRank);
    EP_DEVICE_ASSERT(view.is_rdma() == kRdma);

    // The admitted input element is BF16; prequantized rows are opaque FP8
    // packs, so this type only sizes the plain path.
    using XType = bfloat16_t;
    // Hidden counts are element counts in the device layout; the template
    // carries the byte count, matching DeepEP-Ascend's kNumHiddenBytes.
    constexpr uint32_t kNumHiddenElems = kPrequantized ? kNumHiddenBytes : kNumHiddenBytes / sizeof(XType);
    static_assert(!(kPrequantized && kSmoothInt8), "Prequantized FP8 and Shared Smooth INT8 are exclusive");
    using ub_layout_t = DispatchUBLayoutWithBuffer<kNumRanks, kNumMaxTokensPerRank, kNumHiddenElems, kNumTopk,
                                                   kNumExperts, kNumVecCores, kNumUbBytes, kNumRanksPerGroup,
                                                   kPrequantized, kSmoothInt8, kDedup, kRdma>;
    EP_STATIC_ASSERT(sizeof(ub_layout_t) <= kNumUbBytes, "Dispatch UB capacity");
    // Lane count is a compile-time fact; the map asserts at least one lane.
    // UB address space starts at zero; the map's member order is the layout.
    auto* ub = reinterpret_cast<__ubuf__ ub_layout_t*>(uint64_t(0U));

    profile::DeviceProfile profile_state;
    profile_state.Init(profile_out);
    profile_state.Value<0>(profile::DeviceProfile::EntryClock(profile_out));
    profile_state.Mark<1>();

    const uint32_t magic = RotateDispatchServerDedupMagic(view, core.index);
    profile_state.Mark<2>();
    profile_state.Mark<3>();

    // Bind runtime inputs once for the count, sender and receiver phases.
    DispatchContext context{};
    context.view = view;
    context.x = x;
    context.expert_ids = expert_ids;
    context.expert_scales = expert_scales;
    context.expand_x = expand_x_out;
    context.dynamic_scales = dynamic_scales_out;
    context.expert_token_nums = expert_token_nums_out;
    context.send_counts = send_counts_out;
    context.token_type = token_type_out;
    context.destination_index = destination_index_out;
    context.relay_read_index = relay_read_index_out;
    context.source_mask = source_mask_out;
    context.source_weights = source_weights_out;
    context.input_scales = input_scales;
    context.profile = &profile_state;
    context.num_tokens = uint32_t(num_tokens);
    context.window_offset = DispatchServerDedupWindowOffset(int64_t(magic));
    context.magic = magic;
    context.core = core;
    CountPhaseState count_state;
    count_stage_begin<ub_layout_t>(context, count_state);
    profile_state.Mark<4>();

    SenderPhaseState sender_state;
    ReceiverPhaseState receiver_state;
    const uint32_t send_cores = core.count / 2U;
    profile_state.Mark<5>();

    // A spare producer posts the short directory independently of data
    // QP0. Long stripes keep their original paired histograms. All other
    // quantizers start immediately and reuse the resident IDs after their
    // last release. Count scratch and quantizer scratch overlap in UB.
    const bool directory = ub_layout_t::DirectStripe(context.num_tokens) &&
                           core.index == ep32_roce::DirectoryOwner(context.num_tokens, ub_layout_t::kPrepackWorkers);
    const bool localCountsLater = ub_layout_t::kPairCount && context.view.ranks_per_host == kNumRanksPerHost &&
                                  core.index >= ub_layout_t::kEp32Qps && !directory;
    if (!localCountsLater) {
        profile_state.Mark<6>();
        count_send<ub_layout_t>(context, ub, count_state);
        profile_state.Mark<7>();
    }

    const bool sender_core = core.index < send_cores;
    // The latter half borrows the sender overlay until its metadata stores
    // retire. Count TX uses a separate buffer throughout this phase.
    const bool pack = sender_core || ub_layout_t::kEp32RankPrepack;
    if (pack) {
        profile_state.Mark<8>();
        send_stage<ub_layout_t, XType>(context, ub, sender_state);
    }
    if (localCountsLater) {
        context.routes_loaded = pack && sender_state.work_count;
        profile_state.Mark<6>();
        count_send<ub_layout_t>(context, ub, count_state);
        profile_state.Mark<7>();
    }
    const bool frames = ub_layout_t::SharedFrames(context.num_tokens);
    if (sender_core || (frames && (ep32_roce::ForwardHelper(core.index) || core.index >= 40U))) {
        if constexpr (ub_layout_t::kEp32RankPrepack) {
            expand_ep32_stripes<ub_layout_t>(context, ub);
            // Non-paired layouts use the separate count/relay retirement path.
            if constexpr (!ub_layout_t::kPairCount) {
                if (core.index < ub_layout_t::kEp32Qps) {
                    const uint32_t peer = uint32_t(context.view.rank) ^ kNumRanksPerHost;
                    comm::Quiet(peer, sender_state.rdma_workspace + (ub_layout_t::kStreamPaired ? 768U : 512U));
                    context.retirement.Completed(peer);
                }
            }
        }
        profile_state.Mark<9>();
    }
    if (!sender_core || frames) {
        profile_state.Mark<10>();
        if constexpr (ub_layout_t::kShardPrefix) {
            const uint32_t receiver = core.index - send_cores;
            if (receiver < ub_layout_t::kNumExperts / 128U) publish_count_group(context, ub, count_state, receiver);
            profile_state.Mark<11>();
            profile_state.Mark<27>();
        } else {
            count_recv<ub_layout_t>(context, ub, count_state);
            profile_state.Mark<11>();
            profile_state.Mark<12>();
            count_complete_recv_prefix<ub_layout_t>(context, ub, count_state);
            profile_state.Mark<13>();
            profile_state.Mark<14>();
            count_complete_cumsum<ub_layout_t>(context, ub, count_state);
        }
        profile_state.Mark<15>();
        profile_state.Mark<16>();
        if constexpr (!ub_layout_t::kShardPrefix) asc_sync_pipe(PIPE_ALL);
        profile_state.Mark<17>();
        profile_state.Mark<18>();
        recv_stage<ub_layout_t>(context, ub, receiver_state, count_state.recv_cnt_workspace_gm);
        profile_state.Mark<19>();
    }

    profile_state.Mark<20>();
    count_finish(count_state);
    if constexpr (ub_layout_t::kPairCount) {
        // Short stripes occupy the first min(BS, 8) queues. The directory
        // may have its own QP or share QP0. Retire each owner once, after
        // fanout and receive work, using the released Count TX buffer.
        const bool stripe = core.index < ub_layout_t::kEp32Qps && core.index < context.num_tokens;
        if (context.view.ranks_per_host == kNumRanksPerHost && (stripe || directory)) {
            comm::Quiet(uint32_t(context.view.rank) ^ kNumRanksPerHost, ub->count_tx);
        }
    }
    if (context.retirement.Pending()) {
        if (core.index >= send_cores)
            context.retirement.Finish(reinterpret_cast<__ubuf__ uint8_t*>(ub->workspace.phases.receiver.prefix));
        else if (sender_state.has_scratch)
            context.retirement.Finish(ub->buffers.sender.wire);
        else
            context.retirement.Finish(reinterpret_cast<__ubuf__ uint8_t*>(ub->workspace.phases.count.histogram));
    }
    profile_state.Mark<21>();
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    if (core.index >= send_cores)
        receiver_export_packet_trace<ub_layout_t>(context, ub, receiver_state, &profile_state);
#endif
    profile_state.Finish(uint32_t(rank_idx), kNumRanks, uint32_t(num_tokens));
#endif
}

// One SuperKernel sub-entry template. `kSkSlot` only distinguishes the four
// symbols the bind table requires; the logic is identical.
template <uint32_t kNumRanks, uint32_t kNumMaxTokensPerRank, uint32_t kNumHiddenBytes, uint32_t kNumTopk,
          uint32_t kNumExperts, uint32_t kNumVecCores, uint32_t kNumUbBytes, uint32_t kNumRanksPerGroup,
          bool kPrequantized, bool kSmoothInt8, bool kDedup, bool kRdma, uint32_t kSkSlot>
__aicore__ inline void dispatch_impl_sk(const DispatchArgs* args, sk::SkSystemArgs* system_args)
{
    system_args->SkInit();
    const CoreContext core{uint32_t(system_args->SkGetBlockIdx()), uint32_t(system_args->SkGetNumBlocks())};
    dispatch_body<kNumRanks, kNumMaxTokensPerRank, kNumHiddenBytes, kNumTopk, kNumExperts, kNumVecCores, kNumUbBytes,
                  kNumRanksPerGroup, kPrequantized, kSmoothInt8, kDedup, kRdma>(
        args->x, args->expert_ids, args->expert_scales, args->expand_x_out, args->dynamic_scales_out,
        args->expert_token_nums_out, args->send_counts_out, args->token_type_out, args->destination_index_out,
        args->relay_read_index_out, args->source_mask_out, args->source_weights_out, args->input_scales,
        args->peer_ptrs, args->rdma_remote_base, args->rdma_stage_base, args->profile_out, args->rank_idx,
        args->num_tokens, args->physical_ranks_per_host, args->backend, args->stage_block_num, args->peer_mem_bytes,
        core);
}

}  // namespace deep_ep
