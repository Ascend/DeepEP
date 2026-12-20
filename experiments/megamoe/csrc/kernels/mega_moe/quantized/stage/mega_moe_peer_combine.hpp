// One AIV1 owns its block's two peer queues throughout the routed waves.
#pragma once

#include "shmem.h"
#include "../common/mega_moe_hybrid_prefix.hpp"
#include "../common/mega_moe_peer_policy.hpp"
#include "mega_moe_gmm2_combine.hpp"
#include "mega_moe_unpermute.hpp"

namespace MegaMoeOptimizedImpl {

// Split the existing metadata scratch between two independent queues and a
// small cache of the original dispatch indices. No additional UB allocation.
namespace PeerReturn {
constexpr uint32_t QueueWords = FLASH_PEER_BATCH * 64U / sizeof(int32_t);
constexpr uint32_t CountsBase = 2U * QueueWords;
constexpr uint32_t RouteBase = CountsBase + 2U * hybrid_prefix::Stride;
constexpr uint32_t Experts = 7U;
constexpr uint32_t CachedRows = 32U;
constexpr uint32_t WqeEvent = SYNC_EVENT_ID4;
constexpr uint32_t CacheEvent = SYNC_EVENT_ID5;
static_assert(RouteBase + 2U * Experts * CachedRows <= WAVE_COMBINE_META_INFO_TOKEN_CAPACITY * META_INFO_SIZE);

__aicore__ inline bool CountsResident(const Params& params)
{
    return params.tilingData->dispatchBufferConfig.routeItemsPerBatch >=
           static_cast<int32_t>(hybrid_prefix::Ranks * hybrid_prefix::Stride);
}

__aicore__ inline void WaitForRoutes(WaveCombineScratch& scratch)
{
    if (!scratch.peerRoutesPending) return;
    WaitFlag<HardEvent::MTE2_S>(CacheEvent);
    scratch.peerRoutesPending = false;
}
}  // namespace PeerReturn

// Launch after the first dispatch. Each owner needs the routes for only two
// source ranks. The packet epoch has already qualified both lists. For a
// narrow UB layout the original count packet may overlap the dispatch ring.
__aicore__ inline void PreparePeerReturnRoutes(const Params& params, uint32_t owner, const LocalTensor<int32_t>& prefix,
                                               WaveCombineScratch& scratch)
{
    const auto& t = *params.tilingData;
    if (t.nativeLl) return;  // native dispatch publishes tags in the existing per-row metadata
    const bool needCounts = !PeerReturn::CountsResident(params);
    if ((!needCounts && t.bs <= 128U) || prefix.GetValue(t.moeExpertPerRank * hybrid_prefix::Ranks - 1U) == 0) return;

    if (needCounts) {
        constexpr uint32_t bytes = hybrid_prefix::Stride * sizeof(int32_t);
        GlobalTensor<int32_t> counts;
        counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.expertCountRecvPtr));
        DataCopyPad(scratch.metaInfoTensor[PeerReturn::CountsBase], counts[owner * hybrid_prefix::Stride],
                    {2U, bytes, (FLASH_PEER_OWNERS - 1U) * bytes, 0U, 0U}, {false, 0U, 0U, 0U});
    }
    if (t.bs > 128U) {
        // Two strided reads cover all experts. A long or skewed segment can
        // fall back to the original GM tags without expanding this cache.
        constexpr uint32_t width = PeerReturn::CachedRows * sizeof(int32_t);
        const uint32_t step = static_cast<uint32_t>(CalcDispatchRouteIndexAlignSize(&t));
        GlobalTensor<int32_t> lists;
        lists.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.maskRecvPtr));
        for (uint32_t lane = 0; lane < 2U; ++lane) {
            const uint32_t peer = owner + lane * FLASH_PEER_OWNERS;
            auto dst =
                scratch.metaInfoTensor[PeerReturn::RouteBase + lane * PeerReturn::Experts * PeerReturn::CachedRows];
            DataCopyPad(dst, lists[peer * (step / sizeof(int32_t))],
                        {static_cast<uint16_t>(t.moeExpertPerRank), width, hybrid_prefix::Ranks * step - width, 0U, 0U},
                        {false, 0U, 0U, 0U});
        }
    }
    SetFlag<HardEvent::MTE2_S>(PeerReturn::CacheEvent);
    scratch.peerRoutesPending = true;
}

namespace PeerReturn {
// Peer dispatch preserves [expert][source][ordinal] order. Short lists are
// embedded in the count word. A slice may start partway through either list.
struct Routes {
    uint32_t word;
    uint32_t ordinal;
    uint32_t cached;
    __aicore__ inline uint32_t Flat(const Params& params, const WaveCombineScratch& scratch, uint32_t row,
                                    uint32_t i) const
    {
        if (word) return hybrid_prefix::Index(word, ordinal + i);
        if (cached == NativeReturns::TagsBase) {
            return static_cast<uint32_t>(scratch.metaInfoTensor.GetValue(cached + i * META_INFO_SIZE + RANK_ID)) &
                   0xffffU;
        }
        if (cached) return static_cast<uint32_t>(scratch.metaInfoTensor.GetValue(cached + i));
        const auto record = reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr);
        return static_cast<uint32_t>(ReadGmByPassDCache(record + row * META_INFO_SIZE + RANK_ID)) & 0xffffU;
    }
};

template <typename DispatchScratch>
__aicore__ inline Routes GetRoutes(const Params& params, const DispatchScratch& dispatch, WaveCombineScratch& scratch,
                                   uint32_t lane, uint32_t peer, uint32_t expert, uint32_t count, uint32_t ordinal,
                                   FlashPeerRange range)
{
    const uint32_t rows = range.count;
    if (params.tilingData->nativeLl) {
        // The packed count words and 32-bit dispatch lists do not exist on
        // this path. FIX completion also orders dispatch's immutable tags.
        constexpr uint32_t start = NativeReturns::TagsBase;
        constexpr uint32_t words = WAVE_COMBINE_META_INFO_TOKEN_CAPACITY * META_INFO_SIZE;
        static_assert(start < RouteBase && start < words);
        if (rows < 4U || rows > (words - start) / META_INFO_SIZE) return {};
        GlobalTensor<int32_t> tags;
        tags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr));
        SyncFuncStatic<HardEvent::S_MTE2, CacheEvent>();
        DataCopy(scratch.metaInfoTensor[start], tags[range.first * META_INFO_SIZE], rows * META_INFO_SIZE);
        SyncFuncStatic<HardEvent::MTE2_S, CacheEvent>();
        return {0U, 0U, start};
    }
    const uint32_t bs = params.tilingData->bs;
    if (count == 1U || (count == 2U && bs <= 256U)) {
        const uint32_t word = CountsResident(params)
                                  ? dispatch.validTopkIndexTensor.GetValue(peer * hybrid_prefix::Stride + expert)
                                  : scratch.metaInfoTensor.GetValue(CountsBase + lane * hybrid_prefix::Stride + expert);
        return {word, ordinal, 0U};
    }
    if (bs > 128U && ordinal + rows <= CachedRows) {
        return {0U, 0U, RouteBase + (lane * Experts + expert) * CachedRows + ordinal};
    }
    return {};
}

__aicore__ inline void CopyLocalRows(const Params& params, uint32_t peer, FlashPeerRange range, const Routes& routes,
                                     const WaveCombineBufferConfig& buffers, WaveCombineScratch& scratch,
                                     uint32_t& sequence, uint32_t sourceRow)
{
    // The peer and the complete BF16 row width are known for the whole run.
    constexpr uint32_t h = FLASH_PEER_HIDDEN;
    const uint64_t offset = params.peermemInfo.combineSendPtr - params.peermemInfo.rankSyncInWorldPtr;
    GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.gmm2MmadResPtr));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(GetRankWinAddrWithOffset(peer, offset)));
    for (uint32_t i = 0U; i < range.count; ++i, ++sequence) {
        const uint32_t slot = sequence % buffers.rowBufferCount;
        const auto event = static_cast<TEventID>(buffers.eventBase + slot);
        if (sequence >= buffers.rowBufferCount) WaitFlag<HardEvent::MTE3_MTE2>(event);
        auto tile = scratch.rowBufferTensor[slot * h];
        DataCopy(tile, src[(sourceRow + i) * h], h);
        SetFlag<HardEvent::MTE2_MTE3>(event);
        const uint32_t flat = routes.Flat(params, scratch, range.first + i, i);
        WaitFlag<HardEvent::MTE2_MTE3>(event);
        DataCopy(dst[flat * h], tile, h);
        SetFlag<HardEvent::MTE3_MTE2>(event);
    }
    if (params.tilingData->nativeLl && !NativeReturns::RankRelease(params.tilingData->bs)) {
        // Publish only after every transfer in this local run is complete.
        // The MTE3_MTE2 slot events remain paired with their usual consumers.
        SyncFuncStatic<HardEvent::MTE3_S, WqeEvent>();
        const auto base = params.peermemInfo.llReadyPtr - params.peermemInfo.rankSyncInWorldPtr;
        auto* status = GetRankWinAddrWithOffset(peer, base);
        for (uint32_t i = 0U; i < range.count; ++i) {
            const auto flat = routes.Flat(params, scratch, range.first + i, i);
            WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(status + NativeReturns::ReadyByte(flat)),
                                scratch.native.stamp);
        }
    }
}
}  // namespace PeerReturn

#if ACLSHMEM_UDMA_SUPPORTED
__aicore__ inline bool HasFlashPeerQueues(const Params& params)
{
    if (params.tilingData->nativeLl) return params.tilingData->llChannels != 0U;
    if (ACLSHMEM_RELAY_SUPPORTED || aclshmemi_get_state() == nullptr) return false;
    auto* info = aclshmemi_udma_qp_info_fetch();
    return info != nullptr && info->qp_num == 1U;
}

namespace PeerReturn {
inline constexpr aclshmemx_udma_op_config_t DeferredRow{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t SubmittedRow{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};

__aicore__ inline __ubuf__ uint8_t* Descriptors(WaveCombineScratch& scratch, uint32_t lane)
{
    return reinterpret_cast<__ubuf__ uint8_t*>(scratch.metaInfoTensor[lane * QueueWords].GetPhyAddr());
}

// Keep the first short transfer immediate. Subsequent tiny slices for the
// same QP share a submit, with a final SO marker terminating any partial batch.
__aicore__ inline void PutRows(const Params& params, WaveCombineScratch& scratch, uint32_t peer, uint32_t lane,
                               FlashPeerRange range, const Routes& routes)
{
    constexpr uint32_t rowBytes = FLASH_PEER_HIDDEN * sizeof(bfloat16_t);
    auto* source = params.workspaceInfo.gmm2MmadResPtr + static_cast<uint64_t>(range.first) * rowBytes;
    auto* wqes = Descriptors(scratch, lane);
    auto& batch = scratch.returnBatch[lane];
    // Only the early path guarantees an SO submit by this owner on both A4 and A8.
    const bool coalesce = params.tilingData->earlyReduce && params.tilingData->bs <= 128U;
    const uint32_t limit = coalesce ? 4U : FLASH_PEER_BATCH;
    const bool first = (scratch.startedQueues & (1U << lane)) == 0U;
    scratch.startedQueues |= 1U << lane;
    for (uint32_t i = 0U; i < range.count; ++i, source += rowBytes) {
        const auto flat = routes.Flat(params, scratch, range.first + i, i);
        auto* dst = params.peermemInfo.combineSendPtr + flat * rowBytes;
        if ((coalesce && first && i == 0U) || (!coalesce && range.count == 1U)) {
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S, SubmittedRow>(dst, source, nullptr, rowBytes, peer, 0U, 0U);
        } else if (batch.pending_count + 1U == limit || (!coalesce && i + 1U == range.count)) {
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, SubmittedRow>(dst, source, wqes, rowBytes, peer, 0U, WqeEvent,
                                                                        aclshmemx_submit_t(batch));
        } else {
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, DeferredRow>(dst, source, wqes, rowBytes, peer, 0U, WqeEvent,
                                                                       aclshmemx_defer_t(batch));
        }
    }
}
}  // namespace PeerReturn
#endif

// Select each link once. A missing QP leaves that peer on the existing MTE path.
__aicore__ inline uint32_t FlashPeerQueueMask(const Params& params, uint32_t rank, uint32_t ranksPerNode, uint32_t job,
                                              WaveCombineScratch& scratch)
{
    if (params.tilingData->nativeLl) return scratch.native.Init(params, rank, job);
    uint32_t mask = 0U;
#if ACLSHMEM_UDMA_SUPPORTED
    if (!HasFlashPeerQueues(params)) return mask;
    auto* info = aclshmemi_udma_qp_info_fetch();
    for (uint32_t lane = 0U; lane < 2U; ++lane) {
        const uint32_t peer = job + lane * FLASH_PEER_OWNERS;
        if (UseLocalCombine(rank, peer, ranksPerNode) ||
            !(aclshmemi_get_state()->topo_list[peer] & ACLSHMEM_TRANSPORT_UDMA))
            continue;
        const uint32_t slot = aclshmemi_udma_compute_slot(peer, static_cast<uint32_t>(-1));
        if (slot == static_cast<uint32_t>(-1)) continue;
        auto* ctx = aclshmemi_udma_get_qp_ctx(info, slot, 0U);
        // SHMEM requires a submit batch strictly smaller than the SQ depth.
        if (ctx && ctx->state_addr && ctx->buf_addr && ctx->depth > FLASH_PEER_BATCH && ctx->wqe_size == 64U) {
            mask |= 1U << lane;
        }
    }
#endif
    return mask;
}

__aicore__ inline void ProgressPeerQueues(WaveCombineScratch& scratch)
{
    if (scratch.native.active) scratch.native.Progress(scratch.metaInfoTensor);
}

__aicore__ inline void WaitFlashSliceReady(__gm__ int32_t* ready, int32_t required, OptimizedAscendTimerDevice& timer)
{
    OptimizedAscendTimerWaitScope wait(timer.Enabled() ? &timer : nullptr, OptimizedAscendTimer::AIV_COMBINE_WAIT);
    WaitUntilGmFlagAtLeast(ready, required);
}

template <typename DispatchScratch>
__aicore__ inline uint32_t SendFlashPeerSlice(const MoeStageCommonConfig& common, const Params& params,
                                              const DispatchScratch& dispatch, uint32_t job, uint32_t queueMask,
                                              uint32_t expert, uint32_t first, uint32_t rows,
                                              const WaveCombineBufferConfig& buffers, WaveCombineScratch& scratch,
                                              uint32_t& rowSequence, OptimizedAscendTimerDevice& timer,
                                              __gm__ int32_t* deferredReady = nullptr, int32_t required = 0)
{
    PeerReturn::WaitForRoutes(scratch);
    uint32_t posted = 0U;
    const uint32_t firstLane = queueMask == 2U ? 1U : 0U;
    const auto& prefix = dispatch.cumsumInfoTensor;
    const auto& workspace = params.workspaceInfo;
    const bool recycle = workspace.resultCounterStride != 0U;
    const uint32_t expertBase =
        recycle && expert != 0U ? static_cast<uint32_t>(prefix.GetValue(expert * common.worldSize - 1U)) : 0U;
    const uint32_t localFirst = first - expertBase;
    const uint32_t resultFirst = workspace.ResultRow(expert, localFirst, first);
    for (uint32_t turn = 0; turn < 2U; ++turn) {
        const uint32_t lane = firstLane ^ turn;
        const uint32_t peer = job + lane * FLASH_PEER_OWNERS;
        const uint32_t index = expert * common.worldSize + peer;
        const uint32_t lo = index == 0U ? 0U : static_cast<uint32_t>(prefix.GetValue(index - 1U));
        const uint32_t hi = static_cast<uint32_t>(prefix.GetValue(index));
        const auto range = ClipFlashPeerRows(lo, hi, first, first + rows);
        if (!range.count) continue;
        if (deferredReady) {
            if (scratch.native.active && ReadGmByPassDCache(deferredReady) < required) ProgressPeerQueues(scratch);
            WaitFlashSliceReady(deferredReady, required, timer);
            deferredReady = nullptr;
        }
        const auto routes =
            PeerReturn::GetRoutes(params, dispatch, scratch, lane, peer, expert, hi - lo, range.first - lo, range);
        const uint32_t sourceRow = resultFirst + (range.first - first);
        const uint32_t queue = queueMask & (1U << lane);
        OptimizedAscendTimerTileScope span(
            timer.Enabled() ? &timer : nullptr,
            queue ? OptimizedAscendTimer::AIV_COMBINE_ISSUE : OptimizedAscendTimer::AIV_COMBINE, range.first - first,
            static_cast<uint32_t>(-1), range.count);
        if (queue && scratch.native.active) {
            scratch.native.rows += range.count;
            auto src =
                reinterpret_cast<uint64_t>(params.workspaceInfo.gmm2MmadResPtr) + sourceRow * NativeReturns::RowBytes;
            for (uint32_t i = 0U; i < range.count; ++i, src += NativeReturns::RowBytes) {
                const auto flat = routes.Flat(params, scratch, range.first + i, i);
                scratch.native.Append(lane, flat, src, scratch.metaInfoTensor);
            }
            posted |= queue;
            continue;
        }
#if ACLSHMEM_UDMA_SUPPORTED
        if (queue) {
            PeerReturn::PutRows(params, scratch, peer, lane, range, routes);
            posted |= queue;
            continue;
        }
#endif
        PeerReturn::CopyLocalRows(params, peer, range, routes, buffers, scratch, rowSequence, sourceRow);
    }
    if (recycle) {
        const uint32_t expertEnd = static_cast<uint32_t>(prefix.GetValue((expert + 1U) * common.worldSize - 1U));
        if (first + WorkspaceInfo::ResultRows < expertEnd) {
            // Even owners with no rows in this slice must participate. All
            // underlying transfers are already complete before the atomic.
            scratch.native.RetireSources(scratch.metaInfoTensor);
            DrainCombineRowBuffers(rowSequence, buffers.rowBufferCount, buffers.eventBase);
            auto* released = reinterpret_cast<__gm__ int32_t*>(workspace.Released(expert, localFirst));
            AscendC::AtomicAdd(released, 1);
        }
    }
    return posted;
}

// Every destination receives exactly one epoch, even on an empty route. An
// SO on QP 0 orders prior RO rows on the same queue. Scalar-produced marker
// bytes must independently be visible to UDMA before its descriptor is posted.
__aicore__ inline void SendPeerMarkers(const Params& params, uint32_t owner, uint32_t rankId, uint32_t core,
                                       uint32_t posted, WaveCombineScratch& scratch)
{
    static_assert(RANK_SYNC_COUNTER_SLOT_BYTES >= 64U);
    PeerReturn::WaitForRoutes(scratch);
    auto* epoch = PeerEpochSlot(params.peermemInfo, core);
    const int32_t next = ReadGmByPassDCache(epoch) + 1;
    const uint32_t offset = rankId * INT_CACHELINE;
    if (params.tilingData->nativeLl) {
        NativeReturns::RecordRows(params.peermemInfo, owner, scratch.native.rows);
        // Row-stamped transfers already waited at the end of each local
        // run. For small BS wait once, after the MTE ring has drained,
        // before exposing the rank close to either local destination.
        if (posted != 3U && NativeReturns::RankRelease(params.tilingData->bs)) {
            SyncFuncStatic<HardEvent::MTE3_S, PeerReturn::WqeEvent>();
        }
        asc_sync_data_barrier(DSB_DDR);
        for (uint32_t lane = 0U; lane < 2U; ++lane) {
            const uint32_t peer = owner + lane * FLASH_PEER_OWNERS;
            if (posted & (1U << lane)) {
                scratch.native.Submit(lane, scratch.metaInfoTensor, true);
            } else {
                WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(g_winRankAddr_[peer]) + offset, next);
            }
        }
        return;
    }
#if ACLSHMEM_UDMA_SUPPORTED
    auto* marker = epoch + 8U;
    if (posted) {
        WriteGmByPassDCache(marker, next);
        asc_sync_data_barrier(DSB_DDR);
    }
    auto* signal = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.rankSyncInWorldPtr) + offset;
#endif
    PipeBarrier<PIPE_ALL>();
    for (uint32_t lane = 0U; lane < 2U; ++lane) {
        const uint32_t peer = owner + lane * FLASH_PEER_OWNERS;
#if ACLSHMEM_UDMA_SUPPORTED
        if (posted & (1U << lane)) {
            auto& batch = scratch.returnBatch[lane];
            if (batch.pending_count) {
                aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                    reinterpret_cast<__gm__ uint8_t*>(signal), reinterpret_cast<__gm__ uint8_t*>(marker),
                    PeerReturn::Descriptors(scratch, lane), sizeof(int32_t), peer, 0U, PeerReturn::WqeEvent,
                    aclshmemx_submit_t(batch));
            } else {
                aclshmemx_udma_qp_put_nbi<int32_t, PIPE_S, ACLSHMEMX_UDMA_OP_CONFIG_SO>(signal, marker, nullptr, 1U,
                                                                                        peer, 0U, 0U);
            }
            continue;
        }
#endif
        WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(g_winRankAddr_[peer]) + offset, next);
    }
}

__aicore__ inline void QuietFlashPeerQueues(uint32_t job, uint32_t posted, OptimizedAscendTimerDevice& timer,
                                            WaveCombineScratch& scratch)
{
    if (!posted) return;
    if (scratch.native.active) {
        timer.StartSpan(OptimizedAscendTimer::AIV_COMBINE_WAIT);
        scratch.native.Drain(posted);
        timer.EndSpan(OptimizedAscendTimer::AIV_COMBINE_WAIT);
        return;
    }
#if ACLSHMEM_UDMA_SUPPORTED
    timer.StartSpan(OptimizedAscendTimer::AIV_COMBINE_WAIT);
    for (uint32_t lane = 0; lane < 2U; ++lane) {
        if (posted & (1U << lane)) aclshmemx_udma_qp_quiet(job + lane * FLASH_PEER_OWNERS, 0U);
    }
    timer.EndSpan(OptimizedAscendTimer::AIV_COMBINE_WAIT);
#endif
}

}  // namespace MegaMoeOptimizedImpl
