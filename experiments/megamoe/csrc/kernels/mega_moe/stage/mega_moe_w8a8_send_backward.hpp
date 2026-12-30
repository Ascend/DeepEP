// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Included inside MegaMoeTrainW8A8 after FusedTrain is declared. The producer has already published
// the completed GM output tile; no Cube acknowledgement is required because
// packedY retains all tiles until the invocation's communication drain.
#pragma once

#ifdef DEEPEP_MEGAMOE_UDMA
__aicore__ inline void FusedTrain::RetireDxWindow(DxPutWindow& window, DxQuiet reason)
{
    if (window.peer < 0) return;
#ifdef DEEPEP_MEGAMOE_TIMER
    uint32_t outstanding = 0, flags = 0x4231;
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    if (timer_ && FlexPipeline(MegaMoeTransport::kFlexDx)) {
        for (const auto& live : pendingDx_) outstanding += live.rows;
        flags = reason;
    }
#endif
    MegaMoeTrainTimerPassiveScope retire(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE_WAIT, window.expert,
                                         window.row, window.rows, window.column, 256, 256, outstanding, window.width, flags,
                                         window.peer);
#endif
    aclshmemx_udma_qp_quiet(window.peer, BackwardUdmaQueue());
    window.peer = -1;
    window.rows = 0;
}

__aicore__ inline void FusedTrain::RetireDxPut(DxQuiet reason)
{
    const uint32_t peers = DxWindowPeers();
    for (uint32_t i = 0; i < peers; ++i) RetireDxWindow(pendingDx_[i], reason);
}

__aicore__ inline void FusedTrain::RetireDxPutForPeer(uint32_t peer)
{
    const uint32_t peers = DxWindowPeers();
    if (peers == 1U) {
        RetireDxPut(ReplayPeer);
        return;
    }
    const uint32_t slot = FlexDxPeers::Find(pendingDx_, peers, peer);
    if (slot < peers) RetireDxWindow(pendingDx_[slot], ReplayPeer);
}
#endif

__aicore__ inline void FusedTrain::SendDxRows(uint32_t expert, uint32_t row, uint32_t rows, uint32_t col,
                                              uint32_t columns, bool drain)
{
    uint32_t start = Begin(expert) + row;
    const uint32_t rowBytes = a.hidden * sizeof(bfloat16_t);
    const uint32_t colBytes = col * sizeof(bfloat16_t);
    const uint32_t sendBytes = columns * sizeof(bfloat16_t);
    const uint32_t traceColumn = a.balanceMap ? col : UINT32_MAX;
    const uint32_t traceWidth = a.balanceMap ? columns : 0;
    const uint32_t dxWorker = VCore() / 2U, dxWorkers = GetBlockNum();
#ifdef DEEPEP_MEGAMOE_UDMA
    const uint32_t dxSparseLanes = MegaMoeTransport::SparseQpLanes(a.udmaStages);
    const bool dxSparseActive = dxSparseLanes > 0U && (a.udmaStages & MegaMoeTransport::BackwardCombine) != 0U &&
                                MegaMoeUdmaPlan::SparseActive(dxWorkers, dxSparseLanes);
#else
    constexpr uint32_t dxSparseLanes = 0U;
    constexpr bool dxSparseActive = false;
#endif
    bool sparseSinglePeer = false;
    if (dxSparseActive && rows > 0U) {
        const uint32_t p0 = uint32_t(I32(a.maps, uint64_t(start) * a.mapStride));
        const uint32_t p1 = uint32_t(I32(a.maps, uint64_t(start + rows - 1U) * a.mapStride));
        if (p0 == p1) {
            const bool useUdma =
                MegaMoeUdmaPlan::UseUdmaForPeer(a.rank, p0, a.world, a.ranksPerNode, dxSparseLanes);
            MegaMoeImpl::WorkRange sub{};
            if (!useUdma) {
                sub = MegaMoeImpl::GetBalancedTokenRange(rows, dxWorker, dxWorkers);
            } else {
                uint32_t lane = 0U;
                if (MegaMoeUdmaPlan::TokenPeerLane(a.rank, p0, BackwardUdmaQueue(), a.world, a.ranksPerNode,
                                                   dxWorkers, dxSparseLanes, lane)) {
                    sub = MegaMoeImpl::GetBalancedTokenRange(rows, lane, dxSparseLanes);
                }
            }
            if (!sub.count) return;
            start += sub.start;
            row += sub.start;
            rows = sub.count;
            sparseSinglePeer = true;
        }
    }
    const auto src = Addr(a.packedY + uint64_t(start) * rowBytes + colBytes);
#ifdef DEEPEP_MEGAMOE_UDMA
    // ComputeFlexDp retires both slots and skips prefetch at a dX poll.
    // Submit copies the descriptors to SQ before EVENT_ID3 is reused.
    constexpr uint32_t wqeBase = 136U * 1024U;
    static_assert(wqeBase + MegaMoeUrma::indexedPutBurstRows * 64U <= 140288U);
    const bool burst16 = rows > 8U && (UsesDxTeam16() || UsesDxTeamBurst() || dxSparseActive);
    const uint32_t wqeRows = burst16 ? MegaMoeUrma::indexedPutBurstRows : 8U;
#endif
    // Preload maps in 4 KiB chunks at UB 220 KiB (disjoint from [0,128K) data, 136K wqe, 228K records).
    const uint32_t mapChunkCap = (4096U / (a.mapStride * 4U)) > 0U ? (4096U / (a.mapStride * 4U)) : 1U;
    LocalTensor<int32_t> dxMaps{TPosition::VECIN, 220U * 1024U, 1024U};
    GlobalTensor<int32_t> gmMaps;
    gmMaps.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.maps));
    gmMaps.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    const bool largeBatchPp = (!a.balanceMap || drain) && uint64_t(Total()) * a.hidden <= 160ULL * 1024ULL * 1024ULL;
    for (uint32_t chunkBase = 0U; chunkBase < rows; chunkBase += mapChunkCap) {
        const uint32_t chunkRows = rows - chunkBase < mapChunkCap ? rows - chunkBase : mapChunkCap;
        SyncFunc<HardEvent::S_MTE2>();
        DataCopyPad(dxMaps, gmMaps[uint64_t(start + chunkBase) * a.mapStride],
                    DataCopyExtParams{1, chunkRows * a.mapStride * 4U, 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SyncFunc<HardEvent::MTE2_S>();
        auto rec = [&](uint32_t idx, uint32_t field) __aicore__ -> uint32_t {
            return static_cast<uint32_t>(dxMaps.GetValue(idx * a.mapStride + field));
        };
        auto dstSlot = [&](uint32_t idx) __aicore__ -> uint64_t {
            return uint64_t(rec(idx, 1U)) * a.topk + rec(idx, 2U);
        };
        const uint32_t worker = VCore() / 2U, workers = GetBlockNum();
#ifdef DEEPEP_MEGAMOE_UDMA
        const uint32_t sparseLanes = MegaMoeTransport::SparseQpLanes(a.udmaStages);
        const bool sparseDx = !sparseSinglePeer && sparseLanes > 0U &&
                              (a.udmaStages & MegaMoeTransport::BackwardCombine) != 0U &&
                              MegaMoeUdmaPlan::SparseActive(workers, sparseLanes);
#else
        constexpr uint32_t sparseLanes = 0U;
        constexpr bool sparseDx = false;
#endif
        for (uint32_t first = 0U; first < chunkRows;) {
            const uint32_t target = rec(first, 0U);
            uint32_t end = sparseSinglePeer ? chunkRows : (first + 1U);
            // Sparse workers see the entire tile. Source ranks are grouped
            // within an expert, just as for the X and dY peer spans.
            if (sparseDx) {
                uint32_t limit = chunkRows;
                if (rec(chunkRows - 1U, 0U) == target) end = limit;
                while (end < limit) {
                    const uint32_t mid = (end + limit) / 2U;
                    if (rec(mid, 0U) == target) end = mid + 1U;
                    else limit = mid;
                }
            } else {
                while (end < chunkRows && rec(end, 0U) == target) ++end;
            }
            const uint32_t runLen = end - first;
            const bool useUdma = MegaMoeUdmaPlan::UseUdmaForPeer(a.rank, target, a.world, a.ranksPerNode, sparseLanes);
            uint32_t subStart = 0U, span = runLen;
            if (sparseDx) {
                MegaMoeImpl::WorkRange sub{};
                if (!useUdma) {
                    sub = MegaMoeImpl::GetBalancedTokenRange(runLen, worker, workers);
                } else {
                    uint32_t lane = 0U;
                    if (MegaMoeUdmaPlan::TokenPeerLane(a.rank, target, BackwardUdmaQueue(), a.world, a.ranksPerNode,
                                                       workers, sparseLanes, lane)) {
                        sub = MegaMoeImpl::GetBalancedTokenRange(runLen, lane, sparseLanes);
                    }
                }
                if (!sub.count) {
                    first = end;
                    continue;
                }
                subStart = sub.start;
                span = sub.count;
            }
            const uint32_t gFirst = chunkBase + first + subStart;
#ifdef DEEPEP_MEGAMOE_UDMA
            if (useUdma && (a.udmaStages & MegaMoeTransport::BackwardCombine)) {
                const uint32_t peers = DxWindowPeers();
                uint32_t slot = 0;
                if (peers > 1U) {
                    slot = FlexDxPeers::Find(pendingDx_, peers, target);
                    if (slot == peers) {
                        // Each (peer, QP) has a separate completion domain.
                        // Evict just one live peer, at most 128 rows in flight.
                        if (FlexPipeline(MegaMoeTransport::kFlexDx)) {
                            slot = FlexDxPeers::Evict(dxVictim_, peers);
                            RetireDxWindow(pendingDx_[slot], PeerEviction);
                        } else {
                            RetireDxPut();
                            slot = 0;
                        }
                    }
                }
                auto& window = pendingDx_[slot];
                if (peers == 1U || window.rows + span > FlexDxPeers::Limit(peers))
                    RetireDxWindow(window, PeerCapacity);
                LocalTensor<uint8_t> wqe{TPosition::VECIN, wqeBase, wqeRows * 64U};
                MegaMoeTrainTimerPassiveScope submit(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE, expert, row + gFirst,
                                                     span, traceColumn, 256, 256, 0, traceWidth, 0x4230, target);
                MegaMoeUrma::PutIndexedRows<false>(Peer(a.rank, peer.result + colBytes), src + uint64_t(gFirst) * rowBytes,
                                                   span, rowBytes, sendBytes, target, BackwardUdmaQueue(),
                                                   reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr()), EVENT_ID3,
                                                   [&](uint32_t i) __aicore__ { return dstSlot(first + subStart + i); },
                                                   wqeRows);
#ifdef DEEPEP_MEGAMOE_TIMER
                if (window.rows == 0) {
                    window.expert = expert;
                    window.row = row + gFirst;
                    window.column = traceColumn;
                    window.width = traceWidth;
                }
#endif
                window.peer = static_cast<int32_t>(target);
                window.rows += span;
            } else
#endif
            {
                const auto dst = Peer(target, peer.result + colBytes);
                MegaMoeTrainTimerPassiveScope local(timer_, MegaMoeTrainTimer::AIV_BW_COMBINE, expert, row + gFirst,
                                                    span, traceColumn, 256, 256, 0, traceWidth,
                                                    target == a.rank ? 0x4232 : 0x4233, target);
                const uint32_t slotBytes = largeBatchPp ? (64U * 1024U) : (32U * 1024U);
                if (columns == a.hidden && rowBytes <= slotBytes && rowBytes % 32U == 0U) {
                    GlobalTensor<uint8_t> gmSrc, gmDst;
                    gmSrc.SetGlobalBuffer(src);
                    gmDst.SetGlobalBuffer(dst);
                    gmSrc.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    gmDst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    MegaMoeImpl::SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID4>();
                    MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID4>();
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                    const uint32_t maxBatch = slotBytes / rowBytes;
                    uint32_t bufSlot = 0U;
                    for (uint32_t off = 0U; off < span; bufSlot ^= 1U) {
                        const uint32_t batch = span - off < maxBatch ? span - off : maxBatch;
                        const auto ev = bufSlot ? EVENT_ID5 : EVENT_ID4;
                        LocalTensor<uint8_t> buf{TPosition::VECIN, bufSlot * slotBytes, slotBytes};
                        WaitFlag<HardEvent::MTE3_MTE2>(ev);
                        DataCopy(buf, gmSrc[uint64_t(gFirst + off) * rowBytes], batch * rowBytes);
                        SetFlag<HardEvent::MTE2_MTE3>(ev);
                        WaitFlag<HardEvent::MTE2_MTE3>(ev);
                        for (uint32_t j = 0U; j < batch; ++j) {
                            DataCopy(gmDst[dstSlot(first + subStart + off + j) * rowBytes], buf[j * rowBytes], rowBytes);
                        }
                        SetFlag<HardEvent::MTE3_MTE2>(ev);
                        off += batch;
                    }
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                    MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID4>();
                } else {
                    for (uint32_t i = 0U; i < span; ++i)
                        Copy(reinterpret_cast<uint64_t>(dst) + dstSlot(first + subStart + i) * rowBytes,
                             reinterpret_cast<uint64_t>(src) + uint64_t(gFirst + i) * rowBytes, sendBytes);
                }
            }
            first = end;
        }
    }
}

__aicore__ inline void FusedTrain::SendTile(uint32_t e, uint32_t localRow, uint32_t col, uint32_t rows, uint32_t cols)
{
    if (rows == 0 || cols == 0) return;

    // A 256 x 256 BF16 tile occupies 128 KiB. Routing metadata lives above
    // the payload, so all remote stores can remain in flight together. This
    // follows ordinary CombineTokens' stable-UB, enqueue-many-stores pattern,
    // while preserving this training operator's per-token route addresses.
    // The caller supplies M/N tiles <= 256. Pad UB rows for short N tails.
    const uint32_t ubStride = (cols + 15U) / 16U * 16U;
    const uint32_t start = Begin(e) + localRow;
    LocalTensor<bfloat16_t> tile{TPosition::VECIN, 0, 65536};
    LocalTensor<int32_t> maps{TPosition::VECIN, 131072, 256 * 8};
    GlobalTensor<bfloat16_t> source;
    GlobalTensor<int32_t> mapSource;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.packedY) + uint64_t(start) * a.hidden + col);
    mapSource.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.maps) + uint64_t(start) * a.mapStride);
    source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    mapSource.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

    // These UB regions are reused sequentially by activation, quantization
    // and send helpers on this AIV; protect prior readers before replacing it.
    SyncFunc<HardEvent::MTE3_MTE2>();
    SyncFunc<HardEvent::V_MTE2>();
    SyncFunc<HardEvent::S_MTE2>();
    DataCopyPad(tile, source, DataCopyExtParams{uint16_t(rows), cols * 2U, (a.hidden - cols) * 2U, 0, 0},
                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
    DataCopyPad(maps, mapSource, DataCopyExtParams{1, rows * a.mapStride * 4U, 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    SyncFunc<HardEvent::MTE2_S>();
    SyncFunc<HardEvent::MTE2_MTE3>();

    // Rows from one peer often visit equally spaced TopK slots. Submit each
    // such run as a strided DMA. A peer change or an irregular stride starts
    // a new run; the remote address of each route stays the same.
    auto routeAt = [&](uint32_t row) __aicore__ -> uint64_t {
        return uint64_t(maps.GetValue(row * a.mapStride + 1U)) * a.topk + maps.GetValue(row * a.mapStride + 2U);
    };
    uint32_t row = 0;
    while (row < rows) {
        const uint32_t rank = maps.GetValue(row * a.mapStride);
        const uint64_t remoteBase = reinterpret_cast<uint64_t>(Peer(rank, 0));
        do {
            const uint32_t first = row++;
            const uint64_t route = routeAt(first);
            uint32_t gap = 0;
            if (row < rows && uint32_t(maps.GetValue(row * a.mapStride)) == rank) {
                const uint64_t next = routeAt(row);
                if (next > route) {
                    const uint64_t step = next - route;
                    const uint64_t gapBytes = (step * a.hidden - cols) * sizeof(bfloat16_t);
                    if (gapBytes <= UINT32_MAX) {
                        gap = static_cast<uint32_t>(gapBytes);
                        ++row;
                        uint64_t expected = next + step;
                        while (row < rows && uint32_t(maps.GetValue(row * a.mapStride)) == rank &&
                               routeAt(row) == expected) {
                            ++row;
                            expected += step;
                        }
                    }
                }
            }
            GlobalTensor<bfloat16_t> target;
            target.SetGlobalBuffer(
                reinterpret_cast<__gm__ bfloat16_t*>(remoteBase + peer.result + (route * a.hidden + col) * 2U));
            target.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad(target, tile[first * ubStride],
                        DataCopyExtParams{static_cast<uint16_t>(row - first), cols * 2U, 0, gap, 0});
        } while (row < rows && uint32_t(maps.GetValue(row * a.mapStride)) == rank);
    }
    // One completion per tile, never the old read/write/wait per token.
    SyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void FusedTrain::LoadFlexDpMaps(uint32_t start, uint32_t rows, uint32_t ubShift)
{
    LocalTensor<int32_t> maps{TPosition::VECIN, DpUb::maps + ubShift, DpUb::batch * 8};
    GlobalTensor<int32_t> mapSource;
    mapSource.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.maps) + uint64_t(start) * a.mapStride);
    mapSource.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    SyncFunc<HardEvent::S_MTE2>();
    DataCopyPad(maps, mapSource, DataCopyExtParams{1, rows * a.mapStride * 4U, 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
}

__aicore__ inline void FusedTrain::SendFlexDpRows(uint32_t rows, LocalTensor<float> sums, uint32_t dpSlot,
                                                 uint32_t ubShift, bool compactReady)
{
    const auto dpEv = dpSlot ? EVENT_ID3 : EVENT_ID2;
    const uint32_t paddedAddr = DpUb::padded + ubShift + dpSlot * DpUb::slot;
    LocalTensor<int32_t> maps{TPosition::VECIN, DpUb::maps + ubShift, DpUb::batch * 8};
    LocalTensor<bfloat16_t> compact{TPosition::VECOUT, DpUb::compact + ubShift, 32};
    LocalTensor<uint16_t> padded{TPosition::VECOUT, paddedAddr, 128};
    if (!compactReady && MegaMoeFlexTrain::Fp32Topk(a)) {
        LocalTensor<float> paddedFp32{TPosition::VECOUT, paddedAddr, 64};
        WaitFlag<HardEvent::MTE3_S>(dpEv);
        for (uint32_t row = 0; row < rows; ++row) paddedFp32.SetValue(row * 8U, sums.GetValue(row));
        SyncFunc<HardEvent::S_MTE3>();
        uint32_t lastRank = 0xffffffffU;
        uint64_t remoteBase = 0;
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t rank = maps.GetValue(row * a.mapStride);
            if (rank != lastRank) {
                remoteBase = reinterpret_cast<uint64_t>(Peer(rank, 0));
                lastRank = rank;
            }
            const uint64_t route =
                uint64_t(maps.GetValue(row * a.mapStride + 1U)) * a.topk + maps.GetValue(row * a.mapStride + 2U);
            GlobalTensor<float> target;
            target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(remoteBase + peer.dp + route * 4U));
            target.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad(target, paddedFp32[row * 8U], DataCopyExtParams{1, 4, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE3_S>(dpEv);
        return;
    }
    if (!compactReady) {
        SyncFunc<HardEvent::S_V>();
        Cast(compact, sums, RoundMode::CAST_RINT, rows);
        SyncFunc<HardEvent::V_S>();
    }
    auto raw = compact.ReinterpretCast<uint16_t>();
    WaitFlag<HardEvent::MTE3_S>(dpEv);
    for (uint32_t row = 0; row < rows; ++row) padded.SetValue(row * 16U, raw.GetValue(row));
    SyncFunc<HardEvent::S_MTE3>();

    uint32_t lastRank = 0xffffffffU;
    uint64_t remoteBase = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t rank = maps.GetValue(row * a.mapStride);
        if (rank != lastRank) {
            remoteBase = reinterpret_cast<uint64_t>(Peer(rank, 0));
            lastRank = rank;
        }
        const uint32_t token = maps.GetValue(row * a.mapStride + 1U);
        const uint32_t slot = maps.GetValue(row * a.mapStride + 2U);
        const uint64_t route = uint64_t(token) * a.topk + slot;
        GlobalTensor<uint16_t> target;
        target.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(remoteBase + peer.dp + route * 2U));
        target.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyPad(target, padded[row * 16U], DataCopyExtParams{1, 2, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE3_S>(dpEv);
}

__aicore__ inline LocalTensor<int32_t> FusedTrain::DpMapSlot(uint32_t slot)
{
    static_assert(kDpMapBase + 3U * kDpMapSlotBytes <= 134144U);
    return LocalTensor<int32_t>{TPosition::VECIN, kDpMapBase + slot * kDpMapSlotBytes,
                                kDpMapSlotBytes / sizeof(int32_t)};
}

__aicore__ inline void FusedTrain::LoadDpMaps(uint32_t start, uint32_t rows, LocalTensor<int32_t> maps)
{
    GlobalTensor<int32_t> mapSource;
    mapSource.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.maps) + uint64_t(start) * a.mapStride);
    mapSource.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    const uint32_t bytes = rows * a.mapStride * sizeof(int32_t);
    DataCopyPad(maps, mapSource, DataCopyExtParams{1, bytes, 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
}

__aicore__ inline void FusedTrain::SendDpRows(uint32_t start, uint32_t rows, LocalTensor<float> sums,
                                             uint32_t dpSlot, bool mapsReady, uint32_t castMap)
{
    const auto dpEv = dpSlot ? EVENT_ID3 : EVENT_ID2;
    const uint32_t paddedAddr = 135680U + dpSlot * 512U;
    const bool prepared = castMap != UINT32_MAX;
    auto maps = DpMapSlot(prepared ? castMap : (mapsReady ? dpSlot : 0U));
    LocalTensor<bfloat16_t> compact{TPosition::VECOUT, 135168U + dpSlot * 64U, 32};
    LocalTensor<uint16_t> padded{TPosition::VECOUT, paddedAddr, 128};
    if (!mapsReady) {
        SyncFunc<HardEvent::S_MTE2>();
        LoadDpMaps(start, rows, maps);
        SyncFunc<HardEvent::MTE2_S>();
    }

    if (MegaMoeFlexTrain::Fp32Topk(a)) {
        LocalTensor<float> paddedFp32{TPosition::VECOUT, paddedAddr, 64};
        WaitFlag<HardEvent::MTE3_S>(dpEv);
        for (uint32_t row = 0; row < rows; ++row) paddedFp32.SetValue(row * 8U, sums.GetValue(row));
        SyncFunc<HardEvent::S_MTE3>();
        uint32_t lastRank = 0xffffffffU;
        uint64_t remoteBase = 0;
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t rank = maps.GetValue(row * a.mapStride);
            if (rank != lastRank) {
                remoteBase = reinterpret_cast<uint64_t>(Peer(rank, 0));
                lastRank = rank;
            }
            const uint64_t route =
                uint64_t(maps.GetValue(row * a.mapStride + 1U)) * a.topk + maps.GetValue(row * a.mapStride + 2U);
            GlobalTensor<float> target;
            target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(remoteBase + peer.dp + route * 4U));
            target.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad(target, paddedFp32[row * 8U], DataCopyExtParams{1, 4, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE3_S>(dpEv);
        return;
    }
    if (!prepared) {
        SyncFunc<HardEvent::S_V>();
        Cast(compact, sums, RoundMode::CAST_RINT, rows);
        SyncFunc<HardEvent::V_S>();
    }
    auto raw = compact.ReinterpretCast<uint16_t>();
    WaitFlag<HardEvent::MTE3_S>(dpEv);
    for (uint32_t row = 0; row < rows; ++row) padded.SetValue(row * 16U, raw.GetValue(row));
    SyncFunc<HardEvent::S_MTE3>();

    uint32_t lastRank = 0xffffffffU;
    uint64_t remoteBase = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t rank = maps.GetValue(row * a.mapStride);
        if (rank != lastRank) {
            remoteBase = reinterpret_cast<uint64_t>(Peer(rank, 0));
            lastRank = rank;
        }
        const uint32_t token = maps.GetValue(row * a.mapStride + 1U);
        const uint32_t slot = maps.GetValue(row * a.mapStride + 2U);
        const uint64_t route = uint64_t(token) * a.topk + slot;
        GlobalTensor<uint16_t> target;
        target.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(remoteBase + peer.dp + route * 2U));
        target.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyPad(target, padded[row * 16U], DataCopyExtParams{1, 2, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE3_S>(dpEv);
}
