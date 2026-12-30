/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026

#ifndef MEGA_MOE_TOKEN_DISPATCH_H
#define MEGA_MOE_TOKEN_DISPATCH_H

/*
 * 功能：按真实路由搬运 Dispatch 数据并发布 GMM1 ready；输入为专家 slice 和本核行范围。
 * 输出：与原 balance+rotate 一致的 token/scale/metadata 落位。
 * 保留 Prefill 的规则配额快路径；索引批量预取、token 环跨 peer 复用，不增加 UB 或核间同步。
 */

#ifdef DEEPEP_MEGAMOE_UDMA
#include "shmem.h"
#endif
#include "../common/mega_moe_utils.hpp"
#include "../common/mega_moe_forward_transport.hpp"
#ifdef DEEPEP_MEGAMOE_UDMA
#include "../common/mega_moe_dispatch_meta_batch.hpp"
#include "../common/mega_moe_w8a8_peer_cut.hpp"
#endif
#include "csrc/kernels/common/mega_moe_peer_rows.hpp"
#include "mega_moe_token_quant.hpp"
#include "mega_moe_count_arrival.hpp"

namespace MegaMoeImpl {

using namespace AscendC;

// Token Dispatch 的阶段私有配置。任务分工(BlockJobContext)与 count 槽位(BlockWorkspaceContext)
// 与 GMM 阶段共用编排层的同一份实例，不在此重复持有。
struct TokenDispatchConfig {
    uint64_t maxOutputSize;
    MegaMoeDispatchBufferConfig bufferConfig;
    uint64_t routeIndexAlignSize;
    uint64_t quantWinOffset;
    uint32_t quantTokenAlignBytes;
    uint32_t quantScaleAlignBytes;
    uint32_t quantTokenScaleAlignBytes;
    uint32_t wireBytes;
#ifdef DEEPEP_MEGAMOE_UDMA
    uint32_t receiveRows;
#endif
    uint32_t slotBytes;
    uint32_t ranksPerNode;
};

template <typename ActivationType>
struct TokenDispatchScratch {
    PeerRowLimitsCache peerRowLimitsCache{};  // 标量对象状态；与可复用的 UB Tensor 内容分离。
    GlobalTensor<int32_t> expertRevNumsGlobalTensor;
    GlobalTensor<int32_t> cumsumInfoGlobalTensor;
    LocalTensor<int32_t> validTopkIndexTensor;
    LocalTensor<int32_t> cumsumInfoTensor;
    // Contiguous runtime-sized ring. A slot view is built from this UB base on demand.
    uint32_t copyTmpBaseAddr;
#ifdef DEEPEP_MEGAMOE_UDMA
    __ubuf__ uint8_t* wqeScratch = nullptr;
    ForwardPeerCutCache peerCuts{};
#endif
    LocalTensor<int32_t> metaInfoTensor;
    LocalTensor<int32_t> expertTokenNumsOutTensor;
    int64_t revTokenElemCnt;
    int64_t revScaleElemCnt;
};

// 当前物理 AIV1 在单个专家内负责的左闭右开 row 区间。
struct ExpertDispatchCoreRange {
    uint32_t expertGlobalRowBegin;
    uint32_t localExpertRowBegin;
    uint32_t localExpertRowEnd;
};

// 状态仅活到当前专家的 owner 范围结束；发布 ready 前必须排空，不能带入 SwiGLU 的 UB。
struct DispatchCopyProgress {
    uint32_t issuedRows = 0U;
    int32_t pendingRow = -1;
    int32_t pendingSavedRow = 0;
};

struct DispatchRouteSegment {
    uint32_t sourceRank;
    int32_t dstRow;
    int32_t savedRow;
    uint32_t indexOffset;
    int32_t rowCount;
};

struct DispatchRouteBatch {
    DispatchRouteSegment segments[MAX_DISPATCH_BUFFER_COUNT];
    uint32_t count = 0U;
    uint32_t usedItems = 0U;
};

// 由 tiling/peermem/quant 配置装配 Token Dispatch 阶段配置（普通与 wave 编排模板共用）。
__aicore__ inline TokenDispatchConfig CreateTokenDispatchConfig(const Params& params,
                                                                const QuantProcessConfig& quantProcessConfig)
{
    uint64_t quantWinOffset =
        static_cast<uint64_t>(params.peermemInfo.quantTokenScalePtr - params.peermemInfo.rankSyncInWorldPtr);
    const uint32_t wire = params.tilingData->bf16Dispatch
                              ? Bf16DispatchLayout(params.tilingData->h, params.tilingData->topK).wireBytes
                              : quantProcessConfig.quantTokenScaleAlignBytes;
    return {.maxOutputSize = params.tilingData->maxOutputSize,
            .bufferConfig = params.tilingData->dispatchBufferConfig,
            .routeIndexAlignSize = static_cast<uint64_t>(CalcDispatchRouteIndexAlignSize(params.tilingData)),
            .quantWinOffset = quantWinOffset,
            .quantTokenAlignBytes = quantProcessConfig.quantTokenAlignBytes,
            .quantScaleAlignBytes = quantProcessConfig.quantScaleAlignBytes,
            .quantTokenScaleAlignBytes = quantProcessConfig.quantTokenScaleAlignBytes,
            .wireBytes = wire,
#ifdef DEEPEP_MEGAMOE_UDMA
            // Host staging includes a BF16 row and two 512-byte metadata/alignment regions.
            // A second quantized packet fits only if both packets stay inside that allocation.
            .receiveRows = MegaMoeTransport::UseTunedDispatchWindow(*params.tilingData)
                               ? MegaMoeTransport::TunedDispatchWindowRows(*params.tilingData)
                               : params.tilingData->dispatchBufferConfig.bufferCount *
                                     (wire <= params.tilingData->h + 512U ? 2U : 1U),
#endif
            .slotBytes = params.tilingData->bf16Dispatch ? params.tilingData->dispatchBufferConfig.copyBufferBytes
                                                         : quantProcessConfig.quantTokenScaleAlignBytes,
            .ranksPerNode = params.tilingData->dispatchRanksPerNode};
}

template <typename ActivationType>
__aicore__ inline LocalTensor<ActivationType> GetDispatchCopyBuffer(const TokenDispatchConfig& context,
                                                                    const TokenDispatchScratch<ActivationType>& scratch,
                                                                    int32_t bufferIdx)
{
    return LocalTensor<ActivationType>(TPosition::VECCALC,
                                       scratch.copyTmpBaseAddr + static_cast<uint32_t>(bufferIdx) * context.slotBytes,
                                       context.slotBytes / sizeof(ActivationType));
}

#ifdef DEEPEP_MEGAMOE_UDMA
__aicore__ inline bool UseDispatchUdma(const TokenDispatchConfig& context, const Params& params, int32_t peer)
{
    return MegaMoeUdmaPlan::UseUdmaForPeer(
        params.workspaceInfo.trainingRank, static_cast<uint32_t>(peer), params.tilingData->epWorldSize,
        context.ranksPerNode, params.tilingData->udmaSparseLanes);
}

// The previous GM-to-UB reads must complete before a physical AIV reuses its receive slots.
template <typename ActivationType>
__aicore__ inline void PrefetchDispatchRows(const TokenDispatchConfig& context, const Params& params,
                                            const TokenDispatchScratch<ActivationType>& scratch,
                                            int32_t indexOffset, uint32_t count, int32_t peer, int32_t firstRow,
                                            bool deferQuiet = false)
{
    const uint32_t owner = GetBlockIdx() / GetTaskRation();
    const uint32_t qp = ForwardUdmaQueueForOwner(params, owner);
    const uint32_t slots = context.bufferConfig.bufferCount;
    const auto& ws = params.workspaceInfo;
    const uint32_t pitch = ws.dispatchRowPitch ? ws.dispatchRowPitch : context.wireBytes;
    auto* target = ws.dispatchRowPitch
                       ? ws.dispatchRevDataPtr + uint64_t(firstRow + ws.waveRowDelta) * pitch
                       : ws.dispatchStaging + uint64_t(owner) * context.receiveRows * pitch;
    SyncFuncStatic<HardEvent::MTE2_S, MAX_DISPATCH_BUFFER_COUNT>();
    aclshmemx_submit_state_t state{};
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t token = scratch.validTopkIndexTensor.GetValue(indexOffset + i) / params.tilingData->topK;
        auto* src = params.peermemInfo.quantTokenScalePtr + uint64_t(token) * context.wireBytes;
        auto* dst = target + uint64_t(i) * pitch;
        if (!scratch.wqeScratch || count == 1) {
            aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(dst, src, nullptr, context.wireBytes, peer, qp);
        } else if (i + 1 == count || (i + 1) % slots == 0) {
            aclshmemx_udma_qp_get_nbi<uint8_t>(dst, src, scratch.wqeScratch, context.wireBytes, peer, qp,
                                               EVENT_ID7, aclshmemx_submit_t(state));
            state = {};
        } else {
            aclshmemx_udma_qp_get_nbi<uint8_t>(dst, src, scratch.wqeScratch, context.wireBytes, peer, qp,
                                               EVENT_ID7, aclshmemx_defer_t(state));
        }
    }
    if (!deferQuiet) aclshmemx_udma_qp_quiet(peer, qp);
}
#endif

template <bool IsBufferReuse, bool TopkWeightsPrefetch, typename ActivationType>
__aicore__ inline void FetchDispatchTokenAndMetaInfo(const TokenDispatchConfig& context, const Params& params,
                                                     TokenDispatchScratch<ActivationType>& scratch, int32_t bufferIdx,
                                                     int32_t topkIndex, int32_t remoteRankIdx, uint32_t stagingRow,
                                                     int32_t dstRow,
                                                     GlobalTensor<ActivationType>& remoteRankGlobalTensor)
{
    TEventID eventId = static_cast<TEventID>(bufferIdx);
    LocalTensor<ActivationType> copyTmpTensor = GetDispatchCopyBuffer(context, scratch, bufferIdx);
    int32_t tokenIndex = topkIndex / static_cast<int32_t>(params.tilingData->topK);
    uint64_t remoteCopyOffset = static_cast<uint64_t>(tokenIndex) * context.wireBytes;
    if constexpr (IsBufferReuse) {
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
    }
#ifdef DEEPEP_MEGAMOE_UDMA
    if (params.workspaceInfo.dispatchStaging && UseDispatchUdma(context, params, remoteRankIdx)) {
        // After quiet the payload already belongs to GMM1. Fetch only the
        // aligned FP32 TopK suffix (when present), keeping its existing offset in the UB slot.
        const auto& ws = params.workspaceInfo;
        const uint32_t offset = ws.dispatchRowPitch ? context.quantTokenAlignBytes + context.quantScaleAlignBytes : 0U;
        if (context.wireBytes > offset) {
            const uint64_t slot = uint64_t(GetBlockIdx() / GetTaskRation()) * context.receiveRows + stagingRow;
            auto* packet = ws.dispatchRowPitch
                               ? ws.dispatchRevDataPtr + uint64_t(dstRow + ws.waveRowDelta) * ws.dispatchRowPitch
                               : ws.dispatchStaging + slot * context.wireBytes;
            GlobalTensor<ActivationType> local;
            local.SetGlobalBuffer(reinterpret_cast<__gm__ ActivationType*>(packet + offset));
            local.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopy(copyTmpTensor[offset], local, context.wireBytes - offset);
        }
    } else
#endif
    {
        DataCopy(copyTmpTensor, remoteRankGlobalTensor[remoteCopyOffset], context.wireBytes);
    }
    SetFlag<AscendC::HardEvent::MTE2_MTE3>(eventId);

    if constexpr (IsBufferReuse) {
        WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
    }
    scratch.metaInfoTensor[bufferIdx * INT32_PER_256B].SetValue(RANK_ID, remoteRankIdx);
    scratch.metaInfoTensor[bufferIdx * INT32_PER_256B].SetValue(TOKEN_ID, tokenIndex);
    scratch.metaInfoTensor[bufferIdx * INT32_PER_256B].SetValue(
        TOPK_INDEX, topkIndex % static_cast<int32_t>(params.tilingData->topK));
    if constexpr (TopkWeightsPrefetch) {
        SetFlag<AscendC::HardEvent::MTE2_S>(eventId);
    } else {
        SetFlag<AscendC::HardEvent::S_MTE3>(eventId);
    }
}

// copyIdx 是 workspace 绝对行号；待写行可能来自上一个 peer，不能再读取已复用的 route-index 缓冲。
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void StoreDispatchTokenAndMetaInfo(const TokenDispatchConfig& context, const Params& params,
                                                     TokenDispatchScratch<ActivationType>& scratch, int32_t bufferIdx,
                                                     int32_t copyIdx, int32_t savedRow)
{
    GlobalTensor<ActivationType> tokenRevGlobalTensor;
    GlobalTensor<QuantScaleType> scaleRevGlobalTensor;
    GlobalTensor<int32_t> metaInfoGlobalTensor;
    tokenRevGlobalTensor.SetGlobalBuffer(
        reinterpret_cast<__gm__ ActivationType*>(params.workspaceInfo.dispatchRevDataPtr));
    scaleRevGlobalTensor.SetGlobalBuffer(
        reinterpret_cast<__gm__ QuantScaleType*>(params.workspaceInfo.dispatchRevScalePtr));
    metaInfoGlobalTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr));
    TEventID eventId = static_cast<TEventID>(bufferIdx);
    WaitFlag<AscendC::HardEvent::MTE2_MTE3>(eventId);
    LocalTensor<ActivationType> tokenScaleBuffer = GetDispatchCopyBuffer(context, scratch, bufferIdx);
    auto dataBuffer = tokenScaleBuffer;
    if constexpr (TopkWeightsPrefetch) {
        if (params.workspaceInfo.savedDispatchBf16Ptr != nullptr) {
            const uint32_t h = params.tilingData->h;
            const Bf16DispatchLayout layout(h, params.tilingData->topK);
            auto raw = tokenScaleBuffer.template ReinterpretCast<bfloat16_t>();
            GlobalTensor<bfloat16_t> saved;
            saved.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.savedDispatchBf16Ptr));
            DataCopyPad(saved[static_cast<uint64_t>(savedRow) * h], raw, {1U, h * 2U, 0U, 0U, 0U});
            dataBuffer = tokenScaleBuffer[layout.wireBytes];
            auto* data = reinterpret_cast<__ubuf__ int8_t*>(dataBuffer.GetPhyAddr());
            auto* scale = reinterpret_cast<__ubuf__ uint16_t*>(data + layout.dataBytes);
            auto* maxExp = reinterpret_cast<__ubuf__ uint16_t*>(data + layout.dataBytes + layout.scaleBytes);
            SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID2>();
            Mxfp8::ComputeFp8Token<bfloat16_t, fp8_e4m3fn_t>(reinterpret_cast<__ubuf__ bfloat16_t*>(raw.GetPhyAddr()),
                                                             maxExp, scale, maxExp + layout.scaleBytes, data, h,
                                                             h / 32U);
            SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID2>();
        }
    }
    LocalTensor<QuantScaleType> scaleBuffer =
        dataBuffer[context.quantTokenAlignBytes].template ReinterpretCast<QuantScaleType>();
    if constexpr (TopkWeightsPrefetch) {
        WaitFlag<AscendC::HardEvent::MTE2_S>(eventId);
        uint32_t weightOffsetInUb = params.workspaceInfo.savedDispatchBf16Ptr
                                        ? params.tilingData->h * 2U
                                        : context.quantTokenAlignBytes + context.quantScaleAlignBytes;
        LocalTensor<int32_t> weightBitsTensor = tokenScaleBuffer[weightOffsetInUb].template ReinterpretCast<int32_t>();
        int32_t topkSlot = scratch.metaInfoTensor[bufferIdx * INT32_PER_256B].GetValue(TOPK_INDEX);
        int32_t weightBits = weightBitsTensor.GetValue(static_cast<uint32_t>(topkSlot));
        auto metadata = scratch.metaInfoTensor[bufferIdx * INT32_PER_256B];
        metadata.SetValue(WEIGHT_INDEX, weightBits);
        metadata.SetValue(SAVED_ROW_INDEX, savedRow);
        SetFlag<AscendC::HardEvent::S_MTE3>(eventId);
    }
    const auto& ws = params.workspaceInfo;
    const int64_t row = copyIdx + ws.waveRowDelta;
    if (ws.dispatchRowPitch) {
        // A pending row can belong to the previous peer. Its own slot, not
        // the current issue loop, identifies local rows (which have no GET).
        if (!UseDispatchUdma(context, params, scratch.metaInfoTensor[bufferIdx * INT32_PER_256B].GetValue(RANK_ID))) {
            DataCopy(tokenRevGlobalTensor[row * ws.dispatchRowPitch], dataBuffer, context.wireBytes);
        }
    } else {
        DataCopyPad(tokenRevGlobalTensor[row * scratch.revTokenElemCnt], dataBuffer,
                    {1, static_cast<uint16_t>(scratch.revTokenElemCnt * sizeof(ActivationType)), 0U, 0U, 0U});
        DataCopyPad(scaleRevGlobalTensor[row * scratch.revScaleElemCnt], scaleBuffer,
                    {1, static_cast<uint16_t>(scratch.revScaleElemCnt * sizeof(QuantScaleType)), 0U, 0U, 0U});
    }
    WaitFlag<AscendC::HardEvent::S_MTE3>(eventId);
    DataCopy(metaInfoGlobalTensor[copyIdx * INT32_PER_256B], scratch.metaInfoTensor[bufferIdx * INT32_PER_256B],
             INT32_PER_256B);
    if constexpr (TopkWeightsPrefetch) {
        const auto& workspace = params.workspaceInfo;
        if (workspace.savedDispatchFp8Ptr != nullptr) {
            GlobalTensor<ActivationType> saved;
            GlobalTensor<QuantScaleType> scales;
            saved.SetGlobalBuffer(reinterpret_cast<__gm__ ActivationType*>(workspace.savedDispatchFp8Ptr));
            scales.SetGlobalBuffer(reinterpret_cast<__gm__ QuantScaleType*>(workspace.savedDispatchScalePtr));
            const uint32_t h = params.tilingData->h;
            DataCopyPad(saved[uint64_t(savedRow) * h], dataBuffer, {1U, h, 0U, 0U, 0U});
            DataCopyPad(scales[uint64_t(savedRow) * (h / 32)], scaleBuffer, {1U, h / 32, 0U, 0U, 0U});
        }
        if (workspace.savedRoutesPtr != nullptr) {
            GlobalTensor<int32_t> savedRoutes;
            savedRoutes.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace.savedRoutesPtr));
            DataCopy(savedRoutes[static_cast<int64_t>(savedRow) * INT32_PER_256B],
                     scratch.metaInfoTensor[bufferIdx * INT32_PER_256B], INT32_PER_256B);
        }
    }
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
    SetFlag<AscendC::HardEvent::MTE3_S>(eventId);
}

// 环形槽持续跨 peer 使用：先发起下一行读，再写出上一行，避免每个小 peer 段都排空 MTE。
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void CopyTokensAndMetaForDispatch(const TokenDispatchConfig& context, const Params& params,
                                                    GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                                    int32_t rowDstOffset, int32_t savedRow, int32_t remoteRankIdx,
                                                    int32_t copyStartIdx, int32_t copyNum,
                                                    DispatchCopyProgress& progress)
{
    const MegaMoeDispatchBufferConfig& bufferConfig = context.bufferConfig;
    int32_t bufferCount = bufferConfig.bufferCount;

    GlobalTensor<ActivationType> remoteRankGlobalTensor;
    remoteRankGlobalTensor.SetGlobalBuffer(
        reinterpret_cast<__gm__ ActivationType*>(winRankAddr[remoteRankIdx] + context.quantWinOffset));
    for (int32_t issueIdx = 0; issueIdx < copyNum; ++issueIdx) {
        // 单槽没有读写重叠空间，必须先写出；否则 reuse 会等一个尚未发布的 MTE3 事件。
        if (bufferCount == 1 && progress.pendingRow >= 0) {
            StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                context, params, scratch, 0, progress.pendingRow, progress.pendingSavedRow);
            progress.pendingRow = -1;
        }
        int32_t issueBufferIdx = progress.issuedRows % bufferCount;
        uint32_t stagingRow = 0;
#ifdef DEEPEP_MEGAMOE_UDMA
        stagingRow = issueIdx % context.receiveRows;
        if (params.workspaceInfo.dispatchStaging &&
            UseDispatchUdma(context, params, remoteRankIdx) && stagingRow == 0) {
            const uint32_t left = copyNum - issueIdx;
            PrefetchDispatchRows(context, params, scratch, copyStartIdx + issueIdx,
                                 left < context.receiveRows ? left : context.receiveRows, remoteRankIdx,
                                 rowDstOffset + issueIdx);
        }
#endif
        int32_t topkIndex = scratch.validTopkIndexTensor.GetValue(copyStartIdx + issueIdx);
        if (progress.issuedRows < static_cast<uint32_t>(bufferCount)) {
            FetchDispatchTokenAndMetaInfo<false, TopkWeightsPrefetch>(context, params, scratch, issueBufferIdx,
                                                                      topkIndex, remoteRankIdx, stagingRow,
                                                                      rowDstOffset + issueIdx, remoteRankGlobalTensor);
        } else {
            FetchDispatchTokenAndMetaInfo<true, TopkWeightsPrefetch>(context, params, scratch, issueBufferIdx,
                                                                     topkIndex, remoteRankIdx, stagingRow,
                                                                     rowDstOffset + issueIdx, remoteRankGlobalTensor);
        }
        if (progress.pendingRow >= 0) {
            StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                context, params, scratch, (progress.issuedRows - 1U) % bufferCount, progress.pendingRow,
                progress.pendingSavedRow);
        }
        if constexpr (TopkWeightsPrefetch) {
            if (params.workspaceInfo.savedGateUpPtr != nullptr) {
                scratch.metaInfoTensor[issueBufferIdx * INT32_PER_256B].SetValue(SAVED_RUN_LENGTH_INDEX,
                                                                                 copyNum - issueIdx);
            }
        }
        progress.pendingRow = rowDstOffset + issueIdx;
        if constexpr (TopkWeightsPrefetch) {
            progress.pendingSavedRow = savedRow + issueIdx;
        }
        ++progress.issuedRows;
    }
}

template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void DrainDispatchCopyBuffers(const TokenDispatchConfig& context, const Params& params,
                                                TokenDispatchScratch<ActivationType>& scratch,
                                                const DispatchCopyProgress& progress)
{
    uint32_t bufferCount = context.bufferConfig.bufferCount;
    if (progress.pendingRow >= 0) {
        StoreDispatchTokenAndMetaInfo<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
            context, params, scratch, (progress.issuedRows - 1U) % bufferCount, progress.pendingRow,
            progress.pendingSavedRow);
    }
    uint32_t used = progress.issuedRows < bufferCount ? progress.issuedRows : bufferCount;
    for (uint32_t bufferIdx = 0U; bufferIdx < used; ++bufferIdx) {
        TEventID eventId = static_cast<TEventID>(bufferIdx);
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
        WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
    }
}

// 发布一个 source-rank 段覆盖到的 GMM1 tile ready 计数。
__aicore__ inline void PublishGmm1TileReady(const MoeSyncWorkspaceLayout& syncLayout, const Params& params,
                                            uint32_t localExpertId, int32_t gmm1TileRowCount,
                                            int32_t segmentExpertRowBegin, int32_t segmentExpertRowEnd)
{
    if (segmentExpertRowBegin >= segmentExpertRowEnd) {
        return;
    }
    SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID5>();
    DataSyncBarrier<MemDsbT::ALL>();
    __gm__ int32_t* gmm1TileReadyCount =
        reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.flagDispatchToGmm1Ptr) +
        static_cast<uint64_t>(localExpertId) * syncLayout.dispatchFlagSlotCountPerExpert;
    int32_t firstTileIdx = segmentExpertRowBegin / gmm1TileRowCount;
    int32_t lastTileIdx = (segmentExpertRowEnd - 1) / gmm1TileRowCount;
    for (int32_t tileIdx = firstTileIdx; tileIdx <= lastTileIdx; ++tileIdx) {
        int32_t tileExpertRowBegin = tileIdx * gmm1TileRowCount;
        int32_t tileExpertRowEnd = tileExpertRowBegin + gmm1TileRowCount;
        int32_t overlapRowBegin =
            segmentExpertRowBegin > tileExpertRowBegin ? segmentExpertRowBegin : tileExpertRowBegin;
        int32_t overlapRowEnd = segmentExpertRowEnd < tileExpertRowEnd ? segmentExpertRowEnd : tileExpertRowEnd;
        AtomicAdd(gmm1TileReadyCount + static_cast<int64_t>(tileIdx) * INT_CACHELINE, overlapRowEnd - overlapRowBegin);
    }
    DataSyncBarrier<MemDsbT::ALL>();
}

// route-index 使用独立的 MTE2_S 事件 6，避免与持续存活的 token 槽 0..5 冲突。
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline void FlushDispatchRouteBatch(const TokenDispatchConfig& context, const Params& params,
                                               GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                               DispatchRouteBatch& batch, DispatchCopyProgress& progress)
{
    if (batch.count == 0U) {
        return;
    }
    SyncFuncStatic<AscendC::HardEvent::MTE2_S, MAX_DISPATCH_BUFFER_COUNT>();
#ifdef DEEPEP_MEGAMOE_UDMA
    // Direct-row GETs have disjoint final destinations. Issue short peer
    // segments together, but keep each original quiet before reading metadata.
    bool issued = false;
    if constexpr (TopkWeightsPrefetch && sizeof(ActivationType) == 1U) {
        if (params.tilingData->multiPeerDirect && batch.count > 1U && !progress.issuedRows) {
            issued = true;
            uint32_t total = 0U;
            for (uint32_t i = 0U; i < batch.count; ++i) {
                const auto& segment = batch.segments[i];
                total += uint32_t(segment.rowCount);
                if (total > context.receiveRows ||
                    !UseDispatchUdma(context, params, static_cast<int32_t>(segment.sourceRank)) ||
                    !UseDispatchMetaBatch(context, params, segment)) {
                    issued = false;
                    break;
                }
            }
            if (issued) {
                for (uint32_t i = 0U; i < batch.count; ++i) {
                    const auto& segment = batch.segments[i];
                    PrefetchDispatchRows(context, params, scratch, segment.indexOffset,
                                         uint32_t(segment.rowCount), segment.sourceRank, segment.dstRow, true);
                }
            }
        }
    }
#endif
    for (uint32_t i = 0U; i < batch.count; ++i) {
        const auto& segment = batch.segments[i];
#ifdef DEEPEP_MEGAMOE_UDMA
        if constexpr (TopkWeightsPrefetch && sizeof(ActivationType) == 1U) {
            if (UseDispatchUdma(context, params, static_cast<int32_t>(segment.sourceRank)) &&
                UseDispatchMetaBatch(context, params, segment)) {
                // A previous local or single-row segment can still own slot 0.
                if (progress.issuedRows) {
                    DrainDispatchCopyBuffers<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                        context, params, scratch, progress);
                    progress = DispatchCopyProgress{};
                }
                auto rows = GetDispatchCopyBuffer(context, scratch, 0).template ReinterpretCast<int32_t>();
                for (uint32_t done = 0; done < uint32_t(segment.rowCount); done += context.receiveRows) {
                    const uint32_t remaining = uint32_t(segment.rowCount) - done;
                    const uint32_t count = remaining < context.receiveRows ? remaining : context.receiveRows;
                    if (issued) {
                        const uint32_t owner = GetBlockIdx() / GetTaskRation();
                        aclshmemx_udma_qp_quiet(segment.sourceRank, ForwardUdmaQueueForOwner(params, owner));
                    } else {
                        PrefetchDispatchRows(context, params, scratch, segment.indexOffset + done, count,
                                             segment.sourceRank, segment.dstRow + done);
                    }
                    StoreDispatchMetaBatch(context, params.workspaceInfo, segment, scratch.validTopkIndexTensor,
                                           rows, done, count, params.tilingData->topK);
                }
                continue;
            }
        }
#endif
        CopyTokensAndMetaForDispatch<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
            context, params, winRankAddr, scratch, segment.dstRow, segment.savedRow, segment.sourceRank,
            segment.indexOffset, segment.rowCount, progress);
    }
    batch.count = 0U;
    batch.usedItems = 0U;
}

/*
 * 保持 Prefill 的 peer 选择、源 ordinal 和目标行不变，只合并多个 peer 的索引读取屏障。
 * 每段 UB 起点按 32B 对齐；容不下完整段时先消费旧 batch，不为填满 UB 切碎小 peer。
 */
template <typename ActivationType, typename QuantScaleType, bool TopkWeightsPrefetch>
__aicore__ inline int32_t DispatchRankTokens(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                             const Params& params, GM_ADDR* winRankAddr,
                                             TokenDispatchScratch<ActivationType>& scratch, uint32_t localExpertId,
                                             int32_t expertGlobalRowBegin, uint32_t remoteRankIdx,
                                             int32_t destinationRowBegin, int32_t segmentMatchOrdinalBegin,
                                             int32_t segmentMatchOrdinalEnd, DispatchRouteBatch& batch,
                                             DispatchCopyProgress& progress)
{
    constexpr uint32_t itemsPerBlock = ALIGN_32 / sizeof(int32_t);
    const uint32_t capacity = static_cast<uint32_t>(context.bufferConfig.routeItemsPerBatch);
    int32_t processed = 0;
    const int32_t rowCount = segmentMatchOrdinalEnd - segmentMatchOrdinalBegin;
    int32_t savedRow = 0;
    if constexpr (TopkWeightsPrefetch) {
        const uint32_t sourceIndex = localExpertId * common.worldSize + remoteRankIdx;
        const int32_t sourceBegin = sourceIndex == 0U ? 0 : scratch.cumsumInfoTensor.GetValue(sourceIndex - 1U);
        savedRow = sourceBegin + segmentMatchOrdinalBegin;
    }
    while (processed < rowCount) {
        const uint32_t remaining = static_cast<uint32_t>(rowCount - processed);
        const uint32_t take = remaining < capacity ? remaining : capacity;
        const uint32_t padded = Ops::Base::CeilAlign(take, itemsPerBlock);
        if (batch.count == MAX_DISPATCH_BUFFER_COUNT || batch.usedItems + padded > capacity) {
            FlushDispatchRouteBatch<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, winRankAddr,
                                                                                         scratch, batch, progress);
        }
        const uint64_t slotOffset =
            (static_cast<uint64_t>(localExpertId) * common.worldSize + remoteRankIdx) * context.routeIndexAlignSize;
        GlobalTensor<int32_t> remoteRouteIndexGlobal;
        remoteRouteIndexGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            params.peermemInfo.maskRecvPtr + slotOffset +
            static_cast<uint64_t>(segmentMatchOrdinalBegin + processed) * sizeof(int32_t)));
        DataCopyPad(scratch.validTopkIndexTensor[batch.usedItems], remoteRouteIndexGlobal,
                    {1U, take * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        batch.segments[batch.count++] = {remoteRankIdx, expertGlobalRowBegin + destinationRowBegin + processed,
                                         savedRow + processed, batch.usedItems, static_cast<int32_t>(take)};
        batch.usedItems += padded;
        processed += static_cast<int32_t>(take);
    }
    return processed;
}

/*
 * 在当前专家的 source-rank 累计行数中二分查找 globalRowIdx 所属的首个 rank。
 * 返回值作为 DispatchOwnedExpertRows 的扫描起点，后续只访问与本核范围相交的连续 rank 段。
 */
template <typename ActivationType>
__aicore__ inline uint32_t FindDispatchSourceRank(const MoeStageCommonConfig& common,
                                                  const TokenDispatchScratch<ActivationType>& scratch,
                                                  uint32_t localExpertId, uint32_t globalRowIdx)
{
    uint32_t expertRankBegin = localExpertId * common.worldSize;
    uint32_t searchBegin = expertRankBegin;
    uint32_t searchEnd = expertRankBegin + common.worldSize;
    while (searchBegin < searchEnd) {
        uint32_t middle = searchBegin + (searchEnd - searchBegin) / 2U;
        uint32_t rankGlobalRowEnd = static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(middle));
        if (rankGlobalRowEnd <= globalRowIdx) {
            searchBegin = middle + 1U;
        } else {
            searchEnd = middle;
        }
    }
    return searchBegin - expertRankBegin;
}

/*
 * 搬运当前物理 AIV1 在一个专家内负责的连续 row。
 * 该范围先按 source-rank prefix 拆段，再从 compact index 槽搬运 token/metadata；全部 rank 段完成后，
 * 按实际覆盖行数累加 GMM1 tile ready。AtomicAdd 允许同一 tile 被多个 range 分段发布。
 */
template <typename ActivationType, typename QuantScaleType, uint32_t PipelineTileM, bool TopkWeightsPrefetch>
__aicore__ inline void DispatchOwnedExpertRows(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                               const MoeSyncWorkspaceLayout& syncLayout, const Params& params,
                                               GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                               uint32_t localExpertId, const ExpertDispatchCoreRange& coreRange)
{
    constexpr int32_t gmm1TileRowCount = static_cast<int32_t>(PipelineTileM);
    uint32_t coreGlobalRowBegin = coreRange.expertGlobalRowBegin + coreRange.localExpertRowBegin;
    uint32_t coreGlobalRowEnd = coreRange.expertGlobalRowBegin + coreRange.localExpertRowEnd;
    // prefix 单调递增，二分找到与本核首行相交的第一个 source rank，避免从 rank 0 线性扫描。
    uint32_t sourceRankIdx = FindDispatchSourceRank(common, scratch, localExpertId, coreGlobalRowBegin);
    int32_t dispatchedRowCount = 0;
    DispatchRouteBatch batch{};
    DispatchCopyProgress progress{};

    while (sourceRankIdx < common.worldSize) {
        uint32_t prefixIndex = localExpertId * common.worldSize + sourceRankIdx;
        uint32_t rankGlobalRowEnd = static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(prefixIndex));
        uint32_t rankGlobalRowBegin =
            prefixIndex == 0U ? 0U : static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(prefixIndex - 1U));
        if (rankGlobalRowBegin >= coreGlobalRowEnd) {
            break;
        }

        uint32_t overlapGlobalRowBegin =
            coreGlobalRowBegin > rankGlobalRowBegin ? coreGlobalRowBegin : rankGlobalRowBegin;
        uint32_t overlapGlobalRowEnd = coreGlobalRowEnd < rankGlobalRowEnd ? coreGlobalRowEnd : rankGlobalRowEnd;
        if (overlapGlobalRowBegin < overlapGlobalRowEnd) {
            int32_t rankDispatchedRowCount = DispatchRankTokens<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                context, common, params, winRankAddr, scratch, localExpertId,
                static_cast<int32_t>(coreRange.expertGlobalRowBegin), sourceRankIdx,
                static_cast<int32_t>(overlapGlobalRowBegin - coreRange.expertGlobalRowBegin),
                static_cast<int32_t>(overlapGlobalRowBegin - rankGlobalRowBegin),
                static_cast<int32_t>(overlapGlobalRowEnd - rankGlobalRowBegin), batch, progress);
            dispatchedRowCount += rankDispatchedRowCount;
        }
        ++sourceRankIdx;
    }
    FlushDispatchRouteBatch<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, winRankAddr, scratch,
                                                                                 batch, progress);
    DrainDispatchCopyBuffers<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, scratch, progress);
    // 所有 source-rank 子段完成后统一发布本核贡献；GMM1 按 tile 累计到完整行数后即可启动。
    PublishGmm1TileReady(syncLayout, params, localExpertId, gmm1TileRowCount,
                         static_cast<int32_t>(coreRange.localExpertRowBegin),
                         static_cast<int32_t>(coreRange.localExpertRowBegin) + dispatchedRowCount);
}

// 原 prefix 仍表示 [expert][source rank] 的真实路由数量，只改变 Dispatch 的目标行排列。
struct DispatchPeerCounts {
    LocalTensor<int32_t> prefix;
    uint32_t expertRankBegin;

    __aicore__ inline uint32_t Get(uint32_t peer) const
    {
        uint32_t index = expertRankBegin + peer;
        int32_t begin = index == 0U ? 0 : prefix.GetValue(index - 1U);
        return static_cast<uint32_t>(prefix.GetValue(index) - begin);
    }
};

// 同一 slice 内各 peer 分段取数，直接落入原连续工作区；GMM/timer 继续使用原 slice 边界。
template <typename ActivationType, typename QuantScaleType, uint32_t PipelineTileM, bool TopkWeightsPrefetch>
__aicore__ inline void DispatchPeerBalancedRows(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                                const MoeSyncWorkspaceLayout& syncLayout, const Params& params,
                                                GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                                uint32_t expertIdx, const ExpertDispatchCoreRange& coreRange,
                                                uint32_t sliceBegin, uint32_t sliceEnd)
{
    DispatchRouteBatch batch{};
    DispatchCopyProgress progress{};
    DispatchPeerCounts counts{scratch.cumsumInfoTensor, expertIdx * common.worldSize};
#if MEGAMOE_PREFILL_PEER_FAST_PATH
    const PeerRowLimits& limits =
        GetCachedPeerRowLimits(scratch.peerRowLimitsCache, counts, expertIdx, common.worldSize);
#else
    const PeerRowLimits limits = GetPeerRowLimits(counts, common.worldSize);
#endif
    const PeerTransferState* state = nullptr;
#if defined(DEEPEP_MEGAMOE_UDMA) && MEGAMOE_PREFILL_PEER_FAST_PATH
    if constexpr (TopkWeightsPrefetch && sizeof(ActivationType) == 1U) {
        if (params.workspaceInfo.dispatchRowPitch &&
            UseForwardPeerCut(params.tilingData->udmaStages, common.worldSize, context.ranksPerNode,
                              limits, sliceBegin, sliceEnd)) {
            state = scratch.peerCuts.PrepareN(counts, limits, common.worldSize, expertIdx, sliceBegin, sliceEnd,
                                              coreRange.localExpertRowBegin);
        }
    }
#endif
    PeerTransferCursor<DispatchPeerCounts> peers(counts, limits, sliceBegin, sliceEnd, coreRange.localExpertRowBegin,
                                                 coreRange.localExpertRowEnd, common.worldSize, common.rankId,
                                                 context.ranksPerNode, state);
    PeerTransfer transfer{};
    while (peers.Next(transfer)) {
        DispatchRankTokens<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
            context, common, params, winRankAddr, scratch, expertIdx,
            static_cast<int32_t>(coreRange.expertGlobalRowBegin), transfer.sourceRank,
            static_cast<int32_t>(transfer.destinationRow), static_cast<int32_t>(transfer.sourceOrdinalBegin),
            static_cast<int32_t>(transfer.sourceOrdinalBegin + transfer.rowCount), batch, progress);
    }
    FlushDispatchRouteBatch<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, winRankAddr, scratch,
                                                                                 batch, progress);
    DrainDispatchCopyBuffers<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, scratch, progress);
#if defined(DEEPEP_MEGAMOE_UDMA) && MEGAMOE_PREFILL_PEER_FAST_PATH
    if (state) scratch.peerCuts.resume = peers.IrregularState();
#endif
    // 每个 owner 仍独占连续目标行；本核所有 peer 段落地后按目标行发布一次贡献。
    PublishGmm1TileReady(syncLayout, params, expertIdx, static_cast<int32_t>(PipelineTileM),
                         static_cast<int32_t>(coreRange.localExpertRowBegin),
                         static_cast<int32_t>(coreRange.localExpertRowEnd));
}

// Only a complete first-wave slot can use its source counts directly.
// Keep adjacent source queues together in the original dispatch order.
// A complete peer is never divided between two workers by this policy.
template <class Counts>
__aicore__ inline WorkRange FirstPeerBand(const Counts& counts, uint32_t worker, uint32_t workers,
                                           uint32_t expert, uint32_t rank, uint32_t peers,
                                           uint32_t ranksPerNode, uint32_t width)
{
    const uint32_t groups = (peers + width - 1U) / width;
    const uint32_t first = (expert * groups) % workers;
    const uint32_t band = (worker + workers - first) % workers;
    if (band >= groups) return {};
    const uint32_t lo = band * width;
    const uint32_t hi = lo + width < peers ? lo + width : peers;
    uint32_t before = 0U, rows = 0U;
    for (uint32_t i = 0; i < hi; ++i) {
        const uint32_t count = counts.Get(GetDispatchPeer(i, rank, peers, ranksPerNode));
        if (i < lo) before += count;
        else rows += count;
    }
    return {before, rows};
}

// Keep the original lane split and destination rows. Batch multiple peer spans
// across adjacent GMM1 tiles (up to context.receiveRows) so multiPeerDirect can
// overlap cross-node GET RTTs, then flush and publish all touched tiles once.
// Keep out-of-line so dense Dispatch does not pay sparse I-cache or stack cost.
template <typename ActivationType, typename QuantScaleType, uint32_t PipelineTileM, bool TopkWeightsPrefetch,
          bool PeerBalanced>
__attribute__((noinline)) __aicore__ inline void DispatchSparseExpertSlice(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                                 const BlockJobContext& blockJob,
                                                 const MoeSyncWorkspaceLayout& syncLayout, const Params& params,
                                                 GM_ADDR* winRankAddr, TokenDispatchScratch<ActivationType>& scratch,
                                                 uint32_t expertIdx, uint32_t expertGlobalRowBegin,
                                                 uint32_t expertGlobalRowEnd, uint32_t waveSliceBegin,
                                                 uint32_t waveSliceEnd, uint32_t turnSliceBegin, uint32_t turnSliceEnd,
                                                 uint32_t sparseLanes)
{
    const uint32_t owner = GetBlockIdx() / GetTaskRation();
    const uint32_t workers = blockJob.totalJobs;
    const uint32_t qp = ForwardUdmaQueueForOwner(params, owner);
    const uint32_t rpn = context.ranksPerNode;
    const uint32_t lanePhase = ((blockJob.jobIndex & 3U) + 4U - (owner & 3U)) & 3U;
    DispatchRouteBatch batch{};
    DispatchCopyProgress progress{};

    constexpr uint32_t kMaxPendingTiles = 16U;
    uint32_t pendingTiles[kMaxPendingTiles];
    uint32_t pendingTileRows[kMaxPendingTiles];
    uint32_t pendingTileCount = 0U;
    uint32_t pendingBatchRows = 0U;
    bool pendingBatchRemote = false;

    auto flushAndPublish = [&]() __aicore__ {
        if (!pendingTileCount) return;
        FlushDispatchRouteBatch<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, winRankAddr,
                                                                                     scratch, batch, progress);
        DrainDispatchCopyBuffers<ActivationType, QuantScaleType, TopkWeightsPrefetch>(context, params, scratch,
                                                                                      progress);
        progress = DispatchCopyProgress{};
        SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID5>();
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        __gm__ int32_t* gmm1TileReadyCount =
            reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.flagDispatchToGmm1Ptr) +
            static_cast<uint64_t>(expertIdx) * syncLayout.dispatchFlagSlotCountPerExpert;
        for (uint32_t i = 0U; i < pendingTileCount; ++i) {
            AscendC::AtomicAdd(gmm1TileReadyCount + static_cast<int64_t>(pendingTiles[i]) * INT_CACHELINE,
                               static_cast<int32_t>(pendingTileRows[i]));
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        pendingTileCount = 0U;
        pendingBatchRows = 0U;
    };

    auto recordPendingTiles = [&](uint32_t beginRow, uint32_t endRow) __aicore__ {
        const uint32_t firstTile = beginRow / PipelineTileM;
        const uint32_t lastTile = (endRow - 1U) / PipelineTileM;
        for (uint32_t tile = firstTile; tile <= lastTile; ++tile) {
            const uint32_t tileBegin = tile * PipelineTileM;
            const uint32_t tileEnd = tileBegin + PipelineTileM;
            const uint32_t lo = beginRow > tileBegin ? beginRow : tileBegin;
            const uint32_t hi = endRow < tileEnd ? endRow : tileEnd;
            const uint32_t rows = hi - lo;
            bool merged = false;
            for (uint32_t i = pendingTileCount; i > 0U; --i) {
                if (pendingTiles[i - 1U] == tile) {
                    pendingTileRows[i - 1U] += rows;
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                pendingTiles[pendingTileCount] = tile;
                pendingTileRows[pendingTileCount] = rows;
                ++pendingTileCount;
            }
        }
    };

    auto handleSpan = [&](uint32_t sourceRank, uint32_t dstRow, uint32_t ordinalBegin, uint32_t rowCount) __aicore__ {
        if (!rowCount) return;
        const bool isRemote =
            MegaMoeUdmaPlan::UseUdmaForPeer(common.rankId, sourceRank, common.worldSize, rpn, sparseLanes);
        WorkRange sub{};
        if (!isRemote) {
            sub = GetBalancedTokenRange(rowCount, owner, workers);
        } else {
            uint32_t lane = 0U;
            if (!MegaMoeUdmaPlan::TokenPeerLane(common.rankId, sourceRank, qp, common.worldSize, rpn, workers,
                                                sparseLanes, lane)) {
                return;
            }
            sub = GetBalancedTokenRange(rowCount, (lane + lanePhase) & 3U, sparseLanes);
        }
        if (!sub.count) return;
#ifdef DEEPEP_MEGAMOE_UDMA
        const uint32_t maxBatchRows = context.receiveRows > 0U ? context.receiveRows : PipelineTileM;
#else
        const uint32_t maxBatchRows = PipelineTileM;
#endif
        for (uint32_t done = 0U; done < sub.count;) {
            const uint32_t row = dstRow + sub.start + done;
            const uint32_t remaining = sub.count - done;
            // Keep remote UDMA batches pure (not mixed with local MTE self copies)
            // and bounded to maxBatchRows so FlushDispatchRouteBatch's multiPeerDirect
            // overlaps multiple peer GET RTTs before a single quiet/publish barrier.
            if (pendingTileCount > 0U &&
                (isRemote != pendingBatchRemote ||
                 (pendingBatchRows + remaining > maxBatchRows && pendingBatchRows > 0U))) {
                flushAndPublish();
            }
            // Bound any single huge span (> maxBatchRows, where multiPeerDirect cannot fire
            // anyway) to one GMM1 tile so early tiles publish immediately to AIC without
            // waiting for later tiles; keep short spans (<= maxBatchRows) merged across tiles.
            const uint32_t room = PipelineTileM - (row % PipelineTileM);
            const uint32_t maxSpanRows =
                remaining > maxBatchRows ? room : (kMaxPendingTiles * PipelineTileM - (row % PipelineTileM));
            const uint32_t take = remaining < maxSpanRows ? remaining : maxSpanRows;
            const uint32_t firstTile = row / PipelineTileM;
            const uint32_t lastTile = (row + take - 1U) / PipelineTileM;
            const uint32_t tilesNeeded = lastTile - firstTile + 1U;
            if (pendingTileCount > 0U && pendingTileCount + tilesNeeded > kMaxPendingTiles) {
                flushAndPublish();
            }
            const uint32_t ordinal = ordinalBegin + sub.start + done;
            DispatchRankTokens<ActivationType, QuantScaleType, TopkWeightsPrefetch>(
                context, common, params, winRankAddr, scratch, expertIdx, static_cast<int32_t>(expertGlobalRowBegin),
                sourceRank, static_cast<int32_t>(row), static_cast<int32_t>(ordinal),
                static_cast<int32_t>(ordinal + take), batch, progress);
            recordPendingTiles(row, row + take);
            pendingBatchRows += take;
            pendingBatchRemote = isRemote;
            done += take;
            if (done < sub.count) {
                flushAndPublish();
            }
        }
    };

    const bool usePeerBalanced = PeerBalanced && (!TopkWeightsPrefetch || expertGlobalRowEnd <= context.maxOutputSize);
    if (usePeerBalanced) {
        DispatchPeerCounts counts{scratch.cumsumInfoTensor, expertIdx * common.worldSize};
#if MEGAMOE_PREFILL_PEER_FAST_PATH
        const PeerRowLimits& limits =
            GetCachedPeerRowLimits(scratch.peerRowLimitsCache, counts, expertIdx, common.worldSize);
#else
        const PeerRowLimits limits = GetPeerRowLimits(counts, common.worldSize);
#endif
        PeerTransferCursor<DispatchPeerCounts> peers(counts, limits, waveSliceBegin, waveSliceEnd, turnSliceBegin,
                                                     turnSliceEnd, common.worldSize, common.rankId, rpn);
        PeerTransfer transfer{};
        while (peers.Next(transfer)) {
            handleSpan(transfer.sourceRank, transfer.destinationRow, transfer.sourceOrdinalBegin, transfer.rowCount);
        }
    } else {
        const uint32_t sliceGlobalBegin = expertGlobalRowBegin + turnSliceBegin;
        const uint32_t sliceGlobalEnd = expertGlobalRowBegin + turnSliceEnd;
        uint32_t sourceRankIdx = FindDispatchSourceRank(common, scratch, expertIdx, sliceGlobalBegin);
        while (sourceRankIdx < common.worldSize) {
            const uint32_t prefixIndex = expertIdx * common.worldSize + sourceRankIdx;
            const uint32_t rankGlobalRowEnd = static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(prefixIndex));
            const uint32_t rankGlobalRowBegin =
                prefixIndex == 0U ? 0U : static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(prefixIndex - 1U));
            if (rankGlobalRowBegin >= sliceGlobalEnd) break;
            const uint32_t lo = sliceGlobalBegin > rankGlobalRowBegin ? sliceGlobalBegin : rankGlobalRowBegin;
            const uint32_t hi = sliceGlobalEnd < rankGlobalRowEnd ? sliceGlobalEnd : rankGlobalRowEnd;
            if (lo < hi) {
                handleSpan(sourceRankIdx, lo - expertGlobalRowBegin, lo - rankGlobalRowBegin, hi - lo);
            }
            ++sourceRankIdx;
        }
    }
    flushAndPublish();
}

/*
 * Dispatch 唯一执行入口：搬运调用方给定的左闭右开专家 token 范围，并发布 GMM1 tile ready。
 * 调用方负责提前规划范围、推进 WAVE/专家位置以及在必要时恢复 prefix；本函数只做范围裁剪、AIV1 分工、
 * 专家/source-rank 拆段和数据发送。共享底层搬运与同步，非量化 Combine 路径可选择 peer 均衡落位。
 */
template <typename ActivationType, typename QuantScaleType, uint32_t PipelineTileM, bool TopkWeightsPrefetch,
          bool PeerBalanced = false>
__aicore__ inline bool DispatchTokenRange(const TokenDispatchConfig& context, const MoeStageCommonConfig& common,
                                          const BlockJobContext& blockJob, const MoeSyncWorkspaceLayout& syncLayout,
                                          const Params& params, GM_ADDR* winRankAddr,
                                          TokenDispatchScratch<ActivationType>& scratch, const ExpertTokenRange& range,
                                          uint32_t localOffset = 0, uint32_t localLimit = UINT32_MAX,
                                          bool frontload = false, bool initialPeers = false)
{
    if constexpr (g_coreType == AIC) {
        return false;
    }
    if (GetSubBlockIdx() != 1U || blockJob.totalJobs == 0U) {
        return false;
    }

    // maxOutputSize 是 Dispatch workspace 的硬边界，先统一裁剪再做分核。
    uint32_t dispatchGlobalRowBegin = static_cast<uint32_t>(
        range.begin.globalTokenIndex < context.maxOutputSize ? range.begin.globalTokenIndex : context.maxOutputSize);
    uint32_t dispatchGlobalRowEnd = static_cast<uint32_t>(
        range.end.globalTokenIndex < context.maxOutputSize ? range.end.globalTokenIndex : context.maxOutputSize);
    if (dispatchGlobalRowEnd <= dispatchGlobalRowBegin) {
        return false;
    }

#ifdef DEEPEP_MEGAMOE_UDMA
    const uint32_t sparseLanes = params.tilingData->udmaSparseLanes;
    if (sparseLanes > 0U && (params.tilingData->udmaStages & MegaMoeTransport::ForwardDispatch) &&
        MegaMoeUdmaPlan::SparseActive(blockJob.totalJobs, sparseLanes)) {
        const uint64_t turnGlobalBegin64 =
            uint64_t(dispatchGlobalRowBegin) + uint64_t(localOffset) * blockJob.totalJobs;
        if (turnGlobalBegin64 >= dispatchGlobalRowEnd) return false;
        const uint32_t turnGlobalBegin = static_cast<uint32_t>(turnGlobalBegin64);
        const uint64_t turnGlobalEnd64 =
            (localLimit == UINT32_MAX) ? uint64_t(dispatchGlobalRowEnd)
                                       : (turnGlobalBegin64 + uint64_t(localLimit) * blockJob.totalJobs);
        const uint32_t turnGlobalEnd =
            turnGlobalEnd64 < dispatchGlobalRowEnd ? static_cast<uint32_t>(turnGlobalEnd64) : dispatchGlobalRowEnd;
        uint32_t lastExpertExclusive = range.end.expertIdx + (range.end.tokenIndexInExpert == 0U ? 0U : 1U);
        if (lastExpertExclusive > common.moeExpertPerRank) lastExpertExclusive = common.moeExpertPerRank;
        for (uint32_t expertIdx = range.begin.expertIdx; expertIdx < lastExpertExclusive; ++expertIdx) {
            const uint32_t expertGlobalRowBegin =
                expertIdx == 0U
                    ? 0U
                    : static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(expertIdx * common.worldSize - 1U));
            const uint32_t expertGlobalRowEnd =
                static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue((expertIdx + 1U) * common.worldSize - 1U));
            if (expertGlobalRowEnd <= turnGlobalBegin || expertGlobalRowBegin >= turnGlobalEnd) continue;
            const uint32_t waveSliceBegin =
                dispatchGlobalRowBegin > expertGlobalRowBegin ? dispatchGlobalRowBegin - expertGlobalRowBegin : 0U;
            const uint32_t waveSliceEnd = dispatchGlobalRowEnd < expertGlobalRowEnd
                                              ? dispatchGlobalRowEnd - expertGlobalRowBegin
                                              : expertGlobalRowEnd - expertGlobalRowBegin;
            const uint32_t turnSliceBegin =
                turnGlobalBegin > expertGlobalRowBegin ? turnGlobalBegin - expertGlobalRowBegin : 0U;
            const uint32_t turnSliceEnd = turnGlobalEnd < expertGlobalRowEnd
                                              ? turnGlobalEnd - expertGlobalRowBegin
                                              : expertGlobalRowEnd - expertGlobalRowBegin;
            DispatchSparseExpertSlice<ActivationType, QuantScaleType, PipelineTileM, TopkWeightsPrefetch, PeerBalanced>(
                context, common, blockJob, syncLayout, params, winRankAddr, scratch, expertIdx, expertGlobalRowBegin,
                expertGlobalRowEnd, waveSliceBegin, waveSliceEnd, turnSliceBegin, turnSliceEnd, sparseLanes);
        }
        return turnGlobalEnd < dispatchGlobalRowEnd;
    }
#endif

    const uint32_t dispatchRowCount = dispatchGlobalRowEnd - dispatchGlobalRowBegin;
    const auto turn = MegaMoeTransport::GetDispatchTurn(blockJob.jobIndex, dispatchGlobalRowBegin,
                                                        localOffset, frontload);
    const WorkRange ownedRange =
        GetRotatedBalancedTokenRange(dispatchRowCount, turn.worker, blockJob.totalJobs, dispatchGlobalRowBegin);
    if (turn.offset >= ownedRange.count) {
        return false;
    }
    const uint32_t remaining = ownedRange.count - turn.offset;
    const uint32_t localRows = remaining < localLimit ? remaining : localLimit;
    const uint32_t coreGlobalRowBegin = dispatchGlobalRowBegin + ownedRange.start + turn.offset;
    const uint32_t coreGlobalRowEnd = coreGlobalRowBegin + localRows;
    uint32_t peerWidth = 0U, shortLimit = 0U;
    if constexpr (PeerBalanced && TopkWeightsPrefetch) {
        if (initialPeers && !frontload && localOffset == 0U && localLimit == UINT32_MAX &&
            dispatchGlobalRowBegin == 0U && dispatchRowCount >= blockJob.totalJobs &&
            range.end.globalTokenIndex <= context.maxOutputSize) {
            // For a complete tile with at most two rows per source on average,
            // split each node's queue between two workers. Keep a source intact
            // and widen bands as needed to fit the available dispatch workers.
            const uint32_t target = (context.ranksPerNode + 1U) / 2U;
            const uint32_t minimum = (common.worldSize + blockJob.totalJobs - 1U) / blockJob.totalJobs;
            peerWidth = target < minimum ? minimum : target;
            const uint32_t limit = common.worldSize * 2U;
            shortLimit = limit < PipelineTileM ? limit : PipelineTileM;
        }
    }

    // end 位于专家内部时需要包含该专家；恰好位于专家边界时 end.expertIdx 已指向下一专家。
    uint32_t lastExpertExclusive = range.end.expertIdx + (range.end.tokenIndexInExpert == 0U ? 0U : 1U);
    if (lastExpertExclusive > common.moeExpertPerRank) {
        lastExpertExclusive = common.moeExpertPerRank;
    }
    for (uint32_t expertIdx = range.begin.expertIdx; expertIdx < lastExpertExclusive; ++expertIdx) {
        uint32_t expertGlobalRowBegin =
            expertIdx == 0U
                ? 0U
                : static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue(expertIdx * common.worldSize - 1U));
        uint32_t expertGlobalRowEnd =
            static_cast<uint32_t>(scratch.cumsumInfoTensor.GetValue((expertIdx + 1U) * common.worldSize - 1U));
        uint32_t bandBegin = coreGlobalRowBegin;
        uint32_t bandEnd = coreGlobalRowEnd;
        if (peerWidth && expertGlobalRowEnd > expertGlobalRowBegin &&
            expertGlobalRowEnd <= dispatchGlobalRowEnd &&
            expertGlobalRowEnd - expertGlobalRowBegin <= shortLimit) {
            const DispatchPeerCounts counts{scratch.cumsumInfoTensor, expertIdx * common.worldSize};
            const WorkRange band = FirstPeerBand(counts, blockJob.jobIndex, blockJob.totalJobs, expertIdx,
                                                 common.rankId, common.worldSize, context.ranksPerNode, peerWidth);
            if (!band.count) continue;
            bandBegin = expertGlobalRowBegin + band.start;
            bandEnd = bandBegin + band.count;
        }
        if (expertGlobalRowEnd <= bandBegin) continue;
        if (expertGlobalRowBegin >= bandEnd) {
            if (peerWidth) continue;  // Another short slot may belong to this worker.
            break;
        }
        uint32_t overlapGlobalRowBegin = bandBegin > expertGlobalRowBegin ? bandBegin : expertGlobalRowBegin;
        uint32_t overlapGlobalRowEnd = bandEnd < expertGlobalRowEnd ? bandEnd : expertGlobalRowEnd;
        if (overlapGlobalRowBegin < overlapGlobalRowEnd) {
            // 将本核的全局连续区间投影为当前专家内的局部 row 区间。
            ExpertDispatchCoreRange expertRange{expertGlobalRowBegin, overlapGlobalRowBegin - expertGlobalRowBegin,
                                                overlapGlobalRowEnd - expertGlobalRowBegin};
            if constexpr (PeerBalanced) {
                if constexpr (TopkWeightsPrefetch) {
                    // A clipped expert can save only the canonical rows that fit in its output buffer.
                    if (expertGlobalRowEnd > context.maxOutputSize) {
                        DispatchOwnedExpertRows<ActivationType, QuantScaleType, PipelineTileM, TopkWeightsPrefetch>(
                            context, common, syncLayout, params, winRankAddr, scratch, expertIdx, expertRange);
                        continue;
                    }
                }
                uint32_t sliceBegin =
                    dispatchGlobalRowBegin > expertGlobalRowBegin ? dispatchGlobalRowBegin - expertGlobalRowBegin : 0U;
                uint32_t sliceEnd = dispatchGlobalRowEnd < expertGlobalRowEnd
                                        ? dispatchGlobalRowEnd - expertGlobalRowBegin
                                        : expertGlobalRowEnd - expertGlobalRowBegin;
                DispatchPeerBalancedRows<ActivationType, QuantScaleType, PipelineTileM, TopkWeightsPrefetch>(
                    context, common, syncLayout, params, winRankAddr, scratch, expertIdx, expertRange, sliceBegin,
                    sliceEnd);
            } else {
                DispatchOwnedExpertRows<ActivationType, QuantScaleType, PipelineTileM, TopkWeightsPrefetch>(
                    context, common, syncLayout, params, winRankAddr, scratch, expertIdx, expertRange);
            }
        }
    }
    return frontload ? localOffset == 0U : localRows < remaining;
}

template <typename ActivationType>
__aicore__ inline void LoadMteExpertCounts(const MoeStageCommonConfig& common, const Params& params,
                                           TokenDispatchScratch<ActivationType>& scratch, uint32_t expectedEpoch)
{
    const uint32_t stride = static_cast<uint32_t>(CalcMteExpertCountRankStride(common.moeExpertPerRank));
    const uint32_t wireWords = common.worldSize * stride;
    const auto& buffers = params.tilingData->dispatchBufferConfig;
    const uint64_t availableBytes = static_cast<uint64_t>(buffers.routeItemsPerBatch) * sizeof(int32_t) +
                                    static_cast<uint64_t>(buffers.bufferCount) * buffers.copyBufferBytes;
    __gm__ int32_t* wire = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.expertCountRecvPtr);
    if (static_cast<uint64_t>(wireWords) * sizeof(int32_t) <= availableBytes) {
        const uint32_t stagingAddr = static_cast<uint32_t>(scratch.validTopkIndexTensor.GetPhyAddr());
        LocalTensor<int32_t> snapshot(TPosition::VECCALC, stagingAddr, wireWords);
        GlobalTensor<int32_t> global;
        global.SetGlobalBuffer(wire);
        uint32_t stale = 0;
        do {
            SyncFuncStatic<AscendC::HardEvent::V_MTE2, SYNC_EVENT_ID2>();
            DataCopyPad(snapshot, global, {1U, static_cast<uint32_t>(wireWords * sizeof(int32_t)), 0U, 0U, 0U},
                        {false, 0U, 0U, 0U});
            SyncFuncStatic<AscendC::HardEvent::MTE2_V, SYNC_EVENT_ID2>();
            asc_vf_call<CheckTransposeExpertCountsVF>(
                reinterpret_cast<__ubuf__ uint32_t*>(snapshot.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(scratch.cumsumInfoTensor.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(scratch.expertTokenNumsOutTensor.GetPhyAddr()), common.worldSize,
                common.moeExpertPerRank, stride, expectedEpoch);
            SyncFuncStatic<AscendC::HardEvent::V_S, SYNC_EVENT_ID2>();
            stale = static_cast<uint32_t>(scratch.expertTokenNumsOutTensor.GetValue(0));
            if (stale != 0U) {
                int64_t startCycle = AscendC::GetSystemCycle();
                while (AscendC::GetSystemCycle() - startCycle < GM_FLAG_POLL_BACKOFF_CYCLES) {
                }
            }
        } while (stale != 0U);
        return;
    }
    // Unusual small-token-buffer / large-expert-table shapes retain a bounded-UB path.
    for (uint32_t expert = 0; expert < common.moeExpertPerRank; ++expert) {
        for (uint32_t source = 0; source < common.worldSize; ++source) {
            __gm__ int32_t* address = wire + source * stride + expert;
            int32_t value = ReadGmByPassDCache(address);
            while ((static_cast<uint32_t>(value) >> 24) != expectedEpoch) {
                int64_t startCycle = AscendC::GetSystemCycle();
                while (AscendC::GetSystemCycle() - startCycle < GM_FLAG_POLL_BACKOFF_CYCLES) {
                }
                value = ReadGmByPassDCache(address);
            }
            scratch.cumsumInfoTensor.SetValue(expert * common.worldSize + source, value & 0x00FFFFFF);
        }
    }
}

// Wave 进入逐专家流水前一次准备完整 count 表；每个物理 block 只发布一次 ready。
// W4 Wave-ahead 路径同时将 prefix 持久化到 GM，避免后续 Activation 覆盖 UB 后丢失 Dispatch 状态。
template <bool NeedCumsumReload = false, typename ActivationType>
__aicore__ inline void PrepareMoeExpertTokenCountTable(const MoeStageCommonConfig& common,
                                                       const BlockWorkspaceContext& countWorkspace,
                                                       const Params& params,
                                                       TokenDispatchScratch<ActivationType>& scratch)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (GetSubBlockIdx() != 1U) {
        return;
    }

    uint32_t rawCountElementCount = common.worldSize * common.moeExpertPerRank;
    // 每次重新准备输入路由都失效缓存。不能仅靠 expertId，否则重复 launch 可能复用旧计数。
    scratch.peerRowLimitsCache = {};
#ifdef DEEPEP_MEGAMOE_UDMA
    scratch.peerCuts = {};
#endif
    const int32_t expectEpoch = ForwardCountTag<false>(params.peermemInfo.rankSyncInWorldPtr, 0U);
    if (UseDecodeRailRouting(params.tilingData)) {
        LoadMteExpertCounts(common, params, scratch, static_cast<uint32_t>(expectEpoch));
    } else {
        GlobalTensor<int32_t> expertCountGlobal;
        expertCountGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.expertCountRecvPtr));
        DataCopyPad(scratch.cumsumInfoTensor, expertCountGlobal,
                    {1U, rawCountElementCount * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    {true, 0U, 0U, 0U});
        SyncFuncStatic<AscendC::HardEvent::MTE2_V, SYNC_EVENT_ID2>();

        /*
         * 到达校验：count 槽高 8 位为发送侧写入的 launch epoch(与 rankSync 计数槽同源,见
         * send_mask.h PublishExpertCounts)。跨卡同步信号与 count 数据跨源/跨通道无到达序,
         * 同步放行不代表 count 已落地——先向量校验整个快照，失败则按原协议从 GM 轮询。
         */
        asc_vf_call<CheckExpertCountEpochVF>(
            reinterpret_cast<__ubuf__ uint32_t*>(scratch.cumsumInfoTensor.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(scratch.expertTokenNumsOutTensor.GetPhyAddr()), rawCountElementCount,
            static_cast<uint32_t>(expectEpoch));
        SyncFuncStatic<AscendC::HardEvent::V_S, SYNC_EVENT_ID2>();
        if (scratch.expertTokenNumsOutTensor.GetValue(0) != 0) {
            // 快照尚未全部到达：保留原 bypass-DCache 轮询，不引入反复 DMA 的可见性假设。
            // VF 已剥离 UB epoch，因此回退必须从 GM 重读，不能再次判断 UB 高位。
            __gm__ int32_t* rawCountGm = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.expertCountRecvPtr);
            for (uint32_t slotIdx = 0U; slotIdx < rawCountElementCount; ++slotIdx) {
                int32_t slotValue = AscendC::ReadGmByPassDCache(rawCountGm + slotIdx);
                while (((slotValue >> 24) & 0xFF) != expectEpoch) {
                    int64_t startCycle = AscendC::GetSystemCycle();
                    while (AscendC::GetSystemCycle() - startCycle < GM_FLAG_POLL_BACKOFF_CYCLES) {
                    }
                    slotValue = AscendC::ReadGmByPassDCache(rawCountGm + slotIdx);
                }
                scratch.cumsumInfoTensor.SetValue(slotIdx, slotValue & 0x00FFFFFF);
            }
        }
    }
    SyncFuncStatic<AscendC::HardEvent::S_V, SYNC_EVENT_ID2>();

    ComputeExpertCountTables(scratch.cumsumInfoTensor, scratch.expertTokenNumsOutTensor, common.moeExpertPerRank,
                             common.worldSize, params.tilingData->maxOutputSize);
    SyncFuncStatic<AscendC::HardEvent::V_S, SYNC_EVENT_ID2>();
    uint64_t countOffset = GetExpertCountWorkspaceOffset(countWorkspace, common.moeExpertPerRank, 0U, true);
    SyncFuncStatic<AscendC::HardEvent::V_MTE3, SYNC_EVENT_ID2>();
    DataCopyPad(scratch.expertRevNumsGlobalTensor[countOffset], scratch.expertTokenNumsOutTensor,
                {1U, common.moeExpertPerRank * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U});
    if constexpr (NeedCumsumReload) {
        DataCopyPad(scratch.cumsumInfoGlobalTensor, scratch.cumsumInfoTensor,
                    {1U, rawCountElementCount * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U});
    }
    SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID2>();

    __gm__ int32_t* countTableReady =
        reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.flagSendCntCalToUpdParamsPtr) +
        static_cast<uint64_t>(countWorkspace.blockIdx) * INT_CACHELINE;
    DataSyncBarrier<MemDsbT::ALL>();
    WriteGmByPassDCache(countTableReady, static_cast<int32_t>(1));
    DataSyncBarrier<MemDsbT::ALL>();
}

/*
 * W4 的 Activation/SwiGLU 会覆盖 AIV1 UB 0 开始的 prefix 表。调用方在执行 DispatchTokenRange 前，
 * 从当前物理 block 的 GM 备份恢复“首专家前缀 + 本次范围覆盖的专家前缀”。
 */
template <typename ActivationType>
__aicore__ inline void ReloadDispatchCumsumRange(const MoeStageCommonConfig& common,
                                                 TokenDispatchScratch<ActivationType>& scratch, uint32_t firstExpertIdx,
                                                 uint32_t lastExpertIdx)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (GetSubBlockIdx() != 1U) {
        return;
    }

    if (firstExpertIdx >= common.moeExpertPerRank || firstExpertIdx > lastExpertIdx) {
        return;
    }
    if (lastExpertIdx >= common.moeExpertPerRank) {
        lastExpertIdx = common.moeExpertPerRank - 1U;
    }
    constexpr uint32_t INT32_PER_32B = ALIGN_32 / sizeof(int32_t);
    uint32_t requiredBeginIndex = firstExpertIdx == 0U ? 0U : firstExpertIdx * common.worldSize - 1U;
    uint32_t alignedBeginIndex = requiredBeginIndex / INT32_PER_32B * INT32_PER_32B;
    uint32_t requiredEndIndex = (lastExpertIdx + 1U) * common.worldSize;
    uint32_t reloadElementCount = requiredEndIndex - alignedBeginIndex;
    DataCopyPad(scratch.cumsumInfoTensor[alignedBeginIndex], scratch.cumsumInfoGlobalTensor[alignedBeginIndex],
                {1U, reloadElementCount * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, {true, 0U, 0U, 0U});
    SyncFuncStatic<AscendC::HardEvent::MTE2_S, SYNC_EVENT_ID2>();
}

template <typename ActivationType>
__aicore__ inline void ExportCompactExpertTokenCounts(const MoeStageCommonConfig& common,
                                                      const BlockWorkspaceContext& countWorkspace, const Params& params,
                                                      TokenDispatchScratch<ActivationType>& scratch)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (GetSubBlockIdx() != 1U || countWorkspace.blockIdx != 0U) {
        return;
    }

    uint64_t countOffset = GetExpertCountWorkspaceOffset(countWorkspace, common.moeExpertPerRank, 0U, true);
    GlobalTensor<int32_t> expertRevTokenNums;
    expertRevTokenNums.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.expertRevTokenNumsPtr));
    DataCopyPad(scratch.expertTokenNumsOutTensor, expertRevTokenNums[countOffset],
                {1U, common.moeExpertPerRank * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, {true, 0U, 0U, 0U});
    SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID2>();

    GlobalTensor<int32_t> expertTokenNumsOut;
    expertTokenNumsOut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertTokenNumsOutGmAddr));
    DataCopyPad(expertTokenNumsOut, scratch.expertTokenNumsOutTensor,
                {1U, common.moeExpertPerRank * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U});
    SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
    if (params.tilingData->savedExpertOffsets) {
        // Use the same physical counts just exported for the W8A8 forward.
        auto* offsets = reinterpret_cast<__gm__ int32_t*>(params.tilingData->savedExpertOffsets);
        int32_t rows = 0;
        WriteGmByPassDCache(offsets, rows);
        for (uint32_t expert = 0; expert < common.moeExpertPerRank; ++expert) {
            rows += scratch.expertTokenNumsOutTensor.GetValue(expert);
            WriteGmByPassDCache(offsets + expert + 1, rows);
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }
}

}  // namespace MegaMoeImpl

#endif  // MEGA_MOE_TOKEN_DISPATCH_H
