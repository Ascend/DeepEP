// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#ifndef MEGA_MOE_UNPERMUTE_H
#define MEGA_MOE_UNPERMUTE_H
#include "../common/mega_moe_mxfp8_utils.hpp"
#include "kernels/mega_moe_common/common/mega_moe_utils.hpp"
#ifdef DEEPEP_MEGAMOE_ROCE
#include "kernels/mega_moe_ep32/common/mega_moe_roce.hpp"
#include "kernels/mega_moe_ep32/stage/mega_moe_route_host_masks.hpp"
#include "kernels/mega_moe_ep32/stage/mega_moe_combine_vf.hpp"
#endif

namespace MegaMoeImpl {

using namespace AscendC;

struct TokenUnpermuteConfig {
    AivJobContext job;
    uint32_t quantTokenSizeBytes;
    uint32_t fullTokenChunkJobCount;
    MegaMoeUnpermuteBufferConfig fullTokenChunkConfig;
    MegaMoeUnpermuteBufferConfig tailTokenChunkConfig;
};

struct TokenUnpermuteScratch {
#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
    static constexpr uint32_t maxRows = (HIERARCHICAL_MAX_TOKENS + 55U) / 56U;
#else
    static constexpr uint32_t outputJobs = 2U * BF16_DECODE_AICS - HIERARCHICAL_COMBINE_QPS;
#if defined(DEEPEP_EP32_BALANCED_PACKTAIL)
    static constexpr uint32_t maxRows = 32U;
#else
    static constexpr uint32_t maxRows = (BF16_DECODE_MAX_TOKENS + outputJobs - 1U) / outputJobs;
#endif
#endif
#ifdef DEEPEP_EP32_NATIVE
    bool remote[maxRows]{};
#else
    uint32_t acquiredQps = 0;
    int32_t incomingQp[maxRows]{};
#endif
    uint32_t localMasks[maxRows]{};
    uint32_t firstOutput = 0;
#ifdef DEEPEP_EP32_NATIVE
    uint32_t producers[maxRows]{};
    uint32_t acquiredRanks = 0;
    uint32_t sharedGroup = ~0U;
#endif
#endif
    LocalTensor<bfloat16_t> dataResTensor;
    LocalTensor<float> dataResFp32Tensor;
    LocalTensor<float> topKWeightsTensor;
    LocalTensor<float> fp32ScaleTensor;
    LocalTensor<bfloat16_t> bf16ScaleTensor;
    LocalTensor<bfloat16_t> topKWeightsBf16Tensor;
};

// 加载并转换一批 top-k 权重。
template <typename TopkWeightsType>
__aicore__ inline void LoadTokenUnpermuteWeights(const MoeStageCommonConfig& common, const Params& params,
                                                 TokenUnpermuteScratch& scratch, int32_t jobOffset,
                                                 int32_t batchTokenOffset, int32_t batchTokenCount)
{
    if constexpr (Std::IsSame<TopkWeightsType, float>::value) {
        GlobalTensor<float> topKWeightsGm;
        topKWeightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.probsGmAddr));
        DataCopyPad(scratch.topKWeightsTensor,
                    topKWeightsGm[static_cast<uint64_t>(jobOffset + batchTokenOffset) * common.topK],
                    {1U, static_cast<uint32_t>(batchTokenCount * common.topK * sizeof(float)), 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    }
    if constexpr (Std::IsSame<TopkWeightsType, bfloat16_t>::value) {
        GlobalTensor<bfloat16_t> topKWeightsGm;
        topKWeightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.probsGmAddr));
        DataCopyPad(scratch.topKWeightsBf16Tensor,
                    topKWeightsGm[static_cast<uint64_t>(jobOffset + batchTokenOffset) * common.topK],
                    {1U, static_cast<uint32_t>(batchTokenCount * common.topK * sizeof(bfloat16_t)), 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
        SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID2>();
        Cast(scratch.topKWeightsTensor, scratch.topKWeightsBf16Tensor, RoundMode::CAST_NONE,
             batchTokenCount * common.topK);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
}

// 将一个 MoE 专家的输入搬入 UB，并按 Combine 模式完成 Cast 或 MXFP8 反量化。
template <uint8_t CombineMode>
__aicore__ inline void LoadMoeExpertInput(const TokenUnpermuteConfig& context, const MoeStageCommonConfig& common,
                                          TokenUnpermuteScratch& scratch, const GlobalTensor<bfloat16_t>& expandedX,
                                          uint64_t expertInputIndex, TEventID event,
                                          LocalTensor<bfloat16_t>& dataInBf16, LocalTensor<float>& dataInFp32)
{
    WaitFlag<HardEvent::V_MTE2>(event);
    if constexpr (CombineMode == COMBINE_NO_QUANT) {
        DataCopy(dataInBf16, expandedX[expertInputIndex * common.tokenHiddenDim], common.tokenHiddenDim);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        Cast(dataInFp32, dataInBf16, RoundMode::CAST_NONE, common.tokenHiddenDim);
    } else {
        uint32_t quantTokenElementCount = context.quantTokenSizeBytes / sizeof(bfloat16_t);
        DataCopy(dataInBf16, expandedX[expertInputIndex * quantTokenElementCount], quantTokenElementCount);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        uint32_t nScale = Ops::Base::CeilDiv(common.tokenHiddenDim, static_cast<uint32_t>(MXFP_SCALE_GROUP_NUM));
        using Fp8Type = typename std::conditional<CombineMode == MXFP8_E4M3_COMM_QUANT, fp8_e4m3fn_t, fp8_e5m2_t>::type;
        Mxfp8::DeQuantMxFp8<Fp8Type, bfloat16_t>(dataInBf16, dataInFp32, scratch.bf16ScaleTensor,
                                                 scratch.fp32ScaleTensor, nScale, common.tokenHiddenDim);
    }
}

// 累加一个 token 对应的全部 MoE 专家输入。
template <uint8_t CombineMode, bool TopkWeightsPrefetch>
__aicore__ inline void AccumulateMoeExpertsForToken(const TokenUnpermuteConfig& context,
                                                    const MoeStageCommonConfig& common, TokenUnpermuteScratch& scratch,
                                                    int32_t tokenIdx, int32_t localIdx,
                                                    const GlobalTensor<bfloat16_t>& expandedX,
                                                    const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    for (int32_t expertIdx = 0; expertIdx < static_cast<int32_t>(common.topK); ++expertIdx) {
        int32_t accumulationItemIdx = localIdx * static_cast<int32_t>(common.topK + common.sharedExpertNum) + expertIdx;
        int32_t inputBufferIdx = accumulationItemIdx % bufferConfig.inputBufferCount;
        TEventID event = static_cast<TEventID>(inputBufferIdx);
        LocalTensor<bfloat16_t> dataInBf16 =
            scratch.dataResTensor[(inputBufferIdx + 1) * bufferConfig.bf16SlotElementCount];
        LocalTensor<float> dataInFp32 =
            scratch.dataResFp32Tensor[(inputBufferIdx + 1) * bufferConfig.fp32SlotElementCount];
        uint64_t expertInputIndex = static_cast<uint64_t>(tokenIdx) * common.topK + expertIdx;
        LoadMoeExpertInput<CombineMode>(context, common, scratch, expandedX, expertInputIndex, event, dataInBf16,
                                        dataInFp32);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
        PipeBarrier<PIPE_V>();
        if (expertIdx == 0) {
            if constexpr (TopkWeightsPrefetch) {
                DataCopy(scratch.dataResFp32Tensor, dataInFp32, common.tokenHiddenDim);
            } else {
                float expertScale = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + expertIdx);
                Muls(scratch.dataResFp32Tensor, dataInFp32, expertScale, common.tokenHiddenDim);
            }
        } else {
            if constexpr (!TopkWeightsPrefetch) {
                float expertScale = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + expertIdx);
                Muls(dataInFp32, dataInFp32, expertScale, common.tokenHiddenDim);
                PipeBarrier<PIPE_V>();
            }
            Add(scratch.dataResFp32Tensor, scratch.dataResFp32Tensor, dataInFp32, common.tokenHiddenDim);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE2>(event);
    }
}

#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
__aicore__ inline void AcquireLocalRows(const Params& params, TokenUnpermuteScratch& scratch, uint32_t index)
{
    uint32_t pending = scratch.producers[index] & ~scratch.acquiredRanks;
    if (pending && static_cast<uint32_t>(ReadGmByPassDCache(ClosureSlot(params, 97U))) ==
                       params.tilingData->hierarchicalSequence) {
        DataSyncBarrier<MemDsbT::DDR>();
        scratch.acquiredRanks = 0xffffU;
        pending = 0;
    }
    while (pending) {
        const uint32_t rank = __builtin_ctz(pending);
        WaitUntilGmFlagEquals(ClosureSlot(params, 80U + rank), params.tilingData->hierarchicalSequence);
        scratch.acquiredRanks |= 1U << rank;
        pending &= pending - 1U;
    }
}
#endif
// Weighted gateway mode receives one FP32 sum for the remote host. Raw remote
// top-k slots remain untouched and must never be read or weighted a second time.
__aicore__ inline void AccumulateHierarchicalReducedToken(const TokenUnpermuteConfig& context,
                                                          const MoeStageCommonConfig& common, const Params& params,
                                                          TokenUnpermuteScratch& scratch, int32_t tokenIdx,
                                                          int32_t localIdx, const GlobalTensor<bfloat16_t>& expandedX,
                                                          const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    // Borrow an input slot, not the BF16 output slot: the previous token's MTE3
    // may still be reading that output. Return the slot event before normal use.
    uint32_t localMask = 0U;
    bool hasRemote = false;
    if (UseInputEarlyClosure(params.tilingData, params.inputScaleGmAddr != nullptr) && params.tilingData->aicNum == BF16_DECODE_AICS) {
        localMask = scratch.localMasks[tokenIdx - scratch.firstOutput];
#ifdef DEEPEP_EP32_NATIVE
        hasRemote = scratch.remote[tokenIdx - scratch.firstOutput];
        AcquireLocalRows(params, scratch, tokenIdx - scratch.firstOutput);
#else
        hasRemote = scratch.incomingQp[tokenIdx - scratch.firstOutput] >= 0;
#endif
    } else {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        auto ids = scratch.dataResFp32Tensor[bufferConfig.fp32SlotElementCount].template ReinterpretCast<int32_t>();
#ifdef DEEPEP_EP32_INT64_IDS
        LoadWideRouteIds(ids, ids[32], params.expertIdxGmAddr, tokenIdx * common.topK, common.topK);
#else
        GlobalTensor<int32_t> idsGm;
        idsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr));
        DataCopyPad(ids, idsGm[static_cast<uint64_t>(tokenIdx) * common.topK], {1U, common.topK * 4U, 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
#endif
        const uint32_t expertsPerHost = HIERARCHICAL_RANKS_PER_HOST * common.moeExpertPerRank;
        for (uint32_t k = 0U; k < common.topK; ++k) {
            const uint32_t host = static_cast<uint32_t>(ids.GetValue(k)) / expertsPerHost;
            hasRemote |= host == (1U - HierarchicalHost(common.rankId));
            if (host == HierarchicalHost(common.rankId)) {
                localMask |= uint32_t{1} << k;
            }
        }
        SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
#ifdef DEEPEP_EP32_DIRECT96
    // Submit every local run before waiting on shared or remote progress.
    SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
    for (uint32_t k = 0; k < Direct96::Active::topK;) {
        if (!(localMask & (1U << k))) { ++k; continue; }
        const uint32_t start = k++;
        while (k < Direct96::Active::topK && (localMask & (1U << k))) ++k;
        DataCopy(scratch.dataResTensor[(start + 1U) * Direct96::Active::hidden], expandedX[(tokenIdx * Direct96::Active::topK + start) * Direct96::Active::hidden],
                 (k - start) * Direct96::Active::hidden);
    }
#else
    bool first = true;
#ifdef DEEPEP_EP32_NATIVE
    uint32_t start = 0;
    const uint32_t run = ConsecutiveSlots(localMask, start);
    if (run && run <= bufferConfig.inputBufferCount) {
        for (uint32_t i = 0; i < run; ++i) WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(i));
        auto input = scratch.dataResTensor[bufferConfig.bf16SlotElementCount];
        DataCopy(input, expandedX[(tokenIdx * common.topK + start) * common.tokenHiddenDim],
                 run * common.tokenHiddenDim);
        SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
        asc_vf_call<SumConsecutiveVF>(reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(scratch.topKWeightsTensor.GetPhyAddr()) + localIdx * common.topK + start,
            reinterpret_cast<__ubuf__ float*>(scratch.dataResFp32Tensor.GetPhyAddr()), run, common.tokenHiddenDim);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < run; ++i) SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(i));
        localMask = 0;
        first = false;
    }
#else
    const uint32_t allMask = 0xffffffffU >> (32U - common.topK);
    if (localMask == allMask) {
        AccumulateMoeExpertsForToken<COMBINE_NO_QUANT, false>(context, common, scratch, tokenIdx, localIdx, expandedX,
                                                              bufferConfig);
        return;
    }
#endif
    for (uint32_t k = 0U; k < common.topK; ++k) {
        if ((localMask & (uint32_t{1} << k)) == 0U) {
            continue;
        }
        const uint32_t index = (localIdx * (common.topK + common.sharedExpertNum) + k) % bufferConfig.inputBufferCount;
        const TEventID event = static_cast<TEventID>(index);
        auto inputBf16 = scratch.dataResTensor[(index + 1U) * bufferConfig.bf16SlotElementCount];
        auto inputFp32 = scratch.dataResFp32Tensor[(index + 1U) * bufferConfig.fp32SlotElementCount];
        LoadMoeExpertInput<COMBINE_NO_QUANT>(context, common, scratch, expandedX,
                                             static_cast<uint64_t>(tokenIdx) * common.topK + k, event, inputBf16,
                                             inputFp32);
        const float weight = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + k);
        SyncFuncStatic<HardEvent::S_V, EVENT_ID0>();
        PipeBarrier<PIPE_V>();
        if (first) {
            Muls(scratch.dataResFp32Tensor, inputFp32, weight, common.tokenHiddenDim);
            first = false;
        } else {
            Muls(inputFp32, inputFp32, weight, common.tokenHiddenDim);
            PipeBarrier<PIPE_V>();
            Add(scratch.dataResFp32Tensor, scratch.dataResFp32Tensor, inputFp32, common.tokenHiddenDim);
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(event);
    }
    if (!hasRemote) {
        if (first) Duplicate(scratch.dataResFp32Tensor, 0.0F, common.tokenHiddenDim);
        PipeBarrier<PIPE_V>();
        return;
    }
    // Acquire the remote partial while the vector pipe finishes using the local input slot.
#ifdef DEEPEP_EP32_TOKEN_EPOCH
    auto* suffix = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.combinePartialRecvPtr) +
                   static_cast<uint64_t>(tokenIdx) * PartialStride(common.tokenHiddenDim) +
                   RETURN_BYTES / sizeof(int32_t) - 1U;
    RoceWaitCommit(suffix, params.tilingData->hierarchicalSequence,
                   HierarchicalGateway(common.rankId), nullptr, ~0U, tokenIdx);
#else
    if (UseInputEarlyClosure(params.tilingData, params.inputScaleGmAddr != nullptr) && params.tilingData->aicNum == BF16_DECODE_AICS) {
#ifdef DEEPEP_EP32_NATIVE
        auto* row = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.combinePartialRecvPtr) +
                    static_cast<uint64_t>(tokenIdx) * PartialStride(common.tokenHiddenDim);
        RoceWaitCommit(row + common.tokenHiddenDim, params.tilingData->hierarchicalSequence,
                       HierarchicalGateway(common.rankId), nullptr, ~0U, tokenIdx);
#else
        const uint32_t qp = scratch.incomingQp[tokenIdx - scratch.firstOutput];
        if ((scratch.acquiredQps & (1U << qp)) == 0) {
            auto* commit = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.combineReduceCommitPtr +
                                                             qp * HIERARCHICAL_FLAG_BYTES);
            RoceWaitCommit(commit, params.tilingData->hierarchicalSequence,
                           HierarchicalGateway(common.rankId), nullptr, qp + 1U);
            scratch.acquiredQps |= 1U << qp;
        }
#endif
    }
#endif
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    auto partial = scratch.dataResFp32Tensor[bufferConfig.fp32SlotElementCount];
    GlobalTensor<float> partialGm;
    partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.peermemInfo.combinePartialRecvPtr));
#if defined(DEEPEP_EP32_PACKTAIL) && !defined(DEEPEP_EP32_FP32_RETURN)
    auto codes = scratch.dataResTensor[bufferConfig.bf16SlotElementCount].ReinterpretCast<float>();
    DataCopy(codes, partialGm[static_cast<uint64_t>(tokenIdx) * PartialStride(common.tokenHiddenDim)],
             RETURN_BYTES / sizeof(float));
    SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
    asc_vf_call<DecodeReturnVF>(reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ float*>(partial.GetPhyAddr()));
    PipeBarrier<PIPE_V>();
#else
    DataCopy(partial, partialGm[static_cast<uint64_t>(tokenIdx) * PartialStride(common.tokenHiddenDim)],
             common.tokenHiddenDim);
    SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
#endif
    if (first) {
        DataCopy(scratch.dataResFp32Tensor, partial, common.tokenHiddenDim);
    } else {
        Add(scratch.dataResFp32Tensor, scratch.dataResFp32Tensor, partial, common.tokenHiddenDim);
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
#endif
}

#endif
// 等待该共享专家的 GMM2 结果就绪后累加进当前 token（等待与累加是一体动作，调用方无需分两步）。
template <uint32_t Gmm1TileM>
__aicore__ inline void AccumulateSharedExpertForToken(const MoeStageCommonConfig& common, const Params& params,
                                                      TokenUnpermuteScratch& scratch, int32_t tokenIdx,
                                                      int32_t localIdx, uint32_t sharedExpertIdx,
                                                      const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    uint32_t tokenGroupIndex = static_cast<uint32_t>(tokenIdx) / Gmm1TileM;
    uint32_t tokenGroupCount = Ops::Base::CeilDiv(common.tokenNum, Gmm1TileM);
    uint64_t sharedExpertStride = static_cast<uint64_t>(tokenGroupCount) * INT_CACHELINE;
    __gm__ int32_t* counterAddr = GetCombineSyncCounterAddress(
        reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.sharedExpertGmm2TileCounterPtr) +
            static_cast<uint64_t>(sharedExpertIdx) * sharedExpertStride,
        tokenGroupIndex);
#ifdef DEEPEP_MEGAMOE_ROCE
    const auto sharedPolicy = SelectSharedExpertPolicy(params.tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4,
                                                       common.sharedExpertNum, common.tokenNum, params.tilingData->sharedFp8);
#else
    const auto sharedPolicy = SelectSharedExpertPolicy(params.tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4,
                                                       common.sharedExpertNum, common.tokenNum);
#endif
    uint32_t gmm2NTilesPerGroup = Ops::Base::CeilDiv(common.tokenHiddenDim, sharedPolicy.gmm2TileN);
#ifdef DEEPEP_EP32_BS96
    if (scratch.sharedGroup != tokenGroupIndex) {
        WaitUntilGmFlagEquals(counterAddr, static_cast<int32_t>(gmm2NTilesPerGroup));
        scratch.sharedGroup = tokenGroupIndex;
    }
#else
    WaitUntilGmFlagEquals(counterAddr, static_cast<int32_t>(gmm2NTilesPerGroup));
#endif

    GlobalTensor<bfloat16_t> sharedResult;
    sharedResult.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.sharedExpertResultPtr));
#ifdef DEEPEP_EP32_DIRECT96
    SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
    DataCopy(scratch.dataResTensor[(Direct96::Active::topK + 1U) * NATIVE_H], sharedResult[tokenIdx * NATIVE_H], NATIVE_H);
#else
    int32_t accumulationItemIdx = localIdx * static_cast<int32_t>(common.topK + common.sharedExpertNum) +
                                  static_cast<int32_t>(common.topK + sharedExpertIdx);
    int32_t inputBufferIdx = accumulationItemIdx % bufferConfig.inputBufferCount;
    TEventID event = static_cast<TEventID>(inputBufferIdx);
    LocalTensor<bfloat16_t> dataInBf16 =
        scratch.dataResTensor[(inputBufferIdx + 1) * bufferConfig.bf16SlotElementCount];
    LocalTensor<float> dataInFp32 = scratch.dataResFp32Tensor[(inputBufferIdx + 1) * bufferConfig.fp32SlotElementCount];
    WaitFlag<HardEvent::V_MTE2>(event);
    DataCopy(
        dataInBf16,
        sharedResult[(static_cast<uint64_t>(sharedExpertIdx) * common.tokenNum + tokenIdx) * common.tokenHiddenDim],
        common.tokenHiddenDim);
    SetFlag<HardEvent::MTE2_V>(event);
    WaitFlag<HardEvent::MTE2_V>(event);
    SetFlag<HardEvent::S_V>(event);
    WaitFlag<HardEvent::S_V>(event);
    Cast(dataInFp32, dataInBf16, RoundMode::CAST_NONE, common.tokenHiddenDim);
    PipeBarrier<PIPE_V>();
    Add(scratch.dataResFp32Tensor, scratch.dataResFp32Tensor, dataInFp32, common.tokenHiddenDim);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(event);
#endif
}

template <uint8_t CombineMode, typename TopkWeightsType, bool TopkWeightsPrefetch, uint32_t Gmm1TileM>
__aicore__ inline void ProcessTokenUnpermuteBatch(
    const TokenUnpermuteConfig& context, const MoeStageCommonConfig& common, const Params& params,
    TokenUnpermuteScratch& scratch, const MegaMoeUnpermuteBufferConfig& bufferConfig,
    const GlobalTensor<bfloat16_t>& expandedX, GlobalTensor<bfloat16_t>& output, int32_t jobOffset,
    int32_t batchTokenOffset, int32_t batchTokenCount, TEventID outputBufferEvent)
{
    if constexpr (!TopkWeightsPrefetch) {
        LoadTokenUnpermuteWeights<TopkWeightsType>(common, params, scratch, jobOffset, batchTokenOffset,
                                                   batchTokenCount);
    }
    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.inputBufferCount; ++bufferIdx) {
        SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(bufferIdx));
    }
#ifdef DEEPEP_EP32_NATIVE
    const bool localFirst = NativeSplitFirstWave(params.tilingData);
    for (uint32_t pass = 0; pass < 2U; ++pass)
#endif
#if defined(DEEPEP_EP32_TOKEN_PIPELINE) && defined(DEEPEP_EP32_TOKEN_EPOCH) && !defined(DEEPEP_EP32_NATIVE)
    // Per-owner output reordering only. Suffix is a scheduling hint.
    // The original RoceWaitCommit still acquires every required remote row.
    // Slots, localIdx, original weights, and the final output address stay paired.
    auto arrived = [&](int32_t i) __aicore__ {
        const uint32_t t=jobOffset+batchTokenOffset+i;
        auto* last=reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.combinePartialRecvPtr)+
            static_cast<uint64_t>(t)*PartialStride(common.tokenHiddenDim)+RETURN_BYTES/sizeof(int32_t)-1U;
        return static_cast<uint32_t>(ReadGmByPassDCache(last))==params.tilingData->hierarchicalSequence;
    };
    uint32_t deferred=0;
    for (int32_t iteration=0;iteration<2*batchTokenCount;++iteration) {
        const bool first=iteration<batchTokenCount;
        const int32_t localIdx=first?iteration:iteration-batchTokenCount;
        if (first) {
            if (batchTokenCount<=28 && !arrived(localIdx)) {deferred|=1U<<localIdx;continue;}
        } else if (batchTokenCount>28 || !(deferred&(1U<<localIdx))) continue;
#else
    for (int32_t localIdx = 0; localIdx < batchTokenCount; ++localIdx) {
#endif
        int32_t tokenIdx = jobOffset + batchTokenOffset + localIdx;
#ifdef DEEPEP_EP32_NATIVE
        if ((scratch.localMasks[tokenIdx - scratch.firstOutput] != 0U) != (pass == 0U ? localFirst : !localFirst)) continue;
#endif
#ifdef DEEPEP_EP32_DIRECT96
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
#endif
#ifdef DEEPEP_MEGAMOE_ROCE
        if (UseHierarchicalCombineReduction(params.tilingData)) {
            AccumulateHierarchicalReducedToken(context, common, params, scratch, tokenIdx, localIdx, expandedX,
                                               bufferConfig);
        } else {
            AccumulateMoeExpertsForToken<CombineMode, TopkWeightsPrefetch>(context, common, scratch, tokenIdx, localIdx,
                                                                           expandedX, bufferConfig);
        }
#else
        AccumulateMoeExpertsForToken<CombineMode, TopkWeightsPrefetch>(context, common, scratch, tokenIdx, localIdx,
                                                                       expandedX, bufferConfig);
#endif
        for (uint32_t sharedExpertIdx = 0; sharedExpertIdx < common.sharedExpertNum; ++sharedExpertIdx) {
            AccumulateSharedExpertForToken<Gmm1TileM>(common, params, scratch, tokenIdx, localIdx, sharedExpertIdx,
                                                      bufferConfig);
        }
        WaitFlag<HardEvent::MTE3_V>(outputBufferEvent);
#ifdef DEEPEP_EP32_DIRECT96
        // Acquire the gateway partial even when there is no shared projection.
        if (scratch.remote[tokenIdx - scratch.firstOutput]) {
            auto* row = reinterpret_cast<__gm__ float*>(params.peermemInfo.combinePartialRecvPtr) +
                        static_cast<uint64_t>(tokenIdx) * PartialStride(NATIVE_H);
            RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(row + NATIVE_H), params.tilingData->hierarchicalSequence,
                           HierarchicalGateway(common.rankId), nullptr, ~0U, tokenIdx);
            GlobalTensor<float> partial;
            partial.SetGlobalBuffer(row);
            DataCopy(scratch.dataResFp32Tensor, partial, NATIVE_H);
        }
        SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
        const uint32_t index = tokenIdx - scratch.firstOutput;
        auto* rows = reinterpret_cast<__ubuf__ bfloat16_t*>(scratch.dataResTensor.GetPhyAddr());
        auto* weights = reinterpret_cast<__ubuf__ float*>(scratch.topKWeightsTensor.GetPhyAddr()) + localIdx * Direct96::Active::topK;
        auto* remote = reinterpret_cast<__ubuf__ float*>(scratch.dataResFp32Tensor.GetPhyAddr());
        if (scratch.remote[index]) FinishOutput<true>(rows, weights, remote, scratch.localMasks[index]);
        else FinishOutput<false>(rows, weights, remote, scratch.localMasks[index]);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
#else
        Cast(scratch.dataResTensor, scratch.dataResFp32Tensor, RoundMode::CAST_RINT, common.tokenHiddenDim);
#endif
        SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID3>();
        DataCopy(output[static_cast<uint64_t>(tokenIdx) * common.tokenHiddenDim], scratch.dataResTensor,
                 common.tokenHiddenDim);
        SetFlag<HardEvent::MTE3_V>(outputBufferEvent);
    }
    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.inputBufferCount; ++bufferIdx) {
        WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(bufferIdx));
    }
}

/*
 * 构造 Unpermute 使用的 UB 视图，并返回当前 AIV 对应的 buffer 配置（普通/wave/a8w4 编排共用）。
 * UB 从地址 0 起按下列顺序连续排布（N = inputBufferCount，每段起点=上一段末尾）：
 *   [dataRes    ] (N+1) 个 bf16 槽 × bf16SlotElementCount —— 累加结果 bf16 输出
 *   [dataResFp32] (N+1) 个 fp32 槽 × fp32SlotElementCount —— fp32 累加中间态
 *   [topKWeights] topKWeightsBufferBytes —— 本批 token 的 topk 权重（fp32）
 *   [权重转换区 ] 仅 TopkWeightsType==bf16 时存在（topKWeightsConversionBufferBytes）
 *   [bf16Scale  ] 仅量化 combine 时存在，Align32(ceil(H/32)·2B·扩展系数)
 *   [fp32Scale  ] 仅量化 combine 时存在，Align32(ceil(H/32)·4B·扩展系数)
 */
template <typename TopkWeightsType, int32_t CombineQuantMode>
__aicore__ inline MegaMoeUnpermuteBufferConfig CreateTokenUnpermuteBuffers(const TokenUnpermuteConfig& context,
                                                                           uint32_t tokenHiddenDim,
                                                                           TokenUnpermuteScratch& scratch)
{
    MegaMoeUnpermuteBufferConfig bufferConfig = context.job.jobIndex < context.fullTokenChunkJobCount
                                                    ? context.fullTokenChunkConfig
                                                    : context.tailTokenChunkConfig;

    uint32_t bf16ScaleBufAlign = 0U;
    uint32_t fp32ScaleBufAlign = 0U;
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
        uint32_t scaleNum = Ops::Base::CeilDiv(tokenHiddenDim, static_cast<uint32_t>(ALIGN_32));
        bf16ScaleBufAlign = Ops::Base::CeilAlign(
            scaleNum * static_cast<uint32_t>(sizeof(bfloat16_t)) * static_cast<uint32_t>(DEQUANT_BF16_SCALE_EXPANSION),
            static_cast<uint32_t>(ALIGN_32));
        fp32ScaleBufAlign = Ops::Base::CeilAlign(
            scaleNum * static_cast<uint32_t>(sizeof(float)) * static_cast<uint32_t>(DEQUANT_FP32_SCALE_EXPANSION),
            static_cast<uint32_t>(ALIGN_32));
    }

    uint32_t bf16SlotBytes = bufferConfig.bf16SlotElementCount * sizeof(bfloat16_t);
    uint32_t fp32SlotBytes = bufferConfig.fp32SlotElementCount * sizeof(float);
    uint32_t dataResBufBytes = (bufferConfig.inputBufferCount + 1) * bf16SlotBytes;
    uint32_t dataResFp32BufBytes = (bufferConfig.inputBufferCount + 1) * fp32SlotBytes;
#ifdef DEEPEP_EP32_DIRECT96
    // One VF consumes all inputs. A second FP32 slot remains available for the initial route snapshot.
    dataResBufBytes = (Direct96::Active::topK + 1U + DEEPEP_EP32_NATIVE_S) * NATIVE_H * sizeof(bfloat16_t);
    dataResFp32BufBytes = 2U * NATIVE_H * sizeof(float);
    bufferConfig.inputBufferCount = 1;
    bufferConfig.tokensPerBatch = 2;
    bufferConfig.topKWeightsBufferBytes = 64U;
#endif
    uint32_t dataResAddr = 0U;
    scratch.dataResTensor =
        LocalTensor<bfloat16_t>(TPosition::VECCALC, dataResAddr, dataResBufBytes / sizeof(bfloat16_t));
    uint32_t dataResFp32Addr = dataResAddr + dataResBufBytes;
    scratch.dataResFp32Tensor =
        LocalTensor<float>(TPosition::VECCALC, dataResFp32Addr, dataResFp32BufBytes / sizeof(float));
    uint32_t tempAddr = dataResFp32Addr + dataResFp32BufBytes;

    scratch.topKWeightsTensor =
        LocalTensor<float>(TPosition::VECCALC, tempAddr, bufferConfig.topKWeightsBufferBytes / sizeof(float));
    tempAddr += bufferConfig.topKWeightsBufferBytes;
    if constexpr (Std::IsSame<TopkWeightsType, bfloat16_t>::value) {
        scratch.topKWeightsBf16Tensor = LocalTensor<bfloat16_t>(
            TPosition::VECCALC, tempAddr, bufferConfig.topKWeightsConversionBufferBytes / sizeof(bfloat16_t));
        tempAddr += bufferConfig.topKWeightsConversionBufferBytes;
    }
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
        scratch.bf16ScaleTensor =
            LocalTensor<bfloat16_t>(TPosition::VECCALC, tempAddr, bf16ScaleBufAlign / sizeof(bfloat16_t));
        tempAddr += bf16ScaleBufAlign;
        scratch.fp32ScaleTensor = LocalTensor<float>(TPosition::VECCALC, tempAddr, fp32ScaleBufAlign / sizeof(float));
    }
    return bufferConfig;
}

#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
// Stable queues of original row indices, one per half word. Each worker has <= 5 rows.
__aicore__ inline uint32_t OutputRowOrder(const uint32_t* masks, uint32_t count, bool localFirst)
{
    if (count == 1U) return 1U;
    if (count == 2U)
        return (masks[0] != 0U) != localFirst && (masks[1] != 0U) == localFirst ? 0x10002U : 3U;
    uint32_t order = 0U;
    for (uint32_t i = 0; i < count; ++i)
        order |= 1U << (i + ((masks[i] != 0U) == localFirst ? 0U : 16U));
    return order;
}
#endif
// Ordinary rows have reciprocal QP commits. Native rows acquire one partial epoch before
// their first remote DMA. The next launch cannot reuse a source before the last stripe.
template <uint32_t TileM>
__aicore__ inline void OutputStripes(const MoeStageCommonConfig& c, const Params& p, WorkRange range,
                                     uint32_t width, const GlobalTensor<bfloat16_t>& local,
                                     GlobalTensor<bfloat16_t>& output, TokenUnpermuteScratch& scratch)
{
    const uint32_t h = c.tokenHiddenDim, top = c.topK, shared = c.sharedExpertNum;
    const uint32_t elements = (top + shared + 1U) * width;
    LocalTensor<bfloat16_t> rows(TPosition::VECCALC, 0, elements);
    LocalTensor<float> remote(TPosition::VECCALC, elements * 2U, width);
    LocalTensor<float> weights(TPosition::VECCALC, elements * 2U + width * 4U, range.count * top);
    GlobalTensor<float> coeff, partial;
    GlobalTensor<bfloat16_t> extra;
    coeff.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.probsGmAddr));
    partial.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.peermemInfo.combinePartialRecvPtr));
    if (shared) extra.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.workspaceInfo.sharedExpertResultPtr));
    DataCopyPad(weights, coeff[range.start * top], {1U, range.count * top * 4U, 0U, 0U, 0U},
                {false, 0U, 0U, 0U});
    const auto policy = SelectSharedExpertPolicy(true, shared, c.tokenNum, p.tilingData->sharedFp8);
    const uint32_t groups = Ops::Base::CeilDiv(c.tokenNum, TileM);
    uint32_t readyGroup = ~0U;
#ifdef DEEPEP_EP32_NATIVE
    bool writing = false;
    uint32_t order = OutputRowOrder(scratch.localMasks, range.count, NativeSplitFirstWave(p.tilingData));
#endif
    for (uint32_t row = 0; row < range.count; ++row) {
#ifdef DEEPEP_EP32_NATIVE
        const uint32_t i = __builtin_ctz(order) & 15U;
        order &= order - 1U;
#else
        const uint32_t i = row;
#endif
        const uint32_t t = range.start + i;
#ifdef DEEPEP_EP32_NATIVE
        const uint32_t mask = scratch.localMasks[i];
        const bool incoming = scratch.remote[i];
        // ID reads handed off before OutputStripes. Cached producers have already
        // been acquired on this MTE2, and V_MTE2 protects input reuse between rows.
        const uint32_t acquired = scratch.acquiredRanks;
        AcquireLocalRows(p, scratch, i);
        if (acquired != scratch.acquiredRanks) SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
#else
        auto ids = rows.template ReinterpretCast<int32_t>();
#ifdef DEEPEP_EP32_INT64_IDS
        LoadWideRouteIds(ids, ids[32], p.expertIdxGmAddr, t * top, top);
#else
        GlobalTensor<int32_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p.expertIdxGmAddr));
        DataCopyPad(ids, source[t * top], {1U, top * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
#endif
        uint32_t mask = 0;
        bool incoming = false;
        for (uint32_t k = 0; k < top; ++k) {
            const uint32_t id = ids.GetValue(k);
            if (id >= 32U * c.moeExpertPerRank) continue;
            if (id / (16U * c.moeExpertPerRank) == HierarchicalHost(c.rankId)) mask |= 1U << k;
            else incoming = true;
        }
        SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
#endif
        for (uint32_t x = 0; x < h; x += width) {
            const uint32_t n = h - x < width ? h - x : width;
            for (uint32_t bits = mask; bits;) {
                uint32_t k;
                const uint32_t count = TakeSlotRun(bits, k);
                const uint32_t slot = (1U + k) * width;
                const uint64_t src = (t * top + k) * h + x;
#ifdef DEEPEP_EP32_NATIVE
                if (width == h) DataCopy(rows[slot], local[src], count * h);
                else
#endif
                    DataCopy(rows[slot], local[src],
                             DataCopyParams{static_cast<uint16_t>(count), static_cast<uint16_t>(n / 16U),
                                            static_cast<uint16_t>((h - n) / 16U), static_cast<uint16_t>((width - n) / 16U)});
            }
            if (shared && readyGroup != t / TileM) {
                auto* flags = reinterpret_cast<__gm__ int32_t*>(p.workspaceInfo.sharedExpertGmm2TileCounterPtr);
                readyGroup = t / TileM;
                for (uint32_t e = 0; e < shared; ++e)
                    WaitUntilGmFlagEquals(GetCombineSyncCounterAddress(flags + e * groups * INT_CACHELINE, readyGroup),
                                          static_cast<int32_t>(Ops::Base::CeilDiv(h, policy.gmm2TileN)));
                SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
            }
            for (uint32_t e = 0; e < shared; ++e)
                DataCopy(rows[(1U + top + e) * width], extra[(e * c.tokenNum + t) * h + x], n);
            if (incoming) {
#ifdef DEEPEP_EP32_NATIVE
                if (!x) {
                    auto* epoch = reinterpret_cast<__gm__ int32_t*>(p.peermemInfo.combinePartialRecvPtr) +
                                  t * PartialStride(h) + h;
                    RoceWaitCommit(epoch, p.tilingData->hierarchicalSequence, HierarchicalGateway(c.rankId),
                                   nullptr, ~0U, t);
                    // RoceWaitCommit already acquires this row for MTE2 on every successful exit.
                }
#endif
                DataCopy(remote, partial[t * PartialStride(h) + x], n);
            }
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
#ifdef DEEPEP_EP32_NATIVE
            // Input rows start at slot 1. Only the vector writer needs the previous output credit.
            if (writing) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
#endif
            auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(rows.GetPhyAddr());
            auto* w = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()) + i * top;
            auto* sum = reinterpret_cast<__ubuf__ float*>(remote.GetPhyAddr());
#ifdef DEEPEP_EP32_DIRECT96
            if (width == h) {
                if (incoming) FinishOutput<true>(dst, w, sum, mask);
                else FinishOutput<false>(dst, w, sum, mask);
            } else
#endif
                asc_vf_call<OutputStripeVF>(dst, w, sum, mask, incoming, top, shared, width, n);
            SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
            DataCopy(output[t * h + x], rows, n);
#ifdef DEEPEP_EP32_NATIVE
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            writing = true;
            if (x + n < h || row + 1U < range.count) SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
#else
            SyncFuncStatic<HardEvent::MTE3_MTE2, EVENT_ID0>();
#endif
        }
    }
#ifdef DEEPEP_EP32_NATIVE
    if (writing) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SyncFuncStatic<HardEvent::MTE3_MTE2, EVENT_ID0>();
    }
#endif
}
#endif

// 原型：MegaMoe::Unpermute。执行当前 token 分区的完整 Unpermute 流水。
template <uint8_t CombineMode, typename TopkWeightsType, bool TopkWeightsPrefetch, uint32_t Gmm1TileM>
__aicore__ inline void UnpermuteTokens(const TokenUnpermuteConfig& context, const MoeStageCommonConfig& common,
                                       const Params& params, TokenUnpermuteScratch& scratch,
                                       const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
#ifdef DEEPEP_EP32_NATIVE
    const uint32_t id = context.job.jobIndex;
    const bool split = SeparateOutputOwner(params.tilingData) && context.job.totalJobs == 56U;
    if (split && id == 54U) return;  // G27/AIV0 has already closed the producer set.
    const uint32_t worker = split ? ((id & 1U) ? 54U - id / 2U : id / 2U) : id;
    const uint32_t jobs = context.job.totalJobs - static_cast<uint32_t>(split);
    const uint32_t per = common.tokenNum / jobs, extra = common.tokenNum % jobs;
    WorkRange tokenRange{worker * per + (worker < extra ? worker : extra), per + (worker < extra)};
#else
    WorkRange tokenRange = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
#endif
    if (tokenRange.count == 0U) {
        return;
    }
#ifdef DEEPEP_MEGAMOE_ROCE
#if defined(DEEPEP_EP32_BALANCED_PACKTAIL)
    {
        if(tokenRange.count>28U || context.job.jobIndex>=28U)trap();
#ifdef DEEPEP_MEGAMOE_TIMER
        params.peermemInfo.flow(15456U+context.job.jobIndex,0,params.tilingData->hierarchicalSequence);
        params.peermemInfo.flow(15456U+context.job.jobIndex,1,tokenRange.start);
        params.peermemInfo.flow(15456U+context.job.jobIndex,2,tokenRange.count);
#endif
#else
    if (UseInputEarlyClosure(params.tilingData, params.inputScaleGmAddr != nullptr) && params.tilingData->aicNum == BF16_DECODE_AICS) {
#endif
        auto ids = scratch.dataResFp32Tensor[bufferConfig.fp32SlotElementCount].template ReinterpretCast<uint32_t>();
#ifdef DEEPEP_EP32_NATIVE
        // Partial visibility is indexed by original token. Only the sender needs the compact QP ordinal.
        const uint32_t begin = tokenRange.start * common.topK, words = tokenRange.count * common.topK;
#ifdef DEEPEP_EP32_INT64_IDS
        auto narrow = ids.template ReinterpretCast<int32_t>();
        LoadWideRouteIds(narrow, narrow[(words + 7U) / 8U * 8U], params.expertIdxGmAddr, begin, words);
#else
        GlobalTensor<uint32_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(params.expertIdxGmAddr));
        DataCopyPad(ids, source[begin], {1U, words * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
#endif
        scratch.firstOutput = tokenRange.start;
        for (uint32_t i = 0; i < tokenRange.count; ++i) {
            for (uint32_t k = 0; k < common.topK; ++k) {
                const uint32_t id = ids.GetValue(i * common.topK + k);
                if (id >= 32U * common.moeExpertPerRank) continue;
                const uint32_t rank = id / common.moeExpertPerRank;
                if (rank / 16U == common.rankId / 16U) {
                    scratch.localMasks[i] |= 1U << k;
                    scratch.producers[i] |= 1U << (rank % 16U);
                } else scratch.remote[i] = true;
            }
        }
        SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
#else
        // Reuse the raw int64 scratch for both masks after narrowing. Carry the QP prefix across chunks.
        const uint32_t batch = bufferConfig.fp32SlotElementCount / (3U * common.topK) / 8U * 8U;
        uint32_t count = 0;
        scratch.firstOutput = tokenRange.start;
#if defined(DEEPEP_EP32_BALANCED_PACKTAIL)
        // TOKEN_EPOCH consumes only the sign of incomingQp.
        const uint32_t stop=tokenRange.start+tokenRange.count;
        for(uint32_t first=tokenRange.start;first<stop;first+=batch){
            const uint32_t rows=stop-first<batch?stop-first:batch;
#else
        for (uint32_t first = 0; first < common.tokenNum; first += batch) {
            const uint32_t rows = common.tokenNum - first < batch ? common.tokenNum - first : batch;
#endif
            const uint32_t words = rows * common.topK;
            auto masks = ids[(words + 7U) / 8U * 8U];
#ifdef DEEPEP_EP32_INT64_IDS
            auto signedIds = ids.template ReinterpretCast<int32_t>();
            LoadWideRouteIds(signedIds, signedIds[(words + 7U) / 8U * 8U], params.expertIdxGmAddr, first * common.topK, words);
#else
            GlobalTensor<uint32_t> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(params.expertIdxGmAddr));
            DataCopyPad(ids, source[first * common.topK], {1U, words * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
#endif
            const uint32_t width = common.moeExpertPerRank * HIERARCHICAL_RANKS_PER_HOST;
            auto* ptr = reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr());
            auto* out = reinterpret_cast<__ubuf__ uint32_t*>(masks.GetPhyAddr());
            asc_vf_call<RouteHostMasksVF<false>>(ptr, out, nullptr, nullptr, rows, common.topK,
                                                 (1U - HierarchicalHost(common.rankId)) * width, width, 0U, 0U);
            SyncFuncStatic<HardEvent::V_S, EVENT_ID0>();
            for (uint32_t j = 0; j < rows; ++j) {
                const uint32_t t = first + j;
                const uint32_t remoteMask = masks.GetValue(j);
                const bool remote = remoteMask != 0U;
                if (t >= tokenRange.start && t < tokenRange.start + tokenRange.count) {
                    scratch.incomingQp[t - tokenRange.start] = remote ? static_cast<int32_t>(count) : -1;
                    scratch.localMasks[t - tokenRange.start] = masks.GetValue((rows + 7U) / 8U * 8U + j);
                }
                count += remote;
            }
            SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
        }
#if !defined(DEEPEP_EP32_BALANCED_PACKTAIL)
        for (uint32_t i = 0; i < tokenRange.count; ++i)
            if (scratch.incomingQp[i] >= 0)
                scratch.incomingQp[i] = CompactOwner(params.tilingData, scratch.incomingQp[i], count);
#endif
#endif
    }
#endif
    int32_t jobLen = static_cast<int32_t>(tokenRange.count);
    int32_t jobOffset = static_cast<int32_t>(tokenRange.start);
    GlobalTensor<bfloat16_t> expandedX;
    expandedX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));

#if !defined(DEEPEP_EP32_BALANCED_PACKTAIL)
#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
    if (UseInputEarlyClosure(params.tilingData, true)) {
#else
    if (UseHierarchicalCombineReduction(params.tilingData) &&
        !UseInputEarlyClosure(params.tilingData, params.inputScaleGmAddr != nullptr)) {
#endif
        const uint32_t limit = params.tilingData->roceScratchUbOffset < ROUTED_UB_BASE ?
                               params.tilingData->roceScratchUbOffset : ROUTED_UB_BASE;
        const uint32_t maxRows = Ops::Base::CeilDiv(256U, context.job.totalJobs < 28U ? context.job.totalJobs : 28U);
        const uint32_t reserve = Ops::Base::CeilAlign(maxRows * common.topK * 4U, 32U);
        const uint32_t cost = 2U * (common.topK + common.sharedExpertNum + 1U) + 4U + (common.topK >= 3U ? 4U : 0U);
        const uint32_t fit = limit > reserve ? (limit - reserve) / cost / 64U * 64U : 0U;
        const uint32_t width = fit < common.tokenHiddenDim ? fit : common.tokenHiddenDim;
        if (width && tokenRange.count <= maxRows &&
#ifndef DEEPEP_EP32_NATIVE
            width < common.tokenHiddenDim &&
#endif
            (common.topK + common.sharedExpertNum + 1U) * width * 2U >= 384U) {
            OutputStripes<Gmm1TileM>(common, params, tokenRange, width, expandedX, output, scratch);
            return;
        }
    }
#endif
#endif
#if defined(DEEPEP_EP32_BALANCED_PACKTAIL)
    if constexpr (CombineMode == COMBINE_NO_QUANT && Std::IsSame<TopkWeightsType, float>::value) {
        if ((params.tilingData->epWorldSize == 32U && params.tilingData->bs <= 512U && params.tilingData->topK == 8U &&
             params.tilingData->aicNum == 28U && !params.tilingData->sharedExpertNum) &&
            params.tilingData->aicNum == 28U && common.topK == 8U && !common.sharedExpertNum &&
            common.tokenHiddenDim == 4096U && jobLen > 0 && jobLen <= 28) {
            // All preceding DMA and route mask operations have drained.
            // BF16 rows 72 KiB, FP32 partial 16 KiB, codes 4128 B in each slot.
            PipeBarrier<PIPE_ALL>();
            DataSyncBarrier<MemDsbT::DDR>();
            constexpr unsigned banks = 2U, pitch = 94816U;
            static_assert(2U * pitch + 28U * 32U <= 192U * 1024U);
            const auto& gm = params.peermemInfo;
            const unsigned seq = params.tilingData->hierarchicalSequence;
            GlobalTensor<float> coeff, part;
            coeff.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.probsGmAddr));
            part.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gm.combinePartialRecvPtr));
            LocalTensor<float> weights(TPosition::VECCALC, 2U * pitch, 28U * 8U);
            DataCopy(weights, coeff[jobOffset * 8U], jobLen * 8U);

            unsigned used = 0;
#ifdef DEEPEP_MEGAMOE_TIMER
            unsigned localRows = 0, reads = 0, arrivals = 0;
            const unsigned rec = 15400U + context.job.jobIndex;
            gm.flow(rec, 0, seq);
            gm.tick(rec, 1);
#endif
            for (unsigned off = 0; off < unsigned(jobLen);) {
                const unsigned left = unsigned(jobLen) - off;
                const unsigned count = left > bufferConfig.tokensPerBatch ? bufferConfig.tokensPerBatch : left;
                if (!count) trap();
                unsigned deferred = 0;
                for (unsigned it = 0; it < 2U * count; ++it) {
                    const bool first = it < count;
                    const unsigned j = first ? it : it - count, i = j + off, t = unsigned(jobOffset) + i;
                    auto* commit = reinterpret_cast<__gm__ int32_t*>(gm.combinePartialRecvPtr) +
                                   t * PartialStride(4096U) + RETURN_BYTES / 4U - 1U;
                    // Local suffix is a hint. Always use the original commit acquire below.
                    if (first) {
                        if (uint32_t(ReadGmByPassDCache(commit)) != seq) {
                            deferred |= 1U << j;
                            continue;
                        }
                    } else if (!(deferred & (1U << j)))
                        continue;
                    const unsigned bank = used % banks, base = bank * pitch;
                    const auto event = static_cast<TEventID>(bank);
                    if (used >= banks) WaitFlag<HardEvent::V_MTE2>(event);
                    LocalTensor<bfloat16_t> rows(TPosition::VECCALC, base, 4128U * 9U);
                    LocalTensor<float> remote(TPosition::VECCALC, base + 74304U, 4096U);
                    LocalTensor<float> codes(TPosition::VECCALC, base + 90688U, RETURN_BYTES / 4U);
                    const unsigned mask = scratch.localMasks[i];
                    const bool incoming = scratch.incomingQp[i] >= 0;
                    unsigned positions = 0U, rowCount = 0U;
                    for (unsigned bits = mask; bits; bits &= bits - 1U) {
                        const unsigned k = __builtin_ctz(bits), idx = t * 8U + k;
                        const uint64_t desc =
                            ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(HyMap(gm) + idx * 64U));
                        if (unsigned(desc >> 32) != seq) trap();
                        const unsigned key = unsigned(desc);
                        positions |= k << (3U * rowCount);
                        auto dst = rows[(1U + rowCount) * 4128U];
                        ++rowCount;
                        if (!key)
                            DataCopy(dst, expandedX[idx * 4096U], 4096U);
                        else {
                            const unsigned e = key / 256U, src = (common.rankId & 16U) | ((key / 16U) & 15U);
                            if (e < 8U || e >= 20U) trap();
                            GlobalTensor<bfloat16_t> mapped;
                            if (BorrowedResult(common.rankId, src)) {
                                const unsigned ptr = 655360U + 64U * (16U * e + (src & 15U));
                                const uint64_t span =
                                    ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(HyMap(gm) + ptr));
                                const unsigned at = unsigned(span) & 65535U, len = unsigned(span) >> 16U;
                                if (uint32_t(span >> 32U) != seq || (key & 15U) >= len || at + len > 208U) trap();
                                mapped.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                                    GetRankWinAddrWithOffset(src, HeadOffset(gm, e + 12U) + 262144U)));
                                DataCopy(dst, mapped[(at + (key & 15U)) * 4096U], 4096U);
#ifdef DEEPEP_MEGAMOE_TIMER
                                ++reads;
#endif
                            } else {
                                mapped.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(HeadBase(gm, e) + 262144U));
                                DataCopy(dst, mapped[(key % 256U) * 4096U], 4096U);
                            }
                        }
#ifdef DEEPEP_MEGAMOE_TIMER
                        ++localRows;
#endif
                    }
                    if (incoming) {
                        RoceWaitCommit(commit, seq, HierarchicalGateway(common.rankId), nullptr, ~0U, t);
                        DataCopy(codes, part[uint64_t(t) * PartialStride(4096U)], RETURN_BYTES / 4U);
#ifdef DEEPEP_MEGAMOE_TIMER
                        ++arrivals;
#endif
                    }
                    SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID2>();
                    if (used >= banks) WaitFlag<HardEvent::MTE3_V>(event);
                    auto* partial = reinterpret_cast<__ubuf__ float*>(remote.GetPhyAddr());
                    if (incoming) {
                        asc_vf_call<DecodeReturnVF>(reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr()), partial);
                        PipeBarrier<PIPE_V>();
                    }
                    auto* rowPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(rows.GetPhyAddr());
                    auto* wPtr = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()) + i * 8U;
                    auto* codePtr = reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr());
                    switch (rowCount + 9U * unsigned(incoming)) {
                        case 0:
                            asc_vf_call<CompactFinishVF<0U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 1:
                            asc_vf_call<CompactFinishVF<1U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 2:
                            asc_vf_call<CompactFinishVF<2U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 3:
                            asc_vf_call<CompactFinishVF<3U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 4:
                            asc_vf_call<CompactFinishVF<4U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 5:
                            asc_vf_call<CompactFinishVF<5U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 6:
                            asc_vf_call<CompactFinishVF<6U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 7:
                            asc_vf_call<CompactFinishVF<7U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 8:
                            asc_vf_call<CompactFinishVF<8U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 9:
                            asc_vf_call<CompactFinishVF<0U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 10:
                            asc_vf_call<CompactFinishVF<1U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 11:
                            asc_vf_call<CompactFinishVF<2U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 12:
                            asc_vf_call<CompactFinishVF<3U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 13:
                            asc_vf_call<CompactFinishVF<4U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 14:
                            asc_vf_call<CompactFinishVF<5U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 15:
                            asc_vf_call<CompactFinishVF<6U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 16:
                            asc_vf_call<CompactFinishVF<7U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        case 17:
                            asc_vf_call<CompactFinishVF<8U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                            break;
                        default:
                            trap();
                    }
                    SetFlag<HardEvent::V_MTE2>(event);
                    SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID3>();
                    DataCopy(output[uint64_t(t) * 4096U], rows, 4096U);
                    SetFlag<HardEvent::MTE3_V>(event);
                    ++used;
                }
                off += count;
            }
            for (unsigned k = 0; k < banks && k < used; ++k) {
                WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(k));
                WaitFlag<HardEvent::MTE3_V>(static_cast<TEventID>(k));
            }
            if (used != unsigned(jobLen)) trap();
            PipeBarrier<PIPE_ALL>();
            DataSyncBarrier<MemDsbT::DDR>();
#ifdef DEEPEP_MEGAMOE_TIMER
            gm.tick(rec, 2);
            gm.flow(rec, 3, jobOffset);
            gm.flow(rec, 4, used);
            gm.flow(rec, 5, localRows);
            gm.flow(rec, 6, reads);
            gm.flow(rec, 7, arrivals);
#endif
            return;
        }
    }
#endif
    constexpr TEventID outputBufferEvent = EVENT_ID0;
    SetFlag<HardEvent::MTE3_V>(outputBufferEvent);
#ifdef DEEPEP_EP32_NATIVE
    // When weights span batches, use the same ordering across the whole worker range.
    const bool separate = jobLen > bufferConfig.tokensPerBatch;
    uint32_t order = separate ? OutputRowOrder(scratch.localMasks, jobLen, NativeSplitFirstWave(params.tilingData)) : 0U;
    const int32_t step = separate ? 1 : jobLen;
#else
    const int32_t step = bufferConfig.tokensPerBatch;
#endif
    for (int32_t start = 0; start < jobLen; start += step) {
        const int32_t batchTokenCount = start + step > jobLen ? jobLen - start : step;
        int32_t offset = start;
#ifdef DEEPEP_EP32_NATIVE
        if (order) {
            offset = __builtin_ctz(order) & 15U;
            order &= order - 1U;
        }
#endif
        ProcessTokenUnpermuteBatch<CombineMode, TopkWeightsType, TopkWeightsPrefetch, Gmm1TileM>(
            context, common, params, scratch, bufferConfig, expandedX, output, jobOffset, offset,
            batchTokenCount, outputBufferEvent);
    }
    WaitFlag<HardEvent::MTE3_V>(outputBufferEvent);
}

}  // namespace MegaMoeImpl

#endif  // MEGA_MOE_UNPERMUTE_H
