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

#ifndef MEGA_MOE_UNPERMUTE_H
#define MEGA_MOE_UNPERMUTE_H

#include "../common/mega_moe_mxfp8_utils.hpp"
#include "common/mega_moe_utils.hpp"
#include "../common/mega_moe_utils.hpp"

namespace MegaMoeImpl {

using namespace AscendC;

struct TokenUnpermuteConfig {
    AivJobContext job;
    uint64_t sharedOutput = 0;
    __gm__ int32_t* sharedDownReady = nullptr;
    uint32_t sharedDownRows = 256U;
    uint32_t quantTokenSizeBytes;
    uint32_t fullTokenChunkJobCount;
    MegaMoeUnpermuteBufferConfig fullTokenChunkConfig;
    MegaMoeUnpermuteBufferConfig tailTokenChunkConfig;
};

struct TokenUnpermuteScratch {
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
                                                    const MoeStageCommonConfig& common, const Params& params,
                                                    TokenUnpermuteScratch& scratch, int32_t tokenIdx, int32_t localIdx,
                                                    const GlobalTensor<bfloat16_t>& expandedX,
                                                    const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    bool hasValue = false;
    for (int32_t expertIdx = 0; expertIdx < static_cast<int32_t>(common.topK); ++expertIdx) {
        const uint64_t expertInputIndex = static_cast<uint64_t>(tokenIdx) * common.topK + expertIdx;
        float weight = 1.0F;
        if constexpr (!TopkWeightsPrefetch) {
            weight = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + expertIdx);
            // Legacy fallback accepts equal batches with masked routes.
            // Only a zero-weight slot can be masked. Avoid an ID read on
            // the normal path and never load an unwritten Combine row.
            if (weight == 0.0F && reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr)[expertInputIndex] == -1)
                continue;
        }
        int32_t accumulationItemIdx = localIdx * static_cast<int32_t>(common.topK + common.sharedExpertNum) + expertIdx;
        int32_t inputBufferIdx = accumulationItemIdx % bufferConfig.inputBufferCount;
        TEventID event = static_cast<TEventID>(inputBufferIdx);
        LocalTensor<bfloat16_t> dataInBf16 =
            scratch.dataResTensor[(inputBufferIdx + 1) * bufferConfig.bf16SlotElementCount];
        LocalTensor<float> dataInFp32 =
            scratch.dataResFp32Tensor[(inputBufferIdx + 1) * bufferConfig.fp32SlotElementCount];
        LoadMoeExpertInput<CombineMode>(context, common, scratch, expandedX, expertInputIndex, event, dataInBf16,
                                        dataInFp32);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
        PipeBarrier<PIPE_V>();
        AccumulateRoute<!TopkWeightsPrefetch>(scratch.dataResFp32Tensor, dataInFp32, common.tokenHiddenDim, !hasValue,
                                              weight);
        if (hasValue) PipeBarrier<PIPE_V>();
        hasValue = true;
        SetFlag<HardEvent::V_MTE2>(event);
    }
    if (!hasValue) {
        Duplicate(scratch.dataResFp32Tensor, 0.0F, common.tokenHiddenDim);
        PipeBarrier<PIPE_V>();
    }
}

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
    const auto sharedPolicy = SelectSharedExpertPolicy(params.tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4,
                                                       common.sharedExpertNum, common.tokenNum);
    uint32_t gmm2NTilesPerGroup = Ops::Base::CeilDiv(common.tokenHiddenDim, sharedPolicy.gmm2TileN);
    WaitUntilGmFlagEquals(counterAddr, static_cast<int32_t>(gmm2NTilesPerGroup));

    GlobalTensor<bfloat16_t> sharedResult;
    sharedResult.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.sharedExpertResultPtr));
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
    int32_t readyGroup = -1;
    for (int32_t localIdx = 0; localIdx < batchTokenCount; ++localIdx) {
        int32_t tokenIdx = jobOffset + batchTokenOffset + localIdx;
        AccumulateMoeExpertsForToken<CombineMode, TopkWeightsPrefetch>(context, common, params, scratch, tokenIdx,
                                                                       localIdx, expandedX, bufferConfig);
        for (uint32_t sharedExpertIdx = 0; sharedExpertIdx < common.sharedExpertNum; ++sharedExpertIdx) {
            AccumulateSharedExpertForToken<Gmm1TileM>(common, params, scratch, tokenIdx, localIdx, sharedExpertIdx,
                                                      bufferConfig);
        }
        WaitFlag<HardEvent::MTE3_V>(outputBufferEvent);
        Cast(scratch.dataResTensor, scratch.dataResFp32Tensor, RoundMode::CAST_RINT, common.tokenHiddenDim);
        if (context.sharedOutput) {
            const int32_t group = tokenIdx / context.sharedDownRows;
            if (context.sharedDownReady && readyGroup != group) {
                WaitUntilGmFlagAtLeast(context.sharedDownReady + group * INT_CACHELINE,
                                       CeilDiv(common.tokenHiddenDim, 256U));
                readyGroup = group;
            }
            GlobalTensor<bfloat16_t> shared;
            shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(context.sharedOutput));
            shared.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            auto input = scratch.dataResTensor[bufferConfig.bf16SlotElementCount];
            auto fp = scratch.dataResFp32Tensor[bufferConfig.fp32SlotElementCount];
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(input, shared[uint64_t(tokenIdx) * common.tokenHiddenDim], common.tokenHiddenDim);
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            PipeBarrier<PIPE_V>();
            Cast(scratch.dataResFp32Tensor, scratch.dataResTensor, RoundMode::CAST_NONE, common.tokenHiddenDim);
            Cast(fp, input, RoundMode::CAST_NONE, common.tokenHiddenDim);
            PipeBarrier<PIPE_V>();
            Add(scratch.dataResFp32Tensor, scratch.dataResFp32Tensor, fp, common.tokenHiddenDim);
            PipeBarrier<PIPE_V>();
            Cast(scratch.dataResTensor, scratch.dataResFp32Tensor, RoundMode::CAST_RINT, common.tokenHiddenDim);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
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

#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
constexpr uint32_t kUnpermuteTokenSlotBytes = 120U * 1024U;

// Interleave two independent 64-column vectors. Each keeps the original TopK
// order, rounding to BF16 before adding shared Down and once more on output.
__simd_vf__ inline void ReduceRoutedSharedPairY(__ubuf__ bfloat16_t* dst, __ubuf__ bfloat16_t* src,
                                               uint32_t hidden, uint32_t topk)
{
    static constexpr Reg::CastTrait toFloat = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait toBf16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                              Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    uint32_t remaining = hidden / 2U;
    for (uint16_t i = 0; i < hidden / 128U; ++i) {
        const uint32_t col = i * 128U;
        auto mask = Reg::UpdateMask<float>(remaining);
        Reg::RegTensor<bfloat16_t> raw0, raw1, route0, route1, sh0, sh1, out0, out1;
        Reg::RegTensor<float> acc0, acc1, v0, v1, routed0, routed1, shared0, shared1, y0, y1;
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw0, src + col);
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw1, src + col + 64U);
        Reg::Cast<float, bfloat16_t, toFloat>(acc0, raw0, mask);
        Reg::Cast<float, bfloat16_t, toFloat>(acc1, raw1, mask);
        for (uint16_t k = 1; k < topk; ++k) {
            const uint32_t offset = k * hidden + col;
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw0, src + offset);
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw1, src + offset + 64U);
            Reg::Cast<float, bfloat16_t, toFloat>(v0, raw0, mask);
            Reg::Cast<float, bfloat16_t, toFloat>(v1, raw1, mask);
            Reg::Add(acc0, acc0, v0, mask);
            Reg::Add(acc1, acc1, v1, mask);
        }
        const uint32_t sharedOffset = topk * hidden + col;
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sh0, src + sharedOffset);
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sh1, src + sharedOffset + 64U);
        Reg::Cast<bfloat16_t, float, toBf16>(route0, acc0, mask);
        Reg::Cast<bfloat16_t, float, toBf16>(route1, acc1, mask);
        Reg::Cast<float, bfloat16_t, toFloat>(shared0, sh0, mask);
        Reg::Cast<float, bfloat16_t, toFloat>(shared1, sh1, mask);
        Reg::Cast<float, bfloat16_t, toFloat>(routed0, route0, mask);
        Reg::Cast<float, bfloat16_t, toFloat>(routed1, route1, mask);
        Reg::Add(y0, routed0, shared0, mask);
        Reg::Add(y1, routed1, shared1, mask);
        Reg::Cast<bfloat16_t, float, toBf16>(out0, y0, mask);
        Reg::Cast<bfloat16_t, float, toBf16>(out1, y1, mask);
        Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + col, out0, mask);
        Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + col + 64U, out1, mask);
    }
}

// Two disjoint slots. Each contains [K BF16 routed rows][shared Down][output].
// Combine is globally complete. Only shared Down needs a per-group ready check.
__aicore__ inline void UnpermuteFullTokenY(const TokenUnpermuteConfig& ctx, const MoeStageCommonConfig& common,
                                          const GlobalTensor<bfloat16_t>& source,
                                          const GlobalTensor<bfloat16_t>& shared,
                                          const GlobalTensor<bfloat16_t>& output)
{
    const uint32_t h = common.tokenHiddenDim;
    const uint32_t k = common.topK;
    const uint32_t routed = k * h;
    const uint32_t inputs = routed + h;
    const uint32_t rows = ctx.sharedDownRows;
    const int32_t target = static_cast<int32_t>(CeilDiv(h, 256U));
    const uint32_t groups = CeilDiv(common.tokenNum, rows);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    auto issue = [&](uint32_t s, uint64_t token, uint32_t g, bool firstInGroup) __aicore__ {
        const auto id = s ? EVENT_ID1 : EVENT_ID0;
        LocalTensor<bfloat16_t> in{TPosition::VECIN, s * kUnpermuteTokenSlotBytes, inputs};
        WaitFlag<HardEvent::V_MTE2>(id);
        DataCopy(in, source[token * routed], routed);
        if (firstInGroup && ctx.sharedDownReady) {
            WaitUntilGmFlagAtLeast(ctx.sharedDownReady + g * INT_CACHELINE, target);
        }
        DataCopy(in[routed], shared[token * h], h);
        SetFlag<HardEvent::MTE2_V>(id);
    };
    uint32_t slot = 0U;
    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t base = g * rows;
        const uint32_t count = Min(common.tokenNum - base, rows);
        const WorkRange r = TilingByJobContext(count, ctx.job.jobIndex, ctx.job.totalJobs, 1U);
        if (r.count == 0U) continue;
        issue(slot, base + r.start, g, true);
        for (uint32_t i = 0; i < r.count; ++i, slot ^= 1U) {
            const uint64_t token = base + r.start + i;
            if (i + 1U < r.count) {
                issue(slot ^ 1U, token + 1U, g, false);
            }
            const auto id = slot ? EVENT_ID1 : EVENT_ID0;
            const uint32_t offset = slot * kUnpermuteTokenSlotBytes;
            LocalTensor<bfloat16_t> in{TPosition::VECIN, offset, inputs};
            LocalTensor<bfloat16_t> out{TPosition::VECOUT, offset + inputs * 2U, h};
            WaitFlag<HardEvent::MTE2_V>(id);
            WaitFlag<HardEvent::MTE3_V>(id);
            auto* src = reinterpret_cast<__ubuf__ bfloat16_t*>(in.GetPhyAddr());
            auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
            __VEC_SCOPE__ { ReduceRoutedSharedPairY(dst, src, h, k); }
            SetFlag<HardEvent::V_MTE2>(id);
            SetFlag<HardEvent::V_MTE3>(id);
            WaitFlag<HardEvent::V_MTE3>(id);
            DataCopy(output[token * h], out, h);
            SetFlag<HardEvent::MTE3_V>(id);
        }
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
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
    if (common.tokenNum == 0U) {
        return;
    }
    GlobalTensor<bfloat16_t> expandedX;
    expandedX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));

    if constexpr (CombineMode == COMBINE_NO_QUANT && TopkWeightsPrefetch) {
        const uint32_t H = common.tokenHiddenDim;
        if (common.sharedExpertNum == 0U && H <= 8192U && ((H * sizeof(bfloat16_t)) % 32U == 0U)) {
            // Fast pipelined multi-row burst Unpermute (224 KiB <= 248 KiB UB):
            // [0, 56K): in0, [56K, 112K): in1, [112K, 144K): temp, [144K, 176K): sum,
            // [176K, 208K): out0/1, [208K, 224K): sharedBuf.
            constexpr uint32_t kInSlotBytes = 57344U;
            expandedX.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            LocalTensor<float> temp{TPosition::VECCALC, 114688U, 8192U};
            LocalTensor<float> sum{TPosition::VECCALC, 147456U, 8192U};
            LocalTensor<bfloat16_t> sharedBuf{TPosition::VECIN, 212992U, 8192U};
            GlobalTensor<bfloat16_t> sharedGm;
            if (context.sharedOutput) {
                sharedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(context.sharedOutput));
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
                if (common.topK && H && H % 128U == 0U &&
                    (uint64_t(common.topK) + 2U) * H * sizeof(bfloat16_t) <= kUnpermuteTokenSlotBytes) {
                    UnpermuteFullTokenY(context, common, expandedX, sharedGm, output);
                    return;
                }
#endif
            }
            const uint32_t maxBurst = kInSlotBytes / (H * static_cast<uint32_t>(sizeof(bfloat16_t)));
            const uint32_t halfTopk = (common.topK + 1U) / 2U;
            const uint32_t burst = maxBurst >= halfTopk ? halfTopk : (maxBurst >= 1U ? maxBurst : 1U);
            const uint32_t chunks = (common.topK + burst - 1U) / burst;
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            const uint32_t sharedTarget = CeilDiv(H, 256U);
            // Keep the read group aligned with the shared Down producer's ready counter.
            const uint32_t groupRows = context.sharedDownRows;
            const uint32_t numGroups = CeilDiv(common.tokenNum, groupRows);
            uint32_t outSlot = 0U;
            auto loadTokenChunk = [&](uint32_t tok, uint32_t cIdx) __aicore__ {
                const uint32_t slot = cIdx & 1U;
                const auto id = slot ? EVENT_ID1 : EVENT_ID0;
                const uint32_t kStart = cIdx * burst;
                const uint32_t kTake = common.topK - kStart < burst ? common.topK - kStart : burst;
                LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * kInSlotBytes,
                                              kInSlotBytes / sizeof(bfloat16_t)};
                WaitFlag<HardEvent::V_MTE2>(id);
                DataCopy(input, expandedX[(static_cast<uint64_t>(tok) * common.topK + kStart) * H], kTake * H);
                SetFlag<HardEvent::MTE2_V>(id);
            };
            for (uint32_t g = 0U; g < numGroups; ++g) {
                const uint32_t gBase = g * groupRows;
                const uint32_t gCount = common.tokenNum - gBase < groupRows ? common.tokenNum - gBase : groupRows;
                const WorkRange gRange =
                    TilingByJobContext(gCount, context.job.jobIndex, context.job.totalJobs, 1U);
                if (gRange.count == 0U) continue;
                bool groupReady = !context.sharedDownReady;
                const bool continuousTwoChunk = (chunks == 2U);
                if (continuousTwoChunk) {
                    const uint32_t firstTok = gBase + gRange.start;
                    loadTokenChunk(firstTok, 0U);
                    loadTokenChunk(firstTok, 1U);
                }
                for (uint32_t i = 0U; i < gRange.count; ++i, outSlot ^= 1U) {
                    const uint32_t tokenIdx = gBase + gRange.start + i;
                    LocalTensor<bfloat16_t> outBuf{TPosition::VECOUT, 180224U + outSlot * 16384U, 8192U};
                    const auto outId = outSlot ? EVENT_ID1 : EVENT_ID0;
                    bool sharedIssued = false;
                    if (context.sharedOutput) {
                        if (!groupReady &&
                            ReadGmByPassDCache(context.sharedDownReady + g * INT_CACHELINE) >= int32_t(sharedTarget)) {
                            DataSyncBarrier<MemDsbT::ALL>();
                            groupReady = true;
                        }
                        if (groupReady) {
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            DataCopy(sharedBuf, sharedGm[static_cast<uint64_t>(tokenIdx) * H], H);
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                            sharedIssued = true;
                        }
                    }
                    if (!continuousTwoChunk) {
                        for (uint32_t c = 0; c < (chunks < 2U ? chunks : 2U); ++c) loadTokenChunk(tokenIdx, c);
                    }
                    WaitFlag<HardEvent::MTE3_V>(outId);
                    for (uint32_t c = 0; c < chunks; ++c) {
                        const uint32_t slot = c & 1U;
                        const auto id = slot ? EVENT_ID1 : EVENT_ID0;
                        const uint32_t kStart = c * burst;
                        const uint32_t kTake = common.topK - kStart < burst ? common.topK - kStart : burst;
                        LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * kInSlotBytes,
                                                      kInSlotBytes / sizeof(bfloat16_t)};
                        WaitFlag<HardEvent::MTE2_V>(id);
                        for (uint32_t j = 0; j < kTake; ++j) {
                            if (kStart + j == 0U) {
                                Cast(sum, input[j * H], RoundMode::CAST_NONE, H);
                                PipeBarrier<PIPE_V>();
                            } else {
                                Cast(temp, input[j * H], RoundMode::CAST_NONE, H);
                                PipeBarrier<PIPE_V>();
                                Add(sum, sum, temp, H);
                                PipeBarrier<PIPE_V>();
                            }
                        }
                        SetFlag<HardEvent::V_MTE2>(id);
                        if (continuousTwoChunk) {
                            if (i + 1U < gRange.count) loadTokenChunk(tokenIdx + 1U, c);
                        } else if (c + 2U < chunks) {
                            loadTokenChunk(tokenIdx, c + 2U);
                        }
                    }
                    if (context.sharedOutput) {
                        if (!sharedIssued) {
                            if (!groupReady) {
                                WaitUntilGmFlagAtLeast(context.sharedDownReady + g * INT_CACHELINE, sharedTarget);
                                groupReady = true;
                            }
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                            DataCopy(sharedBuf, sharedGm[static_cast<uint64_t>(tokenIdx) * H], H);
                            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                        }
                        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                        // Bit-exact BF16(FP32(BF16(sum)) + FP32(shared)) via full-width vector ops.
                        Cast(outBuf, sum, RoundMode::CAST_RINT, H);
                        PipeBarrier<PIPE_V>();
                        Cast(sum, outBuf, RoundMode::CAST_NONE, H);
                        Cast(temp, sharedBuf, RoundMode::CAST_NONE, H);
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        Add(sum, sum, temp, H);
                        PipeBarrier<PIPE_V>();
                        Cast(outBuf, sum, RoundMode::CAST_RINT, H);
                        PipeBarrier<PIPE_V>();
                    } else {
                        Cast(outBuf, sum, RoundMode::CAST_RINT, H);
                    }
                    SetFlag<HardEvent::V_MTE3>(outId);
                    WaitFlag<HardEvent::V_MTE3>(outId);
                    DataCopy(output[static_cast<uint64_t>(tokenIdx) * H], outBuf, H);
                    SetFlag<HardEvent::MTE3_V>(outId);
                }
            }
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            PipeBarrier<PIPE_ALL>();
            return;
        }
    }

    WorkRange tokenRange = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
    if (tokenRange.count == 0U) {
        return;
    }
    int32_t jobLen = static_cast<int32_t>(tokenRange.count);
    int32_t jobOffset = static_cast<int32_t>(tokenRange.start);
    constexpr TEventID outputBufferEvent = EVENT_ID0;
    SetFlag<HardEvent::MTE3_V>(outputBufferEvent);
    for (int32_t batchTokenOffset = 0; batchTokenOffset < jobLen; batchTokenOffset += bufferConfig.tokensPerBatch) {
        int32_t batchTokenCount = batchTokenOffset + bufferConfig.tokensPerBatch > jobLen ? jobLen - batchTokenOffset
                                                                                          : bufferConfig.tokensPerBatch;
        ProcessTokenUnpermuteBatch<CombineMode, TopkWeightsType, TopkWeightsPrefetch, Gmm1TileM>(
            context, common, params, scratch, bufferConfig, expandedX, output, jobOffset, batchTokenOffset,
            batchTokenCount, outputBufferEvent);
    }
    WaitFlag<HardEvent::MTE3_V>(outputBufferEvent);
}

}  // namespace MegaMoeImpl

#endif  // MEGA_MOE_UNPERMUTE_H
