// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#ifndef MEGA_MOE_UNPERMUTE_H
#define MEGA_MOE_UNPERMUTE_H

#include "../common/mega_moe_mxfp8_utils.hpp"
#include "../common/mega_moe_utils.hpp"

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
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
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
        SyncFuncStatic<HardEvent::V_MTE2, SYNC_EVENT_ID2>();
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

// Each BF16 word is the high half of one FP32 word. Preserve the separate
// FP32 multiply and add and the first route's signed zero.
template <bool First, bool Weighted = true>
__simd_vf__ inline void AccumulateBf16InterleavedVF(__ubuf__ uint16_t* input, __ubuf__ float* sum, float weight,
                                                    uint16_t pairs)
{
    constexpr uint32_t lanes = 64U;
    Reg::RegTensor<uint16_t> zero, packed;
    Reg::RegTensor<float> lo, hi, old0, old1, scale;
    Reg::Duplicate(zero, static_cast<uint16_t>(0));
    Reg::Duplicate(scale, weight);
    Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t pair = 0; pair < pairs; ++pair) {
        uint32_t offset = pair * 2U * lanes;
        Reg::LoadAlign(packed, input + offset);
        if constexpr (!First) {
            // Hoist UB accumulator loads before Mul to hide load-to-use latency (bitwise exact).
            Reg::LoadAlign(old0, sum + offset);
            Reg::LoadAlign(old1, sum + offset + lanes);
        }
        Reg::Interleave(reinterpret_cast<Reg::RegTensor<uint16_t>&>(lo),
                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(hi), zero, packed);
        if constexpr (Weighted) {
            Reg::Mul(lo, lo, scale, full);
            Reg::Mul(hi, hi, scale, full);
        }
        if constexpr (!First) {
            Reg::Add(lo, old0, lo, full);
            Reg::Add(hi, old1, hi, full);
        }
        Reg::StoreAlign(sum + offset, lo, full);
        Reg::StoreAlign(sum + offset + lanes, hi, full);
    }
}

__aicore__ inline bool UseInterleavedUnpermute(const MoeStageCommonConfig& common, const Params& params)
{
    return params.tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 && common.tokenHiddenDim % 128U == 0U &&
           common.tokenHiddenDim / 128U <= 65535U;
}

// 累加一个 token 对应的全部 MoE 专家输入。
struct DedupUnpermuteSlots {
    uint32_t keep;
    uint32_t weighted;
};

__aicore__ inline LocalTensor<int32_t> LoadDedupUnpermuteIds(const MoeStageCommonConfig& common, const Params& params,
                                                             uint32_t token, uint32_t count, uint32_t bytes)
{
    auto ids = LocalTensor<int32_t>(TPosition::VECCALC, 0U, bytes / sizeof(int32_t));
    GlobalTensor<int32_t> idsGm;
    idsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr));
    SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID6>();
    DataCopyPad(ids, idsGm[uint64_t(token) * common.topK],
                {1U, count * common.topK * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, {false, 0U, 0U, 0U});
    SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID6>();
    return ids;
}

__aicore__ inline DedupUnpermuteSlots GetDedupUnpermuteSlots(const MoeStageCommonConfig& common,
                                                             LocalTensor<int32_t> ids)
{
    uint32_t firstSlot[8]{};
    DedupUnpermuteSlots result{};
    for (uint32_t slot = 0; slot < common.topK; ++slot) {
        const uint32_t rank = static_cast<uint32_t>(ids.GetValue(slot)) / common.moeExpertPerRank;
        if (rank >= common.worldSize || rank >= 8U) continue;
        if (firstSlot[rank] == 0U) {
            firstSlot[rank] = 1U << slot;
            result.keep |= 1U << slot;
        } else {
            result.weighted |= firstSlot[rank];
        }
    }
    return result;
}

template <uint8_t CombineMode, bool TopkWeightsPrefetch, bool DedupKernel>
__aicore__ inline void AccumulateMoeExpertsForToken(const TokenUnpermuteConfig& context,
                                                    const MoeStageCommonConfig& common, const Params& params,
                                                    TokenUnpermuteScratch& scratch, int32_t tokenIdx, int32_t localIdx,
                                                    const GlobalTensor<bfloat16_t>& expandedX,
                                                    const MegaMoeUnpermuteBufferConfig& bufferConfig, bool interleaved,
                                                    DedupUnpermuteSlots slots)
{
    bool hasValue = false;
    for (int32_t expertIdx = 0; expertIdx < static_cast<int32_t>(common.topK); ++expertIdx) {
        const uint32_t bit = 1U << expertIdx;
        if constexpr (DedupKernel) {
            if (!(slots.keep & bit)) continue;
        }
        const uint64_t expertInputIndex = static_cast<uint64_t>(tokenIdx) * common.topK + expertIdx;
        float maskedWeight = 1.0F;
        if constexpr (!TopkWeightsPrefetch && !DedupKernel) {
            maskedWeight = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + expertIdx);
            // Legacy fallback accepts equal batches with masked routes.
            // Only a zero-weight slot can be masked. Avoid an ID read on
            // the normal path and never load an unwritten Combine row.
            if (maskedWeight == 0.0F &&
                reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr)[expertInputIndex] == -1) {
                continue;
            }
        }
        const bool firstInput = !hasValue;
        int32_t accumulationItemIdx = localIdx * static_cast<int32_t>(common.topK + common.sharedExpertNum) + expertIdx;
        int32_t inputBufferIdx = accumulationItemIdx % bufferConfig.inputBufferCount;
        TEventID event = static_cast<TEventID>(inputBufferIdx);
        LocalTensor<bfloat16_t> dataInBf16 =
            scratch.dataResTensor[(inputBufferIdx + 1) * bufferConfig.bf16SlotElementCount];
        LocalTensor<float> dataInFp32 =
            scratch.dataResFp32Tensor[(inputBufferIdx + 1) * bufferConfig.fp32SlotElementCount];
        if constexpr (CombineMode == COMBINE_NO_QUANT && !TopkWeightsPrefetch) {
            if (interleaved) {
                WaitFlag<HardEvent::V_MTE2>(event);
                DataCopy(dataInBf16, expandedX[expertInputIndex * common.tokenHiddenDim], common.tokenHiddenDim);
                SetFlag<HardEvent::MTE2_V>(event);
                WaitFlag<HardEvent::MTE2_V>(event);
                float weight = DedupKernel
                                   ? ((slots.weighted & bit)
                                          ? 1.0F
                                          : scratch.topKWeightsTensor.GetValue(localIdx * common.topK + expertIdx))
                                   : maskedWeight;
                auto input = reinterpret_cast<__ubuf__ uint16_t*>(dataInBf16.GetPhyAddr());
                auto sum = reinterpret_cast<__ubuf__ float*>(scratch.dataResFp32Tensor.GetPhyAddr());
                uint16_t pairs = static_cast<uint16_t>(common.tokenHiddenDim / 128U);
                PipeBarrier<PIPE_V>();
                if (DedupKernel && (slots.weighted & bit)) {
                    if (firstInput)
                        asc_vf_call<AccumulateBf16InterleavedVF<true, false>>(input, sum, 1.0F, pairs);
                    else
                        asc_vf_call<AccumulateBf16InterleavedVF<false, false>>(input, sum, 1.0F, pairs);
                } else if (firstInput) {
                    asc_vf_call<AccumulateBf16InterleavedVF<true>>(input, sum, weight, pairs);
                } else {
                    asc_vf_call<AccumulateBf16InterleavedVF<false>>(input, sum, weight, pairs);
                }
                PipeBarrier<PIPE_V>();
                hasValue = true;
                SetFlag<HardEvent::V_MTE2>(event);
                continue;
            }
        }
        LoadMoeExpertInput<CombineMode>(context, common, scratch, expandedX, expertInputIndex, event, dataInBf16,
                                        dataInFp32);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
        PipeBarrier<PIPE_V>();
        float weight = maskedWeight;
        if constexpr (!TopkWeightsPrefetch && DedupKernel) {
            if (!(slots.weighted & bit)) {
                weight = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + expertIdx);
            }
        }
        if (DedupKernel && (slots.weighted & bit)) {
            AccumulateRoute<false>(scratch.dataResFp32Tensor, dataInFp32, common.tokenHiddenDim, firstInput, 1.0F);
        } else {
            AccumulateRoute<!TopkWeightsPrefetch>(scratch.dataResFp32Tensor, dataInFp32, common.tokenHiddenDim,
                                                  firstInput, weight);
        }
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

template <uint8_t CombineMode, typename TopkWeightsType, bool TopkWeightsPrefetch, uint32_t Gmm1TileM, bool DedupKernel>
__aicore__ inline void ProcessTokenUnpermuteBatch(
    const TokenUnpermuteConfig& context, const MoeStageCommonConfig& common, const Params& params,
    TokenUnpermuteScratch& scratch, const MegaMoeUnpermuteBufferConfig& bufferConfig,
    const GlobalTensor<bfloat16_t>& expandedX, GlobalTensor<bfloat16_t>& output, int32_t jobOffset,
    int32_t batchTokenOffset, int32_t batchTokenCount, TEventID outputBufferEvent)
{
    LocalTensor<int32_t> dedupIds;
    if constexpr (DedupKernel) {
        dedupIds = LoadDedupUnpermuteIds(common, params, jobOffset + batchTokenOffset, batchTokenCount,
                                         DedupUnpermuteIdBytes(common.topK));
    }
    if constexpr (!TopkWeightsPrefetch) {
        LoadTokenUnpermuteWeights<TopkWeightsType>(common, params, scratch, jobOffset, batchTokenOffset,
                                                   batchTokenCount);
    }
    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.inputBufferCount; ++bufferIdx) {
        SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(bufferIdx));
    }
    if constexpr ((CombineMode == COMBINE_NO_QUANT || CombineMode == MXFP8_E4M3_COMM_QUANT) && DedupKernel &&
                  !TopkWeightsPrefetch) {
        const bool enablePrefetch = (CombineMode == COMBINE_NO_QUANT) ? UseInterleavedUnpermute(common, params) : true;
        if (enablePrefetch && batchTokenCount <= static_cast<int32_t>(DEDUP_ID_BATCH_TOKENS) &&
            common.sharedExpertNum == 0U && bufferConfig.inputBufferCount >= 2 &&
            (params.tilingData->dedupMode & DEDUP_COMBINE) != 0U) {
            DedupUnpermuteSlots batchSlots[DEDUP_ID_BATCH_TOKENS];
            for (int32_t t = 0; t < batchTokenCount; ++t) {
                batchSlots[t] = GetDedupUnpermuteSlots(common, dedupIds[t * common.topK]);
            }
            const uint32_t numBufs = static_cast<uint32_t>(bufferConfig.inputBufferCount);
            const uint32_t prefetchDepth = numBufs < 4U ? numBufs : 4U;
            const uint32_t copyElems = (CombineMode == COMBINE_NO_QUANT)
                                           ? common.tokenHiddenDim
                                           : (context.quantTokenSizeBytes / sizeof(bfloat16_t));
            const uint32_t nScale =
                (CombineMode == COMBINE_NO_QUANT)
                    ? 0U
                    : Ops::Base::CeilDiv(common.tokenHiddenDim, static_cast<uint32_t>(MXFP_SCALE_GROUP_NUM));
            const uint16_t pairs = static_cast<uint16_t>(common.tokenHiddenDim / 128U);
            int32_t prodTok = 0;
            uint32_t prodSlot = 0U;
            uint32_t produced = 0U;
            uint32_t consumed = 0U;
            uint32_t inFlight = 0U;
            const auto advanceProducer = [&]() __aicore__ {
                while (prodTok < batchTokenCount) {
                    const uint32_t keep = batchSlots[prodTok].keep;
                    while (prodSlot < common.topK && !(keep & (1U << prodSlot))) ++prodSlot;
                    if (prodSlot < common.topK) return;
                    ++prodTok;
                    prodSlot = 0U;
                }
            };
            const auto issuePrefetch = [&]() __aicore__ {
                while (inFlight < prefetchDepth) {
                    advanceProducer();
                    if (prodTok >= batchTokenCount) break;
                    const uint32_t buf = produced % numBufs;
                    const TEventID ev = static_cast<TEventID>(buf);
                    WaitFlag<HardEvent::V_MTE2>(ev);
                    const uint64_t idx =
                        static_cast<uint64_t>(jobOffset + batchTokenOffset + prodTok) * common.topK + prodSlot;
                    LocalTensor<bfloat16_t> dst = scratch.dataResTensor[(buf + 1U) * bufferConfig.bf16SlotElementCount];
                    DataCopy(dst, expandedX[idx * copyElems], copyElems);
                    SetFlag<HardEvent::MTE2_V>(ev);
                    ++produced;
                    ++inFlight;
                    ++prodSlot;
                }
            };
            issuePrefetch();
            for (int32_t localIdx = 0; localIdx < batchTokenCount; ++localIdx) {
                const int32_t tokenIdx = jobOffset + batchTokenOffset + localIdx;
                const DedupUnpermuteSlots slots = batchSlots[localIdx];
                bool first = true;
                for (uint32_t slot = 0U; slot < common.topK; ++slot) {
                    const uint32_t bit = 1U << slot;
                    if (!(slots.keep & bit)) continue;
                    const uint32_t buf = consumed % numBufs;
                    const TEventID ev = static_cast<TEventID>(buf);
                    LocalTensor<bfloat16_t> dataInBf16 =
                        scratch.dataResTensor[(buf + 1U) * bufferConfig.bf16SlotElementCount];
                    const bool preWeighted = (slots.weighted & bit) != 0U;
                    const float weight =
                        preWeighted ? 1.0F : scratch.topKWeightsTensor.GetValue(localIdx * common.topK + slot);
                    WaitFlag<HardEvent::MTE2_V>(ev);
                    if constexpr (CombineMode == COMBINE_NO_QUANT) {
                        auto input = reinterpret_cast<__ubuf__ uint16_t*>(dataInBf16.GetPhyAddr());
                        auto sum = reinterpret_cast<__ubuf__ float*>(scratch.dataResFp32Tensor.GetPhyAddr());
                        if (first) {
                            if (preWeighted)
                                asc_vf_call<AccumulateBf16InterleavedVF<true, false>>(input, sum, 1.0F, pairs);
                            else
                                asc_vf_call<AccumulateBf16InterleavedVF<true, true>>(input, sum, weight, pairs);
                            first = false;
                        } else {
                            if (preWeighted)
                                asc_vf_call<AccumulateBf16InterleavedVF<false, false>>(input, sum, 1.0F, pairs);
                            else
                                asc_vf_call<AccumulateBf16InterleavedVF<false, true>>(input, sum, weight, pairs);
                        }
                    } else {
                        if (first) {
                            if (preWeighted) {
                                Mxfp8::DeQuantAccumMxFp8<fp8_e4m3fn_t, bfloat16_t, true, false>(
                                    dataInBf16, scratch.dataResFp32Tensor, scratch.bf16ScaleTensor,
                                    scratch.fp32ScaleTensor, nScale, common.tokenHiddenDim, 1.0F);
                            } else {
                                Mxfp8::DeQuantAccumMxFp8<fp8_e4m3fn_t, bfloat16_t, true, true>(
                                    dataInBf16, scratch.dataResFp32Tensor, scratch.bf16ScaleTensor,
                                    scratch.fp32ScaleTensor, nScale, common.tokenHiddenDim, weight);
                            }
                            first = false;
                        } else {
                            if (preWeighted) {
                                Mxfp8::DeQuantAccumMxFp8<fp8_e4m3fn_t, bfloat16_t, false, false>(
                                    dataInBf16, scratch.dataResFp32Tensor, scratch.bf16ScaleTensor,
                                    scratch.fp32ScaleTensor, nScale, common.tokenHiddenDim, 1.0F);
                            } else {
                                Mxfp8::DeQuantAccumMxFp8<fp8_e4m3fn_t, bfloat16_t, false, true>(
                                    dataInBf16, scratch.dataResFp32Tensor, scratch.bf16ScaleTensor,
                                    scratch.fp32ScaleTensor, nScale, common.tokenHiddenDim, weight);
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(ev);
                    ++consumed;
                    --inFlight;
                    issuePrefetch();
                }
                if (first) {
                    Duplicate(scratch.dataResFp32Tensor, 0.0F, common.tokenHiddenDim);
                    PipeBarrier<PIPE_V>();
                }
                WaitFlag<HardEvent::MTE3_V>(outputBufferEvent);
                Cast(scratch.dataResTensor, scratch.dataResFp32Tensor, RoundMode::CAST_RINT, common.tokenHiddenDim);
                PipeBarrier<PIPE_V>();
                SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID3>();
                DataCopy(output[static_cast<uint64_t>(tokenIdx) * common.tokenHiddenDim], scratch.dataResTensor,
                         common.tokenHiddenDim);
                SetFlag<HardEvent::MTE3_V>(outputBufferEvent);
            }
            for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.inputBufferCount; ++bufferIdx) {
                WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(bufferIdx));
            }
            return;
        }
    }
    for (int32_t localIdx = 0; localIdx < batchTokenCount; ++localIdx) {
        int32_t tokenIdx = jobOffset + batchTokenOffset + localIdx;
        DedupUnpermuteSlots slots{~uint32_t{0}, 0U};
        if constexpr (DedupKernel) {
            slots = GetDedupUnpermuteSlots(common, dedupIds[localIdx * common.topK]);
        }
        AccumulateMoeExpertsForToken<CombineMode, TopkWeightsPrefetch, DedupKernel>(
            context, common, params, scratch, tokenIdx, localIdx, expandedX, bufferConfig,
            UseInterleavedUnpermute(common, params), slots);
        for (uint32_t sharedExpertIdx = 0; sharedExpertIdx < common.sharedExpertNum; ++sharedExpertIdx) {
            AccumulateSharedExpertForToken<Gmm1TileM>(common, params, scratch, tokenIdx, localIdx, sharedExpertIdx,
                                                      bufferConfig);
        }
        WaitFlag<HardEvent::MTE3_V>(outputBufferEvent);
        Cast(scratch.dataResTensor, scratch.dataResFp32Tensor, RoundMode::CAST_RINT, common.tokenHiddenDim);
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
                                                                           TokenUnpermuteScratch& scratch,
                                                                           uint32_t dedupIdBytes = 0U)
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
    uint32_t dataResAddr = dedupIdBytes;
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

// 原型：MegaMoe::Unpermute。执行当前 token 分区的完整 Unpermute 流水。
template <uint8_t CombineMode, typename TopkWeightsType, bool TopkWeightsPrefetch, uint32_t Gmm1TileM,
          bool DedupKernel = false>
__aicore__ inline void UnpermuteTokens(const TokenUnpermuteConfig& context, const MoeStageCommonConfig& common,
                                       const Params& params, TokenUnpermuteScratch& scratch,
                                       const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    WorkRange tokenRange = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
    if (tokenRange.count == 0U) {
        return;
    }
    int32_t jobLen = static_cast<int32_t>(tokenRange.count);
    int32_t jobOffset = static_cast<int32_t>(tokenRange.start);
    GlobalTensor<bfloat16_t> expandedX;
    expandedX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));

    constexpr TEventID outputBufferEvent = EVENT_ID0;
    SetFlag<HardEvent::MTE3_V>(outputBufferEvent);
    for (int32_t batchTokenOffset = 0; batchTokenOffset < jobLen; batchTokenOffset += bufferConfig.tokensPerBatch) {
        int32_t batchTokenCount = batchTokenOffset + bufferConfig.tokensPerBatch > jobLen ? jobLen - batchTokenOffset
                                                                                          : bufferConfig.tokensPerBatch;
        ProcessTokenUnpermuteBatch<CombineMode, TopkWeightsType, TopkWeightsPrefetch, Gmm1TileM, DedupKernel>(
            context, common, params, scratch, bufferConfig, expandedX, output, jobOffset, batchTokenOffset,
            batchTokenCount, outputBufferEvent);
    }
    WaitFlag<HardEvent::MTE3_V>(outputBufferEvent);
}

}  // namespace MegaMoeImpl

#endif  // MEGA_MOE_UNPERMUTE_H
