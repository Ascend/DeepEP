// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_UNPERMUTE_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_UNPERMUTE_H

#include "../../common/mega_moe_mxfp8_utils.hpp"
#include "../common/mega_moe_utils.hpp"
#include "../common/mega_moe_peer_policy.hpp"
#include "mega_moe_unpermute_fused.hpp"
#include "mega_moe_gmm2_combine.hpp"

namespace MegaMoeOptimizedImpl {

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
    if (params.tilingData->topkWeightsPrefetch != 0U) {
        // pre-quant路径已在SwiGLU中应用过，所有Combine实现都必须避免重复加权。
        Duplicate(scratch.topKWeightsTensor, 1.0F, batchTokenCount * common.topK);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        return;
    }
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
    {
        DataCopy(dataInBf16, expandedX[expertInputIndex * common.tokenHiddenDim], common.tokenHiddenDim);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        Cast(dataInFp32, dataInBf16, RoundMode::CAST_NONE, common.tokenHiddenDim);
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
    GlobalTensor<int32_t> routeIds;
    routeIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr));
    bool hasRoutedValue = false;
    for (int32_t expertIdx = 0; expertIdx < static_cast<int32_t>(common.topK); ++expertIdx) {
        // -1不产生远端Combine写回，必须跳过；读取未初始化槽再乘零仍可能传播NaN。
        if (params.tilingData->variableTokenCounts != 0U &&
            routeIds.GetValue(static_cast<uint64_t>(tokenIdx) * common.topK + expertIdx) < 0)
            continue;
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
        if (!hasRoutedValue) {
            {
                float expertScale = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + expertIdx);
                Muls(scratch.dataResFp32Tensor, dataInFp32, expertScale, common.tokenHiddenDim);
            }
        } else {
            {
                float expertScale = scratch.topKWeightsTensor.GetValue(localIdx * common.topK + expertIdx);
                Muls(dataInFp32, dataInFp32, expertScale, common.tokenHiddenDim);
                PipeBarrier<PIPE_V>();
            }
            Add(scratch.dataResFp32Tensor, scratch.dataResFp32Tensor, dataInFp32, common.tokenHiddenDim);
            PipeBarrier<PIPE_V>();
        }
        hasRoutedValue = true;
        SetFlag<HardEvent::V_MTE2>(event);
    }
    if (!hasRoutedValue) {
        Duplicate(scratch.dataResFp32Tensor, 0.0F, common.tokenHiddenDim);
        PipeBarrier<PIPE_V>();
    }
}

// 共享结果在本卡 GM，逐 M 组等到所有 N 块写回完成后才能读取。
template <uint32_t Gmm1TileM>
__aicore__ inline void WaitForSharedExpertResult(const MoeStageCommonConfig& common, const Params& params,
                                                 uint32_t tokenGroupIndex, uint32_t sharedExpertIdx)
{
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
}

template <uint32_t Gmm1TileM>
__aicore__ inline void AccumulateSharedExpertForToken(const MoeStageCommonConfig& common, const Params& params,
                                                      TokenUnpermuteScratch& scratch, int32_t tokenIdx,
                                                      int32_t localIdx, uint32_t sharedExpertIdx,
                                                      const MegaMoeUnpermuteBufferConfig& bufferConfig)
{
    WaitForSharedExpertResult<Gmm1TileM>(common, params, static_cast<uint32_t>(tokenIdx) / Gmm1TileM, sharedExpertIdx);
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
    {
        LoadTokenUnpermuteWeights<TopkWeightsType>(common, params, scratch, jobOffset, batchTokenOffset,
                                                   batchTokenCount);
    }
    for (int32_t bufferIdx = 0; bufferIdx < bufferConfig.inputBufferCount; ++bufferIdx) {
        SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(bufferIdx));
    }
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

    return bufferConfig;
}

#if defined(__DAV_C310__)
// 仅复用host已经批准的dataRes/dataResFp32前缀，不侵占其后的top-k权重区。
// 同一token的top-k结果在GM连续，以一次2D搬运收集；两个槽分别由MTE3归还。
template <bool HasSharedOutput, uint32_t Gmm1TileM>
__aicore__ inline bool TryFusedTokenUnpermute(const MoeStageCommonConfig& common, const Params& params,
                                              TokenUnpermuteScratch& scratch,
                                              const MegaMoeUnpermuteBufferConfig& buffers, const WorkRange& range,
                                              const GlobalTensor<bfloat16_t>& input, GlobalTensor<bfloat16_t>& output)
{
    const uint32_t prefixBytes = (buffers.inputBufferCount + 1U) * (buffers.bf16SlotElementCount * sizeof(bfloat16_t) +
                                                                    buffers.fp32SlotElementCount * sizeof(float));
    constexpr uint32_t sharedRows = HasSharedOutput ? 1U : 0U;
    const uint32_t rowsPerToken = common.topK + sharedRows;
    const uint32_t capacity = common.topK == 0U ? 0U : prefixBytes / (2U * rowsPerToken * sizeof(bfloat16_t));
    uint32_t chunk = (capacity / 128U) * 128U;
    chunk = chunk < common.tokenHiddenDim ? chunk : common.tokenHiddenDim;
    // 非整向量尾部保留原实现；不能越界读GM或使用未初始化的BF16 lane。
    if (params.tilingData->variableTokenCounts != 0U || common.sharedExpertNum != sharedRows ||
        common.tokenHiddenDim % 128U != 0U || chunk == 0U || common.topK > 65535U) {
        return false;
    }
    const uint32_t slotElements = rowsPerToken * chunk;
    LocalTensor<bfloat16_t> packed(TPosition::VECCALC, 0U, 2U * slotElements);
    GlobalTensor<bfloat16_t> sharedResult;
    uint32_t lastSharedGroup = ~uint32_t{0};
    if constexpr (HasSharedOutput) {
        sharedResult.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.sharedExpertResultPtr));
    }
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t sequence = 0U;
    for (uint32_t batch = 0; batch < range.count; batch += buffers.tokensPerBatch) {
        const uint32_t count = Min(static_cast<uint32_t>(buffers.tokensPerBatch), range.count - batch);
        LoadTokenUnpermuteWeights<float>(common, params, scratch, range.start, batch, count);
        for (uint32_t local = 0; local < count; ++local) {
            const uint64_t token = range.start + batch + local;
            if constexpr (HasSharedOutput) {
                const uint32_t group = token / Gmm1TileM;
                // 本核顺序处理连续 token，已就绪的组在本次 launch 内无需重复轮询。
                if (group != lastSharedGroup) {
                    WaitForSharedExpertResult<Gmm1TileM>(common, params, group, 0U);
                    lastSharedGroup = group;
                }
            }
            for (uint32_t channel = 0; channel < common.tokenHiddenDim; channel += chunk) {
                const uint32_t columns = Min(chunk, common.tokenHiddenDim - channel);
                const uint32_t slot = sequence++ % 2U;
                const auto event = static_cast<TEventID>(slot);
                auto tile = packed[slot * slotElements];
                WaitFlag<HardEvent::MTE3_MTE2>(event);
                DataCopyPad(
                    tile, input[token * common.topK * common.tokenHiddenDim + channel],
                    {static_cast<uint16_t>(common.topK), columns * 2U, (common.tokenHiddenDim - columns) * 2U, 0U, 0U},
                    {false, 0U, 0U, 0U});
                if constexpr (HasSharedOutput) {
                    // 共享行来自本地 workspace，追加到本次实际宽度的 TopK 紧凑行之后。
                    DataCopy(tile[common.topK * columns], sharedResult[token * common.tokenHiddenDim + channel],
                             columns);
                }
                SetFlag<HardEvent::MTE2_V>(event);
                WaitFlag<HardEvent::MTE2_V>(event);
                WeightedUnpermuteVf<HasSharedOutput>(
                    reinterpret_cast<__ubuf__ bfloat16_t*>(tile.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(scratch.topKWeightsTensor.GetPhyAddr()) + local * common.topK,
                    common.topK, columns);
                SetFlag<HardEvent::V_MTE3>(event);
                WaitFlag<HardEvent::V_MTE3>(event);
                DataCopy(output[token * common.tokenHiddenDim + channel], tile, columns);
                SetFlag<HardEvent::MTE3_MTE2>(event);
            }
        }
        // 下一批会覆写同一权重区，必须保证本批VF已经读完权重；不排空输出MTE3。
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    return true;
}
#endif

__aicore__ inline void SelectCombineBank(PeermemInfo& mem, const MegaMoeOptimizedTilingData* t, uint32_t core)
{
    if constexpr (g_coreType == AIV) {
        if (!t->earlyReduce) return;
        const auto epoch = static_cast<uint32_t>(ReadGmByPassDCache(PeerEpochSlot(mem, core)));
        const uint64_t bank = (epoch >> 1U) & 1U;
        if (t->nativeLl) {
            // An all-empty routed wave may bypass queue creation and close.
            if (GetSubBlockIdx() == 1U) NativeReturns::RecordRows(mem, core / 2U, 0U);
            // Fixed capacities keep both bank strides independent of the BS
            // sequence. Exact row epochs invalidate old tokens without a clear.
            mem.combineSendPtr += bank * NativeWave::Window::bankBytes(t->h, t->topK);
            mem.llReadyPtr += bank * NativeWave::Window::Rows * NativeReturns::ReadyBytes;
            return;
        }
        mem.combineSendPtr += bank * t->numMaxTokensPerRank * t->topK * t->h * sizeof(bfloat16_t);
    }
}

__aicore__ inline void AwaitPeerOutput(const Params& params, const AivJobContext& job)
{
    auto* epoch = PeerEpochSlot(params.peermemInfo, job.jobIndex);
    const int32_t next = ReadGmByPassDCache(epoch) + 1;
    auto* signals = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.rankSyncInWorldPtr);
    GmSignalWaitBarrier(signals + job.jobIndex * INT_CACHELINE, next);
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    WriteGmByPassDCache(epoch, next);
}

struct EarlyReduction {
    uint32_t count = 0U;
    uint32_t mask = 0U;
    bool strided = false;
};

#if defined(__DAV_C310__)
static_assert(COMBINE_TOKEN_GROUP_SIZE == L1_TILE_M_256);
constexpr uint32_t PEER_TOKENS_PER_CORE = 16U;
constexpr uint32_t PEER_SLOT_ELEMENTS = (FLASH_PEER_TOPK + 1U) * FLASH_PEER_HIDDEN;

__aicore__ inline uint32_t PeerReductionSlots(const Params& params, const MegaMoeUnpermuteBufferConfig& buffers,
                                              const WorkRange& range)
{
    const auto& t = *params.tilingData;
    // The peer plan already verified H, K, S1 and fixed per-rank capacity.
    if (!t.peerPutMode || t.sharedExpertNum != 1U || !range.count || range.count > PEER_TOKENS_PER_CORE) return 0U;
    const uint32_t bytes = (buffers.inputBufferCount + 1U) * (buffers.bf16SlotElementCount * sizeof(bfloat16_t) +
                                                              buffers.fp32SlotElementCount * sizeof(float));
    constexpr uint32_t slotBytes = PEER_SLOT_ELEMENTS * sizeof(bfloat16_t);
    if (range.count >= 3U && bytes >= 3U * slotBytes) return 3U;
    return bytes >= 2U * slotBytes ? 2U : 0U;
}

// The output of each peer is immutable after its release marker. Missing
// markers only delay work until the global wait. No payload value is reserved.
template <uint32_t ExpertsPerRank>
__aicore__ inline EarlyReduction MatchPeerEpochs(const LocalTensor<int32_t>& ids, const LocalTensor<int32_t>& signals,
                                                 int32_t epoch, uint32_t tokens)
{
    EarlyReduction ready{};
    for (uint32_t row = 0; row < tokens; ++row) {
        uint32_t k = 0U;
        for (; k < FLASH_PEER_TOPK; ++k) {
            const uint32_t expert = static_cast<uint32_t>(ids.GetValue(row * FLASH_PEER_TOPK + k));
            const uint32_t peer = expert / ExpertsPerRank;
            if (peer >= 64U || signals.GetValue(peer * INT_CACHELINE) != epoch) break;
        }
        if (k == FLASH_PEER_TOPK) {
            ready.mask |= 1U << row;
            ++ready.count;
        }
    }
    return ready;
}

__aicore__ inline EarlyReduction SnapshotPeerOutputs(const Params& params, const WorkRange& range, uint32_t core)
{
    constexpr uint32_t flagWords = 64U * INT_CACHELINE;
    LocalTensor<int32_t> signals(TPosition::VECCALC, 0U, flagWords);
    LocalTensor<int32_t> ids(TPosition::VECCALC, flagWords * sizeof(int32_t), PEER_TOKENS_PER_CORE * FLASH_PEER_TOPK);
    GlobalTensor<int32_t> routes, flags;
    routes.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr));
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.rankSyncInWorldPtr));
    flags.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    DataCopyPad(ids, routes[range.start * FLASH_PEER_TOPK],
                {1U, static_cast<uint32_t>(range.count * FLASH_PEER_TOPK * sizeof(int32_t)), 0U, 0U, 0U},
                {false, 0U, 0U, 0U});
    DataCopy(signals, flags, flagWords);
    const int32_t epoch = ReadGmByPassDCache(PeerEpochSlot(params.peermemInfo, core)) + 1;
    SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID0>();
    const auto ready = params.tilingData->moeExpertPerRank == 6U
                           ? MatchPeerEpochs<6U>(ids, signals, epoch, range.count)
                           : MatchPeerEpochs<7U>(ids, signals, epoch, range.count);
    // The row ring below reuses the very same UB bytes.
    SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID0>();
    return ready;
}

__aicore__ inline void StorePeerOutput(LocalTensor<bfloat16_t> tile, GlobalTensor<bfloat16_t>& output, uint32_t token,
                                       TEventID event)
{
    WaitFlag<HardEvent::MTE2_V>(event);
    WeightedUnpermuteVf<true, FLASH_PEER_TOPK>(reinterpret_cast<__ubuf__ bfloat16_t*>(tile.GetPhyAddr()), nullptr,
                                               FLASH_PEER_TOPK, FLASH_PEER_HIDDEN);
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);
    DataCopy(output[token * FLASH_PEER_HIDDEN], tile, FLASH_PEER_HIDDEN);
    SetFlag<HardEvent::MTE3_MTE2>(event);
}

// Keep MTE2 one full token ahead of the VF. On long runs a third slot lets
// MTE3 drain its previous output without holding up the next read. Skipped
// rows do not advance the ring and unused slots issue no initial events.
__aicore__ inline void ReducePeerRows(const MoeStageCommonConfig& common, const Params& params, const WorkRange& range,
                                      uint32_t mask, bool sharedReady, uint32_t depth, uint32_t stride = 1U)
{
    if (mask == 0U) return;
    constexpr uint32_t routed = FLASH_PEER_TOPK * FLASH_PEER_HIDDEN;
    LocalTensor<bfloat16_t> slots(TPosition::VECCALC, 0U, depth * PEER_SLOT_ELEMENTS);
    GlobalTensor<bfloat16_t> input, shared, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.sharedExpertResultPtr));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));

    uint32_t group = ~0U;
    uint32_t pending = 0U;
    uint32_t previous = 0U;
    uint32_t issued = 0U;
    uint32_t slot = 0U;
    for (uint32_t row = 0; row < range.count; ++row) {
        if (!(mask & (1U << row))) continue;
        const uint32_t token = range.start + row * stride;
        const auto event = static_cast<TEventID>(slot);
        auto tile = slots[slot * PEER_SLOT_ELEMENTS];
        if (issued >= depth) WaitFlag<HardEvent::MTE3_MTE2>(event);
        DataCopy(tile, input[token * routed], routed);
        if (!sharedReady && group != token / L1_TILE_M_256) {
            group = token / L1_TILE_M_256;
            WaitForSharedExpertResult<L1_TILE_M_256>(common, params, group, 0U);
        }
        DataCopy(tile[routed], shared[token * FLASH_PEER_HIDDEN], FLASH_PEER_HIDDEN);
        SetFlag<HardEvent::MTE2_V>(event);
        if (issued) {
            StorePeerOutput(slots[previous * PEER_SLOT_ELEMENTS], output, pending, static_cast<TEventID>(previous));
        }
        ++issued;
        pending = token;
        previous = slot;
        slot = slot + 1U == depth ? 0U : slot + 1U;
    }
    StorePeerOutput(slots[previous * PEER_SLOT_ELEMENTS], output, pending, static_cast<TEventID>(previous));
    for (uint32_t i = 0; i < Min(issued, depth); ++i) {
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(i));
    }
}

// The producer gives every route its own 32-bit release word, so payloads
// need no sentinel values. A single strided copy gathers one worker's tokens
// (e.g. 10, 74, ...). Pending rows can be bypassed without reordering TopK.
__aicore__ inline WorkRange NativeTokenRange(uint32_t bs, const AivJobContext& job)
{
    if (job.jobIndex >= bs) return {};
    return {job.jobIndex, 1U + (bs - job.jobIndex - 1U) / job.totalJobs};
}

__aicore__ inline uint32_t SnapshotNativeRows(const Params& params, const WorkRange& range, uint32_t stride,
                                              uint64_t pair, uint32_t candidates)
{
    constexpr uint32_t bytes = NativeReturns::ReadyBytes;
    constexpr uint32_t pitch = bytes / sizeof(uint64_t);
    static_assert(FLASH_PEER_TOPK == 6U && pitch == 4U);
    GlobalTensor<uint64_t> ready;
    ready.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(params.peermemInfo.llReadyPtr));
    ready.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint64_t> status(TPosition::VECCALC, 0U, PEER_TOKENS_PER_CORE * pitch);
    DataCopyPad(status, ready[range.start * pitch],
                {static_cast<uint16_t>(range.count), bytes, (stride - 1U) * bytes, 0U, 0U}, {false, 0U, 0U, 0U});
    SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID0>();
    for (uint32_t i = 0U; i < range.count; ++i) {
        if (!(candidates & (1U << i))) continue;
        const uint32_t base = pitch * i;
        if (status.GetValue(base) != pair || status.GetValue(base + 1U) != pair || status.GetValue(base + 2U) != pair) {
            candidates &= ~(1U << i);
        }
    }
    SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID0>();
    return candidates;
}

// One token belongs to this worker on the rank-release path. Each
// observed close certifies every preceding write from that source. Resume
// from the first missing contributor without a 64-cacheline snapshot.
__aicore__ inline bool ReadyFromRanks(const Params& params, uint32_t token, uint32_t next, uint32_t& route,
                                      uint32_t& source)
{
    auto* flags = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.rankSyncInWorldPtr);
    auto* ids = reinterpret_cast<__gm__ int32_t*>(params.expertIdxGmAddr) + token * FLASH_PEER_TOPK;
    while (route < FLASH_PEER_TOPK) {
        if (source == NativeWave::Window::Peers) {
            const auto expert = static_cast<uint32_t>(ReadGmByPassDCache(ids + route));
            source = expert / params.tilingData->moeExpertPerRank;
        }
        if (source >= NativeWave::Window::Peers ||
            static_cast<uint32_t>(ReadGmByPassDCache(flags + source * INT_CACHELINE)) != next)
            return false;
        ++route;
        source = NativeWave::Window::Peers;
    }
    return true;
}

__aicore__ inline EarlyReduction ReduceNativeRows(const TokenUnpermuteConfig& context,
                                                  const MoeStageCommonConfig& common, const Params& params,
                                                  WaveCombineScratch* transport)
{
    const auto& job = context.job;
    const auto range = NativeTokenRange(common.tokenNum, job);
    const uint32_t depth = PeerReductionSlots(params, context.fullTokenChunkConfig, range);
    if (!depth) return {};

    // Each group of 256 shared rows covers four adjacent bits of a worker's
    // mask. Only the first successful check is needed for each such group.
    constexpr uint32_t perGroup = L1_TILE_M_256 / NativeWave::Window::Peers;
    constexpr uint32_t groupMask = (1U << perGroup) - 1U;
    auto* shared = reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.sharedExpertGmm2TileCounterPtr);
    const auto policy =
        SelectSharedExpertPolicy(params.tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4, 1U, common.tokenNum);
    const auto expected = static_cast<int32_t>(Ops::Base::CeilDiv(FLASH_PEER_HIDDEN, policy.gmm2TileN));
    const auto stamp = static_cast<uint32_t>(ReadGmByPassDCache(PeerEpochSlot(params.peermemInfo, job.jobIndex)));
    const uint64_t pair = static_cast<uint64_t>(stamp) * 0x100000001ULL;
    EarlyReduction done{0U, 0U, true};
    const uint32_t all = (1U << range.count) - 1U;
    uint32_t sharedReady = 0U;
    const bool byRank = NativeReturns::RankRelease(params.tilingData->bs);
    if (byRank && range.count != 1U) return {};
    uint32_t route = 0U, source = NativeWave::Window::Peers;
    auto* close =
        reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.rankSyncInWorldPtr) + job.jobIndex * INT_CACHELINE;
    // All this worker's sends are posted. Only borrow time from the exact
    // wait AwaitPeerOutput would do next. Never make a late shared tile or
    // an absent route a prerequisite for reaching the local barrier.
    const uint32_t budget = range.count <= 2U ? 1U : 3U;
    uint32_t idle = 0U;
    while (done.mask != all) {
        if (transport && GetSubBlockIdx() == 1U && transport->native.active) transport->native.Poll();
        for (uint32_t first = 0U; first < range.count; first += perGroup) {
            if (sharedReady & (1U << first)) continue;
            if (ReadGmByPassDCache(GetCombineSyncCounterAddress(shared, first / perGroup)) == expected) {
                sharedReady |= groupMask << first;
            }
        }
        const uint32_t candidates = sharedReady & all & ~done.mask;
        uint32_t ready = 0U;
        if (candidates) {
            if (byRank) {
                ready = ReadyFromRanks(params, range.start, stamp + 1U, route, source) ? 1U : 0U;
            } else {
                ready = SnapshotNativeRows(params, range, job.totalJobs, pair, candidates);
            }
        }
        if (!ready) {
            if (++idle == budget) {
                if (static_cast<uint32_t>(ReadGmByPassDCache(close)) == stamp + 1U) break;
                idle = 0U;
            }
            continue;
        }
        ReducePeerRows(common, params, range, ready, true, depth, job.totalJobs);
        done.mask |= ready;
        for (uint32_t bits = ready; bits; bits &= bits - 1U) ++done.count;
        idle = 0U;
    }
    return done;
}
#endif

__aicore__ inline EarlyReduction ReduceReadyPrefix(const TokenUnpermuteConfig& context,
                                                   const MoeStageCommonConfig& common, const Params& params,
                                                   WaveCombineScratch* transport = nullptr)
{
#if defined(__DAV_C310__)
    if (params.tilingData->nativeLl) return ReduceNativeRows(context, common, params, transport);
    // At most four rows per AIV on decode. Do not serialize a speculative
    // snapshot and a partial drain on the two sides of the AIV barrier.
    if (!params.tilingData->earlyReduce || common.tokenNum <= 256U) return {};
    const auto& job = context.job;
    const auto range = TilingByJobContext(common.tokenNum, job.jobIndex, job.totalJobs, 1U);
    const auto& buffers =
        job.jobIndex < context.fullTokenChunkJobCount ? context.fullTokenChunkConfig : context.tailTokenChunkConfig;
    const uint32_t depth = PeerReductionSlots(params, buffers, range);
    if (!depth) return {};

    // The routed A4 tile can be 128 rows. Shared GMM2 always publishes by 256.
    const uint32_t group = range.start / L1_TILE_M_256;
    if ((range.start + range.count - 1U) / L1_TILE_M_256 != group) return {};
    auto* shared = GetCombineSyncCounterAddress(
        reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.sharedExpertGmm2TileCounterPtr), group);
    const auto policy =
        SelectSharedExpertPolicy(params.tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4, 1U, common.tokenNum);
    const auto expected = Ops::Base::CeilDiv(FLASH_PEER_HIDDEN, policy.gmm2TileN);
    if (ReadGmByPassDCache(shared) != static_cast<int32_t>(expected)) return {};

    const auto ready = SnapshotPeerOutputs(params, range, job.jobIndex);
    ReducePeerRows(common, params, range, ready.mask, true, depth);
    return ready;
#else
    return {};
#endif
}

// 原型：MegaMoe::Unpermute。执行当前 token 分区的完整 Unpermute 流水。
template <uint8_t CombineMode, typename TopkWeightsType, bool TopkWeightsPrefetch, uint32_t Gmm1TileM>
__aicore__ inline void UnpermuteTokens(const TokenUnpermuteConfig& context, const MoeStageCommonConfig& common,
                                       const Params& params, TokenUnpermuteScratch& scratch,
                                       const MegaMoeUnpermuteBufferConfig& bufferConfig, EarlyReduction completed = {})
{
    if constexpr (g_coreType == AIC) {
        return;
    }
    WorkRange tokenRange = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
#if defined(__DAV_C310__)
    if (completed.strided) tokenRange = NativeTokenRange(common.tokenNum, context.job);
#endif
    if (tokenRange.count == completed.count) {
        return;
    }
#if defined(__DAV_C310__)
    if constexpr (CombineMode == COMBINE_NO_QUANT) {
        const auto& plan = completed.strided ? context.fullTokenChunkConfig : bufferConfig;
        const uint32_t depth = PeerReductionSlots(params, plan, tokenRange);
        if (depth) {
            const uint32_t remaining = ((1U << tokenRange.count) - 1U) & ~completed.mask;
            ReducePeerRows(common, params, tokenRange, remaining, false, depth,
                           completed.strided ? context.job.totalJobs : 1U);
            return;
        }
    }
#endif
    int32_t jobLen = static_cast<int32_t>(tokenRange.count);
    int32_t jobOffset = static_cast<int32_t>(tokenRange.start);
    GlobalTensor<bfloat16_t> expandedX;
    expandedX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    GlobalTensor<bfloat16_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));

#if defined(__DAV_C310__)
    if constexpr (CombineMode == COMBINE_NO_QUANT && !TopkWeightsPrefetch &&
                  Std::IsSame<TopkWeightsType, float>::value) {
        // 3510下DISABLE映射硬件mode4=NOTALLOC_KEEP，与DS归并读策略一致。
        // 保留已有L2命中、不为一次性消费分配新行；不改完成边界或数据布局。
        expandedX.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        if (TryFusedTokenUnpermute<false, Gmm1TileM>(common, params, scratch, bufferConfig, tokenRange, expandedX,
                                                     output)) {
            return;
        }
#if defined(DEEPEP_MEGAMOE_S1_FUSED_UNPERMUTE)
        if (common.sharedExpertNum == 1U && TryFusedTokenUnpermute<true, Gmm1TileM>(
                                                common, params, scratch, bufferConfig, tokenRange, expandedX, output)) {
            return;
        }
#endif
    }
#endif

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

}  // namespace MegaMoeOptimizedImpl

#endif  // DEEPEP_OPTIMIZED_MEGA_MOE_UNPERMUTE_H
