// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

/*!
 * \file mega_moe_wave_a8w4.h
 * \brief MegaMoe A8W4 动态 Wave 调度
 */

#ifndef MEGA_MOE_WAVE_A8W4_H
#define MEGA_MOE_WAVE_A8W4_H

#include "c_api/atomic/scalar_atomic.h"
#include "common/mega_moe_utils.hpp"
#include "common/mega_moe_aiv0_tail.hpp"
#include "mega_moe_arch35.hpp"
#include "stage/mega_moe_gmm2_combine_dedup.hpp"
#include "stage/mega_moe_token_dispatch_dedup.hpp"

namespace MegaMoeImpl {

#define TemplateMegaMoeA8W4WaveTypeClass                                                                    \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode, \
        int32_t CombineQuantMode, bool TopkWeightsPrefetch, bool FuseGateUp, typename SharedWeightType,     \
        bool DedupKernel, bool ExpertOrder
#define TemplateMegaMoeA8W4WaveTypeFunc                                                                            \
    XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, CombineQuantMode, TopkWeightsPrefetch, FuseGateUp, \
        SharedWeightType, DedupKernel, ExpertOrder

template <typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode,
          int32_t CombineQuantMode, bool TopkWeightsPrefetch, bool FuseGateUp, typename SharedWeightType = Weight1Type,
          bool DedupKernel = false, bool ExpertOrder = false>
class MegaMoeA8W4Wave : public MegaMoe<XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, CombineQuantMode,
                                       TopkWeightsPrefetch, SharedWeightType, DedupKernel> {
private:
    using MegaMoeBase = MegaMoe<XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, CombineQuantMode,
                                TopkWeightsPrefetch, SharedWeightType, DedupKernel>;
    friend MegaMoeBase;
    static constexpr bool kTokenCombine = MegaMoeBase::kA8W4TokenCombine;
    static constexpr bool SharedWeightFp8 = MegaMoeBase::SharedWeightFp8;

public:
    using MegaMoeBase::Init;
    __aicore__ inline void Process();

private:
    using QuantOutType = typename MegaMoeBase::QuantOutType;
    using ActivationType = typename MegaMoeBase::ActivationType;
    using QuantScaleOutType = typename MegaMoeBase::QuantScaleOutType;
    using ActivationQuantOutType = typename MegaMoeBase::ActivationQuantOutType;

    static constexpr uint32_t A_ELEMS_PER_BYTE = MegaMoeBase::A_ELEMS_PER_BYTE;
    static constexpr uint32_t GMM1_TILE_M = MegaMoeBase::GMM1_TILE_M;
    static constexpr uint32_t EPILOGUE_TILE_M = MegaMoeBase::EPILOGUE_TILE_M;
    // 一个逻辑任务对应一对 gate/up；生产、SwiGLU 和 GMM2 ready 必须使用同一粒度。
    static constexpr uint32_t GMM1_TASK_N = FuseGateUp ? GMM1_FUSED_TILE_N : L1_TILE_N;

    using Gmm1Config =
        GmmKernel::Config<true, 0, QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, false,
                          TopkWeightsPrefetch, false, false, false, true, FuseGateUp>;
    GmmKernel::CatlassGmm1<typename Gmm1Config::ProblemConfig> gmm1CatlassContext_;
    int32_t gmm2SubmittedSequence_ = 0;

    using MegaMoeBase::aivJob_;
    using MegaMoeBase::commonConfig_;
    using MegaMoeBase::countWorkspace_;
    using MegaMoeBase::DispatchBuffInit;
    using MegaMoeBase::epilogueOp_;
    using MegaMoeBase::exceptionDump_;
    using MegaMoeBase::gmmExecutionConfig_;
    using MegaMoeBase::gmmLoopCount_;
    using MegaMoeBase::mGroupsPerWave_;
    using MegaMoeBase::moeWeightTensorListAddrs_;
    using MegaMoeBase::params_;
    using MegaMoeBase::RunGmm2CombineForExpert;
    using MegaMoeBase::syncWorkspaceLayout_;
    using MegaMoeBase::timer_;
    using MegaMoeBase::tokenDispatchConfig_;
    using MegaMoeBase::tokenDispatchScratch_;
    using MegaMoeBase::waveCombineJob_;
    using MegaMoeBase::waveCombineScratch_;

    using SharedActivationCursor = typename MegaMoeBase::SharedActivationCursor;
    using MegaMoeBase::sharedExpertNum_;
    using MegaMoeBase::TryRunSharedExpertActivation;

    // 各任务流保留一个待办项，不分配随 BS 增长的任务队列。
    struct AivTaskCursor {
        ExpertTokenPosition position{};
        ExpertTokenRange slice{};
        uint64_t wave = 0U;
        uint32_t waveFirstRow = 0;
        uint32_t mGroups = 0U;
        uint32_t startBlockIdx = 0U;
        uint32_t nextTile = 0U;
        uint32_t tileCount = 0U;
    };
    __aicore__ inline bool UseEp4Flag(uint8_t flag) const
    {
        if constexpr (DedupKernel && !SharedWeightFp8 && !TopkWeightsPrefetch) {
            return (params_.tilingData->ep4S0Prefill & flag) != 0U;
        }
        return false;
    }
    __aicore__ inline bool UseGmm2N512() const
    {
        if constexpr (DedupKernel && kTokenCombine && !SharedWeightFp8 && !TopkWeightsPrefetch && !FuseGateUp) {
            return ((params_.tilingData->ep4S0ExpOpt & EP4_EXP_GMM2_N512) != 0U) &&
                   (commonConfig_.tokenHiddenDim % (2U * L1_TILE_N) == 0U) &&
                   (commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF <= 1024U) &&
                   ((commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF) % 64U == 0U);
        }
        return false;
    }
    __aicore__ inline uint32_t Gmm2TileN() const
    {
        return UseGmm2N512() ? (2U * L1_TILE_N) : L1_TILE_N;
    }
    __aicore__ inline uint32_t W0Groups() const
    {
        if constexpr (DedupKernel && kTokenCombine && !SharedWeightFp8 && !TopkWeightsPrefetch) {
            if (params_.tilingData->scratchWaveSlots == 0U) {
                return DecodeEp4W0Groups(params_.tilingData->ep4S0ExpOpt);
            }
        }
        return 0U;
    }
    __aicore__ inline uint32_t WaveMGroupLimit(uint64_t wave) const
    {
        if (wave == 0U) {
            const uint32_t w0 = W0Groups();
            if (w0 != 0U && w0 < mGroupsPerWave_) return w0;
        }
        return mGroupsPerWave_;
    }

    struct CombineBatch {
        uint64_t firstRow = 0U;
        uint32_t count = 0U;
        WorkRange pending{};
        uint64_t wave = 0U;
        uint32_t expert = 0U;
        uint32_t expertRow = 0U;
    };
    struct TailSplit {
        uint64_t firstWave = uint64_t(-1);
        uint32_t firstExpert = 0U;

        __aicore__ inline bool Owns(const AivTaskCursor& cursor) const
        {
            return cursor.wave > firstWave || (cursor.wave == firstWave && cursor.slice.begin.expertIdx >= firstExpert);
        }
    };
    uint32_t activationRowLimit_ = GMM1_TILE_M;
    __aicore__ inline void InitActivationRowLimit()
    {
        if constexpr (g_coreType == AIV && DedupKernel && !TopkWeightsPrefetch && !FuseGateUp && kTokenCombine) {
            // Bound planar SwiGLU input copies to <= 208 KiB on small-UB devices (950PR)
            // or when EP4_UB216 is explicitly enabled for comparison.
            if (params_.tilingData->ep4S0Prefill & EP4_S0_UB216) {
                static_assert(EP4_PR_ACT_ROWS >= L1_TILE_M_128 && EP4_PR_ACT_ROWS <= GMM1_TILE_M);
                activationRowLimit_ = EP4_PR_ACT_ROWS;
            }
        }
    }
    uint32_t dispatchFirstRow_ = 0;
    __aicore__ inline void BindWave(uint64_t wave, uint32_t logicalBegin)
    {
        const uint32_t slots = params_.tilingData->scratchWaveSlots;
        if (slots) {
            const uint64_t row = (wave % slots) * (uint64_t(mGroupsPerWave_) * GMM1_TILE_M);
            params_.workspaceInfo.waveRowDelta = static_cast<int64_t>(row) - logicalBegin;
        }
    }
    __aicore__ inline bool CanDispatch(uint64_t wave)
    {
        const uint32_t slots = params_.tilingData->scratchWaveSlots;
        if (!slots || wave < slots) return true;
        auto* flag =
            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.scratchReleased) + (wave % slots) * INT_CACHELINE;
        return ReadGmByPassDCache(flag) >=
               static_cast<int32_t>((wave / slots) * gmmExecutionConfig_.blockJob.totalJobs);
    }
    __aicore__ inline void ReleaseWave(uint64_t wave)
    {
        const uint32_t slots = params_.tilingData->scratchWaveSlots;
        if (!slots) return;
        auto* flag =
            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.scratchReleased) + (wave % slots) * INT_CACHELINE;
        SyncFuncStatic<AscendC::HardEvent::MTE3_S, SYNC_EVENT_ID4>();
        AscendC::AtomicAdd(flag, int32_t(1));
    }
    __aicore__ inline bool NextAivSlice(AivTaskCursor& cursor, bool activation, bool trackProgress = true,
                                        const uint32_t* cachedCounts = nullptr);
    __aicore__ inline bool TryRunReadyActivation(const AivTaskCursor& cursor, int32_t& readySequence);
    __aicore__ inline AivJobContext RotatedCombineJob(uint64_t wave) const;
    __aicore__ inline uint32_t TailHalfWavesForAiv0() const;
    __aicore__ inline TailSplit GetTailSplit(uint32_t halfWaves, const uint32_t* cachedCounts = nullptr) const;
    static constexpr uint32_t WS_MAX_BATCHES = 192U;
    struct WsCombineDesc {
        uint32_t firstRow = 0U;
        uint32_t endRow = 0U;
        uint32_t expertRow = 0U;
        uint16_t wave = 0U;
        uint8_t expert = 0U;
        uint8_t sliceCount = 0U;
    };
    struct WsCombineClaim {
        // Single hardware-atomic 32-bit state per (AIV0_j, AIV1_j) pair:
        //   bits [15:0]  = frontClaimed (owned monotonically by AIV1)
        //   bits [31:16] = backClaimed  (owned monotonically by AIV0)
        // Zeroed each launch by ResetSyncStatus before SyncAll<false>().
        // Hardware AtomicCas serializes the two endpoints with zero spin-lock / weak-ordering hazard.
        __gm__ uint32_t* state = nullptr;

        __aicore__ inline void Init(GM_ADDR base, uint32_t pairIdx)
        {
            state = reinterpret_cast<__gm__ uint32_t*>(base) + static_cast<uint64_t>(pairIdx) * INT_CACHELINE;
        }

        __aicore__ inline uint32_t Load() const
        {
            return static_cast<uint32_t>(AscendC::ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(state)));
        }

        __aicore__ inline bool IsExhausted(uint32_t totalBatches) const
        {
            const uint32_t s = Load();
            return (s & 0xFFFFU) + (s >> 16U) >= totalBatches;
        }

        __aicore__ inline bool TryClaimFront(uint32_t totalBatches) const
        {
            uint32_t cur = Load();
            while (true) {
                const uint32_t fc = cur & 0xFFFFU;
                const uint32_t bc = cur >> 16U;
                if (fc + bc >= totalBatches) return false;
                const uint32_t next = (bc << 16U) | (fc + 1U);
                const uint32_t prev = AscendC::AtomicCas(state, cur, next);
                if (prev == cur) return true;
                cur = prev;
            }
        }

        __aicore__ inline bool TryClaimBack(uint32_t totalBatches) const
        {
            uint32_t cur = Load();
            while (true) {
                const uint32_t fc = cur & 0xFFFFU;
                const uint32_t bc = cur >> 16U;
                if (fc + bc >= totalBatches) return false;
                const uint32_t next = ((bc + 1U) << 16U) | fc;
                const uint32_t prev = AscendC::AtomicCas(state, cur, next);
                if (prev == cur) return true;
                cur = prev;
            }
        }
    };
    __aicore__ inline bool CanJoinCombineBatch(bool adjacent, uint32_t sliceCount, uint64_t joinedRows) const
    {
        return adjacent && sliceCount < EP4_COMBINE_SLICES &&
               joinedRows <= uint64_t(waveCombineJob_.totalJobs) * DEDUP_COMBINE_BATCH_ROWS;
    }
    __aicore__ inline void AccumulateWsSlice(WsCombineDesc& desc, uint64_t wave, const ExpertTokenPosition& begin,
                                             uint64_t end) const
    {
        if (desc.sliceCount == 0U) {
            desc.firstRow = static_cast<uint32_t>(begin.globalTokenIndex);
            desc.wave = static_cast<uint16_t>(wave);
        }
        desc.endRow = static_cast<uint32_t>(end);
        desc.expert = static_cast<uint8_t>(begin.expertIdx);
        desc.expertRow = begin.tokenIndexInExpert;
        ++desc.sliceCount;
    }
    __aicore__ inline bool UseWsCombine(uint32_t halfWaves) const
    {
        return UseEp4Flag(EP4_S0_WS_COMBINE) && UseEp4Flag(EP4_S0_BATCH) &&
               params_.tilingData->scratchWaveSlots == 0U && halfWaves != 0U &&
               params_.workspaceInfo.combineWsLockPtr != nullptr;
    }
    __aicore__ inline uint32_t CountWsCombineBatches(const uint32_t* cachedCounts = nullptr);
    __aicore__ inline void DispatchWsCombineDesc(const WsCombineDesc& desc, CombineBatch& batch, uint32_t rowLimit);
    __aicore__ inline bool AdvanceWsCombineBatch(AivTaskCursor& cursor, bool& active, CombineBatch& batch,
                                                 WsCombineDesc& pendingDesc, uint32_t& frontIdx, uint32_t totalBatches,
                                                 bool& wsDone, const WsCombineClaim& claim,
                                                 const uint32_t* cachedCounts);
    __aicore__ inline void SendCombinePart(CombineBatch& batch, uint32_t rowLimit);
    template <bool Tail>
    __aicore__ inline bool AdvanceCombineBatch(AivTaskCursor& cursor, bool& active, const TailSplit& split,
                                               CombineBatch& batch, const uint32_t* cachedCounts = nullptr);
    __aicore__ __attribute__((noinline)) void RunStaticDedupTailCombine(uint32_t halfWaves,
                                                                        const uint32_t* cachedCounts = nullptr);
    __aicore__ inline bool TryRunReadyCombine(const AivTaskCursor& cursor);
    __aicore__ inline bool NextGmm2Completion(AivTaskCursor& cursor, const uint32_t* cachedCounts = nullptr);
    __aicore__ inline bool ReceiveAndAdvanceGmm2Completion(AivTaskCursor& cursor, int32_t& completedSequence,
                                                           const uint32_t* cachedCounts = nullptr);
    static constexpr uint32_t kCompletionCredits = kTokenCombine && !TopkWeightsPrefetch && !FuseGateUp ? 8U : 1U;
    static constexpr int32_t kUrgentPending = kCompletionCredits > 1U ? 4U : 1U;
    __aicore__ inline bool UsesAivGmm2Completion() const
    {
        return params_.workspaceInfo.gmm2SubmittedPtr != nullptr;
    }
    __aicore__ inline bool UsesGmm2WaveLag() const
    {
        // Keep the EP4 prefill shape checks out of non-Dedup kernels.
        if constexpr (DedupKernel && !SharedWeightFp8 && !TopkWeightsPrefetch) {
            return Gmm2WaveLagEnabled(*params_.tilingData);
        }
        return commonConfig_.tokenNum > 256U;
    }
    __aicore__ inline void ProcessAiv1PriorityStages(int32_t& readySequence);
    __aicore__ inline bool IsPositionWithinWave(const ExpertTokenPosition& position, uint32_t waveMGroupCount,
                                                uint64_t wave = 1U) const
    {
        return position.expertIdx < commonConfig_.moeExpertPerRank && waveMGroupCount < WaveMGroupLimit(wave);
    }

    __aicore__ inline void RunGmm1ActivationForExpert(ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo,
                                                      uint32_t& startBlockIdx, int32_t& gmm1TileReadySequence,
                                                      uint32_t tokenStartIndexInExpert, uint32_t sliceTokenCount,
                                                      uint32_t gmm1TilesPerMGroup);
    __aicore__ inline void DispatchNextExpertSlice(ExpertTokenPosition& position, uint32_t& waveMGroupCount,
                                                   uint64_t waveId, const uint32_t* cachedCounts = nullptr);
    __aicore__ inline void RunGmm2CombineForWaveRange(const ExpertTokenPosition& waveBeginPosition,
                                                      const ExpertTokenPosition& waveEndPosition,
                                                      uint32_t waveLastActiveExpertIdx, ExpertLoopState& gmm2State,
                                                      GMMAddrInfo& gmm2AddrInfo, uint32_t& startBlockIdx,
                                                      WaveCombineBufferConfig& combineBufferConfig,
                                                      uint32_t& combineRowSequence, int32_t& gmm1TileReadySequence,
                                                      const uint32_t* cachedCounts = nullptr);
    __aicore__ inline void ProcessMoeExpertStages(int32_t& gmm1TileReadySequence);
};

// 更新当前专家切片的输入、输出及同步地址，并执行 GMM1 和 Activation。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunGmm1ActivationForExpert(
    ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo, uint32_t& startBlockIdx, int32_t& gmm1TileReadySequence,
    uint32_t tokenStartIndexInExpert, uint32_t sliceTokenCount, uint32_t gmm1TilesPerMGroup)
{
    uint32_t problemTileCount = GetMGroupCountForRows(sliceTokenCount, GMM1_TILE_M) * gmm1TilesPerMGroup;
    if (HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob, startBlockIdx)) {
        return;
    }
    UpdateMoeExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                    A_ELEMS_PER_BYTE, true, TopkWeightsPrefetch, ExpertOrder>(
        gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, epilogueOp_,
        gmmAddrInfo, state, tokenStartIndexInExpert, gmm1TilesPerMGroup);
    gmmAddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
    if (UsesAivGmm2Completion()) gmmAddrInfo.routedA8W4Pipeline = &gmm1CatlassContext_;
    gmmAddrInfo.singleUsePackedWeight =
        params_.tilingData->dispatchBatchSlices != 0U && tokenStartIndexInExpert == 0U &&
        sliceTokenCount == static_cast<uint32_t>(Get<M_VALUE>(state.problemShape)) && sliceTokenCount <= GMM1_TILE_M;
    ProblemShape sliceProblemShape = state.problemShape;
    Get<M_VALUE>(sliceProblemShape) = sliceTokenCount;
    timer_.SetSlice(state.expertIdx, tokenStartIndexInExpert, sliceTokenCount);
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 0U) {
            timer_.StartSpan(AscendTimer::AIV_GMM1_PROLOGUE);
        }
    }
    RunGmm1A8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, GMM1_TILE_M,
                EPILOGUE_TILE_M, TopkWeightsPrefetch, false, true, FuseGateUp>(
        epilogueOp_, params_, sliceProblemShape, gmmAddrInfo, startBlockIdx, gmm1TileReadySequence,
        gmmExecutionConfig_.blockJob, static_cast<uint32_t>(state.globalTokenStartIndex) + tokenStartIndexInExpert,
        state.expertIdx, &gmm1CatlassContext_);
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 0U) {
            timer_.EndSpan(AscendTimer::AIV_GMM1_PROLOGUE);
        }
    }
    timer_.ClearSlice();
}

// 只由 AIV1 调用。复用原有分片、分核和完成边界。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::DispatchNextExpertSlice(
    ExpertTokenPosition& position, uint32_t& waveMGroupCount, uint64_t waveId, const uint32_t* cachedCounts)
{
    if (waveMGroupCount == 0) dispatchFirstRow_ = position.globalTokenIndex;
    BindWave(waveId, dispatchFirstRow_);
    const uint32_t waveLimit = WaveMGroupLimit(waveId);
    ExpertTokenRange range = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
        params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank, waveLimit,
        waveMGroupCount, position, cachedCounts);
    const uint32_t batchSlices = params_.tilingData->dispatchBatchSlices;
    if (batchSlices != 0U) {
        for (uint32_t i = 1; i < batchSlices && IsPositionWithinWave(range.end, waveMGroupCount, waveId); ++i) {
            const auto next = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
                params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank, waveLimit,
                waveMGroupCount, range.end, cachedCounts);
            range.end = next.end;
        }
    }
    if (range.end.globalTokenIndex > range.begin.globalTokenIndex) {
        // SwiGLU/Combine 会复用 UB；从 GM 备份恢复本专家 prefix，不依赖上一阶段的 UB 内容。
        const uint32_t lastExpert = range.end.expertIdx - static_cast<uint32_t>(range.end.tokenIndexInExpert == 0U);
        if constexpr (!DedupKernel) {
            ReloadDispatchCumsumRange(commonConfig_, tokenDispatchScratch_, range.begin.expertIdx, lastExpert);
        }
        timer_.SetWave(static_cast<int64_t>(waveId));
        timer_.StartSpan(AscendTimer::AIV_DISPATCH);
        // AIC-balance使用独立GMM1/GMM2游标；只映射通信job，不能修改计算游标或物理核号。
        auto dispatchJob = gmmExecutionConfig_.blockJob;
        if constexpr (kTokenCombine) {
            if (dispatchJob.totalJobs != 0U && dispatchJob.jobIndex < dispatchJob.totalJobs) {
                // 只轮转搬运 owner，不改 peer 配额或 GMM/SwiGLU 共用的物理核编号。
                // 同 wave 的所有 slice 使用同一偏移；取调度器 waveId，不依赖 timer。
                const uint32_t shift = static_cast<uint32_t>(waveId % dispatchJob.totalJobs);
                dispatchJob.jobIndex = dispatchJob.jobIndex >= shift
                                           ? dispatchJob.jobIndex - shift
                                           : dispatchJob.jobIndex + dispatchJob.totalJobs - shift;
            }
        }
        // 小 batch 每核仅几行，直接二分源 rank，避免空 peer 的配额统计/扫描；索引预取仍保留。
        // 只改变行排列，token metadata 随行写出；GMM 和 Combine 的 slice/ready 边界不变。
        if constexpr (DedupKernel) {
            DispatchDeepDedupRange<ActivationType, QuantScaleOutType, GMM1_TILE_M>(
                params_, commonConfig_, tokenDispatchConfig_, tokenDispatchScratch_, dispatchJob, g_winRankAddr_,
                range);
        } else if (commonConfig_.tokenNum <= W4A8_SMALL_BATCH_MAX_TOKENS) {
            DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M, TopkWeightsPrefetch>(
                tokenDispatchConfig_, commonConfig_, dispatchJob, syncWorkspaceLayout_, params_, g_winRankAddr_,
                tokenDispatchScratch_, range);
        } else {
            DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M, TopkWeightsPrefetch, true>(
                tokenDispatchConfig_, commonConfig_, dispatchJob, syncWorkspaceLayout_, params_, g_winRankAddr_,
                tokenDispatchScratch_, range);
        }
        timer_.EndSpan(AscendTimer::AIV_DISPATCH);
    }
    // 数据和 ready flag 发布后才提交进度；空专家也要推进，避免重复或死循环。
    position = range.end;
}

// 惰性枚举原 Wave 的 slice；SwiGLU 只重放 AIC 的独立 GMM1 分核游标，
// 即使本核没有当前 slice 的 tile，也不能漏掉它对后续分核起点的影响。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::NextAivSlice(AivTaskCursor& cursor,
                                                                                      bool activation,
                                                                                      bool trackProgress,
                                                                                      const uint32_t* cachedCounts)
{
    const uint32_t gmm1N =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));
    const auto& job = gmmExecutionConfig_.blockJob;
    while (true) {
        if (!IsPositionWithinWave(cursor.position, cursor.mGroups, cursor.wave) && cursor.mGroups != 0U) {
            cursor.mGroups = 0U;
            ++cursor.wave;
            cursor.waveFirstRow = cursor.position.globalTokenIndex;
            if (trackProgress) {
                UpdateGmmLoopCount(gmmLoopCount_, activation ? LoopCountIndex::GMM1 : LoopCountIndex::GMM2,
                                   cursor.wave);
            }
        }
        if (cursor.position.expertIdx >= commonConfig_.moeExpertPerRank) {
            return false;
        }
        cursor.slice = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
            params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank,
            WaveMGroupLimit(cursor.wave), cursor.mGroups, cursor.position, cachedCounts);
        cursor.position = cursor.slice.end;
        uint32_t rows = static_cast<uint32_t>(cursor.slice.end.globalTokenIndex - cursor.slice.begin.globalTokenIndex);
        if (rows == 0U) {
            continue;
        }
        if (!activation) {
            return true;
        }
        cursor.tileCount = GetMGroupCountForRows(rows, GMM1_TILE_M) * gmm1N;
        cursor.nextTile = GetGmmFirstOwnedTile(job.jobIndex, job.totalJobs, cursor.startBlockIdx);
        cursor.startBlockIdx = GetGmmNextStartBlock(cursor.startBlockIdx, cursor.tileCount, job.totalJobs);
        if (cursor.nextTile < cursor.tileCount) {
            return true;
        }
    }
}

// 只探测本核下一个 GMM1 tile。AIC 按序发布，因此队首未就绪时，后续本核 tile 也不可能就绪。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::TryRunReadyActivation(
    const AivTaskCursor& cursor, int32_t& readySequence)
{
    const auto& begin = cursor.slice.begin;
    if constexpr (TopkWeightsPrefetch) {
        uint32_t tilesPerM =
            Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));
        uint64_t tileSlot = static_cast<uint64_t>(begin.expertIdx) * syncWorkspaceLayout_.gmm1TileStatusCountPerExpert +
                            static_cast<uint64_t>(begin.tokenIndexInExpert / GMM1_TILE_M) * tilesPerM + cursor.nextTile;
        auto flag =
            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.gmm1TileStatusPtr) + tileSlot * INT_CACHELINE;
        if (AscendC::ReadGmByPassDCache(flag) != static_cast<int32_t>(begin.expertIdx + 1U)) {
            return false;
        }
    } else {
        auto flag = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagGmmToEpiloguePtr) +
                    static_cast<uint64_t>(gmmExecutionConfig_.blockJob.jobIndex) * INT_CACHELINE;
        if (AscendC::ReadGmByPassDCache(flag) < readySequence + 1) {
            return false;
        }
    }

    uint32_t rows = static_cast<uint32_t>(cursor.slice.end.globalTokenIndex - begin.globalTokenIndex);
    ExpertLoopState state = CreateExpertLoopState(commonConfig_);
    state.expertIdx = begin.expertIdx;
    state.globalTokenStartIndex = begin.globalTokenIndex - begin.tokenIndexInExpert;
    Get<M_VALUE>(state.problemShape) = rows;
    GMMAddrInfo addr{};
    BindWave(cursor.wave, cursor.waveFirstRow);
    uint32_t tilesPerM =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));
    UpdateMoeExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                    A_ELEMS_PER_BYTE, true, TopkWeightsPrefetch>(
        gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, epilogueOp_, addr,
        state, begin.tokenIndexInExpert, tilesPerM);
    addr.timer = timer_.Enabled() ? &timer_ : nullptr;
    timer_.SetWave(static_cast<int64_t>(cursor.wave));
    timer_.SetSlice(begin.expertIdx, begin.tokenIndexInExpert, rows);
    RunReadyGmm1ActivationTileA8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                                   GMM1_TILE_M, TopkWeightsPrefetch, FuseGateUp>(
        epilogueOp_, state.problemShape, addr, gmmExecutionConfig_.blockJob, cursor.nextTile,
        static_cast<uint32_t>(begin.globalTokenIndex), AscendTimer::AIV_SWIGLU, activationRowLimit_);
    timer_.ClearSlice();
    if constexpr (!TopkWeightsPrefetch) {
        ++readySequence;
    }
    return true;
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline AivJobContext MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RotatedCombineJob(uint64_t wave) const
{
    // 只轮换当前 AIV1 的通信任务，不修改成员中的物理核编号。
    // 输入是 Combine 自己的逻辑 wave（cursor.wave），不是当前 Dispatch/GMM1 的进度；
    // GMM2 滞后一轮时，使用其他阶段的 wave 会把同一批输出分给错误的 owner。
    // GMM2 反向分核、通信 owner 轮换都不改变 slice 的身份和实际生产核数量。
    auto combineJob = waveCombineJob_;
    if (combineJob.totalJobs != 0U && combineJob.jobIndex < combineJob.totalJobs) {
        const uint32_t shift = static_cast<uint32_t>(wave % combineJob.totalJobs);
        // 与 Dispatch 相同：物理核 c 在 wave w 执行逻辑核 (c-w) mod 核数 的连续行任务。
        // 条件减法避免无符号下溢；先取模再转换，保证较大的 wave 编号也能正确轮换。
        combineJob.jobIndex = combineJob.jobIndex >= shift ? combineJob.jobIndex - shift
                                                           : combineJob.jobIndex + combineJob.totalJobs - shift;
    }
    return combineJob;
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline uint32_t MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::TailHalfWavesForAiv0() const
{
    if constexpr (DedupKernel && kTokenCombine) {
        if (SupportsAiv0TailWaves(params_.tilingData->dedupMode)) {
            return DecodeAiv0TailHalfWaves(*params_.tilingData);
        }
    }
    return 0U;
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline typename MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::TailSplit
MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::GetTailSplit(uint32_t halfWaves, const uint32_t* cachedCounts) const
{
    const bool ubBulk = cachedCounts == nullptr && UseEp4Flag(EP4_S0_FAST_INIT);
    LocalTensor<int32_t> localCounts;
    if constexpr (g_coreType == AIV && DedupKernel && !SharedWeightFp8 && !TopkWeightsPrefetch) {
        if (ubBulk) {
            const uint32_t experts = commonConfig_.moeExpertPerRank;
            const uint32_t words = Ops::Base::CeilAlign(experts, static_cast<uint32_t>(ALIGN_32 / sizeof(int32_t)));
            const uint64_t baseOffset = GetExpertCountWorkspaceOffset(countWorkspace_, experts, 0U, true);
            PipeBarrier<PIPE_ALL>();
            GlobalTensor<int32_t> gmCounts;
            gmCounts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.expertRevTokenNumsPtr) +
                                     baseOffset);
            localCounts = LocalTensor<int32_t>(TPosition::VECCALC, 0U, words);
            DataCopy(localCounts, gmCounts, words);
            SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
        }
    }
    const auto readCount = [&](uint32_t expert) __aicore__ -> uint32_t {
        if (cachedCounts != nullptr) return cachedCounts[expert];
        if constexpr (g_coreType == AIV && DedupKernel && !SharedWeightFp8 && !TopkWeightsPrefetch) {
            if (ubBulk) return static_cast<uint32_t>(localCounts.GetValue(expert));
        }
        return GetExpertTokenCountFromWorkspace(params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_,
                                                commonConfig_.moeExpertPerRank, expert);
    };
    TailSplit result{};
    // A wave cut within an expert always consumes a whole number of M-groups.
    // Summing the padded group count once per expert matches NextAivSlice.
    uint64_t mGroups = 0U;
    for (uint32_t expert = 0U; expert < commonConfig_.moeExpertPerRank; ++expert) {
        mGroups += GetMGroupCountForRows(readCount(expert), GMM1_TILE_M);
    }
    const uint64_t w0Limit = WaveMGroupLimit(0U);
    const uint64_t waveCount =
        mGroups == 0U
            ? 0U
            : (mGroups <= w0Limit ? 1U : 1U + Ops::Base::CeilDiv(mGroups - w0Limit, uint64_t(mGroupsPerWave_)));
    const uint32_t whole = halfWaves / 2U;
    if (waveCount > whole) {
        const uint64_t fullSplit = Aiv0TailSplitWave(waveCount, whole);
        if ((halfWaves & 1U) == 0U) {
            result = {fullSplit, 0U};
        } else {
            // Within one wave, each nonempty expert contributes exactly one slice. Walk
            // backwards over the padded intervals to find the second half by slice count.
            const uint64_t splitWave = fullSplit - 1U;
            const uint64_t begin = splitWave == 0U ? 0U : w0Limit + (splitWave - 1U) * mGroupsPerWave_;
            const uint64_t end = splitWave == 0U ? w0Limit : w0Limit + splitWave * mGroupsPerWave_;
            uint64_t expertEnd = mGroups;
            uint32_t slices = 0U, lastExpert = 0U;
            for (uint32_t i = commonConfig_.moeExpertPerRank; i > 0U && expertEnd > begin; --i) {
                const uint32_t expert = i - 1U;
                const uint32_t groups = GetMGroupCountForRows(readCount(expert), GMM1_TILE_M);
                const uint64_t expertBegin = expertEnd - groups;
                if (groups != 0U && expertBegin < end) {
                    if (slices == 0U) lastExpert = expert;
                    ++slices;
                }
                expertEnd = expertBegin;
            }
            // Both lanes derive the same cut from the immutable expert counts.
            // Fixed half waves give the earlier lane the extra slice when odd.
            uint32_t take = slices / 2U;
            if (UseEp4Flag(EP4_S0_ADAPTIVE_TAIL) && halfWaves == 3U) {
                take = Ep4TailSuffixSlices(slices, static_cast<uint32_t>(mGroups - end));
            }
            if (take == 0U) {
                result = {fullSplit, 0U};
            } else {
                uint32_t firstExpert = lastExpert;
                while (take > 1U) {
                    --firstExpert;
                    if (readCount(firstExpert) != 0U) --take;
                }
                result = {fullSplit - 1U, firstExpert};
            }
        }
    }
    if constexpr (g_coreType == AIV && DedupKernel && !SharedWeightFp8 && !TopkWeightsPrefetch) {
        if (ubBulk) PipeBarrier<PIPE_ALL>();
    }
    return result;
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::SendCombinePart(CombineBatch& batch,
                                                                                         uint32_t rowLimit)
{
    WorkRange part = batch.pending;
    if (rowLimit && part.count > rowLimit) part.count = rowLimit;
    timer_.SetWave(static_cast<int64_t>(batch.wave));
    // RunPipelinedDedupCombineSlice already pages internally by DEDUP_COMBINE_BATCH_ROWS and drains per page.
    RunPipelinedDedupCombineSlice<CombineQuantMode>(commonConfig_, params_, part, batch.expert, batch.expertRow,
                                                    batch.firstRow, timer_, batch.count > 1U);
    batch.pending.start += part.count;
    batch.pending.count -= part.count;
    if (!batch.pending.count) batch.count = 0U;
}

// The EP4 dense path has no scratch slots to release. Keep only scalar state
// between probes so SwiGLU and ACK can still make progress on an AIV1 miss.
template <TemplateMegaMoeA8W4WaveTypeClass>
template <bool Tail>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::AdvanceCombineBatch(
    AivTaskCursor& cursor, bool& active, const TailSplit& split, CombineBatch& batch, const uint32_t* cachedCounts)
{
    constexpr uint32_t rowLimit = Tail ? 0U : EP4_AIV1_COMBINE_ROWS;
    if constexpr (!Tail) {
        if (batch.pending.count) {
            SendCombinePart(batch, rowLimit);
            return true;
        }
    }
    const bool owns = split.Owns(cursor) == Tail;
    const auto begin = cursor.slice.begin;
    const auto end = cursor.slice.end.globalTokenIndex;
    const auto wave = cursor.wave;
    // LAST can reference an earlier slice from the other lane. AIV0 must
    // acquire the entire prefix too. AIV1 skips only the terminal AIV0 tail.
    if (Tail || owns) {
        const uint32_t rows = static_cast<uint32_t>(end - begin.globalTokenIndex);
        auto* ready = GetTokenCombineReadyCounter(params_, begin.expertIdx, begin.tokenIndexInExpert);
        const auto target =
            static_cast<int32_t>(GetTokenCombineProducerCount(commonConfig_, waveCombineJob_, rows, Gmm2TileN()));
        if constexpr (Tail) {
            WaitUntilGmFlagAtLeast(ready, target);
        } else if (AscendC::ReadGmByPassDCache(ready) < target) {
            return false;
        }
    }
    if (owns) {
        if (!batch.count) batch.firstRow = begin.globalTokenIndex;
        ++batch.count;
    }
    active = NextAivSlice(cursor, false, !Tail, cachedCounts);
    if (!owns) return true;
    const bool adjacent = active && cursor.wave == wave && split.Owns(cursor) == Tail;
    const auto joinedRows = adjacent ? cursor.slice.end.globalTokenIndex - batch.firstRow : 0U;
    if (CanJoinCombineBatch(adjacent, batch.count, joinedRows)) return true;

    const auto job = RotatedCombineJob(wave);
    const auto rows = static_cast<uint32_t>(end - batch.firstRow);
    batch.pending = GetRotatedBalancedTokenRange(rows, job.jobIndex, job.totalJobs, batch.firstRow);
    batch.wave = wave;
    batch.expert = begin.expertIdx;
    batch.expertRow = begin.tokenIndexInExpert;
    do {
        SendCombinePart(batch, rowLimit);
    } while (Tail && batch.pending.count);
    return true;
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline uint32_t MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::CountWsCombineBatches(
    const uint32_t* cachedCounts)
{
    AivTaskCursor cursor{};
    bool active = NextAivSlice(cursor, false, false, cachedCounts);
    uint32_t batches = 0U;
    uint32_t sliceCount = 0U;
    uint64_t firstRow = 0U;
    while (active) {
        const auto begin = cursor.slice.begin;
        const auto wave = cursor.wave;
        if (sliceCount == 0U) firstRow = begin.globalTokenIndex;
        ++sliceCount;
        active = NextAivSlice(cursor, false, false, cachedCounts);
        const bool adjacent = active && cursor.wave == wave;
        const auto joinedRows = adjacent ? cursor.slice.end.globalTokenIndex - firstRow : 0U;
        if (CanJoinCombineBatch(adjacent, sliceCount, joinedRows)) continue;
        ++batches;
        sliceCount = 0U;
    }
    return batches;
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::DispatchWsCombineDesc(
    const WsCombineDesc& desc, CombineBatch& batch, uint32_t rowLimit)
{
    const auto job = RotatedCombineJob(desc.wave);
    const uint32_t rows = desc.endRow - desc.firstRow;
    batch.firstRow = desc.firstRow;
    batch.count = desc.sliceCount;
    batch.pending = GetRotatedBalancedTokenRange(rows, job.jobIndex, job.totalJobs, desc.firstRow);
    batch.wave = desc.wave;
    batch.expert = desc.expert;
    batch.expertRow = desc.expertRow;
    do {
        SendCombinePart(batch, rowLimit);
    } while (rowLimit == 0U && batch.pending.count);
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::AdvanceWsCombineBatch(
    AivTaskCursor& cursor, bool& active, CombineBatch& batch, WsCombineDesc& pendingDesc, uint32_t& frontIdx,
    uint32_t totalBatches, bool& wsDone, const WsCombineClaim& claim, const uint32_t* cachedCounts)
{
    if (batch.pending.count) {
        SendCombinePart(batch, EP4_AIV1_COMBINE_ROWS);
        return true;
    }
    if (wsDone) return false;
    if (claim.IsExhausted(totalBatches)) {
        pendingDesc.sliceCount = 0U;
        wsDone = true;
        active = false;
        return true;
    }
    if (!active) return false;
    const auto begin = cursor.slice.begin;
    const auto end = cursor.slice.end.globalTokenIndex;
    const auto wave = cursor.wave;
    const uint32_t rows = static_cast<uint32_t>(end - begin.globalTokenIndex);
    auto* ready = GetTokenCombineReadyCounter(params_, begin.expertIdx, begin.tokenIndexInExpert);
    const auto target =
        static_cast<int32_t>(GetTokenCombineProducerCount(commonConfig_, waveCombineJob_, rows, Gmm2TileN()));
    if (AscendC::ReadGmByPassDCache(ready) < target) {
        return false;
    }
    AccumulateWsSlice(pendingDesc, wave, begin, end);
    active = NextAivSlice(cursor, false, true, cachedCounts);
    const bool adjacent = active && cursor.wave == wave;
    const auto joinedRows = adjacent ? cursor.slice.end.globalTokenIndex - pendingDesc.firstRow : 0U;
    if (CanJoinCombineBatch(adjacent, pendingDesc.sliceCount, joinedRows)) return true;
    if (claim.TryClaimFront(totalBatches)) {
        const WsCombineDesc claimed = pendingDesc;
        pendingDesc.sliceCount = 0U;
        ++frontIdx;
        if (frontIdx >= totalBatches) {
            wsDone = true;
            active = false;
        }
        DispatchWsCombineDesc(claimed, batch, EP4_AIV1_COMBINE_ROWS);
    } else {
        pendingDesc.sliceCount = 0U;
        wsDone = true;
        active = false;
    }
    return true;
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ __attribute__((noinline)) void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunStaticDedupTailCombine(
    uint32_t halfWaves, const uint32_t* cachedCounts)
{
    if constexpr (g_coreType == AIV && DedupKernel) {
        if (cachedCounts == nullptr) {
            WaitForMoeExpertTokenCountReady(params_.workspaceInfo.flagSendCntCalToUpdParamsPtr, countWorkspace_, 0U);
        }
        if (UseWsCombine(halfWaves)) {
            const uint32_t totalBatches = CountWsCombineBatches(cachedCounts);
            if (totalBatches > 0U && totalBatches <= WS_MAX_BATCHES) {
                WsCombineDesc batches[WS_MAX_BATCHES];
                AivTaskCursor cursor{};
                bool active = NextAivSlice(cursor, false, false, cachedCounts);
                uint32_t b = 0U;
                WsCombineDesc cur{};
                while (active) {
                    const auto begin = cursor.slice.begin;
                    const auto end = cursor.slice.end.globalTokenIndex;
                    const auto wave = cursor.wave;
                    const uint32_t rows = static_cast<uint32_t>(end - begin.globalTokenIndex);
                    // LAST can reference any earlier slice. Always acquire every slice.
                    auto* ready = GetTokenCombineReadyCounter(params_, begin.expertIdx, begin.tokenIndexInExpert);
                    const auto target = static_cast<int32_t>(
                        GetTokenCombineProducerCount(commonConfig_, waveCombineJob_, rows, Gmm2TileN()));
                    WaitUntilGmFlagAtLeast(ready, target);
                    AccumulateWsSlice(cur, wave, begin, end);
                    active = NextAivSlice(cursor, false, false, cachedCounts);
                    const bool adjacent = active && cursor.wave == wave;
                    const auto joinedRows = adjacent ? cursor.slice.end.globalTokenIndex - cur.firstRow : 0U;
                    if (CanJoinCombineBatch(adjacent, cur.sliceCount, joinedRows)) continue;
                    batches[b++] = cur;
                    cur.sliceCount = 0U;
                }
                WsCombineClaim wsClaim{};
                wsClaim.Init(params_.workspaceInfo.combineWsLockPtr, gmmExecutionConfig_.blockJob.jobIndex);
                CombineBatch batch{};
                for (uint32_t k = 0U; k < b; ++k) {
                    if (!wsClaim.TryClaimBack(b)) break;
                    DispatchWsCombineDesc(batches[b - 1U - k], batch, 0U);
                }
                PipeBarrier<PIPE_ALL>();
                timer_.SetWave(AscendTimer::NO_WAVE);
                return;
            }
        }
        const TailSplit split = GetTailSplit(halfWaves, cachedCounts);
        PipeBarrier<PIPE_ALL>();
        AivTaskCursor cursor{};
        CombineBatch batch{};
        bool active = NextAivSlice(cursor, false, false, cachedCounts);
        while (active) AdvanceCombineBatch<true>(cursor, active, split, batch, cachedCounts);
        PipeBarrier<PIPE_ALL>();
        timer_.SetWave(AscendTimer::NO_WAVE);
    }
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::TryRunReadyCombine(const AivTaskCursor& cursor)
{
    if constexpr (DedupKernel) {
        (void)cursor;
        return true;
    } else {
        const auto& begin = cursor.slice.begin;
        const uint32_t rows = static_cast<uint32_t>(cursor.slice.end.globalTokenIndex - begin.globalTokenIndex);
        const auto combineJob = RotatedCombineJob(cursor.wave);
        // 本次只重映射完整任务，不新增 peer 分段。结合原有全局行前缀，等价首 owner 为
        // (sliceGlobalRowStart + cursor.wave) mod 核数；同 wave 跨专家的 slice 使用同一偏移。
        // 空任务判断必须使用轮换后的 owner，否则小 batch/尾片可能被错误跳过而漏发。
        const WorkRange owned = GetWaveCombineOwnedRange(combineJob, rows, begin.globalTokenIndex);
        if (owned.count == 0U) {
            return true;
        }
        // 只读取当前 expert/slice 的计数；不同 slice 不共用槽，快核后续通知不能代偿慢核。
        // 没就绪就返回，让优先级调度器继续 SwiGLU/Dispatch，不能在探测函数里阻塞。
        auto ready = GetTokenCombineReadyCounter(params_, begin.expertIdx, begin.tokenIndexInExpert);
        if (AscendC::ReadGmByPassDCache(ready) <
            static_cast<int32_t>(GetTokenCombineProducerCount(commonConfig_, waveCombineJob_, rows, Gmm2TileN()))) {
            return false;
        }
        timer_.SetWave(static_cast<int64_t>(cursor.wave));
        ExpertLoopState state = CreateExpertLoopState(commonConfig_);
        state.expertIdx = begin.expertIdx;
        state.globalTokenStartIndex = begin.globalTokenIndex - begin.tokenIndexInExpert;
        BindWave(cursor.wave, cursor.waveFirstRow);
        RunTokenCombineSlice<true>(commonConfig_, combineJob, params_, state, begin.tokenIndexInExpert, rows, timer_,
                                   waveCombineScratch_);
        return true;
    }
}

// Replay the producer's rolling, reversed tile assignment, including cursor
// advances for slices with no tile owned by the paired AIC.
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::NextGmm2Completion(
    AivTaskCursor& cursor, const uint32_t* cachedCounts)
{
    const auto& job = gmmExecutionConfig_.blockJob;
    const bool pairN512 = UseGmm2N512();
    while (NextAivSlice(cursor, false, false, cachedCounts)) {
        const uint32_t rows = cursor.slice.end.globalTokenIndex - cursor.slice.begin.globalTokenIndex;
        const uint32_t tiles = pairN512
                                   ? GetGmm2SliceTiles<GMM1_TILE_M, 2U * L1_TILE_N>(rows, commonConfig_.tokenHiddenDim)
                                   : GetGmm2SliceTiles<GMM1_TILE_M, L1_TILE_N>(rows, commonConfig_.tokenHiddenDim);
        if (AdvanceGmmSlice(job.jobIndex, job.totalJobs, cursor.startBlockIdx, tiles, true)) return true;
    }
    return false;
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::ReceiveAndAdvanceGmm2Completion(
    AivTaskCursor& cursor, int32_t& completedSequence, const uint32_t* cachedCounts)
{
    const auto& begin = cursor.slice.begin;
    auto* ready = GetTokenCombineReadyCounter(params_, begin.expertIdx, begin.tokenIndexInExpert);
    Gmm2AivCompletion::Acknowledge(ready, completedSequence);
    return NextGmm2Completion(cursor, cachedCounts);
}

// SwiGLU 优先。前序激活完成后，AIV1 才等待已经提交的 FIX 事件。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::ProcessAiv1PriorityStages(
    int32_t& readySequence)
{
    uint32_t cachedCountsBuf[128];
    const uint32_t* cachedCounts = nullptr;
    if constexpr (g_coreType == AIV && DedupKernel && !SharedWeightFp8 && !TopkWeightsPrefetch) {
        if (UseEp4Flag(EP4_S0_FAST_INIT) && commonConfig_.moeExpertPerRank <= 128U) {
            const uint32_t experts = commonConfig_.moeExpertPerRank;
            const uint32_t words = Ops::Base::CeilAlign(experts, static_cast<uint32_t>(ALIGN_32 / sizeof(int32_t)));
            const uint64_t baseOffset = GetExpertCountWorkspaceOffset(countWorkspace_, experts, 0U, true);
            PipeBarrier<PIPE_ALL>();
            GlobalTensor<int32_t> gmCounts;
            gmCounts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.expertRevTokenNumsPtr) +
                                     baseOffset);
            LocalTensor<int32_t> localCounts(TPosition::VECCALC, 0U, words);
            DataCopy(localCounts, gmCounts, words);
            SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
            for (uint32_t e = 0U; e < experts; ++e) {
                cachedCountsBuf[e] = static_cast<uint32_t>(localCounts.GetValue(e));
            }
            PipeBarrier<PIPE_ALL>();
            cachedCounts = cachedCountsBuf;
        }
    }
    const uint32_t halfWaves = TailHalfWavesForAiv0();
    const TailSplit split = halfWaves == 0U ? TailSplit{} : GetTailSplit(halfWaves, cachedCounts);
    AivTaskCursor activation{}, combine{}, completion{};
    CombineBatch batch{};
    const bool batchCombine = UseEp4Flag(EP4_S0_BATCH);
    const bool postFix = UseEp4Flag(EP4_S0_POST_FIX);
    bool wsActive = false;
    bool wsDone = false;
    uint32_t wsTotalBatches = 0U;
    uint32_t wsFrontIdx = 0U;
    WsCombineDesc wsPendingDesc{};
    WsCombineClaim wsClaim{};
    if constexpr (g_coreType == AIV && DedupKernel) {
        if (UseWsCombine(halfWaves)) {
            wsTotalBatches = CountWsCombineBatches(cachedCounts);
            if (wsTotalBatches > 0U && wsTotalBatches <= WS_MAX_BATCHES) {
                wsActive = true;
                wsClaim.Init(params_.workspaceInfo.combineWsLockPtr, gmmExecutionConfig_.blockJob.jobIndex);
            }
        }
    }
    bool hasActivation = NextAivSlice(activation, true, true, cachedCounts);
    bool hasCombine = NextAivSlice(combine, false, true, cachedCounts);
    const bool asyncCompletion = UsesAivGmm2Completion();
    const uint64_t gmm2Lag = static_cast<uint64_t>(UsesGmm2WaveLag());
    int32_t completedSequence = 0;
    bool hasCompletion = false;
    __gm__ int32_t* submitted = nullptr;
    if (asyncCompletion) {
        submitted = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.gmm2SubmittedPtr) +
                    uint64_t(gmmExecutionConfig_.blockJob.jobIndex) * INT_CACHELINE;
        Gmm2AivCompletion::InitConsumer(kCompletionCredits);
        hasCompletion = NextGmm2Completion(completion, cachedCounts);
    }
    SharedActivationCursor shared{};
    shared.done = sharedExpertNum_ == 0U;
    ExpertTokenPosition dispatch{};
    uint32_t dispatchGroups = 0U;
    uint64_t dispatchWave = 0U;
    while (hasActivation || hasCombine || (batchCombine && batch.pending.count) || hasCompletion || !shared.done ||
           dispatch.expertIdx < commonConfig_.moeExpertPerRank) {
        if (hasActivation && TryRunReadyActivation(activation, readySequence)) {
            activation.nextTile += gmmExecutionConfig_.blockJob.totalJobs;
            if (activation.nextTile >= activation.tileCount) {
                hasActivation = NextAivSlice(activation, true, true, cachedCounts);
            }
            continue;
        }
        // Earlier activation work must remain runnable, including the next Wave
        // when GMM2 trails GMM1 by one Wave. Only wait on a submitted event.
        const bool priorActivation = hasActivation && activation.wave <= completion.wave + gmm2Lag;
        // The submission counter can lead FIX. Use one snapshot for both ACK priorities.
        const int32_t pending =
            hasCompletion && !priorActivation ? Gmm2AivCompletion::PendingCount(submitted, completedSequence) : 0;
        // Prioritize submitted FIX after the last activation on every Dedup
        // prefill path. EP4 can also do this as soon as Dispatch ends.
        // The pending snapshot still excludes dependent activations and
        // ReceiveAndAdvanceGmm2Completion still waits for the actual FIX flag.
        bool urgent = !hasActivation && sharedExpertNum_ > 0U;
        if constexpr (DedupKernel) {
            const bool dispatchDone = dispatch.expertIdx >= commonConfig_.moeExpertPerRank;
            urgent = urgent || PrioritizeDedupFix(hasActivation, postFix, dispatchDone);
        }
        const int32_t urgentPending = urgent ? 1 : kUrgentPending;
        if (pending >= urgentPending) {
            hasCompletion = ReceiveAndAdvanceGmm2Completion(completion, completedSequence, cachedCounts);
            continue;
        }
        if (dispatch.expertIdx < commonConfig_.moeExpertPerRank) {
            if (dispatchGroups >= WaveMGroupLimit(dispatchWave)) {
                dispatchGroups = 0U;
                ++dispatchWave;
            }
            if (CanDispatch(dispatchWave)) {
                DispatchNextExpertSlice(dispatch, dispatchGroups, dispatchWave, cachedCounts);
                continue;
            }
        }
        if (!shared.done && TryRunSharedExpertActivation(shared)) {
            continue;
        }
        if (wsActive && (hasCombine || batch.pending.count) &&
            AdvanceWsCombineBatch(combine, hasCombine, batch, wsPendingDesc, wsFrontIdx, wsTotalBatches, wsDone,
                                  wsClaim, cachedCounts))
            continue;
        if (!wsActive && batchCombine && (hasCombine || batch.pending.count) &&
            AdvanceCombineBatch<false>(combine, hasCombine, split, batch, cachedCounts))
            continue;
        if (hasCombine && !batchCombine && TryRunReadyCombine(combine)) {
            const auto sent = combine.wave;
            hasCombine = NextAivSlice(combine, false, true, cachedCounts);
            if (!hasCombine || sent != combine.wave) ReleaseWave(sent);
            continue;
        }
        if (pending > 0) {
            hasCompletion = ReceiveAndAdvanceGmm2Completion(completion, completedSequence, cachedCounts);
            continue;
        }
        // 没有可执行任务才退避；不能进入 Combine 的阻塞等待，否则可能挡住 GMM2 所需的 SwiGLU。
        int64_t start = AscendC::GetSystemCycle();
        while (AscendC::GetSystemCycle() - start < GM_FLAG_POLL_BACKOFF_CYCLES) {
        }
    }
    timer_.ClearSlice();
    timer_.SetWave(AscendTimer::NO_WAVE);
}

// 消费一个已完成 Wave 的 GMM2/Combine（调度本体在基类 RunGmm2CombineForExpert）。
// Wave 在专家内结束时需包含该专家；在专家边界结束时，waveEndPosition 已指向下一专家。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunGmm2CombineForWaveRange(
    const ExpertTokenPosition& waveBeginPosition, const ExpertTokenPosition& waveEndPosition,
    uint32_t waveLastActiveExpertIdx, ExpertLoopState& gmm2State, GMMAddrInfo& gmm2AddrInfo, uint32_t& startBlockIdx,
    WaveCombineBufferConfig& combineBufferConfig, uint32_t& combineRowSequence, int32_t& gmm1TileReadySequence,
    const uint32_t* cachedCounts)
{
    uint32_t waveGmm2ExpertEndExclusive =
        waveEndPosition.expertIdx + (waveEndPosition.tokenIndexInExpert == 0U ? 0U : 1U);
    for (uint32_t expertIdx = waveBeginPosition.expertIdx; expertIdx < waveGmm2ExpertEndExclusive; ++expertIdx) {
        uint32_t sliceTokenStartIndexInExpert =
            expertIdx == waveBeginPosition.expertIdx ? waveBeginPosition.tokenIndexInExpert : 0U;
        // WAVE 从专家起点开始时，准备该专家的 GMM2 状态；跨 WAVE slice 沿用已有状态。
        if (sliceTokenStartIndexInExpert == 0U) {
            this->template PrepareGmmExpertState<false>(gmm2State, expertIdx, cachedCounts);
        }
        uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm2State.problemShape));
        uint32_t sliceTokenEndIndexInExpert =
            expertIdx == waveEndPosition.expertIdx ? waveEndPosition.tokenIndexInExpert : expertTokenCount;
        uint32_t sliceTokenCount = sliceTokenEndIndexInExpert - sliceTokenStartIndexInExpert;
        if (sliceTokenCount != 0U) {
            bool isFinalCombine = waveEndPosition.expertIdx >= commonConfig_.moeExpertPerRank &&
                                  expertIdx == waveLastActiveExpertIdx &&
                                  sliceTokenEndIndexInExpert >= expertTokenCount;
            // W4 的 GMM2/Combine 调度集中在基类，派生模板只负责提供当前专家 slice。
            this->template RunGmm2CombineForExpert<FuseGateUp, ExpertOrder>(
                gmm2State, gmm2AddrInfo, startBlockIdx, sliceTokenStartIndexInExpert, sliceTokenCount,
                combineBufferConfig, combineRowSequence, gmm1TileReadySequence, isFinalCombine, true,
                UsesAivGmm2Completion() ? &gmm2SubmittedSequence_ : nullptr);
        }
    }
    if constexpr (!kTokenCombine) {
        DrainCombineRowBuffers(combineRowSequence, combineBufferConfig.rowBufferCount);
    }
}

/*
 * 按 GMM1 调度负载将专家划分为动态 Wave。启动阶段先 Dispatch 第一个完整 Wave；稳态阶段由 AIV1
 * 按专家 slice 交替执行下一 Wave 的 Dispatch 和当前 Wave 的 Activation，同时 AIC/AIV0 执行当前 Wave 的 GMM1。
 * 整 Wave 与专家 slice 都向 DispatchTokenRange 传入显式 [begin, end) 范围。当前 Wave 完成后立即启动
 * GMM2/Combine，无需等待所有专家的 GMM1。
 * 大 bs 下 GMM2 滞后一拍：wave w 的 GMM2/Combine 延至 GMM1(w+1) 之后，用下一 Wave 的 GMM1
 * 覆盖 AIC 等激活的自旋（对齐 A8W8 的 gmm2LaggedTarget 设计；A8W4 的 AIV0 prologue 与
 * AIV1 combine 在 GMM2 调用内均有实活，故三角色整调用同序滞后）。
 * 非量化 token 路径的 AIV1 使用独立的就绪优先级循环；下面保留 AIC/AIV0 和量化路径的原顺序。
 */
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::ProcessMoeExpertStages(
    int32_t& gmm1TileReadySequence)
{
    // GMM1/GMM2 交错流水只记录一次阶段入口，各 Wave 完成轮次由独立计数记录。
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::MOE_GMM1_ACTIVATION);
    uint64_t gmm1Count = 0U;
    uint64_t gmm2Count = 0U;
    if constexpr (ExpertOrder) {
        // One publication protects the execution order, matching counts and prefix.
        // Only the count-table view is shared; scheduling still uses the physical block job.
        countWorkspace_.blockIdx = 0U;
    }
    DispatchBuffInit();
    InitActivationRowLimit();
    PrepareMoeExpertTokenCountTable<true, ExpertOrder>(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_,
                                                       &timer_);
    if constexpr (g_coreType == AIV && kTokenCombine) {
        if constexpr (DedupKernel) {
            timer_.Start(AscendTimer::AIV_DEDUP_PREPASS);
            if (GetSubBlockIdx() == 0U) {
                WaitForMoeExpertTokenCountReady(params_.workspaceInfo.flagSendCntCalToUpdParamsPtr, countWorkspace_,
                                                0U);
                const uint32_t words = Ops::Base::CeilAlign(commonConfig_.worldSize * commonConfig_.moeExpertPerRank,
                                                            static_cast<uint32_t>(ALIGN_32 / sizeof(int32_t)));
                GlobalTensor<int32_t> prefix;
                prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.cumsumInfoPtr) +
                                       uint64_t(words) * countWorkspace_.blockIdx);
                tokenDispatchScratch_.cumsumInfoTensor = LocalTensor<int32_t>(TPosition::VECCALC, 0U, words);
                DataCopy(tokenDispatchScratch_.cumsumInfoTensor, prefix, words);
                SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
            }
            BuildCachedDedupRowDescriptors<ActivationType, GMM1_TILE_M, ExpertOrder>(
                params_, commonConfig_, syncWorkspaceLayout_, tokenDispatchConfig_, tokenDispatchScratch_, aivJob_);
            timer_.End(AscendTimer::AIV_DEDUP_PREPASS);
        }
        if (GetSubBlockIdx() == 1U) {
            ProcessAiv1PriorityStages(gmm1TileReadySequence);
            return;
        }
    }
    constexpr bool kDeferredGmm1 = g_coreType == AIC && DedupKernel && !SharedWeightFp8 && !TopkWeightsPrefetch &&
                                   !FuseGateUp &&
                                   (CombineQuantMode == COMBINE_NO_QUANT || CombineQuantMode == MXFP8_E4M3_COMM_QUANT);
    if constexpr (kDeferredGmm1) {
        const auto& t = *params_.tilingData;
        constexpr uint8_t pipeline = DEDUP_DISPATCH | DEDUP_COMBINE | DEDUP_COMBINE_PIPELINE | DEDUP_CACHED_PREPASS;
        // Dense Dispatch can advance independently of SwiGLU. A scratch ring
        // could instead require an activation credit to supply the next tile.
        if (UsesAivGmm2Completion() && t.scratchWaveSlots == 0U && (t.dedupMode & pipeline) == pipeline &&
            t.epWorldSize == 4U && t.sharedExpertNum == 0U && t.moeExpertPerRank == 128U && t.topK == 10U &&
            t.h == 2560U && t.hiddenDim == 1280U && t.bs >= 512U && t.bs <= EP4_PREFILL_MAX_TOKENS) {
            gmm1CatlassContext_.EnableDeferredGmm1Fix();
        }
    }
    WaveCombineBufferConfig combineBufferConfig{};
    if constexpr (!kTokenCombine) {
        combineBufferConfig = InitWaveCombineBuffers<CombineQuantMode>(commonConfig_, waveCombineScratch_);
    }
    uint32_t combineRowSequence = 0U;

    ExpertLoopState gmm1State = CreateExpertLoopState(commonConfig_);
    ExpertLoopState gmm2State = CreateExpertLoopState(commonConfig_);
    uint32_t coreCountsBuf[(DedupKernel && !SharedWeightFp8 && !TopkWeightsPrefetch) ? 128U : 1U];
    const uint32_t* coreCounts = nullptr;
    bool aicCacheCounts = false;
    uint8_t execToPhysBuf[ExpertOrder ? EP4_ORDER_WORDS : 1U];
    bool aiv0OrderLoaded = false;
    if constexpr (DedupKernel && !SharedWeightFp8 && !TopkWeightsPrefetch) {
        if (UseEp4Flag(EP4_S0_FAST_INIT) && commonConfig_.moeExpertPerRank <= 128U) {
            if constexpr (g_coreType == AIC) {
                aicCacheCounts = true;
            } else if (GetSubBlockIdx() == 0U) {
                // Bulk-load 512B expert counts (and 128B packed order map) once on AIV0 into stack.
                this->WaitForRoutedExpertCounts();
                gmm1State.expertCountTableReady = true;
                const uint32_t experts = commonConfig_.moeExpertPerRank;
                const uint32_t words = Ops::Base::CeilAlign(experts, static_cast<uint32_t>(ALIGN_32 / sizeof(int32_t)));
                const uint64_t baseOffset = GetExpertCountWorkspaceOffset(countWorkspace_, experts, 0U, true);
                PipeBarrier<PIPE_ALL>();
                GlobalTensor<int32_t> gmCounts;
                gmCounts.SetGlobalBuffer(
                    reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.expertRevTokenNumsPtr) + baseOffset);
                LocalTensor<int32_t> localCounts(TPosition::VECCALC, 0U, words);
                DataCopy(localCounts, gmCounts, words);
                LocalTensor<int32_t> localOrder;
                if constexpr (ExpertOrder) {
                    GlobalTensor<int32_t> gmOrder;
                    gmOrder.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.expertExecOrderPtr +
                                                                              EP4_ORDER_WORDS * sizeof(int32_t)));
                    localOrder =
                        LocalTensor<int32_t>(TPosition::VECCALC, words * sizeof(int32_t), EP4_ORDER_PACKED_WORDS);
                    DataCopy(localOrder, gmOrder, EP4_ORDER_PACKED_WORDS);
                }
                SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
                for (uint32_t e = 0U; e < experts; ++e) {
                    coreCountsBuf[e] = static_cast<uint32_t>(localCounts.GetValue(e));
                }
                if constexpr (ExpertOrder) {
                    for (uint32_t i = 0U; i < EP4_ORDER_PACKED_WORDS; ++i) {
                        const uint32_t word = static_cast<uint32_t>(localOrder.GetValue(i));
                        execToPhysBuf[4U * i + 0U] = static_cast<uint8_t>(word & 0xFFU);
                        execToPhysBuf[4U * i + 1U] = static_cast<uint8_t>((word >> 8U) & 0xFFU);
                        execToPhysBuf[4U * i + 2U] = static_cast<uint8_t>((word >> 16U) & 0xFFU);
                        execToPhysBuf[4U * i + 3U] = static_cast<uint8_t>((word >> 24U) & 0xFFU);
                    }
                    aiv0OrderLoaded = true;
                }
                PipeBarrier<PIPE_ALL>();
                coreCounts = coreCountsBuf;
            }
        }
    }
    const uint32_t* gmm2Counts = coreCounts != nullptr ? coreCounts : (aicCacheCounts ? coreCountsBuf : nullptr);
    if constexpr (ExpertOrder) {
        // Wait once on block 0's publication, then cache the 128-byte packed uint8
        // exec->phys map (2 cachelines) on core-local stack so GMM1/GMM2 never touch GM.
        if constexpr (g_coreType == AIC) {
            this->WaitForRoutedExpertCounts();
            gmm1State.expertCountTableReady = true;
        } else if (GetSubBlockIdx() == 0U && !gmm1State.expertCountTableReady) {
            this->WaitForRoutedExpertCounts();
            gmm1State.expertCountTableReady = true;
        }
        if (!aiv0OrderLoaded) {
            __gm__ uint32_t* packedOrder = reinterpret_cast<__gm__ uint32_t*>(params_.workspaceInfo.expertExecOrderPtr +
                                                                              EP4_ORDER_WORDS * sizeof(int32_t));
            for (uint32_t i = 0U; i < EP4_ORDER_PACKED_WORDS; ++i) {
                const uint32_t word = AscendC::ReadGmByPassDCache(packedOrder + i);
                execToPhysBuf[4U * i + 0U] = static_cast<uint8_t>(word & 0xFFU);
                execToPhysBuf[4U * i + 1U] = static_cast<uint8_t>((word >> 8U) & 0xFFU);
                execToPhysBuf[4U * i + 2U] = static_cast<uint8_t>((word >> 16U) & 0xFFU);
                execToPhysBuf[4U * i + 3U] = static_cast<uint8_t>((word >> 24U) & 0xFFU);
            }
        }
    }
    GMMAddrInfo gmm1AddrInfo{};
    GMMAddrInfo gmm2AddrInfo{};
    if constexpr (ExpertOrder) {
        gmm1AddrInfo.execToPhys = execToPhysBuf;
        gmm2AddrInfo.execToPhys = execToPhysBuf;
    }
    if (UsesAivGmm2Completion()) gmm2AddrInfo.routedA8W4Pipeline = &gmm1CatlassContext_;
    gmm2AddrInfo.gmm2PairN512 = UseGmm2N512();

    // 两阶段各自跨专家、跨 Wave 轮转。GMM1 从物理核 0 正向分配，
    // GMM2 的逻辑核号反转，从物理核 blockNum-1 反向分配。
    uint32_t gmm1StartBlockIdx = 0U;
    uint32_t gmm2StartBlockIdx = 0U;

    const uint32_t gmm1TilesPerMGroup =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));

    ExpertTokenPosition dispatchPosition{};

    // GMM2 滞后一拍门控：默认与 A8W8 的 GMM2_LAG_MIN_TOKEN_NUM(4096) 同门槛；
    // 关闭态与现役"当前 Wave 完成后立即消费"逐字等价。
    const bool gmm2LagActive = UsesGmm2WaveLag();
    ExpertTokenPosition prevWaveBeginPosition{};
    ExpertTokenPosition prevWaveEndPosition{};
    uint32_t prevWaveLastActiveExpertIdx = commonConfig_.moeExpertPerRank;
    bool hasPendingGmm2Wave = false;

    // 启动阶段：GMM1 开始消费输入前，由 AIV1 先 Dispatch 第一个完整 Wave。
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            ExpertTokenRange firstDispatchRange{dispatchPosition, dispatchPosition};
            ExpertTokenPosition plannedDispatchPosition = dispatchPosition;
            uint32_t firstDispatchWaveMGroupCount = 0U;
            while (IsPositionWithinWave(plannedDispatchPosition, firstDispatchWaveMGroupCount, 0U)) {
                ExpertTokenRange nextDispatchRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
                    params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank,
                    WaveMGroupLimit(0U), firstDispatchWaveMGroupCount, plannedDispatchPosition);
                plannedDispatchPosition = nextDispatchRange.end;
                firstDispatchRange.end = nextDispatchRange.end;
            }
            // count-table 准备刚完成，UB prefix 仍有效；首 WAVE 无需从 GM 备份重复恢复。
            timer_.SetWave(0);
            timer_.StartSpan(AscendTimer::AIV_DISPATCH);
            DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M, TopkWeightsPrefetch>(
                tokenDispatchConfig_, commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_,
                g_winRankAddr_, tokenDispatchScratch_, firstDispatchRange);
            timer_.EndSpan(AscendTimer::AIV_DISPATCH);
            // 首 WAVE 的全部数据和 ready flag 发布完成后，再提交 Dispatch 进度。
            dispatchPosition = plannedDispatchPosition;
        }
    }

    ExpertTokenPosition gmm1Position{};
    while (gmm1Position.expertIdx < commonConfig_.moeExpertPerRank) {
        ExpertTokenPosition waveBeginPosition = gmm1Position;
        ExpertTokenPosition waveEndPosition = gmm1Position;
        uint32_t currentWaveMGroupCount = 0U;
        uint32_t waveLastActiveExpertIdx = commonConfig_.moeExpertPerRank;
        bool currentWaveNeedsGmm1 = true;

        uint32_t nextDispatchWaveMGroupCount = 0U;
        bool nextWaveNeedsDispatch = false;
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 1U) {
                nextWaveNeedsDispatch =
                    IsPositionWithinWave(dispatchPosition, nextDispatchWaveMGroupCount, gmm1Count + 1U);
            }
        }

        while (currentWaveNeedsGmm1 || nextWaveNeedsDispatch) {
            // AIV1 每轮先发送下一 Wave 的一个专家 slice，再处理当前 Wave 的一个专家 slice。
            if constexpr (g_coreType == AIV) {
                if (GetSubBlockIdx() == 1U && nextWaveNeedsDispatch) {
                    DispatchNextExpertSlice(dispatchPosition, nextDispatchWaveMGroupCount, gmm1Count + 1U);
                    nextWaveNeedsDispatch =
                        IsPositionWithinWave(dispatchPosition, nextDispatchWaveMGroupCount, gmm1Count + 1U);
                }
            }

            if (currentWaveNeedsGmm1) {
                if (gmm1Position.tokenIndexInExpert == 0U) {
                    this->template PrepareGmmExpertState<true>(gmm1State, gmm1Position.expertIdx, coreCounts);
                    if (aicCacheCounts) {
                        coreCountsBuf[gmm1Position.expertIdx] =
                            static_cast<uint32_t>(Get<M_VALUE>(gmm1State.problemShape));
                    }
                }
                uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm1State.problemShape));
                uint32_t sliceTokenStartIndexInExpert = gmm1Position.tokenIndexInExpert;
                uint32_t sliceTokenCount = AdvanceExpertTokenPositionInWave<GMM1_TILE_M>(
                    expertTokenCount, WaveMGroupLimit(gmm1Count), currentWaveMGroupCount, gmm1Position);
                if (sliceTokenCount != 0U) {
                    waveLastActiveExpertIdx = gmm1State.expertIdx;
                    timer_.SetWave(static_cast<int64_t>(gmm1Count));
                    BindWave(gmm1Count, waveBeginPosition.globalTokenIndex);
                    RunGmm1ActivationForExpert(gmm1State, gmm1AddrInfo, gmm1StartBlockIdx, gmm1TileReadySequence,
                                               sliceTokenStartIndexInExpert, sliceTokenCount, gmm1TilesPerMGroup);
                }
                waveEndPosition = gmm1Position;
                currentWaveNeedsGmm1 = IsPositionWithinWave(gmm1Position, currentWaveMGroupCount, gmm1Count);
            }
        }
        // No GMM1 event or activation credit may cross into a GMM2 wave.
        if constexpr (kDeferredGmm1) {
            if (gmm1CatlassContext_.HasPendingGmm1Fix()) {
                gmm1CatlassContext_.RetireGmm1Fix(gmm1TileReadySequence);
            }
        }
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM1, ++gmm1Count);
        if (gmm2LagActive) {
            // 滞后一拍：本轮消费上一 Wave 的 GMM2/Combine；当前 Wave 边界缓存到下一轮。
            if (hasPendingGmm2Wave) {
                timer_.SetWave(static_cast<int64_t>(gmm2Count));
                BindWave(gmm2Count, prevWaveBeginPosition.globalTokenIndex);
                RunGmm2CombineForWaveRange(prevWaveBeginPosition, prevWaveEndPosition, prevWaveLastActiveExpertIdx,
                                           gmm2State, gmm2AddrInfo, gmm2StartBlockIdx, combineBufferConfig,
                                           combineRowSequence, gmm1TileReadySequence, gmm2Counts);
                UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
            }
            prevWaveBeginPosition = waveBeginPosition;
            prevWaveEndPosition = waveEndPosition;
            prevWaveLastActiveExpertIdx = waveLastActiveExpertIdx;
            hasPendingGmm2Wave = true;
        } else {
            // 当前 Wave 完成后立即消费，使其 GMM2/Combine 与下一 Wave 的输入预取重叠。
            timer_.SetWave(static_cast<int64_t>(gmm2Count));
            BindWave(gmm2Count, waveBeginPosition.globalTokenIndex);
            RunGmm2CombineForWaveRange(waveBeginPosition, waveEndPosition, waveLastActiveExpertIdx, gmm2State,
                                       gmm2AddrInfo, gmm2StartBlockIdx, combineBufferConfig, combineRowSequence,
                                       gmm1TileReadySequence, gmm2Counts);
            UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
        }
    }
    // 滞后流水收尾：三角色共同补跑最后一个 Wave 的 GMM2/Combine。
    if (hasPendingGmm2Wave) {
        timer_.SetWave(static_cast<int64_t>(gmm2Count));
        BindWave(gmm2Count, prevWaveBeginPosition.globalTokenIndex);
        RunGmm2CombineForWaveRange(prevWaveBeginPosition, prevWaveEndPosition, prevWaveLastActiveExpertIdx, gmm2State,
                                   gmm2AddrInfo, gmm2StartBlockIdx, combineBufferConfig, combineRowSequence,
                                   gmm1TileReadySequence, gmm2Counts);
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
    }
    if (UsesAivGmm2Completion()) {
        if constexpr (g_coreType == AIC) {
            Gmm2AivCompletion::Drain(0, kCompletionCredits);
            gmm1CatlassContext_.End(true);
        } else if (GetSubBlockIdx() == 0U) {
            gmm1CatlassContext_.End();
            const uint32_t halfWaves = TailHalfWavesForAiv0();
            if (halfWaves != 0U) RunStaticDedupTailCombine(halfWaves, coreCounts);
        }
    }
    timer_.SetWave(AscendTimer::NO_WAVE);
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::Process()
{
    this->ProcessWave(*this);
}

}  // namespace MegaMoeImpl

#undef TemplateMegaMoeA8W4WaveTypeClass
#undef TemplateMegaMoeA8W4WaveTypeFunc

#endif
