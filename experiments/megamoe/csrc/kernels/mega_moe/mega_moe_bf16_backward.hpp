// Copyright (c) 2026, Lu Lu
// Modified by guofanfeng 2026

/*
 * DeepEP MegaMoe BF16 training backward kernel.
 *
 * Notation: R rounds to BF16; h is the unweighted FP32 SwiGLU activation
 * with the configured clipping, Hp = R(h*p), and dh = FP32(p)*FP32(dHp). Neither
 * h nor dh denotes the hidden width. For each expert, canonical weights
 * are W1=[2F,K] and W2=[K,F], where K=k_ is the hidden width and n_=2F.
 * The formulas below use that layout; transW=false uses the transposed
 * weight storage and matching gradient layouts.
 *
 * Stage pipeline (saved modes compute each expert's dW2 immediately before P2):
 *
 *   P0-A  route gather           publish source-token dY and saved route indices (AIV)
 *   P0-B  restore count table + Dispatch dO from peers -> ptrDO (AIV0)
 *   P0-C  save=none recompute    Z = Xpacked @ W1.T -> gate/up GM planes (AIC)
 *   P1    GMM2 Grad + epilogue   dHp = dO @ W2; h, Hp, dp partials, dh -> dZ
 *   P2    GMM1 Grad + Combine    packed dX = dZ @ W1 -> peers' ptrD
 *   P3    GMM1 dW                dW1 = dZ.T @ Xpacked -> grad_weight1 (AIC)
 *   P4    save=none GMM2 dW      dW2 = dO.T @ Hp -> grad_weight2 (AIC)
 *   P5    Unpermute              FP32 sum_slot(ptrD) -> BF16 grad_x (AIV)
 *   P6    Reduce/route/unpermute  P1 dp partials -> grad_topk (AIV)
 *
 * P1 writes row-owned dHp to GM. Saved-mode Wave waits for each dO block;
 * recompute waits for complete-expert dO and Gate/Up. Row-ready consumers
 * may replace a 128-row block with Hp after its last dHp column is visible.
 * The expert-ready GM path waits for all producers. The tiled recompute path
 * hands dHp through the paired AIV UB slots instead.
 * Whole-expert Dispatch publishes bwFlagDispatch_[expert]; Wave Dispatch
 * publishes 128-row ready counters. P0 staging occupies a fixed UB window above the
 * P1/P2 work tiles (see StageUb), so dispatch can overlap earlier experts'
 * P1 work without a whole-stage UB ownership handover.
 *
 * Saved forward context (routing metadata, packed X and count-table snapshot)
 * and backward-only scratch are passed as separate buffers.
 */
#ifndef MEGA_MOE_BF16_BACKWARD_HPP
#define MEGA_MOE_BF16_BACKWARD_HPP

#include "common/mega_moe_transport.hpp"
#include "common/mega_moe_bf16_backward_transport.hpp"
#include "common/mega_moe_udma_qp.hpp"
#include "common/mega_moe_forward_combine_peers.hpp"
#ifdef DEEPEP_MEGAMOE_UDMA
#include "../mega_moe_urma/mega_moe_dispatch.hpp"
#include "../mega_moe_urma/mega_moe_combine.hpp"
#endif
#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "common/mega_moe_utils.hpp"
#include "common/mega_moe_hy4_relay.hpp"
#include "stage/mega_moe_combine_send.hpp"
#include "stage/mega_moe_route_bf16.hpp"
#include "stage/mega_moe_topk_weight_gather.hpp"
#include "common/mega_moe_bf16_peer_row_view.hpp"
#include "stage/mega_moe_unpermute_bf16.hpp"
#include "epilogue/block_epilogue_swiglu_bf16_backward.hpp"
#include "catlass_gmm/mega_moe_bf16_catlass_impl_backward.hpp"

using namespace AscendC;

namespace MegaMoeImpl {

using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;

// With tiled save=none output, P1 alternates between the paired AIVs: AIC event 0 targets
// AIV0 and event FLAG_ID_MAX targets AIV1; each AIV consumes local event 0.
// Its P2 uses AIV0 with local ping-pong events 0/1. Saved modes use GM
// completion counters instead of these per-tile output events.
constexpr uint16_t BW_P1_EVENT = 0;  // save=none P1 AIC <-> AIV0/AIV1
constexpr uint32_t BW_TOPK_ROUTE_BATCH_ROWS = 1024;
constexpr uint32_t BW_TOPK_PARTIAL_UB_BYTES = 128 * 1024;

enum BackwardPhase {
    BW_PHASE_RECOMPUTE = 0,
    BW_PHASE_GMM2GRAD = 1,
    BW_PHASE_GMM1GRAD = 2,
    BW_PHASE_DW1 = 3,
    BW_PHASE_DW2 = 4
};

template <typename TopkWeightT = bfloat16_t>
class MegaMoeBF16Backward {
public:
    static_assert(std::is_same_v<TopkWeightT, bfloat16_t> || std::is_same_v<TopkWeightT, float>,
                  "TopK weights must be BF16 or FP32");
    using QuantOutType = bfloat16_t;
    __aicore__ inline MegaMoeBF16Backward(){};
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR gradY, GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2,
                                GM_ADDR gradX, GM_ADDR gradTopkWeights, GM_ADDR gradWeight1, GM_ADDR gradWeight2,
                                GM_ADDR trainingSavedState, GM_ADDR dispatchOutput, GM_ADDR backwardWorkspace,
                                MegaMoeBf16TilingData* tilingData);
    __aicore__ inline void ClearControlInKernel(GM_ADDR backwardWorkspace)
    {
        if constexpr (g_coreType == AscendC::AIV) {
            constexpr uint32_t kZeroChunkWords = 4096U;  // 16 KiB
            LocalTensor<int32_t> zeroUb{AscendC::TPosition::VECIN, 0, kZeroChunkWords};
            Duplicate(zeroUb, int32_t(0), kZeroChunkWords);
            SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            auto zeroRange = [&](GM_ADDR base, uint64_t bytes) __aicore__ {
                const uint64_t blocks = bytes / 32ULL;
                const uint64_t baseBlocks = blocks / blockAivNum_;
                const uint64_t extra = blocks % blockAivNum_;
                const uint64_t startBlock =
                    static_cast<uint64_t>(aivCoreIdx_) * baseBlocks + (aivCoreIdx_ < extra ? aivCoreIdx_ : extra);
                const uint64_t countBlocks = baseBlocks + (aivCoreIdx_ < extra ? 1ULL : 0ULL);
                if (countBlocks == 0ULL) return;
                const uint64_t startWords = startBlock * 8ULL;
                const uint64_t totalWords = countBlocks * 8ULL;
                GlobalTensor<int32_t> dst;
                dst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(base) + startWords, totalWords);
                for (uint64_t off = 0ULL; off < totalWords; off += kZeroChunkWords) {
                    const uint32_t n = static_cast<uint32_t>(
                        (totalWords - off < kZeroChunkWords) ? (totalWords - off) : kZeroChunkWords);
                    DataCopy(dst[off], zeroUb, n);
                }
            };
            const MegaMoeBF16Impl::BackwardWorkspaceLayout bwLayout(*params_.tilingData, splitExperts_, blockAivNum_);
            if (bwLayout.totalBytes > bwLayout.controlOffset) {
                zeroRange(backwardWorkspace + bwLayout.controlOffset, bwLayout.totalBytes - bwLayout.controlOffset);
            }
            const MegaMoeBF16Impl::CompactTokenCountExchangeLayout countLayout(
                worldSize_, expertPerRank_, params_.tilingData->compactTokenCountExchange != 0U);
            const uint64_t winControlEnd =
                MegaMoeBF16Impl::AlignUp(countLayout.payloadOffset, MegaMoeBF16Impl::kAlignment512);
            if (winControlEnd > MegaMoeBF16Impl::kPeerDataOffset) {
                zeroRange(bf16WinRankAddr[rankId_] + MegaMoeBF16Impl::kPeerDataOffset,
                          winControlEnd - MegaMoeBF16Impl::kPeerDataOffset);
            }
            SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            DataSyncBarrier<AscendC::MemDsbT::ALL>();
        }
    }
    __aicore__ inline void SetGradientMap(GM_ADDR map, uint64_t offset, uint32_t home)
    {
        // Shared synchronization lines 13 and 14 are unused. Keep the serial
        // scan for small maps or a different worker count.
        constexpr uint32_t workers = MegaMoeBalance::GradientTiles::kMaskWorkers;
        static_assert(workers * sizeof(uint32_t) <= 2U * 64U);
        const bool parallel = blockNum_ == workers && home <= 32U && expertPerRank_ > home &&
                              worldSize_ * (expertPerRank_ - home) >= workers;
        gradients_.Init(map, offset, home, bf16WinRankAddr, rankId_, worldSize_, expertPerRank_, k_, n_ / 2,
                        params_.tilingData->peerHomeWeights != 0ULL,
                        parallel ? bwWs_.ptrSharedSync + 13U * 64U : nullptr, blockIdx_, !TransposedWeights(),
                        params_.tilingData->fp32WeightGrad != 0U);
        prioritizeReplicas_ = (params_.tilingData->replaySourceX || params_.tilingData->shared.w1) &&
                              gradients_.map && UseGmDxPhase();
    }
    __aicore__ inline bool UseRecomputeReuseDO() const
    {
        return savedGateUpMode_ == MegaMoeBF16Impl::kSaveNone && !Hy4Pipe() &&
               MegaMoeBF16Impl::UseWholeRowTopkGrad(savedGateUpMode_, n_ / 2);
    }
    __aicore__ inline bool UseGmDxPhase() const
    {
        return MegaMoeBF16Impl::UseGmForBackwardDataGrad(savedGateUpMode_) || UseRecomputeReuseDO();
    }
    __aicore__ inline __gm__ int32_t* DoReleasedFlag(uint32_t expert) const
    {
        if (bwWs_.ptrBwFlagDOReleased != nullptr) {
            return reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDOReleased) + expert * INT_CACHELINE;
        }
        return reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDXReady) + expert * INT_CACHELINE + 8;
    }
    __aicore__ inline GM_ADDR DxGmBase() const
    {
        return bwWs_.ptrDX != nullptr ? bwWs_.ptrDX : bwWs_.ptrDO;
    }
    __aicore__ inline void Process(bool dyPublishedDuringShared, bool doDispatchedDuringShared = false,
                                   bool w2PreRestored = false, bool w1PreRestored = false,
                                   bool deferredSharedGrads = false);
    // No in-kernel replica restore or shared path: DynamicOrderSlot is unused
    // and is cleared by the existing backward workspace zero_ on this stream.
    __aicore__ inline bool Hy4Pipe() const
    {
        return m_ == 8192U && k_ == 1536U && n_ == 3072U && topK_ == 16U &&
               params_.tilingData->hy4RelayBase != 0 && expertPerRank_ == 16U &&
               savedGateUpMode_ == MegaMoeBF16Impl::kSaveNone &&
               params_.tilingData->replaySourceX != 0ULL && params_.tilingData->shared.w1 == 0ULL &&
               params_.tilingData->restoreReplicasInKernel == 0U;
    }
    // Only the EP64 compact training graph uses per-expert dX and balanced dW.
    __aicore__ inline bool UseExpertDx() const
    {
        return Hy4Pipe() && blockNum_ == 32U && gradients_.home == 8U &&
               gradients_.map != nullptr && !dynamicReplicaSchedule_ && !usePerExpertBorrow_ &&
               !staggeredReplicaSchedule_ && params_.peerRowsGroups == 0U &&
               params_.tilingData->udmaStages == 31U && params_.tilingData->transW &&
               MegaMoeBF16Impl::UseWholeRowTopkGrad(savedGateUpMode_, n_ / 2);
    }
    template <bool TransW>
    __aicore__ inline void ExpertDx();
    __aicore__ inline void PublishReplay();
    __aicore__ inline void FetchReplay();
    __aicore__ inline void FetchReplayAndPublishDy();
    __aicore__ inline GM_ADDR SharedSyncAddr() const { return bwWs_.ptrSharedSync; }
    __aicore__ inline __gm__ int32_t* Aiv0Arrivals(uint32_t slot) const
    {
        return reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrSharedSync) + (2U + slot) * INT_CACHELINE;
    }
    __aicore__ inline void Aiv0Barrier(uint32_t slot, uint32_t round = 1U)
    {
        auto* flag = Aiv0Arrivals(slot);
        PipeBarrier<PIPE_ALL>();
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AtomicAdd(flag, int32_t(1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        while (ReadGmByPassDCache(flag) < static_cast<int32_t>(round * blockNum_)) {
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }
    __aicore__ inline void AicBarrier(uint32_t slot)
    {
        auto* flag = reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrSharedSync) + (10U + slot) * INT_CACHELINE;
        PipeBarrier<PIPE_ALL>();
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AtomicAdd(flag, int32_t(1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        while (ReadGmByPassDCache(flag) < static_cast<int32_t>(blockNum_)) {
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }
    __aicore__ inline void Aiv0CrossRankSync(uint32_t barrierSlot)
    {
        // Only a subset of AIV0 signals peers. Complete every local producer's
        // writes before any of those lanes announces rank-wide completion.
        PipeBarrier<PIPE_ALL>();
        DataSyncBarrier<MemDsbT::ALL>();
        Aiv0Barrier(barrierSlot);
        auto* arrivals = reinterpret_cast<__gm__ int32_t*>(params_.peermemInfo.ptrBase);
        auto* counter = reinterpret_cast<__gm__ int32_t*>(
                            params_.peermemInfo.ptrBase + MegaMoeBF16Impl::kPeerSyncCountOffset) +
                        aivCoreIdx_ * INT_CACHELINE;
        const int32_t next = *counter + 1;
        for (uint32_t peer = blockIdx_; peer < worldSize_; peer += blockNum_) {
            auto* remote = reinterpret_cast<__gm__ int32_t*>(bf16WinRankAddr[peer]) + rankId_ * INT_CACHELINE;
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            WriteGmByPassDCache(remote, next);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            GmSignalWaitBarrier(arrivals + peer * INT_CACHELINE, next);
        }
        Aiv0Barrier(barrierSlot, 2U);
        *counter = next;
    }
    __aicore__ inline void AdvanceAiv1SyncCounter(int32_t delta)
    {
        if constexpr (g_coreType == AscendC::AIV) {
            if (subBlockIdx_ == 1) {
                auto* counter = reinterpret_cast<__gm__ int32_t*>(
                                    params_.peermemInfo.ptrBase + MegaMoeBF16Impl::kPeerSyncCountOffset) +
                                aivCoreIdx_ * INT_CACHELINE;
                *counter += delta;
            }
        }
    }
    __aicore__ inline void RunAiv0CommDuringShared(bool restoreReplicas, bool isSaveNone)
    {
        if constexpr (g_coreType == AscendC::AIV) {
            if (subBlockIdx_ != 0) return;
            InitStageLayout();
            Aiv0CrossRankSync(0U);
            if (gradients_.map && blockIdx_ == 0)
                gradients_.Begin(groupList_, false, maxOutputSize_);
            // PrepareWaveChunks on AIV0 only
            if (UseStagedWave(0)) {
                const MegaMoeBF16Impl::Wave::GmPeerPrefix prefix{
                    reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.ptrcumsumMM)};
                uint32_t nonempty = 0;
                for (uint32_t visit = 0; visit < ExpertVisits(); ++visit) {
                    uint32_t expert;
                    if (!SelectExpert(visit, expert)) continue;
                    int64_t base;
                    const int64_t rows = ExpertRows(expert, base);
                    if (rows <= 0) continue;
                    if (expert % blockNum_ == blockIdx_ && UseStagedWave(nonempty)) {
                        const WavePlan plan(rows, n_ / 2, blockNum_, 0, 0);
                        AtomicAdd(WaveChunkSlot(expert),
                                  static_cast<int32_t>(plan.SelectChunkTiles(prefix, worldSize_, expertPerRank_, expert,
                                                                             params_.tilingData->dispatchRanksPerNode)));
                    }
                    ++nonempty;
                }
            }
            // PublishDy (AIV_BW_GATHER) on AIV0 only
            {
                MegaMoeTrainTimerFixedScope timerStage(timer_, MegaMoeTrainTimer::AIV_BW_GATHER);
                auto scratch = StageUb(MegaMoeImpl::kCopyBufferBytes).template ReinterpretCast<uint8_t>();
                Bf16Route::PublishDispatchInput(params_.aGmAddr, params_.peermemInfo.sourceTokens,
                                                params_.workspaceInfo.expandedRowIdx, params_.peermemInfo.routeIndices,
                                                m_, k_, topK_, blockIdx_, blockNum_, scratch);
            }
            Aiv0Barrier(1U);
            Aiv0CrossRankSync(2U);
            // RestoreTokenPerExpert on AIV0 only
            {
                MegaMoeTrainTimerFixedScope timerStage(timer_, MegaMoeTrainTimer::AIV_BW_RESTORE_TABLE);
                int32_t perRank = static_cast<int32_t>(perRankStridesInTokenPerExpert_);
                LocalTensor<int32_t> tmpBuffer = StageUb(perRank * sizeof(int32_t)).template ReinterpretCast<int32_t>();
                for (int32_t sourceRank = static_cast<int32_t>(blockIdx_);
                     sourceRank < static_cast<int32_t>(worldSize_); sourceRank += static_cast<int32_t>(blockNum_)) {
                    DataCopy(tmpBuffer, savedTokenPerExpert_[sourceRank * perRank], perRank);
                    SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    DataCopy(tokenPerExpertWin_[sourceRank * perRank], tmpBuffer, perRank);
                    SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }
            Aiv0Barrier(3U);
            // Replica W2 prefetch on AIV0 only (no AIV1 contention, no Fence stall!)
            if (restoreReplicas && params_.tilingData->restoreReplicasInKernel != 0U && gradients_.map != nullptr) {
                MegaMoeBackwardRestore::RestoreReplicas(
                    gradients_.regions, 0ULL, reinterpret_cast<GM_ADDR>(gradients_.map), rankId_, worldSize_,
                    gradients_.home, params_.tilingData->restoreReplicasInKernel, k_, n_ / 2U, params_.bGmAddr,
                    params_.b2GmAddr, params_.tilingData->replicaWeightOffset, bwWs_.ptrRestoreReady,
                    isSaveNone, reinterpret_cast<GM_ADDR>(params_.tilingData->peerHomeWeights), timer_,
                    isSaveNone ? MegaMoeBackwardRestore::RestoreStage::kBoth
                               : MegaMoeBackwardRestore::RestoreStage::kW2Only,
                    0);
                Aiv0Barrier(4U);
            }
            // Full dO Dispatch on AIV0 only
            DispatchAllExpertsBackward();
        }
    }
    __aicore__ inline void DispatchAllExpertsBackward()
    {
        if constexpr (g_coreType == AscendC::AIV) {
            if (subBlockIdx_ != 0) return;
            cumMRows_ = 0;
            uint32_t nonemptyOrdinal = 0;
            uint32_t precedingTiles = 0;
            for (uint32_t visit = 0; visit < ExpertVisits(); ++visit) {
                uint32_t expertIdx;
                if (!UpdateScheduledExpert(visit, expertIdx)) continue;
                const int64_t expertRowBase = cumMRows_;
                GM_ADDR dst = bwWs_.ptrDO + expertRowBase * k_ * sizeof(bfloat16_t);
                if (UseStagedWave(nonemptyOrdinal)) {
                    const auto plan = MakeWavePlan(expertIdx, Get<M_VALUE>(problemShape_), precedingTiles);
                    DispatchStagedBackward(dst, expertIdx, plan);
                    precedingTiles += plan.tiles;
                } else {
                    DispatchTokensBackward(dst, expertIdx);
                }
                ++nonemptyOrdinal;
                cumMRows_ += Get<M_VALUE>(problemShape_);
            }
        }
    }
    __aicore__ inline void RestoreReplicasDuringShared(
        MegaMoeBackwardRestore::RestoreStage stage = MegaMoeBackwardRestore::RestoreStage::kBoth)
    {
        if (params_.tilingData->restoreReplicasInKernel != 0U && gradients_.map != nullptr) {
            MegaMoeBackwardRestore::RestoreReplicas(
                gradients_.regions, 0ULL, reinterpret_cast<GM_ADDR>(gradients_.map), rankId_, worldSize_,
                gradients_.home, params_.tilingData->restoreReplicasInKernel, k_, n_ / 2U, params_.bGmAddr,
                params_.b2GmAddr, params_.tilingData->replicaWeightOffset, nullptr,
                savedGateUpMode_ == MegaMoeBF16Impl::kSaveNone,
                reinterpret_cast<GM_ADDR>(params_.tilingData->peerHomeWeights), timer_, stage, -1);
        }
    }
    __aicore__ inline void DispatchAndRestoreDuringShared(bool restoreReplicas, bool isSaveNone)
    {
        if constexpr (g_coreType == AscendC::AIV) {
            if (restoreReplicas) {
                RestoreReplicasDuringShared(isSaveNone ? MegaMoeBackwardRestore::RestoreStage::kBoth
                                                       : MegaMoeBackwardRestore::RestoreStage::kW2Only);
                SyncAll<true>();
            }
            DispatchAllExpertsBackward();
        }
    }
    __aicore__ inline void SetTimer(MegaMoeTrainTimerDevice* timer)
    {
        timer_ = timer;
        params_.timer = timer;
    }

private:
    __aicore__ inline void InitStageLayout();
    __aicore__ inline AscendC::LocalTensor<QuantOutType> StageUb(uint32_t bytes);
    __aicore__ inline void UnpermuteBuffInit(TPipe* tPipe);
    __aicore__ inline void TopkGradBuffInit(TPipe* tPipe);
    __aicore__ inline void RestoreTokenPerExpert();
    __aicore__ inline void ResetTokenPerExpert();
    __aicore__ inline void ClearEmptyExpertGradWeights();
    __aicore__ inline void ClearGradWeightPlane(GM_ADDR base, uint64_t planeElements, uint32_t expertIdx);
    __aicore__ inline void DispatchTokensBackward(GM_ADDR dstBase, uint32_t expertIdx);
    using WavePlan = MegaMoeBF16Impl::BackwardWavePlan;
    __aicore__ inline bool UseStagedWave(uint32_t ordinal) const
    {
        return MegaMoeBF16Impl::UseBackwardStagedWave(savedGateUpMode_, n_ / 2) && params_.peerRowsGroups == 0U &&
               ordinal < splitExperts_;
    }
    __aicore__ inline bool UseRecomputeDhpRows(uint32_t ordinal) const
    {
        return ordinal < splitExperts_ && MegaMoeBF16Impl::UseRecomputeDhpRowReady(savedGateUpMode_, n_ / 2);
    }
    // For row-ready recompute, the expert counter covers Gate/Up; dHp uses per-row slots.
    __aicore__ inline __gm__ int32_t* RecomputeReady(uint32_t expert) const
    {
        return reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDHpReady) + expert * INT_CACHELINE;
    }
    // The host clears this slot for each backward. One AIV per expert publishes
    // a positive chunk size before dispatch; all three Wave stages read it.
    __aicore__ inline __gm__ int32_t* WaveChunkSlot(uint32_t expert) const
    {
        return reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDHpReady) + expert * INT_CACHELINE + 2;
    }
    __aicore__ inline void PrepareWaveChunks()
    {
        if (!UseStagedWave(0) || aivCoreIdx_ >= expertPerRank_) return;
        const MegaMoeBF16Impl::Wave::GmPeerPrefix prefix{
            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.ptrcumsumMM)};
        if (dynamicReplicaSchedule_) {
            uint32_t nonempty = 0;
            int64_t cursor = 0;
            for (uint32_t expert = 0; expert < expertPerRank_; ++expert) {
                const int64_t rows = NextPhysicalRows(expert, cursor);
                if (rows <= 0) continue;
                if (expert % blockAivNum_ == aivCoreIdx_ && UseStagedWave(nonempty)) {
                    const WavePlan plan(rows, n_ / 2, blockNum_, 0, 0);
                    AtomicAdd(WaveChunkSlot(expert),
                              static_cast<int32_t>(plan.SelectChunkTiles(prefix, worldSize_, expertPerRank_, expert,
                                                                         params_.tilingData->dispatchRanksPerNode)));
                }
                ++nonempty;
            }
            return;
        }
        uint32_t nonempty = 0;
        for (uint32_t visit = 0; visit < ExpertVisits(); ++visit) {
            uint32_t expert;
            if (!SelectExpert(visit, expert)) continue;
            int64_t base;
            const int64_t rows = ExpertRows(expert, base);
            if (rows <= 0) continue;
            if (expert % blockAivNum_ == aivCoreIdx_ && UseStagedWave(nonempty)) {
                const WavePlan plan(rows, n_ / 2, blockNum_, 0, 0);
                AtomicAdd(WaveChunkSlot(expert),
                          static_cast<int32_t>(plan.SelectChunkTiles(prefix, worldSize_, expertPerRank_, expert,
                                                                     params_.tilingData->dispatchRanksPerNode)));
            }
            ++nonempty;
        }
    }
    __aicore__ inline WavePlan MakeWavePlan(uint32_t expert, uint32_t rows, uint32_t precedingTiles) const
    {
        const MegaMoeBF16Impl::Wave::GmPeerPrefix prefix{
            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.ptrcumsumMM)};
        const uint32_t selfBegin = rankId_ ? prefix.Get((rankId_ - 1) * expertPerRank_ + expert) : 0;
        int32_t chunk;
        do {
            chunk = ReadGmByPassDCache(WaveChunkSlot(expert));
        } while (chunk == 0);
        DataSyncBarrier<MemDsbT::ALL>();
        return WavePlan(rows, n_ / 2, blockNum_, selfBegin, precedingTiles, static_cast<uint32_t>(chunk),
                        MegaMoeTransport::SparseQpLanes(params_.tilingData->udmaStages) > 0U &&
                            (params_.tilingData->udmaStages & MegaMoeTransport::BackwardDispatch) != 0U &&
                            MegaMoeUdmaPlan::SparseActive(blockNum_,
                                                          MegaMoeTransport::SparseQpLanes(params_.tilingData->udmaStages)));
    }
    __aicore__ inline void DispatchStagedBackward(GM_ADDR dstBase, uint32_t expert, const WavePlan& plan);
    template <class Prefix>
    __aicore__ inline void DispatchWaveTokensBackward(GM_ADDR dstBase, uint32_t expertIdx, const Prefix& prefix);
    __aicore__ inline void CopyDispatchedGradRows(GlobalTensor<QuantOutType> dst, uint32_t source, uint32_t sourceRow,
                                                  uint32_t rows, int32_t& ping,
                                                  MegaMoeTransport::Stage stage = MegaMoeTransport::BackwardDispatch,
                                                  ForwardCombinePendingPeers* pending = nullptr);
    __aicore__ inline bool UpdateGroupParams(uint32_t expertIdx);
    __aicore__ inline bool UseDxRing() const
    {
        // Saved modes always use 256x256 WideM GMM1GradCombineGM with 1-expert
        // staggered doReleased (halving W1 HBM reads and avoiding AIV0 UB contention).
        return false;
    }

    __aicore__ inline __gm__ int32_t* DynamicOrderSlot(uint32_t visit) const
    {
        return reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrDynamicSchedule) + visit * INT_CACHELINE;
    }
    __aicore__ inline __gm__ int32_t* W2StepSlot(uint32_t visit) const
    {
        return reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrDynamicSchedule) + (64U + visit) * INT_CACHELINE;
    }
    __aicore__ inline __gm__ int32_t* AicDoneSlot() const
    {
        return reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrDynamicSchedule) + 128U * INT_CACHELINE;
    }

    __aicore__ inline uint32_t BackwardReplicaWeightWorkers() const
    {
        // On BF16 saved modes, P2 MTE RestoreReplicas(kW1Only) (2x56 KiB ping-pong on AIV0)
        // hides cleanly behind compute-bound GMM2DW + early dW1 without contending with P1
        // HBM-bound SwiGLU. Keep the UDMA helper available for future multi-node tuning.
        return 0U;
    }

    // Build dynamic ready-expert schedule (for saved modes: runtime-decided by AIV0 core 0
    // based on actual W2 readiness and live AIC watermark, zero hardcoded BW constants)
    // or fallback static 3-bucket schedule (for save=none).
    __aicore__ inline void InitStaggeredReplicaSchedule()
    {
        staggeredReplicaSchedule_ = false;
        dynamicReplicaSchedule_ = false;
        usePerExpertBorrow_ = false;
        scheduledCount_ = 0;
        shimEnd_ = 0;
        if (w2PreRestored_ || params_.tilingData->restoreReplicasInKernel == 0U ||
            bwWs_.ptrRestoreReady == nullptr || gradients_.map == nullptr || expertPerRank_ > 64U) {
            return;
        }
        if (bwWs_.ptrDynamicSchedule != nullptr && savedGateUpMode_ != MegaMoeBF16Impl::kSaveNone) {
            uint32_t count = 0;
            int64_t cursor = 0;
            for (uint32_t e = 0U; e < expertPerRank_; ++e) {
                if (NextPhysicalRows(e, cursor) > 0) {
                    scheduleOrder_[count++] = 0xFF;
                }
            }
            scheduledCount_ = count;
            staggeredReplicaSchedule_ = true;
            dynamicReplicaSchedule_ = true;
            usePerExpertBorrow_ = true;
            return;
        }
        bool used[64] = {};
        uint32_t count = 0;
        int64_t shimRows = 0;
        constexpr uint32_t kMaxShimExperts = 3U;
        constexpr int64_t kShimMinRows = 10240;
        // Bucket 0: non-empty home experts (preferring non-SharedHome first) as a compute shim to hide W2 fetch.
        for (uint32_t pass = 0U; pass < 2U && count < kMaxShimExperts && shimRows < kShimMinRows; ++pass) {
            for (uint32_t e = 0U; e < gradients_.home && e < expertPerRank_; ++e) {
                if (used[e]) continue;
                const bool sharedHome = gradients_.SharedHome(e);
                if ((pass == 0U && sharedHome) || (pass == 1U && !sharedHome)) continue;
                int64_t base = 0;
                const int64_t rows = ExpertRows(e, base);
                if (rows <= 0) continue;
                scheduleOrder_[count++] = static_cast<uint8_t>(e);
                used[e] = true;
                shimRows += rows;
                if (count >= kMaxShimExperts || shimRows >= kShimMinRows) break;
            }
        }
        shimEnd_ = count;
        // Bucket 1: replica + remaining SharedHome experts (prioritized for early P2 dW2/dW1 -> remote grad_reduce).
        for (uint32_t e = 0U; e < expertPerRank_; ++e) {
            if (used[e]) continue;
            if (e >= gradients_.home || gradients_.SharedHome(e)) {
                scheduleOrder_[count++] = static_cast<uint8_t>(e);
                used[e] = true;
            }
        }
        // Bucket 2: remaining home experts (hide owner remote grad_reduce in P2/P3).
        for (uint32_t e = 0U; e < expertPerRank_; ++e) {
            if (used[e]) continue;
            scheduleOrder_[count++] = static_cast<uint8_t>(e);
            used[e] = true;
        }
        scheduledCount_ = count;
        staggeredReplicaSchedule_ = true;
    }

    // Visit experts with remote gradient contributors first. The packed input,
    // scratch and peer-window rows are always addressed in physical slot order.
    __aicore__ inline uint32_t ExpertVisits() const
    {
        if (staggeredReplicaSchedule_) return scheduledCount_;
        return prioritizeReplicas_ ? 2 * expertPerRank_ : expertPerRank_;
    }

    __aicore__ inline bool SelectExpert(uint32_t visit, uint32_t& expert) const
    {
        if (staggeredReplicaSchedule_) {
            if (visit >= scheduledCount_) return false;
            if (dynamicReplicaSchedule_ && scheduleOrder_[visit] == 0xFF) {
                int32_t encoded = 0;
                do {
                    encoded = ReadGmByPassDCache(DynamicOrderSlot(visit));
                } while (encoded == 0);
                DataSyncBarrier<MemDsbT::ALL>();
                scheduleOrder_[visit] = static_cast<uint8_t>(encoded - 1);
            }
            expert = scheduleOrder_[visit];
            return true;
        }
        expert = visit < expertPerRank_ ? visit : visit - expertPerRank_;
        if (!prioritizeReplicas_) return true;
        const bool distributed = expert >= gradients_.home || gradients_.SharedHome(expert);
        return distributed == (visit < expertPerRank_);
    }

    // Only for full, ascending scans of physical slots. Duplicating the prefix
    // walk here used to cost n*(n+1)/2 GM reads per worker. Reordered visits
    // must still use ExpertRows to recover the physical base independently.
    __aicore__ inline int64_t NextPhysicalRows(uint32_t expert, int64_t& cursor) const
    {
        const int64_t rows = groupList_.GetValue(expert);
        const int64_t available = static_cast<int64_t>(maxOutputSize_) - cursor;
        cursor += rows;
        return rows < available ? rows : available;
    }

    __aicore__ inline int64_t ExpertRows(uint32_t expert, int64_t& base) const
    {
        base = 0;
        // Plan::BF16 always supplies counts (groupListType=1), never cumulative ends.
        for (uint32_t e = 0; e < expert; ++e) base += groupList_.GetValue(e);
        const int64_t rows = groupList_.GetValue(expert);
        const int64_t available = static_cast<int64_t>(maxOutputSize_) - base;
        return rows < available ? rows : available;
    }

    __aicore__ inline bool UpdateScheduledExpert(uint32_t visit, uint32_t& expert)
    {
        if (!SelectExpert(visit, expert)) return false;
        if (!prioritizeReplicas_ && !staggeredReplicaSchedule_) return UpdateGroupParams(expert);
        const int64_t rows = ExpertRows(expert, cumMRows_);
        Get<M_VALUE>(problemShape_) = rows;
        return rows > 0;
    }

    __aicore__ inline void UpdateGlobalBuffer(Bf16GMMAddrInfo& gmmAddrInfo, uint32_t phase, uint32_t expertIdx,
                                              int64_t rowBase = -1);
    template <bool HasDropped = false>
    __aicore__ inline void UnpermuteBackward(bool aiv0Only = false);
    __aicore__ inline void ReduceDpPartialBatch(uint16_t batchRows, uint16_t partialTiles, uint16_t partialStride);
    __aicore__ inline void ReduceAndRouteTopkGrad(bool aiv0Only = false);
    __aicore__ inline void CopyTopkGradBatch(uint64_t packedRow, uint64_t remoteRow, uint32_t rank, uint32_t rows,
                                             uint32_t partialTiles, uint32_t partialStride, uint32_t expert,
                                             uint32_t expertRow);
    template <bool HasDropped = false>
    __aicore__ inline void UnpermuteTopkGrad(bool aiv0Only = false);
    __aicore__ inline void CrossRankSyncInWorldSize();
    __aicore__ inline void PublishDy();

    template <bool TransW>
    __aicore__ inline void GMM1RecomputePhase();
    template <bool TransW, bool GmOutput>
    __aicore__ inline void GMM2GradPhase();
    template <bool TransW, bool ExpertReady>
    __aicore__ inline void GMM1GradPhase();
    template <bool TransW>
    __aicore__ inline void GMM1GradReuseDOPhase();
    template <bool TransW>
    __aicore__ inline void GMM1DWPhase();
    template <bool TransW>
    __aicore__ inline void GMM2DWPhase();

    __aicore__ inline int64_t TokenPerExpertLayout(int64_t dim0, int64_t dim1, int64_t dim2)
    {
        return dim0 * perRankStridesInTokenPerExpert_ + dim1 * expertPerRank_ + dim2;
    }

    // P1/P2 own three work tiles at UB offset zero. P0 reuses the disjoint
    // staging region above them, sequentially on each AIV.
    static constexpr uint32_t BW_TILE_BYTES =
        MegaMoeBF16BackwardCatlassImpl::L1_TILE_M * MegaMoeBF16BackwardCatlassImpl::L1_TILE_N * sizeof(bfloat16_t);
    static constexpr uint32_t BW_STAGE_BASE_BYTES = 3 * BW_TILE_BYTES;
    static constexpr uint32_t BW_GRAD_WEIGHT_ZERO_CHUNK_BYTES =
        MegaMoeBF16Impl::ForwardDispatchUbLayout::kCountResetChunkBytes;
    static_assert(BW_STAGE_BASE_BYTES + BW_GRAD_WEIGHT_ZERO_CHUNK_BYTES <=
                      MegaMoeBF16BackwardCatlassImpl::ArchTag::UB_SIZE,
                  "the static staging window must hold the gradient-zero tile");

    TBuf<> DataResBuf_;
    TBuf<> DataResFp32Buf_;
    TBuf<> TopkGradRouteBuf_;
    TBuf<> TopkGradPartialBuf_;
    TBuf<> TopkGradPeerPrefixBuf_;

    __gm__ Mc2Aclnn::Bf16MoeContext* mc2Context_{nullptr};
    Bf16Params params_{};
    MegaMoeTrainTimerDevice* timer_ = nullptr;
    BackwardSavedStateInfo savedState_{};
    BackwardWorkspaceInfo bwWs_{};
    uint32_t splitExperts_ = 0;
    TupleShape problemShape_{};
    using BlockEpilogue =
        MegaMoeBF16Impl::BlockEpilogueSwigluBackwardBF16<MegaMoeBF16BackwardCatlassImpl::L1TileShape, TopkWeightT>;
    BlockEpilogue epilogueOp_;

    GlobalTensor<int32_t> tokenPerExpertWin_;
    GlobalTensor<int32_t> cumsumInWorkSpace_;
    GlobalTensor<int32_t> preSumBeforeRankWorkSpace_;
    GlobalTensor<int32_t> groupList_;
    GlobalTensor<int32_t> savedTokenPerExpert_;
    __gm__ int32_t* bwFlagDispatch_{nullptr};
    __gm__ int32_t* bwFlagAiv1Ready_{nullptr};
    __gm__ int32_t* bwFlagHDone_{nullptr};

    uint32_t m_ = 0;
    uint32_t k_ = 0;
    uint32_t n_ = 0;
    uint32_t topK_ = 0;
    uint32_t rankId_ = 0;
    uint32_t worldSize_ = 0;
    uint32_t expertPerRank_ = 0;
#ifdef DEEPEP_MEGAMOE_BF16_DEV
    static constexpr uint32_t savedGateUpMode_ = MegaMoeBF16Impl::kSaveBf16;
    __aicore__ inline bool TransposedWeights() const { return true; }
#else
    uint32_t savedGateUpMode_ = MegaMoeBF16Impl::kSaveNone;
    __aicore__ inline bool TransposedWeights() const { return params_.tilingData->transW; }
#endif
    uint64_t maxOutputSize_ = 0;
    uint32_t dispatchBlockNumPerEP_ = 0;
    int32_t perRankStridesInTokenPerExpert_ = 0;
    uint32_t blockNum_ = GetBlockNum();
    uint32_t blockAivNum_ = GetBlockNum() * 2;
    uint32_t blockIdx_ = GetBlockIdx() / GetTaskRation();
    uint32_t aivCoreIdx_ = GetBlockIdx();
    uint32_t subBlockIdx_ = GetSubBlockIdx();
    int32_t dispatchCopyElementsPerPing_ = 0;
    int32_t vecSetSyncCom_ = 0;
    uint16_t gmm2PingPongIdx_ = 0;
    uint32_t borrowedDw2Tiles_ = 0;
    uint32_t borrowedDw2PerExpert_[64] = {};
    static constexpr uint32_t kTailExperts = 64;
    uint32_t dwStarts_[kTailExperts] = {};
    bool balancedDw_ = false;

    __aicore__ inline uint32_t Dw2Start(uint32_t expert) const
    {
        return balancedDw_ ? dwStarts_[expert] >> 8U : (expert * 16U) % blockNum_;
    }

    __aicore__ inline void PlanReplicaTails()
    {
        if (!dynamicReplicaSchedule_ || savedGateUpMode_ != MegaMoeBF16Impl::kSaveBf16 ||
            expertPerRank_ > kTailExperts || blockNum_ > 256U) return;
        const MegaMoeBF16Impl::Dw2TilePlan dw2(k_, n_ / 2U);
        const uint32_t dw1 = ((n_ + 255U) / 256U) * ((k_ + 255U) / 256U);
        uint32_t length[kTailExperts] = {};
        int64_t cursor = 0;
        for (uint32_t e = 0; e < expertPerRank_; ++e) {
            const int64_t rows = NextPhysicalRows(e, cursor);
            length[e] = rows > 0 ? static_cast<uint32_t>((rows + 255) / 256) : 0U;
        }
        for (uint32_t e = 0; e < expertPerRank_; ++e) {
            dwStarts_[e] = MegaMoeBF16Impl::WeightTailStarts(length, expertPerRank_, e, dw1, dw2.total, blockNum_);
        }
        balancedDw_ = true;
    }


    // With full-K ownership an expert contributes two uniform dW1 tiles
    // and one dW2 tile to each core. Only 8 and 4 extra tiles need planning.
    // All AICs derive the same plan from immutable packed lengths. No atomics.
    __aicore__ inline void PlanDw()
    {
        uint32_t cost[16] = {}, loads[8] = {}, second[8] = {};
        int64_t rowCursor = 0;
        for (uint32_t e = 0; e < 16; ++e) {
            const int64_t rows = NextPhysicalRows(e, rowCursor);
            cost[e] = rows > 0 ? static_cast<uint32_t>((rows + 255) / 256) : 0U;
        }
        for (uint32_t round = 0; round < 16; ++round) {
            uint32_t e = 0;
            for (uint32_t s = 1; s < 16; ++s) if (cost[s] > cost[e]) e = s;
            if (!cost[e]) break;
            uint32_t g = 0;
            for (uint32_t j = 2; j < 8; j += 2) {
                const uint32_t a = loads[j] > loads[j+1] ? loads[j] : loads[j+1];
                const uint32_t b = loads[g] > loads[g+1] ? loads[g] : loads[g+1];
                if (a < b || (a == b && loads[j]+loads[j+1] < loads[g]+loads[g+1])) g = j;
            }
            loads[g] += cost[e];
            loads[g+1] += cost[e];
            uint32_t h = 0;
            for (uint32_t j = 1; j < 8; ++j)
                if (loads[j] < loads[h] || (loads[j] == loads[h] && second[j] < second[h])) h = j;
            loads[h] += cost[e];
            second[h] += cost[e];
            dwStarts_[e] = (g * 4U) | ((h * 4U) << 8U);
            cost[e] = 0;
        }
        balancedDw_ = true;
    }
    int32_t epilogueDw1Expert_ = -1;
    int64_t cumMRows_ = 0;
    MegaMoeBalance::GradientTiles gradients_{};
    // Once dispatch has drained, both vector partners can process disjoint
    // whole-row batches of a replica. Never split the reduction inside a row.
    __aicore__ inline bool PairedReplicaRows(uint32_t expert) const
    {
        return dynamicReplicaSchedule_ && expert >= gradients_.home &&
               savedGateUpMode_ == MegaMoeBF16Impl::kSaveBf16 &&
               MegaMoeBF16Impl::UseWholeRowTopkGrad(savedGateUpMode_, n_ / 2);
    }

    bool prioritizeReplicas_ = false;
    bool w2PreRestored_ = false;
    bool w1PreRestored_ = false;
    bool staggeredReplicaSchedule_ = false;
    bool dynamicReplicaSchedule_ = false;
    bool usePerExpertBorrow_ = false;
    uint32_t bwdUdmaWorkers_ = 0U;
    uint32_t scheduledCount_ = 0;
    uint32_t shimEnd_ = 0;
    mutable uint8_t scheduleOrder_[64] = {};
    GM_ADDR gradWeight1GmAddr_{nullptr};
    GM_ADDR gradWeight2GmAddr_{nullptr};
    GM_ADDR gradTopkWeightsGmAddr_{nullptr};
};

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::Init(GM_ADDR context, GM_ADDR gradY, GM_ADDR topkWeights,
                                                              GM_ADDR weight1, GM_ADDR weight2, GM_ADDR gradX,
                                                              GM_ADDR gradTopkWeights, GM_ADDR gradWeight1,
                                                              GM_ADDR gradWeight2, GM_ADDR trainingSavedState,
                                                              GM_ADDR dispatchOutput, GM_ADDR backwardWorkspace,
                                                              MegaMoeBf16TilingData* tilingData)
{
    splitExperts_ = tilingData->backwardSplitExperts;
    m_ = tilingData->m;
    k_ = tilingData->k;
    n_ = tilingData->n;
    topK_ = tilingData->topK;
    worldSize_ = tilingData->epWorldSize;
    expertPerRank_ = tilingData->expertPerRank;
    dispatchBlockNumPerEP_ = tilingData->blockNumPerEP;
    maxOutputSize_ = tilingData->maxOutputSize;
    rankId_ = tilingData->rankId;
#ifndef DEEPEP_MEGAMOE_BF16_DEV
    savedGateUpMode_ = tilingData->savedGateUpMode;
#endif

    mc2Context_ = reinterpret_cast<__gm__ Mc2Aclnn::Bf16MoeContext*>(context);
    for (int i = 0; i < worldSize_; i++) {
        bf16WinRankAddr[i] = (GM_ADDR)mc2Context_->epHcclBuffer[i];
    }

    params_.aGmAddr = gradY;
    params_.bGmAddr = weight1;
    params_.b2GmAddr = weight2;
    params_.probsGmAddr = topkWeights;
    params_.y2GmAddr = gradX;
    savedState_ = BackwardSavedStateInfo(trainingSavedState, dispatchOutput, tilingData);
    params_.workspaceInfo = savedState_;
    params_.peermemInfo = Bf16PeermemInfo(bf16WinRankAddr[rankId_], tilingData, true);
    params_.tilingData = tilingData;
    params_.peerRowsGroups = 0;
    gradWeight1GmAddr_ = gradWeight1;
    gradWeight2GmAddr_ = gradWeight2;
    gradTopkWeightsGmAddr_ = gradTopkWeights;
    bwWs_ = BackwardWorkspaceInfo(backwardWorkspace, tilingData, splitExperts_);
    bwFlagDispatch_ = (__gm__ int32_t*)bwWs_.ptrBwFlagDispatchToGmm2Grad;
    bwFlagAiv1Ready_ = (__gm__ int32_t*)bwWs_.ptrBwFlagAiv1Ready;
    bwFlagHDone_ = (__gm__ int32_t*)bwWs_.ptrBwFlagHDone;

    perRankStridesInTokenPerExpert_ =
        Ops::Base::CeilAlign(static_cast<uint32_t>(worldSize_ * expertPerRank_), static_cast<uint32_t>(ALIGN_128));
    tokenPerExpertWin_.SetGlobalBuffer((__gm__ int32_t*)params_.peermemInfo.ptrTokenPerExpert);
    cumsumInWorkSpace_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.ptrcumsumMM));
    preSumBeforeRankWorkSpace_.SetGlobalBuffer((__gm__ int32_t*)params_.workspaceInfo.ptrSumBeforeRank);
    groupList_ = cumsumInWorkSpace_[(worldSize_ - 1) * expertPerRank_];
    savedTokenPerExpert_.SetGlobalBuffer((__gm__ int32_t*)savedState_.ptrSavedTokenPerExpert);

    GM_ADDR gatePlane =
        (savedGateUpMode_ == MegaMoeBF16Impl::kSaveNone) ? bwWs_.ptrRecomputeGate : savedState_.ptrSavedGate;
    GM_ADDR upPlane = (savedGateUpMode_ == MegaMoeBF16Impl::kSaveNone) ? bwWs_.ptrRecomputeUp : savedState_.ptrSavedUp;
    epilogueOp_.Init({gatePlane, upPlane, savedState_.ptrSavedGateScale, savedState_.ptrSavedUpScale,
                      savedState_.ptrSavedGateHigh, savedState_.ptrSavedUpLow, savedState_.ptrSavedUpHigh,
                      bwWs_.ptrGradZ, bwWs_.ptrHp, bwWs_.ptrDpProducts, params_.workspaceInfo.ptrDispatchedTopkWeights,
                      0, 0, tilingData->swigluLimit, savedGateUpMode_, bwWs_.ptrWideDp, tilingData->kimiSiTU != 0U});
    epilogueOp_.UpdateNextProblem({0, n_, 0, 0});
}

// Fixed-position P0 staging window at the top of UB, above the P1/P2 tile
// region [0, BW_STAGE_BASE_BYTES). P0-A gather, count restore and P0-B
// dispatch run sequentially on each lane and share this region.
// Saved Wave consumes dO by canonical M block. Other dHp paths wait for the expert.
// Raw fixed-position binding, same pattern as the epilogue's own tile
// members (VECIN raw tiles at fixed byte offsets, fed by plain DataCopy in
// both directions).  The return type spells bfloat16_t, NOT the class alias
// QuantOutType: in an out-of-line member definition the return type sits
// before the qualified MegaMoeBF16Backward<TopkWeightT>:: name, where class-scope names
// are not visible yet (parameters and the body are fine).
template <typename TopkWeightT>
__aicore__ inline AscendC::LocalTensor<bfloat16_t> MegaMoeBF16Backward<TopkWeightT>::StageUb(uint32_t bytes)
{
    return AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECIN, BW_STAGE_BASE_BYTES, bytes / sizeof(bfloat16_t));
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::InitStageLayout()
{
    constexpr uint32_t available = MegaMoeBF16BackwardCatlassImpl::ArchTag::UB_SIZE - BW_STAGE_BASE_BYTES;
    constexpr uint32_t indexBytes = Bf16Route::kIndexBatch * sizeof(int32_t);
    constexpr uint32_t cols = (available - indexBytes) / (2U * sizeof(QuantOutType)) / 32U * 32U;
    static_assert(cols > 0 && available >= MegaMoeImpl::kCopyBufferBytes);
    dispatchCopyElementsPerPing_ = k_ < cols ? k_ : cols;
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::UnpermuteBuffInit(TPipe* tPipe)
{
    uint32_t unpermuteBufAlign = Ops::Base::CeilAlign(
        static_cast<uint32_t>(UNPERMUTE_LIST_NUM * k_ * sizeof(bfloat16_t)), static_cast<uint32_t>(ALIGN_32));
    const uint32_t extraRowBytes = params_.tilingData->doubleBufferDxUnpermute
                                       ? Ops::Base::CeilAlign(k_ * uint32_t(sizeof(bfloat16_t)), uint32_t(ALIGN_32))
                                       : 0U;
    tPipe->InitBuffer(DataResBuf_, unpermuteBufAlign + extraRowBytes);
    tPipe->InitBuffer(DataResFp32Buf_, unpermuteBufAlign * 2);
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::TopkGradBuffInit(TPipe* tPipe)
{
    tPipe->InitBuffer(TopkGradRouteBuf_,
                      Ops::Base::CeilAlign(BW_TOPK_ROUTE_BATCH_ROWS * static_cast<uint32_t>(sizeof(TopkWeightT)),
                                           static_cast<uint32_t>(ALIGN_32)));
    tPipe->InitBuffer(TopkGradPartialBuf_, BW_TOPK_PARTIAL_UB_BYTES);
    const uint32_t prefixBytes = worldSize_ * expertPerRank_ * sizeof(int32_t);
    tPipe->InitBuffer(TopkGradPeerPrefixBuf_, Ops::Base::CeilAlign(prefixBytes, static_cast<uint32_t>(ALIGN_32)));
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::RestoreTokenPerExpert()
{
    MegaMoeTrainTimerFixedScope timerStage(timer_, MegaMoeTrainTimer::AIV_BW_RESTORE_TABLE);
    int32_t perRank = static_cast<int32_t>(perRankStridesInTokenPerExpert_);
    LocalTensor<int32_t> tmpBuffer = StageUb(perRank * sizeof(int32_t)).template ReinterpretCast<int32_t>();
    // P0 has no TPipe; SyncFunc would access an invalid pipe. Use explicit events.
    for (int32_t sourceRank = static_cast<int32_t>(aivCoreIdx_); sourceRank < static_cast<int32_t>(worldSize_);
         sourceRank += static_cast<int32_t>(blockAivNum_)) {
        DataCopy(tmpBuffer, savedTokenPerExpert_[sourceRank * perRank], perRank);
        SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(tokenPerExpertWin_[sourceRank * perRank], tmpBuffer, perRank);
        SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::ResetTokenPerExpert()
{
    MegaMoeTrainTimerFixedScope timerReset(timer_, MegaMoeTrainTimer::AIV_RESET);
    // Restored counts must be cleared before the next forward's atomic count exchange.
    if (aivCoreIdx_ != blockAivNum_ - 1) {
        return;
    }
    const uint64_t countElements =
        static_cast<uint64_t>(worldSize_) * static_cast<uint32_t>(perRankStridesInTokenPerExpert_);
    constexpr uint32_t chunkElements =
        MegaMoeBF16Impl::ForwardDispatchUbLayout::kCountResetChunkBytes / sizeof(int32_t);
    const uint32_t zeroElements = countElements < chunkElements ? static_cast<uint32_t>(countElements) : chunkElements;
    // The P6 pipe is destroyed; pair events without fetching a TPipe event.
    SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    LocalTensor<int32_t> tmp{AscendC::TPosition::VECIN, 0, zeroElements};
    Duplicate(tmp, 0, zeroElements);
    SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    for (uint64_t offset = 0; offset < countElements; offset += chunkElements) {
        const uint32_t elements =
            countElements - offset < chunkElements ? static_cast<uint32_t>(countElements - offset) : chunkElements;
        DataCopy(tokenPerExpertWin_[offset], tmp, elements);
    }
    SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::CopyDispatchedGradRows(GlobalTensor<QuantOutType> dst,
                                                                                uint32_t source, uint32_t sourceRow,
                                                                                uint32_t rows, int32_t& ping,
                                                                                MegaMoeTransport::Stage stage,
                                                                                ForwardCombinePendingPeers* pending)
{
    const auto& peer = params_.peermemInfo;
    const auto sourceWindow = bf16WinRankAddr[source];
    GlobalTensor<int32_t> routeIds;
    routeIds.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sourceWindow + (peer.routeIndices - peer.ptrBase)) +
                             sourceRow);
    const auto relay = Hy4Relay::MakeLayout(params_.tilingData->hy4RelayBase, rankId_, worldSize_,
                                           params_.tilingData->dispatchRanksPerNode);
    const bool dy = stage == MegaMoeTransport::BackwardDispatch;
    const bool via = Hy4Pipe() && !dy && relay.Remote(source);
    const uint64_t fieldBytes = uint64_t(m_) * k_ * sizeof(bfloat16_t);
    const uint32_t inputPeer = via ? relay.Proxy(source) : source;
    const uint64_t payload = via ? relay.Offset(source, fieldBytes)
                                 : peer.payloadOffset + ((Hy4Pipe() && dy) ? fieldBytes : 0ULL);
    const uint32_t cols = dispatchCopyElementsPerPing_;
    const uint32_t ringBytes = 2U * cols * sizeof(QuantOutType);
    auto slots = StageUb(ringBytes);
    LocalTensor<int32_t> indices{TPosition::VECIN, BW_STAGE_BASE_BYTES + ringBytes, Bf16Route::kIndexBatch};
#ifdef DEEPEP_MEGAMOE_UDMA
    const uint32_t sparseLanes = MegaMoeTransport::SparseQpLanes(params_.tilingData->udmaStages);
    if (MegaMoeUdmaPlan::UseUdmaForPeer(rankId_, inputPeer, worldSize_, params_.tilingData->dispatchRanksPerNode,
                                        sparseLanes) &&
        (params_.tilingData->udmaStages & stage)) {
        auto* target = reinterpret_cast<GM_ADDR>(const_cast<__gm__ QuantOutType*>(dst.GetPhyAddr()));
        auto* src = peer.ptrBase + payload;
        const auto qp = TrainingUdmaQueueForOwner(blockIdx_, rankId_, worldSize_,
                                                  params_.tilingData->dispatchRanksPerNode, blockNum_);
        const uint32_t rowBytes = k_ * sizeof(QuantOutType);
        if (Hy4Pipe()) {
            // Separate scratch beyond both MTE slots and the index batch.
            constexpr uint32_t ub = BW_STAGE_BASE_BYTES + 4U * 1536U;
            static_assert(Bf16Route::kIndexBatch * sizeof(int32_t) <= 256U);
            static_assert(ub + 2304U <= 248U * 1024U);
            static_assert(ub + 2304U <= MegaMoeBF16BackwardCatlassImpl::ArchTag::UB_SIZE);
            LocalTensor<uint8_t> wqe{TPosition::VECIN, ub + 256U, 2048U};
            auto* work = reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr());
            Bf16Route::ForEachSourceBatch(routeIds, indices, rows, [&](uint32_t first, uint32_t count) __aicore__ {
                Hy4Relay::GetBatch(target + uint64_t(first) * rowBytes, src, count, rowBytes, inputPeer, qp, work, via,
                    [&](uint32_t j) __aicore__ { return uint32_t(indices.GetValue(j)) / topK_; });
                if ((first + count) % 256U == 0U || first + count == rows) aclshmemx_udma_qp_quiet(inputPeer, qp);
            });
            return;
        }
        // The remote path borrows the two MTE slots only after any prior local transfer has drained.
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        static_assert(BW_STAGE_BASE_BYTES + 8U * 64U + Bf16Route::kIndexBatch * sizeof(int32_t) <=
                      MegaMoeBF16BackwardCatlassImpl::ArchTag::UB_SIZE);
        LocalTensor<uint8_t> scratch{TPosition::VECIN, BW_STAGE_BASE_BYTES, 8 * 64};
        LocalTensor<int32_t> routeBatch{TPosition::VECIN, BW_STAGE_BASE_BYTES + 8 * 64, Bf16Route::kIndexBatch};
        Bf16Route::ForEachSourceBatch(routeIds, routeBatch, rows, [&](uint32_t first, uint32_t count) __aicore__ {
            const auto index = [&](uint32_t row) __aicore__ -> uint32_t {
                return uint32_t(routeBatch.GetValue(row)) / topK_;
            };
            auto* wqe = reinterpret_cast<__ubuf__ uint8_t*>(scratch.GetPhyAddr());
            // VisitCanonicalPeerRows visits each source at most once per band.
            // Bound outstanding work to one index batch per peer. Each call
            // submits its WQEs before the next peer reuses the UB scratch.
            if (pending && rows <= Bf16Route::kIndexBatch) {
                MegaMoeUrma::GetIndexedRows<8, false>(
                    target + uint64_t(first) * rowBytes, src, count, rowBytes, source, qp, wqe, EVENT_ID3, index);
                pending->Mark<true>(source);
            } else {
                MegaMoeUrma::GetIndexedRows<8>(
                    target + uint64_t(first) * rowBytes, src, count, rowBytes, source, qp, wqe, EVENT_ID3, index);
            }
        });
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        return;
    }
#endif
    const auto inputWindow = via ? bf16WinRankAddr[inputPeer] : sourceWindow;
    GlobalTensor<QuantOutType> input;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ QuantOutType*>(inputWindow + payload));
    if (via) input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

    // For k=1536 UB0..192 KiB belongs to P1/P2. The 12 KiB after
    // that contains the existing pair, index batch, and UDMA WQEs.
    constexpr uint32_t tileBase=BW_STAGE_BASE_BYTES+12U*1024U;
    static_assert(tileBase+6U*2U*3072U<=248U*1024U);
    static_assert(tileBase+6U*2U*3072U<=MegaMoeBF16BackwardCatlassImpl::ArchTag::UB_SIZE);
    if (Hy4Pipe()) {

        constexpr uint32_t batch=6U;
        constexpr uint32_t width=1536U;
        constexpr uint32_t pitch=batch*width;
        LocalTensor<bfloat16_t> stash{TPosition::VECIN,tileBase,2U*pitch};
        Bf16Route::ForEachSourceBatch(routeIds, indices, rows, [&](uint32_t first,uint32_t count) __aicore__ {
            for(uint32_t i=0;i<count;i+=batch) {
                const uint32_t n=count-i < batch ? count-i : batch;
                ping ^= 1;
                auto buf=stash[uint32_t(ping)*pitch];
                const auto ev=ping ? EVENT_ID1 : EVENT_ID0;
                WaitFlag<HardEvent::MTE3_MTE2>(ev);

                const uint32_t tok0=uint32_t(indices.GetValue(i))>>4U;
                bool dense=n>1U && (uint32_t(indices.GetValue(i+n-1))>>4U)==tok0+n-1;
                if (dense) {
                    for (uint32_t j=1; j+1<n; ++j) {
                        if ((uint32_t(indices.GetValue(i+j))>>4U)!=tok0+j) {
                            dense=false; break;
                        }
                    }
                }
                if(dense) {
                    DataCopy(buf,input[uint64_t(tok0)*width],n*width);
                } else {
                for(uint32_t j=0; j<n; ++j) {
                    const uint32_t tok=uint32_t(indices.GetValue(i+j))/16U;
                    DataCopy(buf[j*width], input[uint64_t(tok)*width], width);
                }
                }
                SetFlag<HardEvent::MTE2_MTE3>(ev);
                WaitFlag<HardEvent::MTE2_MTE3>(ev);
                DataCopy(dst[uint64_t(first+i)*width],buf,n*width);
                SetFlag<HardEvent::MTE3_MTE2>(ev);
            }
        });
        return;
    }
    Bf16Route::ForEachSourceToken(routeIds, indices, rows, topK_, [&](uint32_t row, uint32_t token) __aicore__ {
        for (uint32_t col = 0; col < k_; col += cols) {
            const uint32_t count = k_ - col < cols ? k_ - col : cols;
            ping ^= 1;
            const auto event = ping ? EVENT_ID1 : EVENT_ID0;
            auto buf = slots[ping * cols];
            WaitFlag<HardEvent::MTE3_MTE2>(event);
            DataCopy(buf, input[static_cast<uint64_t>(token) * k_ + col], count);
            SetFlag<HardEvent::MTE2_MTE3>(event);
            WaitFlag<HardEvent::MTE2_MTE3>(event);
            DataCopy(dst[static_cast<uint64_t>(row) * k_ + col], buf, count);
            SetFlag<HardEvent::MTE3_MTE2>(event);
        }
    });
}

template <typename TopkWeightT>
template <class Prefix>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::DispatchWaveTokensBackward(GM_ADDR dstBase, uint32_t expertIdx,
                                                                                    const Prefix& prefix)
{
    using namespace MegaMoeBF16Impl::Wave;
    const auto info =
        DescribePeerExpert(prefix, worldSize_, expertPerRank_, expertIdx, maxOutputSize_, params_.peerRowsGroups);
    const PeerCounts<Prefix> counts{prefix, expertPerRank_, expertIdx, info.rows};
    int32_t ping = 0;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
#ifdef DEEPEP_MEGAMOE_UDMA
    const uint32_t sparseLanes = MegaMoeTransport::SparseQpLanes(params_.tilingData->udmaStages);
    const bool sparseDy = sparseLanes > 0U &&
                          (params_.tilingData->udmaStages & MegaMoeTransport::BackwardDispatch) != 0U &&
                          MegaMoeUdmaPlan::SparseActive(blockNum_, sparseLanes);
#else
    constexpr uint32_t sparseLanes = 0U;
    constexpr bool sparseDy = false;
#endif
    if (sparseDy) {
        const uint32_t rpn = params_.tilingData->dispatchRanksPerNode;
        const auto qp = TrainingUdmaQueueForOwner(blockIdx_, rankId_, worldSize_, rpn, blockNum_);
        GlobalTensor<QuantOutType> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ QuantOutType*>(dstBase));
        for (uint32_t source = 0U; source < worldSize_; ++source) {
            const uint32_t rows = counts.Get(source);
            if (!rows) continue;
            WorkRange own{};
            if (!MegaMoeUdmaPlan::UseUdmaForPeer(rankId_, source, worldSize_, rpn, sparseLanes)) {
                own = GetBalancedTokenRange(rows, blockIdx_, blockNum_);
            } else {
                uint32_t lane = 0U;
                if (MegaMoeUdmaPlan::TokenPeerLane(rankId_, source, qp, worldSize_, rpn, blockNum_, sparseLanes, lane)) {
                    own = GetBalancedTokenRange(rows, lane, sparseLanes);
                }
            }
            if (!own.count) continue;
            const uint32_t ownBegin = own.start, ownEnd = own.start + own.count;
            const uint32_t sourceBase = preSumBeforeRankWorkSpace_(source * expertPerRank_ + expertIdx);
            PeerRowCursor cursor(counts, worldSize_, rankId_, params_.peerRowsGroups, info.rows, info.firstSliceRows,
                                 0U, info.rows);
            PeerTransfer transfer{};
            while (cursor.Next(transfer)) {
                if (transfer.sourceRank != source) continue;
                const uint32_t begin = ownBegin > transfer.sourceOrdinalBegin ? ownBegin : transfer.sourceOrdinalBegin;
                const uint32_t ordinalEnd = transfer.sourceOrdinalBegin + transfer.rowCount;
                const uint32_t end = ownEnd < ordinalEnd ? ownEnd : ordinalEnd;
                if (begin < end) {
                    const uint32_t target = transfer.destinationRow + begin - transfer.sourceOrdinalBegin;
                    CopyDispatchedGradRows(output[static_cast<uint64_t>(target) * k_], source, sourceBase + begin,
                                           end - begin, ping);
                }
            }
        }
        uint32_t arrivals = 0U;
        for (uint32_t idx = blockIdx_; idx < worldSize_ * dispatchBlockNumPerEP_; idx += blockNum_) ++arrivals;
        if (arrivals) {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            AtomicAdd(bwFlagDispatch_ + expertIdx * INT_CACHELINE, static_cast<int32_t>(arrivals));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        return;
    }
    for (uint32_t idx = blockIdx_; idx < worldSize_ * dispatchBlockNumPerEP_; idx += blockNum_) {
        const uint32_t source = idx / dispatchBlockNumPerEP_;
        const uint32_t producer = idx % dispatchBlockNumPerEP_;
        const uint32_t rows = counts.Get(source);
        const uint32_t bandRows = (rows + dispatchBlockNumPerEP_ - 1U) / dispatchBlockNumPerEP_;
        const uint32_t ownBegin = producer * bandRows;
        const uint32_t ownEnd = ownBegin + bandRows < rows ? ownBegin + bandRows : rows;
        const uint32_t sourceBase = preSumBeforeRankWorkSpace_(source * expertPerRank_ + expertIdx);
        GlobalTensor<QuantOutType> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ QuantOutType*>(dstBase));
        PeerRowCursor cursor(counts, worldSize_, rankId_, params_.peerRowsGroups, info.rows, info.firstSliceRows, 0U,
                             ownBegin < ownEnd ? info.rows : 0U);
        PeerTransfer transfer{};
        while (cursor.Next(transfer)) {
            if (transfer.sourceRank != source) continue;
            const uint32_t begin = ownBegin > transfer.sourceOrdinalBegin ? ownBegin : transfer.sourceOrdinalBegin;
            const uint32_t ordinalEnd = transfer.sourceOrdinalBegin + transfer.rowCount;
            const uint32_t end = ownEnd < ordinalEnd ? ownEnd : ordinalEnd;
            if (begin < end) {
                const uint32_t target = transfer.destinationRow + begin - transfer.sourceOrdinalBegin;
                CopyDispatchedGradRows(output[static_cast<uint64_t>(target) * k_], source, sourceBase + begin,
                                       end - begin, ping);
            }
        }
        SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AtomicAdd(bwFlagDispatch_ + expertIdx * INT_CACHELINE, int32_t(1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::DispatchStagedBackward(GM_ADDR dstBase, uint32_t expert,
                                                                                const WavePlan& plan)
{
    const MegaMoeBF16Impl::Wave::GmPeerPrefix prefix{
        reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.ptrcumsumMM)};
    const RowSliceReady ready(bwWs_.ptrStagedReady, cumMRows_, expert, WavePlan::tileM);
    GlobalTensor<QuantOutType> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ QuantOutType*>(dstBase));
    int32_t ping = 0;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
#ifdef DEEPEP_MEGAMOE_UDMA
    const uint32_t sparseLanes = MegaMoeTransport::SparseQpLanes(params_.tilingData->udmaStages);
    if (plan.allOwners && sparseLanes > 0U) {
        const uint32_t rpn = params_.tilingData->dispatchRanksPerNode;
        const auto qp = TrainingUdmaQueueForOwner(blockIdx_, rankId_, worldSize_, rpn, blockNum_);
        plan.ForEachTile([&](uint32_t row, uint32_t rows) __aicore__ {
            if (timer_) {
                timer_->SetWave(plan.WaveId(row));
                timer_->SetSlice(expert, row, rows);
            }
            MegaMoeTrainTimerSpanScope span(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH);
            // Sparse peer ownership varies by tile. Publish only completed rows,
            // so a tile never waits for workers with no matching peer.
            uint32_t completedRows = 0;
            ForwardCombinePendingPeers dyPeers{};
            ForwardCombinePendingPeers* pending = &dyPeers;
            MegaMoeBF16Impl::VisitCanonicalPeerRows(
                prefix, worldSize_, expertPerRank_, expert, row, row + rows,
                [&](uint32_t peer, uint32_t ordinal, uint32_t target, uint32_t take) __aicore__ {
                    WorkRange sub{};
                    if (!MegaMoeUdmaPlan::UseUdmaForPeer(rankId_, peer, worldSize_, rpn, sparseLanes)) {
                        sub = GetBalancedTokenRange(take, blockIdx_, blockNum_);
                    } else {
                        uint32_t lane = 0U;
                        if (MegaMoeUdmaPlan::TokenPeerLane(rankId_, peer, qp, worldSize_, rpn, blockNum_,
                                                           sparseLanes, lane)) {
                            sub = GetBalancedTokenRange(take, lane, sparseLanes);
                        }
                    }
                    if (!sub.count) return;
                    completedRows += sub.count;
                    const uint32_t source = preSumBeforeRankWorkSpace_(peer * expertPerRank_ + expert);
                    CopyDispatchedGradRows(output[uint64_t(target + sub.start) * k_], peer,
                                           source + ordinal + sub.start, sub.count, ping,
                                           MegaMoeTransport::BackwardDispatch, pending);
                });
            if (!completedRows) return;
            if (!dyPeers.Empty<true>()) {
                MegaMoeUrma::DrainForwardPeers<true>(dyPeers, qp);
            }
            SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            AtomicAdd(ready.Slot(row), static_cast<int32_t>(completedRows));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        });
        if (timer_) timer_->SetWave(MegaMoeTrainTimerSchema::NO_WAVE);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        return;
    }
#endif
    plan.ForEach((blockIdx_ + expert * 7U) % blockNum_,
                 [&](uint32_t row, uint32_t rows, uint32_t member, uint32_t owners) __aicore__ {
                     const uint32_t rotated = (member + expert + plan.WaveId(row)) % owners;
                     const auto band = GetBalancedTokenRange(rows, rotated, owners);
        if (!band.count) return;
        if (timer_) {
            timer_->SetWave(plan.WaveId(row));
            timer_->SetSlice(expert, row + band.start, band.count);
        }
        MegaMoeTrainTimerSpanScope span(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH);
        ForwardCombinePendingPeers dyPeers{};
        ForwardCombinePendingPeers* pending = nullptr;
#ifdef DEEPEP_MEGAMOE_UDMA
        const auto& tiling = *params_.tilingData;
        if ((tiling.udmaStages & MegaMoeTransport::BackwardDispatch) &&
            (K3Bf16Transport(tiling) || MegaMoeBF16Impl::UseEp32Bf16BackwardBandDrain(tiling, blockNum_))) {
            pending = &dyPeers;
        }
#endif
        MegaMoeBF16Impl::VisitCanonicalPeerRows(
            prefix, worldSize_, expertPerRank_, expert, row + band.start, row + band.start + band.count,
            [&](uint32_t peer, uint32_t ordinal, uint32_t target, uint32_t take) __aicore__ {
                const uint32_t source = preSumBeforeRankWorkSpace_(peer * expertPerRank_ + expert);
                CopyDispatchedGradRows(output[uint64_t(target) * k_], peer, source + ordinal, take, ping,
                                       MegaMoeTransport::BackwardDispatch, pending);
            });
#ifdef DEEPEP_MEGAMOE_UDMA
        // Do not advertise a single row until remote GETs and local MTE writes finish.
        if (pending && !dyPeers.Empty<true>()) {
            const auto qp = TrainingUdmaQueueForOwner(blockIdx_, rankId_, worldSize_,
                                                      params_.tilingData->dispatchRanksPerNode, blockNum_);
            MegaMoeUrma::DrainForwardPeers<true>(dyPeers, qp);
        }
#endif
        SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AtomicAdd(ready.Slot(row), int32_t(1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    });
    if (timer_) timer_->SetWave(MegaMoeTrainTimerSchema::NO_WAVE);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::DispatchTokensBackward(GM_ADDR dstBase, uint32_t expertIdx)
{
    if (timer_ != nullptr) {
        timer_->SetSlice(expertIdx, 0, Get<M_VALUE>(problemShape_));
        timer_->SetTaskShape(128, 256);
    }
    MegaMoeTrainTimerSpanScope timerDispatch(timer_, MegaMoeTrainTimer::AIV_BW_DISPATCH);
    if (params_.peerRowsGroups != 0U) {
        using namespace MegaMoeBF16Impl::Wave;
        if (savedGateUpMode_ == MegaMoeBF16Impl::kSaveMxFp8) {
            // Saved MXFP8 writes dHp to GM. AIV0 can use its first tile for the
            // read-only prefix until Dispatch ends and its SwiGLU epilogue starts.
            static_assert(MegaMoeBF16Impl::kMaxTotalExperts * sizeof(int32_t) <= BW_TILE_BYTES);
            const uint32_t countElements = worldSize_ * expertPerRank_;
            LocalTensor<int32_t> prefixUb{TPosition::VECIN, 0, (countElements + 7U) / 8U * 8U};
            DataCopyPad(prefixUb, cumsumInWorkSpace_,
                        DataCopyExtParams{1U, countElements * uint32_t{sizeof(int32_t)}, 0U, 0U, 0U},
                        DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
            SetFlag<HardEvent::MTE2_S>(EVENT_ID6);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID6);
            DispatchWaveTokensBackward(dstBase, expertIdx, UbPeerPrefix{prefixUb});
        } else {
            const GmPeerPrefix prefix{reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.ptrcumsumMM)};
            DispatchWaveTokensBackward(dstBase, expertIdx, prefix);
        }
        return;
    }
    int64_t widthA = k_;
    int32_t pingpongId = 0;
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
#ifdef DEEPEP_MEGAMOE_UDMA
    const uint32_t sparseLanes = MegaMoeTransport::SparseQpLanes(params_.tilingData->udmaStages);
    if (sparseLanes > 0U && (params_.tilingData->udmaStages & MegaMoeTransport::BackwardDispatch) &&
        MegaMoeUdmaPlan::SparseActive(blockNum_, sparseLanes)) {
        const uint32_t rpn = params_.tilingData->dispatchRanksPerNode;
        const auto qp = TrainingUdmaQueueForOwner(blockIdx_, rankId_, worldSize_, rpn, blockNum_);
        for (uint32_t dstRankIdx = 0U; dstRankIdx < worldSize_; ++dstRankIdx) {
            uint32_t rowStartInDst =
                (dstRankIdx == 0 ? 0 : cumsumInWorkSpace_((dstRankIdx - 1) * expertPerRank_ + expertIdx));
            if (rowStartInDst >= maxOutputSize_) continue;
            int32_t rowsCopyCnt = tokenPerExpertWin_(TokenPerExpertLayout(dstRankIdx, rankId_, expertIdx));
            if (rowStartInDst + rowsCopyCnt > maxOutputSize_) {
                rowsCopyCnt = maxOutputSize_ - rowStartInDst;
            }
            if (rowsCopyCnt <= 0) continue;
            WorkRange sub{};
            if (!MegaMoeUdmaPlan::UseUdmaForPeer(rankId_, dstRankIdx, worldSize_, rpn, sparseLanes)) {
                sub = GetBalancedTokenRange(static_cast<uint32_t>(rowsCopyCnt), blockIdx_, blockNum_);
            } else {
                uint32_t lane = 0U;
                if (MegaMoeUdmaPlan::TokenPeerLane(rankId_, dstRankIdx, qp, worldSize_, rpn, blockNum_,
                                                   sparseLanes, lane)) {
                    sub = GetBalancedTokenRange(static_cast<uint32_t>(rowsCopyCnt), lane, sparseLanes);
                }
            }
            if (sub.count) {
                const int32_t rowSrcOffset = preSumBeforeRankWorkSpace_(dstRankIdx * expertPerRank_ + expertIdx);
                GlobalTensor<QuantOutType> aGlobalTensor;
                aGlobalTensor.SetGlobalBuffer(reinterpret_cast<__gm__ QuantOutType*>(dstBase));
                CopyDispatchedGradRows(aGlobalTensor[static_cast<int64_t>(rowStartInDst + sub.start) * widthA],
                                       dstRankIdx, rowSrcOffset + static_cast<int32_t>(sub.start), sub.count,
                                       pingpongId);
            }
        }
        uint32_t arrivals = 0U;
        for (uint32_t idx = blockIdx_; idx < worldSize_ * dispatchBlockNumPerEP_; idx += blockNum_) ++arrivals;
        if (arrivals) {
            SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            AtomicAdd((__gm__ int32_t*)(bwFlagDispatch_ + expertIdx * INT_CACHELINE), static_cast<int32_t>(arrivals));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        }
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        return;
    }
#endif
    for (uint32_t idx = blockIdx_; idx < worldSize_ * dispatchBlockNumPerEP_; idx += blockNum_) {
        uint32_t dstRankIdx = idx / dispatchBlockNumPerEP_;
        uint32_t aivIdxInGroup = idx % dispatchBlockNumPerEP_;

        uint32_t rowStartInDst =
            (dstRankIdx == 0 ? 0 : cumsumInWorkSpace_((dstRankIdx - 1) * expertPerRank_ + expertIdx));
        if (rowStartInDst < maxOutputSize_) {
            int32_t rowsCopyCnt = tokenPerExpertWin_(TokenPerExpertLayout(dstRankIdx, rankId_, expertIdx));
            if (rowStartInDst + rowsCopyCnt > maxOutputSize_) {
                rowsCopyCnt = maxOutputSize_ - rowStartInDst;
            }
            // Forward saved the exclusive source offset for each local
            // expert; this offset is independent of receive-capacity clipping.
            const int32_t rowSrcOffset = preSumBeforeRankWorkSpace_(dstRankIdx * expertPerRank_ + expertIdx);
            int32_t rowsPerCore = Ops::Base::CeilDiv(rowsCopyCnt, static_cast<int32_t>(dispatchBlockNumPerEP_));
            int32_t rowDstOffsetPerCore = rowStartInDst + aivIdxInGroup * rowsPerCore;
            int32_t rowSrcOffsetPerCore = rowSrcOffset + aivIdxInGroup * rowsPerCore;
            if (rowDstOffsetPerCore + rowsPerCore > rowStartInDst + rowsCopyCnt) {
                rowsPerCore = rowStartInDst + rowsCopyCnt - rowDstOffsetPerCore;
            }
            if (rowsPerCore > 0) {
                GlobalTensor<QuantOutType> aGlobalTensor;
                int64_t gmOffsetA = rowDstOffsetPerCore * widthA;
                aGlobalTensor.SetGlobalBuffer(reinterpret_cast<__gm__ QuantOutType*>(dstBase));
                CopyDispatchedGradRows(aGlobalTensor[gmOffsetA], dstRankIdx, rowSrcOffsetPerCore, rowsPerCore,
                                       pingpongId);
            }
        }
        // Complete MTE3 payload writes before publishing readiness on PIPE_S.
        SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AtomicAdd((__gm__ int32_t*)(bwFlagDispatch_ + expertIdx * INT_CACHELINE), int32_t(1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    }
    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <typename TopkWeightT>
__aicore__ inline bool MegaMoeBF16Backward<TopkWeightT>::UpdateGroupParams(uint32_t expertIdx)
{
    const int32_t splitValue = static_cast<int32_t>(groupList_.GetValue(expertIdx));
    Get<M_VALUE>(problemShape_) = splitValue;
    if (cumMRows_ + Get<M_VALUE>(problemShape_) > maxOutputSize_) {
        Get<M_VALUE>(problemShape_) = maxOutputSize_ - cumMRows_;
    }
    if (Get<M_VALUE>(problemShape_) <= 0) {
        return false;
    }
    return true;
}

// Use aligned int32 stores; the caller supplies a zero tile with its V -> MTE3 dependency.
template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::ClearGradWeightPlane(GM_ADDR base, uint64_t planeElements,
                                                                              uint32_t expertIdx)
{
    constexpr uint64_t WORD_BYTES = sizeof(uint32_t);
    constexpr uint64_t WORDS_PER_32_BYTES = ALIGN_32 / WORD_BYTES;
    const uint64_t dwBytes = params_.tilingData->fp32WeightGrad ? sizeof(float) : sizeof(bfloat16_t);
    const uint64_t planeBytes = planeElements * dwBytes;
    const uint64_t planeWords = planeBytes / WORD_BYTES;
    const uint64_t wordsPerCoreUnaligned = (planeWords + blockAivNum_ - 1) / blockAivNum_;
    const uint64_t wordsPerCore =
        ((wordsPerCoreUnaligned + WORDS_PER_32_BYTES - 1) / WORDS_PER_32_BYTES) * WORDS_PER_32_BYTES;
    const uint64_t coreOffset = static_cast<uint64_t>(aivCoreIdx_) * wordsPerCore;
    if (coreOffset >= planeWords) {
        return;
    }
    const uint64_t remainingWords = planeWords - coreOffset;
    const uint64_t coreWords = wordsPerCore < remainingWords ? wordsPerCore : remainingWords;
    const uint64_t expertOffset = static_cast<uint64_t>(expertIdx) * planeWords;

    GlobalTensor<int32_t> zeroGm;
    zeroGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(base) + expertOffset + coreOffset, coreWords);
    LocalTensor<int32_t> zeroUb = StageUb(BW_GRAD_WEIGHT_ZERO_CHUNK_BYTES).template ReinterpretCast<int32_t>();
    constexpr uint32_t ZERO_CHUNK_WORDS = BW_GRAD_WEIGHT_ZERO_CHUNK_BYTES / sizeof(int32_t);
    for (uint64_t offset = 0; offset < coreWords; offset += ZERO_CHUNK_WORDS) {
        const uint32_t words =
            coreWords - offset < ZERO_CHUNK_WORDS ? static_cast<uint32_t>(coreWords - offset) : ZERO_CHUNK_WORDS;
        DataCopy(zeroGm[offset], zeroUb, words);
    }
}

// Non-empty experts are fully overwritten by the dW1/dW2 GEMMs. Empty experts
// do not launch either GEMM, so all AIVs cooperatively clear only those output
// planes while the AICs compute weight gradients for the non-empty experts.
// Reproduce UpdateGroupParams' maxOutputSize clamp: an expert beyond the
// receive-capacity boundary is also skipped by both GEMMs and must be zero.
template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::ClearEmptyExpertGradWeights()
{
    uint64_t consumedRows = 0;
    bool zeroUbReady = false;
    const uint64_t gradWeight1PlaneElements = static_cast<uint64_t>(n_) * k_;
    const uint64_t gradWeight2PlaneElements =
        static_cast<uint64_t>(k_) * (n_ / MegaMoeBF16BackwardCatlassImpl::SWIGLU_N_HALF);

    for (uint32_t expertIdx = 0; expertIdx < expertPerRank_; ++expertIdx) {
        const int64_t groupValue = static_cast<int32_t>(groupList_.GetValue(expertIdx));
        const int64_t routedRows = groupValue;

        uint64_t effectiveRows = 0;
        if (routedRows > 0 && consumedRows < maxOutputSize_) {
            const uint64_t availableRows = maxOutputSize_ - consumedRows;
            const uint64_t positiveRows = static_cast<uint64_t>(routedRows);
            effectiveRows = positiveRows < availableRows ? positiveRows : availableRows;
        }
        if (effectiveRows == 0) {
            // In tile mode replica slots have no output plane; a shared
            // empty home's tiles are initialized by its owner consumer.
            if (gradients_.map && (expertIdx >= gradients_.home || gradients_.SharedHome(expertIdx))) continue;
            if (!gradients_.map && params_.tilingData->homeCount > 0U && expertIdx >= params_.tilingData->homeCount)
                continue;
            if (!zeroUbReady) {
                // Reuse drained staging storage; InitGlobalMemory cannot follow TPipe allocation.
                LocalTensor<int32_t> zeroUb =
                    StageUb(BW_GRAD_WEIGHT_ZERO_CHUNK_BYTES).template ReinterpretCast<int32_t>();
                constexpr uint32_t ZERO_CHUNK_WORDS = BW_GRAD_WEIGHT_ZERO_CHUNK_BYTES / sizeof(int32_t);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
                Duplicate(zeroUb, static_cast<int32_t>(0), ZERO_CHUNK_WORDS);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
                zeroUbReady = true;
            }
            ClearGradWeightPlane(gradWeight1GmAddr_, gradWeight1PlaneElements, expertIdx);
            ClearGradWeightPlane(gradWeight2GmAddr_, gradWeight2PlaneElements, expertIdx);
        } else {
            consumedRows += effectiveRows;
        }
    }
    if (zeroUbReady) {
        // Retire zero-tile reads before P5 reuses staging storage.
        SetFlag<HardEvent::MTE3_S>(EVENT_ID7);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID7);
    }
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::UpdateGlobalBuffer(Bf16GMMAddrInfo& gmmAddrInfo,
                                                                            uint32_t phase, uint32_t expertIdx,
                                                                            int64_t rowBase)
{
    gmmAddrInfo.timer = timer_;
    const int64_t base = rowBase < 0 ? cumMRows_ : rowBase;
    const uint64_t bf16 = sizeof(bfloat16_t);
    const uint64_t dwBytes = params_.tilingData->fp32WeightGrad ? sizeof(float) : sizeof(bfloat16_t);
    gmmAddrInfo.packedPartial = false;
    const bool home = expertIdx < params_.tilingData->homeCount;
    const uint64_t weightSlot = home ? expertIdx : (expertIdx - params_.tilingData->replicaWeightOffset);
    GM_ADDR weight1 = home ? reinterpret_cast<GM_ADDR>(params_.tilingData->homeWeights[0]) : params_.bGmAddr;
    GM_ADDR weight2 = home ? reinterpret_cast<GM_ADDR>(params_.tilingData->homeWeights[1]) : params_.b2GmAddr;
    const bool phaseNeedsRestore = (phase == BW_PHASE_GMM2GRAD) ? !w2PreRestored_ : !w1PreRestored_;
    if (phaseNeedsRestore && params_.tilingData->restoreReplicasInKernel != 0U &&
        bwWs_.ptrRestoreReady != nullptr && gradients_.map != nullptr && expertIdx >= gradients_.home) {
        gmmAddrInfo.restoreReady = bwWs_.ptrRestoreReady;
        gmmAddrInfo.restoreReplicaSlot = static_cast<int32_t>(expertIdx - gradients_.home);
        gmmAddrInfo.restoreW1Panels = MegaMoeBackwardRestore::PanelCount(n_);
        gmmAddrInfo.restoreW2Panels = MegaMoeBackwardRestore::PanelCount(k_);
        gmmAddrInfo.restoreWholePlane = !TransposedWeights();
    } else {
        gmmAddrInfo.restoreReady = nullptr;
        gmmAddrInfo.restoreReplicaSlot = -1;
    }
    if (phase == BW_PHASE_RECOMPUTE) {
        gmmAddrInfo.aGlobal = params_.workspaceInfo.ptrA + base * k_ * bf16;
        gmmAddrInfo.bGlobal = weight1 + weightSlot * n_ * k_ * bf16;
    } else if (phase == BW_PHASE_GMM2GRAD) {
        gmmAddrInfo.aGlobal = bwWs_.ptrDO + base * k_ * bf16;
        gmmAddrInfo.bGlobal = weight2 + weightSlot * k_ * (n_ / 2) * bf16;
    } else if (phase == BW_PHASE_GMM1GRAD) {
        gmmAddrInfo.aGlobal = bwWs_.ptrGradZ + base * n_ * bf16;
        gmmAddrInfo.bGlobal = weight1 + weightSlot * n_ * k_ * bf16;
    } else if (phase == BW_PHASE_DW1) {
        GM_ADDR x = params_.workspaceInfo.ptrA;
        if (TransposedWeights()) {
            gmmAddrInfo.aGlobal = bwWs_.ptrGradZ + base * n_ * bf16;
            gmmAddrInfo.bGlobal = x + base * k_ * bf16;
        } else {
            gmmAddrInfo.aGlobal = x + base * k_ * bf16;
            gmmAddrInfo.bGlobal = bwWs_.ptrGradZ + base * n_ * bf16;
        }
        if (!gradients_.map || expertIdx < gradients_.home)
            gmmAddrInfo.cGlobal = gradWeight1GmAddr_ + static_cast<uint64_t>(expertIdx) * n_ * k_ * dwBytes;
    } else if (phase == BW_PHASE_DW2) {
        if (TransposedWeights()) {
            gmmAddrInfo.aGlobal = bwWs_.ptrDO + base * k_ * bf16;
            gmmAddrInfo.bGlobal = bwWs_.ptrHp + base * (n_ / 2) * bf16;
        } else {
            gmmAddrInfo.aGlobal = bwWs_.ptrHp + base * (n_ / 2) * bf16;
            gmmAddrInfo.bGlobal = bwWs_.ptrDO + base * k_ * bf16;
        }
        if (!gradients_.map || expertIdx < gradients_.home)
            gmmAddrInfo.cGlobal = gradWeight2GmAddr_ + static_cast<uint64_t>(expertIdx) * k_ * (n_ / 2) * dwBytes;
    }
    if (gradients_.map && (phase == BW_PHASE_DW1 || phase == BW_PHASE_DW2)) {
        const uint32_t matrix = phase == BW_PHASE_DW2 ? 1 : 0;
        if (expertIdx >= gradients_.home) {
            gmmAddrInfo.cGlobal = gradients_.Partial(rankId_, expertIdx, matrix);
            gmmAddrInfo.packedPartial = gradients_.packedPartials;
        }
        if (expertIdx >= gradients_.home || gradients_.SharedHome(expertIdx)) {
            gmmAddrInfo.gradientFlags = gradients_.Flags(rankId_, expertIdx, matrix);
            gmmAddrInfo.gradientEpoch = gradients_.Epoch();
        } else {
            gmmAddrInfo.gradientFlags = nullptr;
        }
    }
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::CrossRankSyncInWorldSize()
{
    MegaMoeTrainTimerWaitScope timerWait(g_coreType == AscendC::AIV ? timer_ : nullptr,
                                         MegaMoeTrainTimer::AIV_SYNC_WAIT);
    Bf16CrossRankSyncInWorldSize(bf16WinRankAddr, params_.peermemInfo.ptrBase, MegaMoeBF16Impl::kPeerSyncCountOffset,
                                 rankId_, worldSize_, {aivCoreIdx_, blockAivNum_});
}

template <typename TopkWeightT>
template <bool TransW>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::GMM1RecomputePhase()
{
    using namespace MegaMoeBF16BackwardCatlassImpl;
    using WeightLayout = std::conditional_t<TransW, ColumnMajor, RowMajor>;
    Bf16GMMAddrInfo gmmAddrInfo{};
    uint32_t startBlockIdx = 0;
    BackwardGroupMatmulParam<RowMajor, WeightLayout, 0, true> gmm1Params;
    cumMRows_ = 0;
    // P0-C uses GEMM {m=Me, n=2F, k=K}: Xpacked @ W1.T for canonical
    // weights, or Xpacked @ W1 for transposed storage. Me is set per expert
    // by UpdateGroupParams; K=k_ and 2F=n_ are fixed here.
    Get<N_VALUE>(problemShape_) = n_;
    Get<K_VALUE>(problemShape_) = k_;
    uint32_t ordinal = 0;
    for (uint32_t visit = 0; visit < ExpertVisits(); ++visit) {
        uint32_t expertIdx;
        if (!UpdateScheduledExpert(visit, expertIdx)) {
            continue;
        }
        const int64_t expertRowBase = cumMRows_;
        if constexpr (g_coreType == AscendC::AIC) {
            if (Hy4Pipe()) {
                MegaMoeTrainTimerWaitScope wait(timer_, MegaMoeTrainTimer::AIC_SYNC_WAIT);
                // Blocked only on this expert's X and probabilities.
                while (ReadGmByPassDCache(DynamicOrderSlot(expertIdx)) < int32_t(blockAivNum_)) {}
                DataSyncBarrier<MemDsbT::ALL>();
            }
        }
        UpdateGlobalBuffer(gmmAddrInfo, BW_PHASE_RECOMPUTE, expertIdx, expertRowBase);
        const int64_t planeOffset =
            expertRowBase * (n_ / MegaMoeBF16BackwardCatlassImpl::SWIGLU_N_HALF) * sizeof(bfloat16_t);
        GroupMatmulRecompute(gmm1Params, problemShape_, gmmAddrInfo, bwWs_.ptrRecomputeGate + planeOffset,
                             bwWs_.ptrRecomputeUp + planeOffset, startBlockIdx, expertIdx);
        if constexpr (g_coreType == AscendC::AIC) {
            if (UseRecomputeDhpRows(ordinal)) {
                SetFlag<HardEvent::FIX_S>(EVENT_ID0);
                WaitFlag<HardEvent::FIX_S>(EVENT_ID0);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                AtomicAdd(RecomputeReady(expertIdx), int32_t(1));
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            }
        }
        ++ordinal;
        cumMRows_ += Get<M_VALUE>(problemShape_);
    }
}

template <typename TopkWeightT>
template <bool TransW, bool GmOutput>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::GMM2GradPhase()
{
    using namespace MegaMoeBF16BackwardCatlassImpl;
    using WeightLayout = std::conditional_t<TransW, RowMajor, ColumnMajor>;
    Bf16GMMAddrInfo gmmAddrInfo{};
    uint32_t startBlockIdx = 0;
    vecSetSyncCom_ = 0;
    uint32_t nextTargetAiv = 0;
    const int32_t dispatchTarget = static_cast<int32_t>(worldSize_ * dispatchBlockNumPerEP_);
    // GmOutput selects GM dHp for saved Gate/Up or a row-owned recompute epilogue. Otherwise the dual
    // target copier selects a paired AIV UB slot through Fixpipe subBlockId;
    // the AIC keeps one BlockMmad instance and L1/L0 event state machine.
    BackwardGroupMatmulParam<RowMajor, WeightLayout, GmOutput ? 0U : DUAL_AIV_TARGET, GmOutput, GmOutput, GmOutput> gmm2Params;
    cumMRows_ = 0;
    // P1 GEMM produces dHp, not dh: canonical dHp = dO @ W2 is
    // [Me,K] x [K,F], with GEMM N=F=n_/2 and K=k_. Transposed storage
    // uses W2.T. The epilogue forms dH=FP32(dHp)*FP32(p), then
    // rounds dGate and dUp to BF16 dZ.
    Get<N_VALUE>(problemShape_) = n_ / MegaMoeBF16BackwardCatlassImpl::SWIGLU_N_HALF;
    Get<K_VALUE>(problemShape_) = k_;
    if constexpr (g_coreType == AscendC::AIV) {
        uint64_t routedRows = 0;
        for (uint32_t expert = 0; expert < expertPerRank_; ++expert) routedRows += groupList_.GetValue(expert);
        epilogueOp_.SetReductionRows(routedRows < maxOutputSize_ ? routedRows : maxOutputSize_, Hy4Pipe());
    }
    uint32_t nonemptyOrdinal = 0;
    uint32_t precedingTiles = 0;
    if constexpr (g_coreType == AscendC::AIC) PlanReplicaTails();
    uint32_t donorVisit = 0, donorStart = 0, donorDone = 0;
    for (uint32_t visit = 0; visit < ExpertVisits(); ++visit) {
        uint32_t expertIdx;
        if (!UpdateScheduledExpert(visit, expertIdx)) continue;
        const int64_t expertRowBase = cumMRows_;
        UpdateGlobalBuffer(gmmAddrInfo, BW_PHASE_GMM2GRAD, expertIdx);
        __gm__ int32_t* dispatchFlag = bwFlagDispatch_ + expertIdx * INT_CACHELINE;
        if constexpr (GmOutput) {
            const bool recomputeRows = UseRecomputeDhpRows(nonemptyOrdinal);
            if (recomputeRows || UseStagedWave(nonemptyOrdinal)) {
                const auto rows = Get<M_VALUE>(problemShape_);
                const auto plan = recomputeRows ? WavePlan(rows, n_ / 2, blockNum_, 0, precedingTiles)
                                                : MakeWavePlan(expertIdx, rows, precedingTiles);
                if (recomputeRows) {
                    if (timer_) timer_->SetSlice(expertIdx, 0, rows);
                    if constexpr (g_coreType == AscendC::AIC) {
                        MegaMoeTrainTimerWaitScope wait(timer_, MegaMoeTrainTimer::AIC_BW_DHP_WAIT);
                        while (ReadGmByPassDCache(dispatchFlag) < dispatchTarget) {
                        }
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                    } else {
                        MegaMoeTrainTimerWaitScope wait(timer_, MegaMoeTrainTimer::AIV_BW_SWIGLU_GRAD_WAIT);
                        while (ReadGmByPassDCache(RecomputeReady(expertIdx)) < static_cast<int32_t>(blockNum_)) {
                        }
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                    }
                }
                // Each AIC takes a prefix of its own P2 output tiles, preserving the complete expert K.
                auto borrow = [&](__gm__ int32_t* priority, uint32_t arrivals) __aicore__ {
                    if constexpr (g_coreType == AscendC::AIC) {
                        while (donorVisit < visit) {
                            uint32_t donor;
                            if (!SelectExpert(donorVisit, donor)) {
                                ++donorVisit;
                                continue;
                            }
                            int64_t donorBase;
                            const int64_t rows = ExpertRows(donor, donorBase);
                            if (rows <= 0) {
                                ++donorVisit;
                                continue;
                            }
                            auto shape = problemShape_;
                            Get<M_VALUE>(shape) = TransW ? k_ : n_ / 2;
                            Get<N_VALUE>(shape) = TransW ? n_ / 2 : k_;
                            Get<K_VALUE>(shape) = rows;
                            const MegaMoeBF16Impl::Dw2TilePlan dw2(Get<M_VALUE>(shape), Get<N_VALUE>(shape));
                            const uint32_t curStart = usePerExpertBorrow_ ? Dw2Start(donor) : donorStart;
                            const uint32_t curDone = usePerExpertBorrow_ ? borrowedDw2PerExpert_[donor] : donorDone;
                            const uint32_t owned = dw2.Owned(gmm2Params.blockIdx, curStart, blockNum_);
                            if (curDone == owned) {
                                ++donorVisit;
                                donorDone = 0;
                                donorStart = dw2.NextStart(donorStart, blockNum_);
                                continue;
                            }
                            auto* hpReady =
                                reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDZReady) + donor * INT_CACHELINE + 1;
                            const uint32_t writers = PairedReplicaRows(donor) ? 2U * blockNum_ : blockNum_;
                            if (ReadGmByPassDCache(hpReady) < static_cast<int32_t>(writers)) return false;
                            if (ReadGmByPassDCache(priority) >= static_cast<int32_t>(arrivals)) return false;
                            DataSyncBarrier<MemDsbT::ALL>();
                            Bf16GMMAddrInfo addr{};
                            UpdateGlobalBuffer(addr, BW_PHASE_DW2, donor, donorBase);
                            using DhpMmad = typename decltype(gmm2Params)::BlockMmad;
                            gmm2Params.blockMmad.~DhpMmad();
                            uint32_t start = curStart, completed = 0;
                            {
                                if (params_.tilingData->fp32WeightGrad) {
                                    BackwardGroupMatmulParam<ColumnMajor, RowMajor, 1, true, true, true, float> dw;
                                    GMM2DW<float>(dw, shape, addr, start, donor, curDone, 1, priority, arrivals,
                                                  &completed);
                                } else {
                                    BackwardGroupMatmulParam<ColumnMajor, RowMajor, 1, true, true, true, bfloat16_t> dw;
                                    GMM2DW<bfloat16_t>(dw, shape, addr, start, donor, curDone, 1, priority, arrivals,
                                                       &completed);
                                }
                            }
                            new (&gmm2Params.blockMmad) DhpMmad(gmm2Params.resource);
                            if (usePerExpertBorrow_) {
                                borrowedDw2PerExpert_[donor] += completed;
                            } else {
                                donorDone += completed;
                                borrowedDw2Tiles_ += completed;
                            }
                            return completed != 0;
                        }
                    }
                    return false;
                };
                GMM2GradStagedWave(gmm2Params, epilogueOp_, problemShape_, gmmAddrInfo,
                                   bwWs_.ptrHp + expertRowBase * (n_ / 2) * sizeof(bfloat16_t), expertIdx,
                                   expertRowBase, plan,
                                   RowSliceReady(bwWs_.ptrStagedReady, expertRowBase, expertIdx, L1_TILE_M),
                                   startBlockIdx, recomputeRows, borrow, PairedReplicaRows(expertIdx));
                if (timer_) timer_->SetWave(MegaMoeTrainTimerSchema::NO_WAVE);
                precedingTiles += plan.tiles;
                const uint32_t columns = (n_ / 2 + L1_TILE_N - 1U) / L1_TILE_N;
                const uint64_t stepTiles = (g_coreType == AscendC::AIC) ? ((static_cast<uint64_t>(rows) + 255ULL) / 256ULL)
                                                                        : static_cast<uint64_t>(plan.tiles);
                startBlockIdx = (startBlockIdx + stepTiles * columns) % blockNum_;
            } else {
                GMM2GradSwiGLUGradGM(
                    gmm2Params, epilogueOp_, problemShape_, gmmAddrInfo,
                    bwWs_.ptrHp + expertRowBase * (n_ / 2) * sizeof(bfloat16_t), startBlockIdx, nextTargetAiv,
                    expertIdx, expertRowBase, dispatchFlag, dispatchTarget,
                    reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDHpReady) + expertIdx * INT_CACHELINE);
            }
            if constexpr (g_coreType == AscendC::AIC) {
                if (dynamicReplicaSchedule_ && blockIdx_ == 0) {
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                    WriteGmByPassDCache(AicDoneSlot(), static_cast<int32_t>(visit + 1));
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                }
            }
            if constexpr (g_coreType == AscendC::AIV) {
                // Idle AIVs must also publish completion after dZ/Hp/partial stores retire.
                PipeBarrier<PIPE_ALL>();
                if (UseStagedWave(nonemptyOrdinal) && (subBlockIdx_ == 1U || PairedReplicaRows(expertIdx))) {
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                    AtomicAdd(reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDZReady) + expertIdx * INT_CACHELINE + 1,
                              int32_t(1));
                }
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                AtomicAdd(reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDZReady) + expertIdx * INT_CACHELINE,
                          int32_t(1));
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            }
        } else {
            GMM2GradSwiGLUGradDualAiv(gmm2Params, epilogueOp_, params_, problemShape_, gmmAddrInfo, startBlockIdx,
                                      vecSetSyncCom_, nextTargetAiv, expertIdx, expertRowBase, dispatchFlag,
                                      dispatchTarget, BW_P1_EVENT);
        }
        ++nonemptyOrdinal;
        cumMRows_ += Get<M_VALUE>(problemShape_);
    }
}

// The ordinary dX -> UB path would race the AIV still running SwiGLU.
// The recomputed Gate band is dead after that expert's 64 dZ arrivals.
// For this shape Gate and dX are both BF16 [rows,1536]. Never overwrite
// dO or Hp (P4), dZ or X (P3), nor the buffers of another expert.
template <typename TopkWeightT>
template <bool TransW>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::ExpertDx()
{
    using namespace MegaMoeBF16BackwardCatlassImpl;
    using WLayout = std::conditional_t<TransW, RowMajor, ColumnMajor>;
    BackwardGroupMatmulParam<RowMajor, WLayout, 0, true, true, true> dx;
    uint32_t cursor = 0U;
    vecSetSyncCom_ = 0; // GM path has no outstanding UB events at P2 exit.
    int64_t rowCursor = 0;
    for (uint32_t e = 0; e < expertPerRank_; ++e) {
        const int64_t offset = rowCursor;
        const int64_t rows = NextPhysicalRows(e, rowCursor);
        if (rows <= 0) continue;
        auto* dzReady = reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDZReady) + e * INT_CACHELINE;
        auto* dxReady = reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDXReady) + e * INT_CACHELINE;
        if constexpr (g_coreType == AscendC::AIC) {
            MegaMoeTrainTimerWaitScope gap(timer_, MegaMoeTrainTimer::AIC_SYNC_WAIT);
            while (ReadGmByPassDCache(dzReady) < static_cast<int32_t>(2U * blockNum_)) {}
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        }
        Bf16GMMAddrInfo addr{};
        UpdateGlobalBuffer(addr, BW_PHASE_GMM1GRAD, e, offset);
        auto shape = problemShape_;
        Get<M_VALUE>(shape) = rows;
        Get<N_VALUE>(shape) = k_;
        Get<K_VALUE>(shape) = n_;
        // Existing GM implementation fences Fixpipe writes, notifies once
        // per AIC (including idle cores) and waits for all arrivals on AIV0.
        GMM1GradCombineGM<WLayout>(dx, params_, shape, addr,
            bwWs_.ptrRecomputeGate + offset * k_ * sizeof(bfloat16_t), cursor, e, dxReady);
    }
}

template <typename TopkWeightT>
template <bool TransW, bool ExpertReady>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::GMM1GradPhase()
{
    if constexpr (!ExpertReady) {
        if (UseExpertDx()) {
            ExpertDx<TransW>();
            return;
        }
    }
    if constexpr (ExpertReady) {
        GMM1GradReuseDOPhase<TransW>();
    } else {
        using namespace MegaMoeBF16BackwardCatlassImpl;
        using WeightLayout = std::conditional_t<TransW, RowMajor, ColumnMajor>;
        Bf16GMMAddrInfo gmmAddrInfo{};
        uint32_t startBlockIdx = 0;
        vecSetSyncCom_ = 0;
        gmm2PingPongIdx_ = 0;
        BackwardGroupMatmulParam<RowMajor, WeightLayout, 0, false> gmm1Params;
        cumMRows_ = 0;
        // P2 GEMM produces packed dX: canonical dZ @ W1 is
        // [Me,2F] x [2F,K], with GEMM N=k_ and K=n_. Transposed storage
        // uses W1.T; Combine sends the resulting rows to source-rank ptrD.
        Get<N_VALUE>(problemShape_) = k_;
        Get<K_VALUE>(problemShape_) = n_;
        for (uint32_t expertIdx = 0; expertIdx < expertPerRank_; expertIdx++) {
            if (!UpdateGroupParams(expertIdx)) {
                continue;
            }
            UpdateGlobalBuffer(gmmAddrInfo, BW_PHASE_GMM1GRAD, expertIdx);
            // mLoc is expert-relative; keep Combine's slice offset at zero.
            GMM1GradCombine<0>(gmm1Params, params_, problemShape_, gmmAddrInfo, startBlockIdx, vecSetSyncCom_,
                               expertIdx, 0, gmm2PingPongIdx_);
            cumMRows_ += Get<M_VALUE>(problemShape_);
        }
    }
}

// Saved-mode dO and dX share the same packed-row/K GM band. Complete
// dW2=dO.T@Hp and all AIC dO reads before P2 overwrites that band with dX;
// other experts occupy disjoint bands.
template <typename TopkWeightT>
template <bool TransW>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::GMM1GradReuseDOPhase()
{
    using namespace MegaMoeBF16BackwardCatlassImpl;
    using WeightLayout = std::conditional_t<TransW, RowMajor, ColumnMajor>;
    uint32_t dxStartBlockIdx = 0;
    uint32_t dw2StartBlockIdx = 0, earlyDw1Start = 0;
    const bool ring = UseDxRing();
    epilogueDw1Expert_ = -1;
    bool hasPendingDx = false;
    uint32_t pendingDxExpert = 0;
    int64_t pendingDxRows = 0;
    int64_t pendingDxRowBase = 0;
    int64_t epilogueDw1Rows = 0;
    int64_t epilogueDw1RowBase = 0;
    bool epilogueDw1IsSharedHome = false;
    vecSetSyncCom_ = 0;
    gmm2PingPongIdx_ = 0;
    cumMRows_ = 0;
    Get<N_VALUE>(problemShape_) = k_;
    Get<K_VALUE>(problemShape_) = n_;
    for (uint32_t visit = 0; visit < ExpertVisits(); ++visit) {
        uint32_t expertIdx;
        if (!UpdateScheduledExpert(visit, expertIdx)) continue;
        auto* dzReady = reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDZReady) + expertIdx * INT_CACHELINE;
        auto* doReleased = DoReleasedFlag(expertIdx);
        auto* dxReady = reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDXReady) + expertIdx * INT_CACHELINE;
        const int64_t rows = Get<M_VALUE>(problemShape_);
        const int64_t rowBase = cumMRows_;
        if (timer_ != nullptr) {
            timer_->SetSlice(expertIdx, 0, rows);
            timer_->SetTaskContext(-1, 2U);
        }
        if constexpr (g_coreType == AscendC::AIC) {
            // Wait for all AIV dZ/Hp stores, which also retire the corresponding AIC dO reads.

            {
                MegaMoeTrainTimerWaitScope timerWait(timer_, MegaMoeTrainTimer::AIC_BW_DX_WAIT);
                while (ReadGmByPassDCache(dzReady) < 2 * static_cast<int32_t>(blockNum_)) {
                }
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            }

            {
                // Drain each CATLASS handle before another reuses its L1/L0 storage.
                auto dwShape = problemShape_;
                Get<M_VALUE>(dwShape) = TransW ? k_ : n_ / MegaMoeBF16BackwardCatlassImpl::SWIGLU_N_HALF;
                Get<N_VALUE>(dwShape) = TransW ? n_ / MegaMoeBF16BackwardCatlassImpl::SWIGLU_N_HALF : k_;
                Get<K_VALUE>(dwShape) = rows;
                Bf16GMMAddrInfo dwAddr{};
                UpdateGlobalBuffer(dwAddr, BW_PHASE_DW2, expertIdx, rowBase);
                uint32_t skip = 0;
                uint32_t localStart = 0;
                if (usePerExpertBorrow_) {
                    localStart = Dw2Start(expertIdx);
                    skip = borrowedDw2PerExpert_[expertIdx];
                    borrowedDw2PerExpert_[expertIdx] = 0;
                } else if (borrowedDw2Tiles_ != 0) {
                    const MegaMoeBF16Impl::Dw2TilePlan dw2(Get<M_VALUE>(dwShape), Get<N_VALUE>(dwShape));
                    const uint32_t local = dw2.Owned(blockIdx_, dw2StartBlockIdx, blockNum_);
                    skip = borrowedDw2Tiles_ < local ? borrowedDw2Tiles_ : local;
                    borrowedDw2Tiles_ -= skip;
                }
                uint32_t& startRef = usePerExpertBorrow_ ? localStart : dw2StartBlockIdx;
                if (params_.tilingData->fp32WeightGrad) {
                    BackwardGroupMatmulParam<ColumnMajor, RowMajor, 1, true, true, true, float> dw2Params;
                    GMM2DW<float>(dw2Params, dwShape, dwAddr, startRef, expertIdx, skip);
                } else {
                    BackwardGroupMatmulParam<ColumnMajor, RowMajor, 1, true, true, true, bfloat16_t> dw2Params;
                    GMM2DW<bfloat16_t>(dw2Params, dwShape, dwAddr, startRef, expertIdx, skip);
                }
                PipeBarrier<PIPE_ALL>();  // retire this core's dO reads and dW2 writes
            }

            // GM dX aliases dO, whereas the independent UB ring has no dO readers.
            if (!ring) {
                DataSyncBarrier<MemDsbT::ALL>();
                AtomicAdd(doReleased, int32_t(1));
                DataSyncBarrier<MemDsbT::ALL>();
            }
            // Only compute remote replica dW1 early in P2 so Owner's cross-rank Reduce
            // receives remote partials immediately; Owner's own SharedHome dW1 runs in P3
            // (prioritized before regular Home) so Owner's dX/Combine is never delayed.
            const bool earlyDw1 = gradients_.map && (expertIdx >= gradients_.home);
            if (earlyDw1) {
                auto dwShape = problemShape_;
                Get<M_VALUE>(dwShape) = TransW ? n_ : k_;
                Get<N_VALUE>(dwShape) = TransW ? k_ : n_;
                Get<K_VALUE>(dwShape) = rows;
                Bf16GMMAddrInfo dwAddr{};
                UpdateGlobalBuffer(dwAddr, BW_PHASE_DW1, expertIdx, rowBase);
                if (balancedDw_) earlyDw1Start = dwStarts_[expertIdx] & 255U;
                if (params_.tilingData->fp32WeightGrad) {
                    BackwardGroupMatmulParam<ColumnMajor, RowMajor, 0, true, true, true, float> dw1Params;
                    GMM1DW<float>(dw1Params, dwShape, dwAddr, earlyDw1Start, expertIdx);
                } else {
                    BackwardGroupMatmulParam<ColumnMajor, RowMajor, 0, true, true, true, bfloat16_t> dw1Params;
                    GMM1DW<bfloat16_t>(dw1Params, dwShape, dwAddr, earlyDw1Start, expertIdx);
                }
                PipeBarrier<PIPE_ALL>();
            } else if (!ring) {
                const bool isSharedHome = gradients_.map && gradients_.SharedHome(expertIdx);
                if (epilogueDw1Expert_ < 0 || (isSharedHome && !epilogueDw1IsSharedHome)) {
                    epilogueDw1Expert_ = static_cast<int32_t>(expertIdx);
                    epilogueDw1Rows = rows;
                    epilogueDw1RowBase = rowBase;
                    epilogueDw1IsSharedHome = isSharedHome;
                }
            }
            if (!ring) {
                // Stagger GM dX by 1 expert: dW2[expertIdx] already hid the 32-core
                // doReleased barrier for pendingDxExpert, eliminating AIC_BW_DO_REUSE_WAIT.
                if (hasPendingDx) {
                    auto* pendingDoReleased = DoReleasedFlag(pendingDxExpert);
                    auto* pendingDxReady =
                        reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDXReady) +
                        pendingDxExpert * INT_CACHELINE;
                    if (timer_ != nullptr) {
                        timer_->SetSlice(pendingDxExpert, 0, pendingDxRows);
                        timer_->SetTaskContext(-1, 2U);
                    }
                    {
                        MegaMoeTrainTimerWaitScope timerWait(timer_, MegaMoeTrainTimer::AIC_BW_DO_REUSE_WAIT);
                        while (ReadGmByPassDCache(pendingDoReleased) < static_cast<int32_t>(blockNum_)) {
                        }
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                    }
                    auto dxShape = problemShape_;
                    Get<M_VALUE>(dxShape) = pendingDxRows;
                    Bf16GMMAddrInfo dxAddr{};
                    UpdateGlobalBuffer(dxAddr, BW_PHASE_GMM1GRAD, pendingDxExpert, pendingDxRowBase);
                    BackwardGroupMatmulParam<RowMajor, WeightLayout, 0, true, true, true> dxParams;
                    GMM1GradCombineGM<WeightLayout>(
                        dxParams, params_, dxShape, dxAddr,
                        DxGmBase() + pendingDxRowBase * k_ * sizeof(bfloat16_t), dxStartBlockIdx,
                        pendingDxExpert, pendingDxReady);
                }
                hasPendingDx = true;
                pendingDxExpert = expertIdx;
                pendingDxRows = rows;
                pendingDxRowBase = rowBase;
                cumMRows_ += rows;
                continue;
            }
        }
        Bf16GMMAddrInfo dxAddr{};
        UpdateGlobalBuffer(dxAddr, BW_PHASE_GMM1GRAD, expertIdx, rowBase);
        if (ring) {
            BackwardGroupMatmulParam<RowMajor, WeightLayout, 0, false, true> dxParams;
            GMM1GradCombine<0>(dxParams, params_, problemShape_, dxAddr, dxStartBlockIdx, vecSetSyncCom_,
                               expertIdx, 0, gmm2PingPongIdx_);
        } else {
            BackwardGroupMatmulParam<RowMajor, WeightLayout, 0, true, true, true> dxParams;
            GMM1GradCombineGM<WeightLayout>(dxParams, params_, problemShape_, dxAddr,
                                           DxGmBase() + rowBase * k_ * sizeof(bfloat16_t), dxStartBlockIdx,
                                           expertIdx, dxReady);
        }
        cumMRows_ += rows;
    }
    if constexpr (g_coreType == AscendC::AIC) {
        if (!ring && hasPendingDx) {
            // Tuck 1 ordinary Home expert's dW1 before the final dX so even the last
            // expert's doReleased barrier is hidden (P3 GMM1DWPhase skips epilogueDw1Expert_).
            if (epilogueDw1Expert_ >= 0) {
                const uint32_t dw1Expert = static_cast<uint32_t>(epilogueDw1Expert_);
                if (timer_ != nullptr) {
                    timer_->SetSlice(dw1Expert, 0, epilogueDw1Rows);
                    timer_->SetTaskContext(-1, 2U);
                }
                auto dwShape = problemShape_;
                Get<M_VALUE>(dwShape) = TransW ? n_ : k_;
                Get<N_VALUE>(dwShape) = TransW ? k_ : n_;
                Get<K_VALUE>(dwShape) = epilogueDw1Rows;
                Bf16GMMAddrInfo dwAddr{};
                UpdateGlobalBuffer(dwAddr, BW_PHASE_DW1, dw1Expert, epilogueDw1RowBase);
                if (balancedDw_) earlyDw1Start = dwStarts_[dw1Expert] & 255U;
                if (params_.tilingData->fp32WeightGrad) {
                    BackwardGroupMatmulParam<ColumnMajor, RowMajor, 0, true, true, true, float> dw1Params;
                    GMM1DW<float>(dw1Params, dwShape, dwAddr, earlyDw1Start, dw1Expert);
                } else {
                    BackwardGroupMatmulParam<ColumnMajor, RowMajor, 0, true, true, true, bfloat16_t> dw1Params;
                    GMM1DW<bfloat16_t>(dw1Params, dwShape, dwAddr, earlyDw1Start, dw1Expert);
                }
                PipeBarrier<PIPE_ALL>();
            }
            auto* pendingDoReleased = DoReleasedFlag(pendingDxExpert);
            auto* pendingDxReady =
                reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrBwFlagDXReady) +
                pendingDxExpert * INT_CACHELINE;
            if (timer_ != nullptr) {
                timer_->SetSlice(pendingDxExpert, 0, pendingDxRows);
                timer_->SetTaskContext(-1, 2U);
            }
            {
                MegaMoeTrainTimerWaitScope timerWait(timer_, MegaMoeTrainTimer::AIC_BW_DO_REUSE_WAIT);
                while (ReadGmByPassDCache(pendingDoReleased) < static_cast<int32_t>(blockNum_)) {
                }
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            }
            auto dxShape = problemShape_;
            Get<M_VALUE>(dxShape) = pendingDxRows;
            Bf16GMMAddrInfo dxAddr{};
            UpdateGlobalBuffer(dxAddr, BW_PHASE_GMM1GRAD, pendingDxExpert, pendingDxRowBase);
            BackwardGroupMatmulParam<RowMajor, WeightLayout, 0, true, true, true> dxParams;
            GMM1GradCombineGM<WeightLayout>(
                dxParams, params_, dxShape, dxAddr,
                DxGmBase() + pendingDxRowBase * k_ * sizeof(bfloat16_t), dxStartBlockIdx,
                pendingDxExpert, pendingDxReady);
            AicBarrier(1U);
        }
    }
}

template <typename TopkWeightT>
template <bool TransW>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::GMM1DWPhase()
{
    using namespace MegaMoeBF16BackwardCatlassImpl;
    const auto run = [&](auto& gmm1Params) __aicore__ {
        using OutputT = typename std::remove_reference_t<decltype(gmm1Params)>::OutputType;
        Bf16GMMAddrInfo gmmAddrInfo{};
        uint32_t startBlockIdx = 0;
        const uint32_t passes = gradients_.map ? 2U : 1U;
        for (uint32_t pass = 0; pass < passes; ++pass) {
            for (uint32_t expertIdx = 0; expertIdx < expertPerRank_; expertIdx++) {
                if (gradients_.map) {
                    const bool isSharedHome = gradients_.SharedHome(expertIdx);
                    // Pass 0: SharedHome experts FIRST so Owner's AIV1 Reduce finishes early.
                    // Pass 1: Regular Home experts LAST to cushion AIV1 Reduce tail.
                    if ((pass == 0U) != isSharedHome) continue;
                }
                int64_t rowBase = 0;
                const int64_t me = ExpertRows(expertIdx, rowBase);
                if (me <= 0) continue;
                if ((gradients_.map && UseGmDxPhase() && expertIdx >= gradients_.home) ||
                    static_cast<int32_t>(expertIdx) == epilogueDw1Expert_) {
                    continue;
                }
                if constexpr (TransW) {
                    Get<M_VALUE>(problemShape_) = n_;
                    Get<N_VALUE>(problemShape_) = k_;
                } else {
                    Get<M_VALUE>(problemShape_) = k_;
                    Get<N_VALUE>(problemShape_) = n_;
                }
                Get<K_VALUE>(problemShape_) = me;
                UpdateGlobalBuffer(gmmAddrInfo, BW_PHASE_DW1, expertIdx, rowBase);
                if (balancedDw_) startBlockIdx = dwStarts_[expertIdx] & 255U;
                GMM1DW<OutputT>(gmm1Params, problemShape_, gmmAddrInfo, startBlockIdx, expertIdx);
            }
        }
    };
    if (params_.tilingData->fp32WeightGrad) {
        BackwardGroupMatmulParam<ColumnMajor, RowMajor, 0, true, true, true, float> gmm1Params;
        run(gmm1Params);
    } else {
        BackwardGroupMatmulParam<ColumnMajor, RowMajor, 0, true, true, true, bfloat16_t> gmm1Params;
        run(gmm1Params);
    }
}

template <typename TopkWeightT>
template <bool TransW>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::GMM2DWPhase()
{
    using namespace MegaMoeBF16BackwardCatlassImpl;
    const auto run = [&](auto& gmm2Params) __aicore__ {
        using OutputT = typename std::remove_reference_t<decltype(gmm2Params)>::OutputType;
        Bf16GMMAddrInfo gmmAddrInfo{};
        uint32_t startBlockIdx = 0;
        cumMRows_ = 0;
        for (uint32_t expertIdx = 0; expertIdx < expertPerRank_; expertIdx++) {
            if (!UpdateGroupParams(expertIdx)) {
                continue;
            }
            const int64_t me = Get<M_VALUE>(problemShape_);
            if constexpr (TransW) {
                Get<M_VALUE>(problemShape_) = k_;
                Get<N_VALUE>(problemShape_) = n_ / MegaMoeBF16BackwardCatlassImpl::SWIGLU_N_HALF;
            } else {
                Get<M_VALUE>(problemShape_) = n_ / MegaMoeBF16BackwardCatlassImpl::SWIGLU_N_HALF;
                Get<N_VALUE>(problemShape_) = k_;
            }
            Get<K_VALUE>(problemShape_) = me;
            UpdateGlobalBuffer(gmmAddrInfo, BW_PHASE_DW2, expertIdx);
            if (balancedDw_) startBlockIdx = dwStarts_[expertIdx] >> 8U;
            GMM2DW<OutputT>(gmm2Params, problemShape_, gmmAddrInfo, startBlockIdx, expertIdx);
            cumMRows_ += me;
        }
    };
    if (params_.tilingData->fp32WeightGrad) {
        BackwardGroupMatmulParam<ColumnMajor, RowMajor, 1, true, true, true, float> gmm2Params;
        run(gmm2Params);
    } else {
        BackwardGroupMatmulParam<ColumnMajor, RowMajor, 1, true, true, true, bfloat16_t> gmm2Params;
        run(gmm2Params);
    }
}

template <typename TopkWeightT>
template <bool HasDropped>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::UnpermuteBackward(bool aiv0Only)
{
    MegaMoeTrainTimerFixedScope timerStage(timer_, MegaMoeTrainTimer::AIV_BW_UNPERMUTE);
    if constexpr (g_coreType == AscendC::AIC) {
        return;
    }
    int32_t coreLen, coreOffset;
    if (aiv0Only) {
        const int32_t total = static_cast<int32_t>(m_);
        const int32_t cores = static_cast<int32_t>(blockNum_);
        const int32_t id = static_cast<int32_t>(blockIdx_);
        const int32_t base = total / cores;
        const int32_t rem = total % cores;
        coreLen = base + (id < rem ? 1 : 0);
        coreOffset = id * base + (id < rem ? id : rem);
    } else {
        MegaMoeImpl::TilingByCore(m_, coreLen, coreOffset, 1);
    }
    const auto& shared = params_.tilingData->shared;
    const auto sharedDx = shared.separateOutput ? 0ULL : shared.dx;
    if (sharedDx && MegaMoeBF16Routing::TryUnpermute<TopkWeightT, true, HasDropped>(
                        params_.workspaceInfo.expandedRowIdxGather, params_.peermemInfo.ptrD,
                        params_.y2GmAddr, k_, topK_, coreOffset, coreLen, Catlass::Arch::Ascend950::UB_SIZE,
                        nullptr, false, reinterpret_cast<GM_ADDR>(sharedDx))) {
        return;
    }

    TPipe unpermutePipe;
    UnpermuteBuffInit(&unpermutePipe);
    GlobalTensor<int32_t> expandedRowIdxGather;
    expandedRowIdxGather.SetGlobalBuffer((__gm__ int32_t*)params_.workspaceInfo.expandedRowIdxGather);
    GlobalTensor<QuantOutType> ptrD;
    ptrD.SetGlobalBuffer((__gm__ QuantOutType*)params_.peermemInfo.ptrD);
    GlobalTensor<QuantOutType> gradX;
    gradX.SetGlobalBuffer((__gm__ QuantOutType*)params_.y2GmAddr);
    GlobalTensor<QuantOutType> sharedGrad;
    if (sharedDx) sharedGrad.SetGlobalBuffer(reinterpret_cast<__gm__ QuantOutType*>(sharedDx));
    const bool doubleWriteback = params_.tilingData->doubleBufferDxUnpermute != 0U;
    auto dataBf16 = DataResBuf_.Get<QuantOutType>();
    auto dataIn0Bf16 = dataBf16[k_];
    auto dataIn1Bf16 = dataBf16[k_ * 2];
    auto dataResFp32 = DataResFp32Buf_.Get<float>();
    auto dataIn0Fp32 = dataResFp32[k_];
    auto dataIn1Fp32 = dataResFp32[k_ * 2];
    SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    if (doubleWriteback) SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    for (int32_t tokenIdx = coreOffset; tokenIdx < coreLen + coreOffset; tokenIdx++) {
        const bool secondOutput = doubleWriteback && ((tokenIdx - coreOffset) & 1);
        const auto outputEvent = secondOutput ? EVENT_ID3 : EVENT_ID2;
        auto dataResBf16 = secondOutput ? dataBf16[k_ * 3] : dataBf16;
        const uint64_t indexBase = uint64_t(tokenIdx) * topK_;
        const auto prefetch = [&](uint32_t slot) __aicore__ {
            const int32_t row = expandedRowIdxGather.GetValue(indexBase + slot);
            MegaMoeBF16Routing::LoadUnpermuteInput<HasDropped>((slot & 1U) ? dataIn1Bf16 : dataIn0Bf16,
                                                  ptrD, row, k_, slot & 1U);
        };
        if (topK_ != 0U) prefetch(0U);
        if (topK_ > 1U) prefetch(1U);

        // Accumulate in FP32 and round once; BF16 scatter_add may use a different rounding tree.
        for (uint32_t expId = 0; expId < topK_; ++expId) {
            if (HasDropped && expandedRowIdxGather.GetValue(indexBase + expId) < 0) {
                if (expId == 0) {
                    Duplicate(dataResFp32, 0.0F, k_);
                    PipeBarrier<PIPE_V>();
                }
                if (expId + 2U < topK_) prefetch(expId + 2U);
                continue;
            }
            auto event = (expId % 2 == 0) ? EVENT_ID0 : EVENT_ID1;
            auto dataInBf16 = (expId % 2 == 0) ? dataIn0Bf16 : dataIn1Bf16;
            auto dataInFp32 = (expId % 2 == 0) ? dataIn0Fp32 : dataIn1Fp32;
            WaitFlag<AscendC::HardEvent::MTE2_V>(event);
            if (expId == 0) {
                // dX includes +0.0F in the first slot, including for a negative zero input.
                Cast(dataInFp32, dataInBf16, AscendC::RoundMode::CAST_NONE, k_);
                PipeBarrier<PIPE_V>();
                Adds(dataResFp32, dataInFp32, 0.0F, k_);
            } else {
                MegaMoeBF16Routing::AccumulateUnpermuteRoute(dataResFp32, dataInFp32, dataInBf16, k_, false);
            }
            SetFlag<AscendC::HardEvent::V_MTE2>(event);
            if (expId + 2U < topK_) prefetch(expId + 2U);
        }
        WaitFlag<AscendC::HardEvent::MTE3_V>(outputEvent);
        Cast(dataResBf16, dataResFp32, AscendC::RoundMode::CAST_RINT, k_);
        if (sharedDx) {
            MegaMoeBF16Routing::LoadUnpermuteInput(dataIn0Bf16, sharedGrad, tokenIdx, k_, 0);
            WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            PipeBarrier<PIPE_V>();
            Cast(dataIn0Fp32, dataIn0Bf16, AscendC::RoundMode::CAST_NONE, k_);
            PipeBarrier<PIPE_V>();
            SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            MegaMoeBF16Routing::AddSharedOutput(dataResBf16, dataResFp32, dataIn0Fp32, k_);
        }
        SetFlag<AscendC::HardEvent::V_MTE3>(outputEvent);
        WaitFlag<AscendC::HardEvent::V_MTE3>(outputEvent);
        DataCopy(gradX[tokenIdx * static_cast<int64_t>(k_)], dataResBf16, k_);
        SetFlag<AscendC::HardEvent::MTE3_V>(outputEvent);
    }
    WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    if (doubleWriteback) WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
    unpermutePipe.Destroy();
}

// Reduce each FP32 partial row into the routing-weight gradient dtype.
template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::ReduceDpPartialBatch(uint16_t batchRows, uint16_t partialTiles,
                                                                              uint16_t partialStride)
{
    constexpr uint16_t fp32PerReg = 256U / sizeof(float);
    const uint16_t repeatsPerRow = static_cast<uint16_t>(
        Ops::Base::CeilDiv(static_cast<uint32_t>(partialTiles), static_cast<uint32_t>(fp32PerReg)));
    LocalTensor<float> partialBuf = TopkGradPartialBuf_.Get<float>();
    LocalTensor<TopkWeightT> routeBuf = TopkGradRouteBuf_.template Get<TopkWeightT>();
    __ubuf__ float* partialData = reinterpret_cast<__ubuf__ float*>(partialBuf.GetPhyAddr());
    __ubuf__ TopkWeightT* routeData = reinterpret_cast<__ubuf__ TopkWeightT*>(routeBuf.GetPhyAddr());

    __VEC_SCOPE__
    {
        for (uint16_t row = 0; row < batchRows; ++row) {
            AscendC::Reg::RegTensor<float> accumulated;
            AscendC::Reg::MaskReg oneLane = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
            if (partialTiles == 1U) {
                AscendC::Reg::DataCopy(accumulated, partialData + static_cast<uint32_t>(row) * partialStride);
            } else {
                AscendC::Reg::Duplicate(accumulated, 0.0F, oneLane);
                uint16_t remaining = partialTiles;
                for (uint16_t repeat = 0; repeat < repeatsPerRow; ++repeat) {
                    const uint16_t lanes = remaining > fp32PerReg ? fp32PerReg : remaining;
                    uint32_t maskLanes = lanes;
                    AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(maskLanes);
                    AscendC::Reg::RegTensor<float> values;
                    AscendC::Reg::RegTensor<float> rowSum;
                    const uint32_t offset =
                        static_cast<uint32_t>(row) * partialStride + static_cast<uint32_t>(repeat) * fp32PerReg;
                    AscendC::Reg::DataCopy(values, partialData + offset);
                    AscendC::Reg::ReduceSum(rowSum, values, mask);
                    AscendC::Reg::Add(accumulated, accumulated, rowSum, oneLane);
                    remaining -= lanes;
                }
            }
            if constexpr (std::is_same_v<TopkWeightT, bfloat16_t>) {
                AscendC::Reg::RegTensor<bfloat16_t> result;
                AscendC::Reg::Cast<bfloat16_t, float, MegaMoeBF16Impl::kBackwardCastFP32ToBF16>(result, accumulated,
                                                                                                oneLane);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B16>(routeData + row,
                                                                                                    result, oneLane);
            } else {
                AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(routeData + row,
                                                                                               accumulated, oneLane);
            }
        }
    }
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::CopyTopkGradBatch(uint64_t packedRow, uint64_t remoteRow,
                                                                           uint32_t rank, uint32_t rows,
                                                                           uint32_t partialTiles,
                                                                           uint32_t partialStride, uint32_t expert,
                                                                           uint32_t expertRow)
{
    GlobalTensor<float> partials;
    partials.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bwWs_.ptrDpProducts));
    auto partialBuf = TopkGradPartialBuf_.template Get<float>();
    auto routeBuf = TopkGradRouteBuf_.template Get<TopkWeightT>();
    const DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(partialTiles * sizeof(float)), 0U,
                                 0U, 0U};
    DataCopyPad(partialBuf, partials[packedRow * partialTiles], copy, DataCopyPadExtParams<float>{false, 0U, 0U, 0U});
    SyncFunc<HardEvent::MTE2_V>();
    ReduceDpPartialBatch(rows, partialTiles, partialStride);
    SyncFunc<HardEvent::V_MTE2>();
    SyncFunc<HardEvent::V_MTE3>();
    GlobalTensor<TopkWeightT> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ TopkWeightT*>(GetRankWinAddrWithOffset(
        bf16WinRankAddr, rank, params_.peermemInfo.ptrTopkGrad - params_.peermemInfo.ptrBase)));
    MegaMoeTrainTimerPassiveScope send(timer_, MegaMoeTrainTimer::AIV_BW_DP_SEND, expert, expertRow, rows, uint32_t(-1),
                                       rows, 1U, partialTiles, 1U, 0U, rank);
    const DataCopyExtParams batchCopy{1U, static_cast<uint32_t>(rows * sizeof(TopkWeightT)), 0U, 0U, 0U};
    output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    DataCopyPad(output[remoteRow], routeBuf, batchCopy);
    if (rank != rankId_) {
        // The AIV exchanging barrier signals can differ from the one posting this DMA.
        // Acknowledge the bytes at the destination before this writer joins the barrier.
        using Bits = std::conditional_t<std::is_same_v<TopkWeightT, float>, uint32_t, uint16_t>;
        auto received = partialBuf.template ReinterpretCast<TopkWeightT>();
        auto receivedBits = received.template ReinterpretCast<Bits>();
        auto expectedBits = routeBuf.template ReinterpretCast<Bits>();
        SyncFunc<HardEvent::MTE3_MTE2>();
        bool arrived;
        do {
            DataCopyPad(received, output[remoteRow], batchCopy, DataCopyPadExtParams<TopkWeightT>{false, 0U, 0U, 0U});
            SyncFunc<HardEvent::MTE2_S>();
            arrived = true;
            for (uint32_t i = 0; i < rows; ++i) {
                if (receivedBits.GetValue(i) != expectedBits.GetValue(i)) {
                    arrived = false;
                    break;
                }
            }
            SyncFunc<HardEvent::S_MTE2>();
        } while (!arrived);
    }
    SyncFunc<HardEvent::MTE3_V>();
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::ReduceAndRouteTopkGrad(bool aiv0Only)
{
    MegaMoeTrainTimerFixedScope timerStage(timer_, MegaMoeTrainTimer::AIV_BW_DP_REDUCE);
    if constexpr (g_coreType == AscendC::AIC) {
        return;
    }
    const uint32_t workerIdx = aiv0Only ? blockIdx_ : aivCoreIdx_;
    const uint32_t workerNum = aiv0Only ? blockNum_ : blockAivNum_;
    const int32_t f = static_cast<int32_t>(n_ / SWIGLU_N_HALF);
    const int32_t partialTiles = static_cast<int32_t>(MegaMoeBF16Impl::BackwardTopkPartialCount(savedGateUpMode_, f));
    const int32_t partialCapacity = static_cast<int32_t>(BW_TOPK_PARTIAL_UB_BYTES / sizeof(float));
    // Masked arithmetic does not mask Reg::DataCopy's full-register load.
    // Reserve one register minus one element as a UB tail guard.
    constexpr int32_t fp32PerReg = 256U / sizeof(float);
    const int32_t partialStride = static_cast<int32_t>(
        Ops::Base::CeilAlign(static_cast<uint32_t>(partialTiles), static_cast<uint32_t>(ALIGN_32 / sizeof(float))));
    if (partialTiles <= 0 || partialStride > partialCapacity - (fp32PerReg - 1)) {
        return;
    }
    const int32_t rowsByPartialUb = (partialCapacity - (fp32PerReg - 1)) / partialStride;
    const int32_t batchCapacity = rowsByPartialUb < static_cast<int32_t>(BW_TOPK_ROUTE_BATCH_ROWS)
                                      ? rowsByPartialUb
                                      : static_cast<int32_t>(BW_TOPK_ROUTE_BATCH_ROWS);
    // Load the cumulative peer boundaries once. Group ownership in eight
    // aligned blocks without changing the order of the row-local reduction.
    constexpr uint32_t routeBlockBytes = 8U * ALIGN_32;
    auto prefixUb = TopkGradPeerPrefixBuf_.Get<int32_t>();
    const uint32_t prefixBytes = worldSize_ * expertPerRank_ * sizeof(int32_t);
    DataCopyPad(prefixUb, cumsumInWorkSpace_, DataCopyExtParams{1U, prefixBytes, 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0U});
    SyncFunc<HardEvent::MTE2_S>();
    if (params_.peerRowsGroups != 0U) {
        using namespace MegaMoeBF16Impl::Wave;
        const UbPeerPrefix prefix{prefixUb};
        constexpr uint32_t rowsPerBlock = routeBlockBytes / sizeof(TopkWeightT);
        for (uint32_t expert = 0; expert < expertPerRank_; ++expert) {
            const auto info =
                DescribePeerExpert(prefix, worldSize_, expertPerRank_, expert, maxOutputSize_, params_.peerRowsGroups);
            if (info.rows == 0U) continue;
            const PeerCounts<UbPeerPrefix> counts{prefix, expertPerRank_, expert, info.rows};
            // Visit each physical fragment once. Keep ownership in aligned source order.
            PeerRowCursor cursor(counts, worldSize_, rankId_, params_.peerRowsGroups, info.rows, info.firstSliceRows,
                                 0U, info.rows);
            PeerTransfer transfer{};
            while (cursor.Next(transfer)) {
                const uint32_t source = transfer.sourceRank;
                const uint32_t rows = counts.Get(source);
                const uint32_t blocks = (rows + rowsPerBlock - 1U) / rowsPerBlock;
                // Rotate short fragments so low-numbered workers do not issue every send.
                const uint32_t worker = (workerIdx + source + expert) % workerNum;
                const uint32_t quotient = blocks / workerNum, extra = blocks % workerNum;
                const uint32_t ownBegin =
                    (worker * quotient + (worker < extra ? worker : extra)) * rowsPerBlock;
                const uint32_t limit = ownBegin + (quotient + (worker < extra ? 1U : 0U)) * rowsPerBlock;
                const uint32_t ownEnd = limit < rows ? limit : rows;
                const uint32_t ordinalEnd = transfer.sourceOrdinalBegin + transfer.rowCount;
                const uint32_t begin = ownBegin > transfer.sourceOrdinalBegin ? ownBegin : transfer.sourceOrdinalBegin;
                const uint32_t end = ownEnd < ordinalEnd ? ownEnd : ordinalEnd;
                if (begin >= end) continue;
                const uint32_t remoteBase = preSumBeforeRankWorkSpace_(source * expertPerRank_ + expert);
                for (uint32_t row = begin; row < end; row += batchCapacity) {
                    const uint32_t take = end - row < static_cast<uint32_t>(batchCapacity) ? end - row : batchCapacity;
                    const uint32_t physicalRow = transfer.destinationRow + row - transfer.sourceOrdinalBegin;
                    CopyTopkGradBatch(info.base + physicalRow, remoteBase + row, source, take, partialTiles,
                                      partialStride, expert, physicalRow);
                }
            }
        }
        return;
    }
    int64_t expertBase = 0;
    int32_t logicalCore = static_cast<int32_t>(workerIdx);
    for (uint32_t expert = 0; expert < expertPerRank_; ++expert) {
        const int64_t groupEnd = static_cast<int32_t>(groupList_.GetValue(expert));
        int64_t expertRows = groupEnd;
        if (expertBase + expertRows > static_cast<int32_t>(maxOutputSize_)) {
            expertRows = static_cast<int64_t>(maxOutputSize_) - expertBase;
        }
        if (expertRows <= 0) {
            continue;
        }
        int64_t rankRowBegin = 0;
        for (uint32_t dstRank = 0; dstRank < worldSize_; ++dstRank) {
            if (rankRowBegin >= expertRows) break;
            int64_t rankRows = prefixUb.GetValue(dstRank * expertPerRank_ + expert) - rankRowBegin;
            if (rankRowBegin + rankRows > expertRows) {
                rankRows = expertRows - rankRowBegin;
            }
            if (rankRows <= 0) {
                continue;
            }
            // Assign whole 32-byte blocks to AIVs so adjacent MTE3 writes cannot overlap.
            constexpr int32_t rowsPerBlock = routeBlockBytes / sizeof(TopkWeightT);
            const int32_t ownershipBlocks = static_cast<int32_t>(
                Ops::Base::CeilDiv(static_cast<uint32_t>(rankRows), static_cast<uint32_t>(rowsPerBlock)));
            const int32_t blocksPerCore = ownershipBlocks / static_cast<int32_t>(workerNum);
            const int32_t extraBlocks = ownershipBlocks % static_cast<int32_t>(workerNum);
            const int32_t coreBlocks = blocksPerCore + (logicalCore < extraBlocks ? 1 : 0);
            const int64_t coreBlockBegin = static_cast<int64_t>(logicalCore) * blocksPerCore +
                                           (logicalCore < extraBlocks ? logicalCore : extraBlocks);
            const int64_t coreRowBegin = coreBlockBegin * rowsPerBlock;
            int64_t coreRows = static_cast<int64_t>(coreBlocks) * rowsPerBlock;
            if (coreRowBegin + coreRows > rankRows) {
                coreRows = rankRows - coreRowBegin;
            }
            if (coreRows > 0) {
                const int64_t dstExpertOffset =
                    static_cast<int64_t>(preSumBeforeRankWorkSpace_(dstRank * expertPerRank_ + expert));
                for (int64_t batchBegin = 0; batchBegin < coreRows; batchBegin += batchCapacity) {
                    const int32_t batchRows = coreRows - batchBegin > batchCapacity
                                                  ? batchCapacity
                                                  : static_cast<int32_t>(coreRows - batchBegin);
                    const int64_t packedRow = expertBase + rankRowBegin + coreRowBegin + batchBegin;
                    CopyTopkGradBatch(packedRow, dstExpertOffset + coreRowBegin + batchBegin, dstRank, batchRows,
                                      partialTiles, partialStride, expert,
                                      static_cast<uint32_t>(packedRow - expertBase));
                }
            }
            // Continue distributing remainder blocks across peer and expert boundaries.
            logicalCore -= extraBlocks;
            if (logicalCore < 0) {
                logicalCore += static_cast<int32_t>(workerNum);
            }
            rankRowBegin += rankRows;
        }
        expertBase += expertRows;
    }
}

template <typename TopkWeightT>
template <bool HasDropped>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::UnpermuteTopkGrad(bool aiv0Only)
{
    MegaMoeTrainTimerFixedScope timerStage(timer_, MegaMoeTrainTimer::AIV_BW_TOPK_UNPERMUTE);
    if constexpr (g_coreType == AscendC::AIC) {
        return;
    }
    int32_t coreLen = 0;
    int32_t coreOffset = 0;
    if (aiv0Only) {
        const int32_t total = static_cast<int32_t>(m_ * topK_);
        const int32_t cores = static_cast<int32_t>(blockNum_);
        const int32_t id = static_cast<int32_t>(blockIdx_);
        const int32_t base = total / cores;
        const int32_t rem = total % cores;
        coreLen = base + (id < rem ? 1 : 0);
        coreOffset = id * base + (id < rem ? id : rem);
    } else {
        MegaMoeImpl::TilingByCore(static_cast<int32_t>(m_ * topK_), coreLen, coreOffset, 1);
    }
    __gm__ int32_t* routeToPacked = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.expandedRowIdxGather);
    using GradientBits = std::conditional_t<std::is_same_v<TopkWeightT, float>, uint32_t, uint16_t>;
    __gm__ GradientBits* routedDp = reinterpret_cast<__gm__ GradientBits*>(params_.peermemInfo.ptrTopkGrad);
    __gm__ GradientBits* gradTopk = reinterpret_cast<__gm__ GradientBits*>(gradTopkWeightsGmAddr_);
    for (int32_t route = coreOffset; route < coreOffset + coreLen; ++route) {
        const int32_t packedRow = routeToPacked[route];
        const GradientBits dpBits =
            HasDropped && packedRow < 0 ? GradientBits{0} : ReadGmByPassDCache(routedDp + packedRow);
        // Each slot has one owner. Preserve its bits and bypass cross-AIV DCache writeback.
        WriteGmByPassDCache(gradTopk + route, dpBits);
    }
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::PublishReplay()
{
    MegaMoeTrainTimerFixedScope publish(timer_, MegaMoeTrainTimer::AIV_BW_REPLAY_PUBLISH);
    CrossRankSyncInWorldSize();
    auto& peer = params_.peermemInfo;

#ifdef DEEPEP_MEGAMOE_UDMA
    const auto relay = Hy4Relay::MakeLayout(params_.tilingData->hy4RelayBase, rankId_, worldSize_,
                                           params_.tilingData->dispatchRanksPerNode);
    if (Hy4Pipe() && subBlockIdx_ == 0) {
        const auto qp = TrainingUdmaQueueForOwner(blockIdx_, rankId_, worldSize_,
                                                 params_.tilingData->dispatchRanksPerNode, blockNum_);
        Hy4Relay::DeviceIO io{peer.ptrBase, reinterpret_cast<GM_ADDR>(params_.tilingData->replaySourceX), qp};
        Hy4Relay::Post(relay, io, rankId_, blockIdx_, blockNum_, m_, k_ * 2U);
    }
#endif
    auto scratch = StageUb(MegaMoeImpl::kCopyBufferBytes).template ReinterpretCast<uint8_t>();
    Bf16Route::PublishDispatchInput(reinterpret_cast<GM_ADDR>(params_.tilingData->replaySourceX), peer.sourceTokens,
                                    params_.workspaceInfo.expandedRowIdx, peer.routeIndices, m_, k_, topK_,
                                    aivCoreIdx_, blockAivNum_, scratch);
    // X, dY and their common route table share one rank handshake.
    if (Hy4Pipe()) {
        const uint64_t bytes = uint64_t(m_) * k_ * sizeof(bfloat16_t);
        CopyContiguous(peer.sourceTokens + bytes, params_.aGmAddr, bytes, aivCoreIdx_, blockAivNum_, scratch);
        // HY4 skips the later dY handshake. Publish the active table with X and dY here.
        if (gradients_.map && aivCoreIdx_ == 0) gradients_.Begin(groupList_, false, maxOutputSize_);
    }
    {
        TPipe pipe;
        const uint64_t routes = uint64_t(m_) * topK_;
        const bool hasDropped = Bf16Route::HasDroppedRoutes(params_.workspaceInfo.expandedRowIdx, routes);
        if (!MegaMoeBF16Routing::TryGatherTopkWeights<TopkWeightT>(
                pipe, params_.probsGmAddr, params_.workspaceInfo.expandedRowIdx, peer.ptrRoutedTopkWeights,
                routes, aivCoreIdx_, blockAivNum_, true, hasDropped)) {
            using Bits = std::conditional_t<sizeof(TopkWeightT) == 2, uint16_t, uint32_t>;
            MegaMoeBF16Routing::GatherTopkWeightsFallback(
                params_.probsGmAddr, params_.workspaceInfo.expandedRowIdx, peer.ptrRoutedTopkWeights,
                routes, aivCoreIdx_, blockAivNum_, scratch.template ReinterpretCast<Bits>(),
                MegaMoeImpl::kCopyBufferBytes / sizeof(Bits), hasDropped);
        }
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
#ifdef DEEPEP_MEGAMOE_UDMA
    if (Hy4Pipe()) {
        DataSyncBarrier<MemDsbT::ALL>();

        // The existing entry barrier protects the tail of the symmetric
        // window. Reuse the publication barrier below for X and dY.
        if (subBlockIdx_ == 0) {
            const auto qp = TrainingUdmaQueueForOwner(blockIdx_,rankId_,worldSize_,
                                                       params_.tilingData->dispatchRanksPerNode,blockNum_);
            Hy4Relay::DeviceIO io{peer.ptrBase, reinterpret_cast<GM_ADDR>(params_.tilingData->replaySourceX), qp};
            Hy4Relay::Drain(relay, io);
            DataSyncBarrier<MemDsbT::ALL>();
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll<true>();
    }
#endif
    CrossRankSyncInWorldSize();
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::FetchReplay()
{
    MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_REDISPATCH_X);
    InitStageLayout();
    const MegaMoeBF16Impl::Wave::GmPeerPrefix prefix{
        reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.ptrcumsumMM)};
    const auto& peer = params_.peermemInfo;
    GlobalTensor<QuantOutType> x;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ QuantOutType*>(savedState_.ptrA));
    auto scratch = StageUb(MegaMoeImpl::kCopyBufferBytes).template ReinterpretCast<uint8_t>();
    const bool allAivReplay =
        !Hy4Pipe() && !(params_.tilingData->udmaStages & MegaMoeTransport::BackwardRedispatch);
    int32_t ping = 0;
    if (subBlockIdx_ == 0 || allAivReplay) {
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
    // A fixed worker per source serializes a concentrated route. Partition
    // the packed expert rows, then intersect each band with the saved peer
    // prefixes. Each lane retains its physical QP and the same target rows.
    const auto& tiling = *params_.tilingData;
#ifdef DEEPEP_MEGAMOE_UDMA
    const uint32_t sparseReplayLanes = MegaMoeTransport::SparseQpLanes(tiling.udmaStages);
    const bool sparseReplay = sparseReplayLanes > 0U &&
                              (tiling.udmaStages & MegaMoeTransport::BackwardRedispatch) != 0U &&
                              MegaMoeUdmaPlan::SparseActive(blockNum_, sparseReplayLanes);
#else
    constexpr uint32_t sparseReplayLanes = 0U;
    constexpr bool sparseReplay = false;
#endif
    const bool stripeReplay = !sparseReplay && tiling.shared.w1 && savedGateUpMode_ == MegaMoeBF16Impl::kSaveBf16 &&
                              !allAivReplay && tiling.dispatchRanksPerNode && worldSize_ > tiling.dispatchRanksPerNode &&
                              worldSize_ <= 128U;
    for (uint32_t e = 0; e < expertPerRank_; ++e) {
        if (!UpdateGroupParams(e)) continue;
        const uint32_t rows = Get<M_VALUE>(problemShape_);
        const auto band = GetBalancedTokenRange(rows, (blockIdx_ + e) % blockNum_, blockNum_);
        const uint32_t jobs = (stripeReplay || sparseReplay) ? worldSize_ : worldSize_ * dispatchBlockNumPerEP_;
        for (uint32_t job = (stripeReplay || sparseReplay) ? 0U : blockIdx_; job < jobs;
             job += (stripeReplay || sparseReplay) ? 1U : blockNum_) {
            const uint32_t src = (stripeReplay || sparseReplay) ? job : job / dispatchBlockNumPerEP_;
            const uint32_t begin = src ? prefix.Get((src - 1) * expertPerRank_ + e) : 0U;
            if (begin >= rows || (stripeReplay && begin >= band.start + band.count)) break;
            const uint32_t limit = src + 1 == worldSize_ ? rows : prefix.Get(src * expertPerRank_ + e);
            const uint32_t end = limit < rows ? limit : rows;
            WorkRange part{};
            if (sparseReplay) {
                const uint32_t rpn = tiling.dispatchRanksPerNode;
                const auto qp = TrainingUdmaQueueForOwner(blockIdx_, rankId_, worldSize_, rpn, blockNum_);
                if (!MegaMoeUdmaPlan::UseUdmaForPeer(rankId_, src, worldSize_, rpn, sparseReplayLanes)) {
                    part = GetBalancedTokenRange(end - begin, blockIdx_, blockNum_);
                } else {
                    uint32_t lane = 0U;
                    if (MegaMoeUdmaPlan::TokenPeerLane(rankId_, src, qp, worldSize_, rpn, blockNum_,
                                                       sparseReplayLanes, lane)) {
                        part = GetBalancedTokenRange(end - begin, lane, sparseReplayLanes);
                    }
                }
            } else {
                part = GetBalancedTokenRange(end - begin, job % dispatchBlockNumPerEP_, dispatchBlockNumPerEP_);
            }
            if (stripeReplay) {
                if (end <= band.start) continue;
                const uint32_t lo = begin > band.start ? begin : band.start;
                const uint32_t hi = end < band.start + band.count ? end : band.start + band.count;
                part.start = lo - begin;
                part.count = hi - lo;
            }
            if (part.count == 0) continue;
            if (allAivReplay) {
                const auto sub = GetBalancedTokenRange(part.count, subBlockIdx_, 2U);
                if (sub.count == 0) continue;
                const uint32_t sourceRow = preSumBeforeRankWorkSpace_(src * expertPerRank_ + e) + part.start + sub.start;
                const uint64_t target = cumMRows_ + begin + part.start + sub.start;
                CopyDispatchedGradRows(x[target * k_], src, sourceRow, sub.count, ping,
                                       MegaMoeTransport::BackwardRedispatch);
                continue;
            }
            const uint32_t sourceRow = preSumBeforeRankWorkSpace_(src * expertPerRank_ + e) + part.start;
            const uint64_t target = cumMRows_ + begin + part.start;
            if (subBlockIdx_ == 0) {
#ifdef DEEPEP_MEGAMOE_UDMA
                const bool remote = MegaMoeUdmaPlan::UseUdmaForPeer(
                                        rankId_, src, worldSize_, tiling.dispatchRanksPerNode, sparseReplayLanes) &&
                                    (tiling.udmaStages & MegaMoeTransport::BackwardRedispatch);
                const bool paired = remote && !Hy4Pipe() && Bf16DispatchPairFits(part.count, Bf16Route::kIndexBatch);
                const auto requestWeights = [&]() __aicore__ {
                    const auto qp = TrainingUdmaQueueForOwner(blockIdx_, rankId_, worldSize_,
                                                              tiling.dispatchRanksPerNode, blockNum_);
                    aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
                        savedState_.ptrDispatchedTopkWeights + target * sizeof(TopkWeightT),
                        peer.ptrRoutedTopkWeights + uint64_t(sourceRow) * sizeof(TopkWeightT), nullptr,
                        part.count * sizeof(TopkWeightT), src, qp);
                    if (!paired && !Hy4Pipe()) aclshmemx_udma_qp_quiet(src, qp);
                };
                // One short X batch can drain p on the same queue.
                if (paired) requestWeights();
#endif
                if (!Hy4Pipe()) {
                    CopyDispatchedGradRows(x[target * k_], src, sourceRow, part.count, ping,
                                           MegaMoeTransport::BackwardRedispatch);
                }
#ifdef DEEPEP_MEGAMOE_UDMA
                if (remote && !paired) requestWeights();
#endif
                if (Hy4Pipe()) {
                    CopyDispatchedGradRows(x[target * k_], src, sourceRow, part.count, ping,
                                           MegaMoeTransport::BackwardRedispatch);
                }
#ifdef DEEPEP_MEGAMOE_UDMA
                // When X is relayed the routing weights still come from src.
                const auto relay = Hy4Relay::MakeLayout(params_.tilingData->hy4RelayBase, rankId_, worldSize_,
                                                       params_.tilingData->dispatchRanksPerNode);
                if (Hy4Pipe() && relay.Remote(src) &&
                    MegaMoeUdmaPlan::UseUdmaForPeer(rankId_, src, worldSize_, tiling.dispatchRanksPerNode,
                                                    sparseReplayLanes) &&
                    (params_.tilingData->udmaStages & MegaMoeTransport::BackwardRedispatch)) {
                    const auto qp = TrainingUdmaQueueForOwner(blockIdx_, rankId_, worldSize_,
                                                             params_.tilingData->dispatchRanksPerNode, blockNum_);
                    aclshmemx_udma_qp_quiet(src, qp);
                }
#endif
            } else {
#ifdef DEEPEP_MEGAMOE_UDMA
                if (MegaMoeUdmaPlan::UseUdmaForPeer(rankId_, src, worldSize_, tiling.dispatchRanksPerNode,
                                                    sparseReplayLanes) &&
                    (params_.tilingData->udmaStages & MegaMoeTransport::BackwardRedispatch)) continue;
#endif
                const auto weights = GetRankWinAddrWithOffset(bf16WinRankAddr, src, peer.ptrRoutedTopkWeights - peer.ptrBase);
                CopyContiguous(savedState_.ptrDispatchedTopkWeights + target * sizeof(TopkWeightT),
                               weights + uint64_t(sourceRow) * sizeof(TopkWeightT),
                               uint64_t(part.count) * sizeof(TopkWeightT), 0, 1, scratch);
            }
        }
        if (Hy4Pipe()) {
            // Each worker owns its GET queue. Drain the local row copies as well.
            if (subBlockIdx_ == 0) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
            PipeBarrier<PIPE_ALL>();
            DataSyncBarrier<MemDsbT::ALL>();
            AtomicAdd(DynamicOrderSlot(e), int32_t(1));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            if (subBlockIdx_ == 0) {
                // Existing dY dispatcher publishes bwFlagDispatch_ for dHp.
                // No group fence between expert e's dY and expert e+1's X.
                DispatchTokensBackward(bwWs_.ptrDO + cumMRows_ * k_ * sizeof(bfloat16_t), e);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
        }
        cumMRows_ += rows;
    }
    if (subBlockIdx_ == 0 || allAivReplay) {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
    if (allAivReplay) {
        cumMRows_ = 0;
        for (uint32_t e = 0; e < expertPerRank_; ++e) {
            if (!UpdateGroupParams(e)) continue;
            const uint32_t rows = Get<M_VALUE>(problemShape_);
            for (uint32_t job = blockIdx_; job < worldSize_ * dispatchBlockNumPerEP_; job += blockNum_) {
                const uint32_t src = job / dispatchBlockNumPerEP_;
                const uint32_t begin = src ? prefix.Get((src - 1) * expertPerRank_ + e) : 0U;
                if (begin >= rows) continue;
                const uint32_t limit = src + 1 == worldSize_ ? rows : prefix.Get(src * expertPerRank_ + e);
                const auto part = GetBalancedTokenRange((limit < rows ? limit : rows) - begin,
                                                       job % dispatchBlockNumPerEP_, dispatchBlockNumPerEP_);
                if (part.count == 0) continue;
                const auto sub = GetBalancedTokenRange(part.count, subBlockIdx_, 2U);
                if (sub.count == 0) continue;
                const uint32_t sourceRow = preSumBeforeRankWorkSpace_(src * expertPerRank_ + e) + part.start + sub.start;
                const uint64_t target = cumMRows_ + begin + part.start + sub.start;
                const auto weights =
                    GetRankWinAddrWithOffset(bf16WinRankAddr, src, peer.ptrRoutedTopkWeights - peer.ptrBase);
                CopyContiguous(savedState_.ptrDispatchedTopkWeights + target * sizeof(TopkWeightT),
                               weights + uint64_t(sourceRow) * sizeof(TopkWeightT),
                               uint64_t(sub.count) * sizeof(TopkWeightT), 0, 1, scratch);
            }
            cumMRows_ += rows;
        }
    }
    cumMRows_ = 0;
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::PublishDy()
{
    MegaMoeTrainTimerFixedScope timerStage(timer_, MegaMoeTrainTimer::AIV_BW_GATHER);
    auto scratch = StageUb(MegaMoeImpl::kCopyBufferBytes).template ReinterpretCast<uint8_t>();
    if (params_.tilingData->replaySourceX) {
        // Replay already published the same physical route table.
        CopyContiguous(params_.peermemInfo.sourceTokens, params_.aGmAddr, uint64_t(m_) * k_ * 2,
                       aivCoreIdx_, blockAivNum_, scratch);
    } else {
        Bf16Route::PublishDispatchInput(params_.aGmAddr, params_.peermemInfo.sourceTokens,
                                       params_.workspaceInfo.expandedRowIdx, params_.peermemInfo.routeIndices,
                                       m_, k_, topK_, aivCoreIdx_, blockAivNum_, scratch);
    }
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::FetchReplayAndPublishDy()
{
    FetchReplay();
    // Every reader on this card must finish before its workers announce readiness to peers.
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    CrossRankSyncInWorldSize();
    PublishDy();
}

template <typename TopkWeightT>
__aicore__ inline void MegaMoeBF16Backward<TopkWeightT>::Process(bool dyPublishedDuringShared,
                                                                 bool doDispatchedDuringShared, bool w2PreRestored,
                                                                 bool w1PreRestored, bool deferredSharedGrads)
{
    w2PreRestored_ = w2PreRestored;
    w1PreRestored_ = w1PreRestored;
    // P0 staging (gather slots / count-table restore / dispatch ring) is a
    // fixed static UB window above the P1/P2 tile region (StageUb), so P0
    // needs no TPipe and no ownership handover into P1.  P5/P6 allocate
    // their reduction buffers in local pipes.
    InitStageLayout();
    bwdUdmaWorkers_ = BackwardReplicaWeightWorkers();
    InitStaggeredReplicaSchedule();
    // The Host-side token-table clear is ordered before this kernel on the
    // same stream. The entry device synchronization makes that local
    // ordering visible to every peer without a Host stream synchronize or
    // aclshmem_barrier_all.
    if (!dyPublishedDuringShared && !deferredSharedGrads) CrossRankSyncInWorldSize();

#ifdef DEEPEP_MEGAMOE_UDMA
    MegaMoeBackwardRestore::UdmaGetState w1UdmaState{};
#endif

    // ---- P0-A: publish source-token dY and this microbatch's route table (all AIV) ----
    if constexpr (g_coreType == AscendC::AIV) {
        if (!doDispatchedDuringShared) {
            if (deferredSharedGrads) {
                if (subBlockIdx_ == 1) {
                    // AIV1 just finished SharedSwiGLU -> GM and enters P1 directly.
                    // Advance its peer sync counter to match AIV0's two Aiv0CrossRankSync calls.
                    AdvanceAiv1SyncCounter(2);
                } else {
                    // AIV0 owns all P0 comm continuously from t=0:
                    // Gather -> CrossRankSync -> RestoreTokenPerExpert -> Bucket 0 (Home Shim) Staged dO Dispatch
                    // -> W2 Prefetch -> Bucket 1/2 dO Dispatch.
                    Aiv0CrossRankSync(0U);
                    if (gradients_.map && blockIdx_ == 0)
                        gradients_.Begin(groupList_, false, maxOutputSize_);
                    if (UseStagedWave(0)) {
                        const MegaMoeBF16Impl::Wave::GmPeerPrefix prefix{
                            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.ptrcumsumMM)};
                        uint32_t nonempty = 0;
                        if (dynamicReplicaSchedule_) {
                            int64_t cursor = 0;
                            for (uint32_t expert = 0; expert < expertPerRank_; ++expert) {
                                const int64_t rows = NextPhysicalRows(expert, cursor);
                                if (rows <= 0) continue;
                                if (expert % blockNum_ == blockIdx_ && UseStagedWave(nonempty)) {
                                    const WavePlan plan(rows, n_ / 2, blockNum_, 0, 0);
                                    AtomicAdd(WaveChunkSlot(expert),
                                              static_cast<int32_t>(plan.SelectChunkTiles(
                                                  prefix, worldSize_, expertPerRank_, expert,
                                                  params_.tilingData->dispatchRanksPerNode)));
                                }
                                ++nonempty;
                            }
                        } else {
                            for (uint32_t visit = 0; visit < ExpertVisits(); ++visit) {
                                uint32_t expert;
                                if (!SelectExpert(visit, expert)) continue;
                                int64_t base;
                                const int64_t rows = ExpertRows(expert, base);
                                if (rows <= 0) continue;
                                if (expert % blockNum_ == blockIdx_ && UseStagedWave(nonempty)) {
                                    const WavePlan plan(rows, n_ / 2, blockNum_, 0, 0);
                                    AtomicAdd(WaveChunkSlot(expert),
                                              static_cast<int32_t>(plan.SelectChunkTiles(
                                                  prefix, worldSize_, expertPerRank_, expert,
                                                  params_.tilingData->dispatchRanksPerNode)));
                                }
                                ++nonempty;
                            }
                        }
                    }
                    {
                        MegaMoeTrainTimerFixedScope timerStage(timer_, MegaMoeTrainTimer::AIV_BW_GATHER);
                        auto scratch = StageUb(MegaMoeImpl::kCopyBufferBytes).template ReinterpretCast<uint8_t>();
                        Bf16Route::PublishDispatchInput(
                            params_.aGmAddr, params_.peermemInfo.sourceTokens, params_.workspaceInfo.expandedRowIdx,
                            params_.peermemInfo.routeIndices, m_, k_, topK_, blockIdx_, blockNum_, scratch);
                    }
                    Aiv0Barrier(1U);
                    Aiv0CrossRankSync(2U);
                    {
                        MegaMoeTrainTimerFixedScope timerStage(timer_, MegaMoeTrainTimer::AIV_BW_RESTORE_TABLE);
                        int32_t perRank = static_cast<int32_t>(perRankStridesInTokenPerExpert_);
                        LocalTensor<int32_t> tmpBuffer =
                            StageUb(perRank * sizeof(int32_t)).template ReinterpretCast<int32_t>();
                        for (int32_t sourceRank = static_cast<int32_t>(blockIdx_);
                             sourceRank < static_cast<int32_t>(worldSize_); sourceRank += static_cast<int32_t>(blockNum_)) {
                            DataCopy(tmpBuffer, savedTokenPerExpert_[sourceRank * perRank], perRank);
                            SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                            WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                            DataCopy(tokenPerExpertWin_[sourceRank * perRank], tmpBuffer, perRank);
                            SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                            WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                        }
                    }
                    Aiv0Barrier(3U);
                }
            } else {
                const bool publishActive = gradients_.map && !Hy4Pipe();
                if (publishActive && aivCoreIdx_ == 0)
                    gradients_.Begin(groupList_, false, maxOutputSize_);
                PrepareWaveChunks();
                if (!dyPublishedDuringShared) PublishDy();
                // Only one lane writes Active, while different lanes notify the peers.
                if (!dyPublishedDuringShared || publishActive) SyncAll<true>();

                // The shared path keeps the mixed-core fence after local publish. The
                // bulk peer pull starts only after that fence and this rank handshake.
                if (!Hy4Pipe()) CrossRankSyncInWorldSize();

                RestoreTokenPerExpert();
                SyncAll<true>();
            }

            if (Hy4Pipe()) {
                FetchReplay();
            } else if (subBlockIdx_ == 0) {
                // AIV0s pull peers' raw route dY into packed dO for all experts.
                // For saved modes (bf16/mxfp8), interleave fine-grained 256-row W2
                // panel fetches between Bucket 0 Home shim experts so dO Dispatch
                // never stalls AIC_BW_DHP while replica W2 finishes right on time.
                const bool needP0Restore = !w2PreRestored_ && params_.tilingData->restoreReplicasInKernel != 0U &&
                                           bwWs_.ptrRestoreReady != nullptr && gradients_.map != nullptr;
                const bool useInterleavedW2 = needP0Restore && staggeredReplicaSchedule_ &&
                                              savedGateUpMode_ != MegaMoeBF16Impl::kSaveNone;
                MegaMoeBackwardRestore::W2PanelStepper w2Stepper;
                if (useInterleavedW2) {
                    w2Stepper.Init(gradients_.regions, 0ULL, reinterpret_cast<GM_ADDR>(gradients_.map), rankId_,
                                   worldSize_, gradients_.home, params_.tilingData->restoreReplicasInKernel, k_,
                                   n_ / 2U, params_.b2GmAddr, params_.tilingData->replicaWeightOffset,
                                   bwWs_.ptrRestoreReady, reinterpret_cast<GM_ADDR>(params_.tilingData->peerHomeWeights),
                                   timer_);
                }
                const auto p0Stage = (savedGateUpMode_ == MegaMoeBF16Impl::kSaveNone)
                                         ? MegaMoeBackwardRestore::RestoreStage::kBoth
                                         : MegaMoeBackwardRestore::RestoreStage::kW2Only;
                bool p0Restored = false;
                auto runP0Restore = [&]() __aicore__ {
                    if (needP0Restore && !p0Restored && !useInterleavedW2) {
                        MegaMoeBackwardRestore::RestoreReplicas(
                            gradients_.regions, 0ULL, reinterpret_cast<GM_ADDR>(gradients_.map), rankId_, worldSize_,
                            gradients_.home, params_.tilingData->restoreReplicasInKernel, k_, n_ / 2U, params_.bGmAddr,
                            params_.b2GmAddr, params_.tilingData->replicaWeightOffset, bwWs_.ptrRestoreReady,
                            savedGateUpMode_ == MegaMoeBF16Impl::kSaveNone,
                            reinterpret_cast<GM_ADDR>(params_.tilingData->peerHomeWeights), timer_, p0Stage, 0);
                        p0Restored = true;
                    }
                };
                const uint32_t w2PanelsTotal = MegaMoeBackwardRestore::PanelCount(k_);
                const uint32_t w2StepBudget = (shimEnd_ > 0U)
                                                  ? ((w2PanelsTotal + shimEnd_) / (shimEnd_ + 1U))
                                                  : w2PanelsTotal;
                // Dynamic ready-expert pools on AIV0 core 0 (zero hardcoded BW constants):
                // - priorityPool: Replica + SharedHome experts (selected immediately once W2 is 100% ready on all 32 workers)
                // - homePool: regular Home experts (automatically serve as dynamic compute shims while W2 is in flight)
                uint8_t priorityPool[64] = {};
                uint8_t homePool[64] = {};
                bool priorityDone[64] = {};
                uint32_t priorityCount = 0U;
                uint32_t homeCount = 0U;
                uint32_t homeCursor = 0U;
                if (dynamicReplicaSchedule_ && blockIdx_ == 0U) {
                    int64_t cursor = 0;
                    for (uint32_t e = 0U; e < expertPerRank_; ++e) {
                        if (NextPhysicalRows(e, cursor) <= 0) continue;
                        if (e >= gradients_.home || gradients_.SharedHome(e)) {
                            priorityPool[priorityCount++] = static_cast<uint8_t>(e);
                        } else {
                            homePool[homeCount++] = static_cast<uint8_t>(e);
                        }
                    }
                }
                cumMRows_ = 0;
                uint32_t nonemptyOrdinal = 0;
                uint32_t precedingTiles = 0;
                for (uint32_t visit = 0; visit < ExpertVisits(); ++visit) {
                    if (dynamicReplicaSchedule_ && blockIdx_ == 0U) {
                        int32_t chosen = -1;
                        // 1. Prefer any pending SharedHome or W2-prefix-ready Replica expert.
                        // Paired with AIC ReadyOperandCopy, 75% panel prefix across all 32 workers
                        // avoids waiting for 100% completion while ensuring the tail panels finish
                        // during this replica's dO dispatch + early K-loop.
                        for (uint32_t i = 0U; i < priorityCount; ++i) {
                            if (priorityDone[i]) continue;
                            const uint32_t e = priorityPool[i];
                            if (e < gradients_.home || w2Stepper.IsSlotPrefixReadyAllWorkers(e)) {
                                chosen = static_cast<int32_t>(e);
                                priorityDone[i] = true;
                                break;
                            }
                        }
                        // 2. Otherwise pick the next Home expert as an automatic dynamic shim.
                        if (chosen < 0 && homeCursor < homeCount) {
                            chosen = static_cast<int32_t>(homePool[homeCursor++]);
                        }
                        // 3. Fallback if all Home experts are exhausted: pick the next pending replica.
                        if (chosen < 0) {
                            for (uint32_t i = 0U; i < priorityCount; ++i) {
                                if (!priorityDone[i]) {
                                    chosen = static_cast<int32_t>(priorityPool[i]);
                                    priorityDone[i] = true;
                                    break;
                                }
                            }
                        }
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                        WriteGmByPassDCache(DynamicOrderSlot(visit), chosen + 1);
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                    }
                    if (!dynamicReplicaSchedule_ && staggeredReplicaSchedule_ && visit == shimEnd_) {
                        runP0Restore();
                    }
                    uint32_t expertIdx;
                    if (!UpdateScheduledExpert(visit, expertIdx)) continue;
                    const int64_t expertRowBase = cumMRows_;
                    GM_ADDR dst = bwWs_.ptrDO + expertRowBase * k_ * sizeof(bfloat16_t);
                    if (UseStagedWave(nonemptyOrdinal)) {
                        const auto plan = MakeWavePlan(expertIdx, Get<M_VALUE>(problemShape_), precedingTiles);
                        DispatchStagedBackward(dst, expertIdx, plan);
                        precedingTiles += plan.tiles;
                    } else {
                        DispatchTokensBackward(dst, expertIdx);
                    }
                    ++nonemptyOrdinal;
                    cumMRows_ += Get<M_VALUE>(problemShape_);
                    if (useInterleavedW2 && w2Stepper.Pending()) {
                        if (dynamicReplicaSchedule_) {
                            if (blockIdx_ == 0U) {
                                const int32_t aicDone = ReadGmByPassDCache(AicDoneSlot());
                                const int32_t lead = static_cast<int32_t>(visit + 1U) - aicDone;
                                uint32_t panels = 0U;
                                if (homeCursor >= homeCount) {
                                    panels = w2Stepper.RemainingPanels();
                                } else if (lead <= 0) {
                                    panels = 2U;
                                } else if (lead == 1) {
                                    panels = 4U;
                                } else {
                                    panels = 5U;
                                }
                                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                                WriteGmByPassDCache(W2StepSlot(visit), static_cast<int32_t>(panels) + 1);
                                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                            }
                            int32_t encodedStep = 0;
                            do {
                                encodedStep = ReadGmByPassDCache(W2StepSlot(visit));
                            } while (encodedStep == 0);
                            w2Stepper.StepPanels(static_cast<uint32_t>(encodedStep - 1));
                        } else if (visit < shimEnd_) {
                            w2Stepper.StepPanels(w2StepBudget);
                        } else {
                            w2Stepper.Drain();
                        }
                    }
                }
                if (useInterleavedW2) {
                    w2Stepper.Drain();
                } else {
                    runP0Restore();
                }
#ifdef DEEPEP_MEGAMOE_UDMA
                // Submit replica W1 UDMA GET AFTER all dO Dispatch and W2PanelStepper finish,
                // so W1 (51 MiB) rides the completely idle HCCS window throughout P1
                // (SwiGLU + GMM2Grad) with zero contention against dO Dispatch!
                if (bwdUdmaWorkers_ > 0U && !w1PreRestored_ && !w1UdmaState.submitted) {
                    MegaMoeBackwardRestore::SubmitUdmaReplicaGet(
                        gradients_.regions, 0ULL, reinterpret_cast<GM_ADDR>(gradients_.map), rankId_, worldSize_,
                        gradients_.home, params_.tilingData->restoreReplicasInKernel, k_, n_ / 2U, params_.bGmAddr,
                        params_.tilingData->replicaWeightOffset, 0U, bwdUdmaWorkers_,
                        reinterpret_cast<GM_ADDR>(params_.tilingData->peerHomeWeights), w1UdmaState, timer_,
                        params_.tilingData->dispatchRanksPerNode,
                        MegaMoeTransport::SparseQpSpec(params_.tilingData->udmaStages));
                }
#endif
            }
        }
    }

    // ---- P0-C: save=none GMM1 recompute ----
    // BF16/MXFP8 modes consume the matching forward-persistent gate/up in P1.
    // Only save=none recomputes GMM1 into backward GM scratch. The AIC does
    // not hand these results through AIV UB, so it can overlap P0-A/P0-B.
    if (savedGateUpMode_ == MegaMoeBF16Impl::kSaveNone) {
        if (TransposedWeights()) {
            GMM1RecomputePhase<true>();
        } else {
            GMM1RecomputePhase<false>();
        }
    }

    // ---- P1: GMM2 dHp + SwiGLU backward epilogue ----
    // GM output: AICs wait for a Wave block or a complete expert before reading dO.
    // AIVs wait for the dHp rows they consume when slice readiness is enabled;
    // otherwise they wait for all expert arrivals. Each owner replaces dHp
    // with Hp after its dP/Hp/dZ computation has consumed the original value.
    // The save=none GM path also waits for the corresponding recompute rows.
    // UB output: AIC alternates dHp tiles between paired AIV slots, with a
    // completion handshake before reuse. Gate/Up comes from P0-C scratch.
    // P0 staging is disjoint from both work paths.
    const bool useGmDataGrad = UseGmDxPhase();
    // For recompute, only P1 needs GM dHp so one AIV can reduce a full row.
    // The later dX/Combine and dW phases keep their existing ownership.
    if (useGmDataGrad || MegaMoeBF16Impl::UseWholeRowTopkGrad(savedGateUpMode_, n_ / 2)) {
        if (TransposedWeights()) {
            GMM2GradPhase<true, true>();
        } else {
            GMM2GradPhase<false, true>();
        }
    } else {
        if (TransposedWeights()) {
            GMM2GradPhase<true, false>();
        } else {
            GMM2GradPhase<false, false>();
        }
    }
    if (!useGmDataGrad) {
        const int32_t p1OutstandingMask = vecSetSyncCom_;
        if constexpr (g_coreType == AscendC::AIC) {
            if ((p1OutstandingMask & 1) != 0) {
                {
                    MegaMoeTrainTimerWaitScope timerWait(timer_, MegaMoeTrainTimer::AIC_BW_DX_UB_WAIT);
                    WaitForVector(BW_P1_EVENT);
                }  // AIV0 wrote its last dZ tile
            }
            if ((p1OutstandingMask & 2) != 0) {
                {
                    MegaMoeTrainTimerWaitScope timerWait(timer_, MegaMoeTrainTimer::AIC_BW_DX_UB_WAIT);
                    WaitForVector(BW_P1_EVENT + FLAG_ID_MAX);
                }  // AIV1 wrote the last dZ tile
            }
            if (UseExpertDx()) {
                // ExpertDx waits on each expert's dZ. Plan the dW panels during this gap.
                PlanDw();
            } else {
                // Pair-local events cover only local tiles; P2/P3 require every AIV's dZ stores.
                const int32_t p1ReadyTarget = 2 * static_cast<int32_t>(blockNum_);
                {
                    MegaMoeTrainTimerWaitScope timerWait(timer_, MegaMoeTrainTimer::AIC_SYNC_WAIT);
                    while (ReadGmByPassDCache(bwFlagAiv1Ready_) < p1ReadyTarget) {
                        const int64_t start = GetSystemCycle();
                        while (GetSystemCycle() - start < 100) {
                        }
                    }
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                }
            }
        }
    }
    if constexpr (g_coreType == AscendC::AIV) {
        // Every AIV retires its dZ/Hp/dpPartials MTE3 writes before these
        // arrivals. save=none AICs consume bwFlagAiv1Ready_ at the P1 exit;
        // saved modes instead use per-expert dzReady before dW2/P2.
        PipeBarrier<PIPE_ALL>();
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AtomicAdd((__gm__ int32_t*)bwFlagAiv1Ready_, int32_t(1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AtomicAdd((__gm__ int32_t*)bwFlagHDone_, int32_t(1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    }
    // Reuse the published dispatch order for saved BF16. Earlier home
    // experts can run dW2 and dX while a late replica finishes SwiGLU.
    // Physical row bases, owner SUM order and the dZ fences stay unchanged.
    if (dynamicReplicaSchedule_ && savedGateUpMode_ != MegaMoeBF16Impl::kSaveBf16) {
        staggeredReplicaSchedule_ = false;
        dynamicReplicaSchedule_ = false;
        prioritizeReplicas_ = true;
    }

    // ---- P2: packed dX GEMM + Combine (AIC + AIV0) ----
    // Saved modes wait for each expert's dzReady, compute dW2, and retire
    // all AIC dO readers before overwriting dO with GM dX. AIV0 waits for
    // that expert's dxReady before Combine. HY4 replay reuses the dead Gate
    // band for dX. Other save=none paths keep their full P1 barrier.
    if (g_coreType == AscendC::AIV && subBlockIdx_ == 1 && gradients_.map) {
        // P1 released all its credits. P2 needs only AIC and AIV0, so this
        // lane can retire owner tiles while dX and other WGrad GEMMs run.
        if constexpr (g_coreType == AscendC::AIV) {
            // AIV1 skipped the two AIV0 exchanges. Round two of slot 2 follows
            // every peer's Active publication, including peers with no local rows.
            if ((deferredSharedGrads || doDispatchedDuringShared) && gradients_.sharedHomes) {
                WaitUntilGmFlagAtLeast(Aiv0Arrivals(2U), static_cast<int32_t>(2U * blockNum_));
            }
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
            const uint32_t sparseLanes = MegaMoeTransport::SparseQpLanes(params_.tilingData->udmaStages);
            gradients_.BindUdma(reinterpret_cast<GM_ADDR>(params_.tilingData->ownerDwScratch), blockIdx_, blockNum_,
                                MegaMoeBalance::GradientTiles::kOwnerWeightLanes, sparseLanes,
                                params_.tilingData->dispatchRanksPerNode);
#endif
            gradients_.Reduce(blockIdx_, blockNum_, gradWeight1GmAddr_, gradWeight2GmAddr_, useGmDataGrad, timer_,
                              bwWs_.ptrOwnerAssist);
        }
    } else {
        if constexpr (g_coreType == AscendC::AIV) {
            if (subBlockIdx_ == 0 && !w1PreRestored_ && params_.tilingData->restoreReplicasInKernel != 0U &&
                bwWs_.ptrRestoreReady != nullptr && gradients_.map != nullptr &&
                savedGateUpMode_ != MegaMoeBF16Impl::kSaveNone) {
#ifdef DEEPEP_MEGAMOE_UDMA
                if (bwdUdmaWorkers_ > 0U && w1UdmaState.submitted) {
                    MegaMoeBackwardRestore::RetireUdmaReplicaGet(
                        bwWs_.ptrRestoreReady, params_.tilingData->restoreReplicasInKernel, k_, n_ / 2U, 0U,
                        bwdUdmaWorkers_, w1UdmaState, timer_);
                } else
#endif
                {
                    // Pull replica W1 on AIV0 during P2's idle Combine-wait window
                    // while AIC computes dW2 and early dW1 (neither reads W1).
                    MegaMoeBackwardRestore::RestoreReplicas(
                        gradients_.regions, 0ULL, reinterpret_cast<GM_ADDR>(gradients_.map), rankId_, worldSize_,
                        gradients_.home, params_.tilingData->restoreReplicasInKernel, k_, n_ / 2U, params_.bGmAddr,
                        params_.b2GmAddr, params_.tilingData->replicaWeightOffset, bwWs_.ptrRestoreReady, false,
                        reinterpret_cast<GM_ADDR>(params_.tilingData->peerHomeWeights), timer_,
                        MegaMoeBackwardRestore::RestoreStage::kW1Only, 0);
                }
            }
        }
        if (useGmDataGrad) {
            if (TransposedWeights()) {
                GMM1GradPhase<true, true>();
            } else {
                GMM1GradPhase<false, true>();
            }
        } else {
            if (TransposedWeights()) {
                GMM1GradPhase<true, false>();
            } else {
                GMM1GradPhase<false, false>();
            }
        }
    }
    if constexpr (g_coreType == AscendC::AIC) {
        if (!useGmDataGrad || UseDxRing()) {
            // Tail sync: ensure AIV0 consumed every dX tile before P3/P4.

            if (vecSetSyncCom_ == 1) {
                {
                    MegaMoeTrainTimerWaitScope timerWait(timer_, MegaMoeTrainTimer::AIC_BW_DX_UB_WAIT);
                    WaitForVector(0);
                }
            } else if (vecSetSyncCom_ >= 2) {
                {
                    MegaMoeTrainTimerWaitScope timerWait(timer_, MegaMoeTrainTimer::AIC_BW_DX_UB_WAIT);
                    WaitForVector(gmm2PingPongIdx_);
                }
                {
                    MegaMoeTrainTimerWaitScope timerWait(timer_, MegaMoeTrainTimer::AIC_BW_DX_UB_WAIT);
                    WaitForVector(1 - gmm2PingPongIdx_);
                }
            }
        }
    }

    // ---- P3 dW1 / save=none P4 dW2 (AIC), overlapped with P5 (AIV) ----
    // Saved-mode dW2 has already run per expert immediately before P2 dX.
    if constexpr (g_coreType == AscendC::AIC) {
        if (deferredSharedGrads) {
            // Compute shared dX right after P2 (dW2/early dW1/dX) instead of P1 tail so
            // Replica E8's dW2/dW1 start ~800 us earlier; publishes sharedDxDone for AIV0 P5.
            MegaMoeSharedBF16::RunDeferredSharedDx(params_.tilingData->shared, bwWs_.ptrSharedSync, timer_);
        }
        if (TransposedWeights()) {
            GMM1DWPhase<true>();
        } else {
            GMM1DWPhase<false>();
        }

        {
            MegaMoeTrainTimerWaitScope timerWait(timer_, MegaMoeTrainTimer::AIC_SYNC_WAIT);
            while (2 * static_cast<int32_t>(blockNum_) != ReadGmByPassDCache(bwFlagHDone_)) {
                const int64_t start = GetSystemCycle();
                while (GetSystemCycle() - start < 100) {
                }
            }
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        }

        if (!useGmDataGrad) {
            if (TransposedWeights()) {
                GMM2DWPhase<true>();
            } else {
                GMM2DWPhase<false>();
            }
        }
        if (deferredSharedGrads) {
            MegaMoeSharedBF16::RunDeferredSharedWeightGrads(params_.tilingData->shared, timer_);
        }
    }

    if constexpr (g_coreType == AscendC::AIV) {
        const bool hasDropped =
            Bf16Route::HasDroppedRoutes(params_.workspaceInfo.expandedRowIdx, static_cast<uint64_t>(m_) * topK_);
        if (gradients_.map != nullptr) {
            // The saved path consumes every expert's dX release in Combine.
            // This also fences its dP partials. Both return planes are disjoint,
            // so publish them together before reading either one.
            const bool publishTogether = savedGateUpMode_ == MegaMoeBF16Impl::kSaveBf16 || UseRecomputeReuseDO();
            if (subBlockIdx_ == 0) {
                auto sendDp = [&]() __aicore__ {
                    TPipe topkGradPipe;
                    TopkGradBuffInit(&topkGradPipe);
                    ReduceAndRouteTopkGrad(true);
                    PipeBarrier<PIPE_ALL>();
                    topkGradPipe.Destroy();
                };
                PipeBarrier<PIPE_ALL>();
                if (publishTogether) sendDp();
                Aiv0CrossRankSync(5U);
                if (deferredSharedGrads) {
                    auto* sharedDxDone =
                        reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrSharedSync) + 15U * INT_CACHELINE;
                    while (ReadGmByPassDCache(sharedDxDone) < static_cast<int32_t>(blockNum_)) {
                    }
                    DataSyncBarrier<MemDsbT::ALL>();
                }
                if (hasDropped) {
                    UnpermuteBackward<true>(true);
                } else {
                    UnpermuteBackward(true);
                }
                if (!publishTogether) {
                    Aiv0CrossRankSync(6U);
                    sendDp();
                    Aiv0CrossRankSync(7U);
                }
                if (hasDropped) {
                    UnpermuteTopkGrad<true>(true);
                } else {
                    UnpermuteTopkGrad(true);
                }
                PipeBarrier<PIPE_ALL>();
                if (gradients_.sharedHomes && bwWs_.ptrOwnerAssist != nullptr) {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                    const uint32_t sparseLanes = MegaMoeTransport::SparseQpLanes(params_.tilingData->udmaStages);
                    const uint32_t tokenQp = TrainingUdmaQueueForOwner(
                        blockIdx_, rankId_, worldSize_, params_.tilingData->dispatchRanksPerNode, blockNum_);
#else
                    constexpr uint32_t sparseLanes = 0U;
                    constexpr uint32_t tokenQp = 0U;
#endif
                    gradients_.AssistReduce(blockIdx_, blockNum_, gradWeight1GmAddr_, gradWeight2GmAddr_, useGmDataGrad,
                                            bwWs_.ptrOwnerAssist,
                                            reinterpret_cast<GM_ADDR>(params_.tilingData->ownerDwScratch), tokenQp,
                                            sparseLanes, timer_);
                    PipeBarrier<PIPE_ALL>();
                }
            } else {
                // Match AIV0's epoch before the final window reuse barrier.
                AdvanceAiv1SyncCounter(publishTogether ? 1 : 3);
            }
            ClearEmptyExpertGradWeights();
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
            ResetTokenPerExpert();
            SyncAll<true>();
            CrossRankSyncInWorldSize();
        } else {
            // AICs write non-empty experts' weight gradients. Use all paired
            // AIVs for the empty-expert zero fill so no single core clears a
            // complete weight plane and the writes overlap the AIC GEMMs.
            ClearEmptyExpertGradWeights();
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
            CrossRankSyncInWorldSize();

            if (deferredSharedGrads) {
                auto* sharedDxDone =
                    reinterpret_cast<__gm__ int32_t*>(bwWs_.ptrSharedSync) + 15U * INT_CACHELINE;
                while (ReadGmByPassDCache(sharedDxDone) < static_cast<int32_t>(blockNum_)) {
                }
                DataSyncBarrier<MemDsbT::ALL>();
            }
            // P5: unpermute dX.
            if (hasDropped) {
                UnpermuteBackward<true>();
            } else {
                UnpermuteBackward();
            }
            SyncAll<true>();

            // Finish the dX phase on all ranks before starting the dP exchange.
            CrossRankSyncInWorldSize();

            TPipe topkGradPipe;
            TopkGradBuffInit(&topkGradPipe);

            ReduceAndRouteTopkGrad();
            PipeBarrier<PIPE_ALL>();
            topkGradPipe.Destroy();
            SyncAll<true>();

            // Finish remote dP writes before the source ranks restore TopK order.

            CrossRankSyncInWorldSize();

            if (hasDropped) {
                UnpermuteTopkGrad<true>();
            } else {
                UnpermuteTopkGrad();
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();

            // The exit barrier protects the next forward from this rank's count-table reset.

            ResetTokenPerExpert();
            SyncAll<true>();
            CrossRankSyncInWorldSize();
        }
    }
}

}  // namespace MegaMoeImpl
#endif
