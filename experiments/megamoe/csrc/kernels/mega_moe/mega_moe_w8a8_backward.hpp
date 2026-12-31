// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Native W8A8 backward consuming the forward Wave's canonical expert rows.
// Cube uses MXFP8 throughout; BF16 vector arithmetic follows BF16 train.
#pragma once

#include <type_traits>

#include "kernel_operator.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "catlass_gmm/mega_moe_w8a8_catlass_backward.hpp"
#include "common/mega_moe_w8a8_backward_params.hpp"
#include "common/mega_moe_flexbal_training.hpp"
#include "common/mega_moe_w8a8_cube_schedule.hpp"
#include "common/mega_moe_w8a8_dw1_ready.hpp"
#include "common/mega_moe_w8a8_dw2_ready.hpp"
#include "common/mega_moe_w8a8_early_dx.hpp"
#include "common/mega_moe_w8a8_vector_pipeline.hpp"
#include "common/mega_moe_gradient_tiles.hpp"
#include "common/w8a8_replica.hpp"
#include "epilogue/block_epilogue_mx_quant_backward.hpp"
#include "epilogue/block_epilogue_swiglu_w8a8_backward.hpp"
#include "epilogue/topk_grad_reduce.hpp"
#include "stage/mega_moe_staged_wave_backward.hpp"
#include "stage/mega_moe_unpermute_bf16.hpp"
#ifdef DEEPEP_MEGAMOE_UDMA
#include "../mega_moe_urma/mega_moe_dispatch.hpp"
#endif
#ifdef DEEPEP_MEGAMOE_UDMA
#include "../mega_moe_urma/mega_moe_combine.hpp"
#include "common/mega_moe_udma_qp.hpp"
#endif
#include "stage/mega_moe_shared_w8a8.hpp"
#include "common/mega_moe_replay_peer_range.hpp"
#include "common/mega_moe_w8a8_wgrad_schedule.hpp"
#include "timer/ascend_timer_device.hpp"

namespace MegaMoeTrainW8A8 {
using namespace AscendC;
using VecShape = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<256>>;
using BwdSwi = MegaMoeTrainW8A8Vec::TrainSwigluBackwardBF16<VecShape>;
using Quant = MegaMoeTrainW8A8Vec::TrainMxQuant;

// Flag 6 fences routing/activation stages; 8/10 transfer BF16 matrix ownership.
// Avoid CANN's reserved SyncAll flags 11..14. Wait on MTE2, then bridge to S
// so both data reads and scalar metadata reads observe the producer.
// Paired AIV1 uses the high flag bank, exactly as in BF16 train.
__aicore__ inline void VectorPublish(uint16_t flag = 6)
{
    SyncFunc<HardEvent::MTE3_S>();
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
    CrossCoreSetFlag<4, PIPE_MTE3>(flag);
}
__aicore__ inline void CubeWait(uint16_t flag = 6)
{
    CrossCoreWaitFlag<4, PIPE_MTE2>(flag);
    CrossCoreWaitFlag<4, PIPE_MTE2>(flag + 16);
    SetFlag<HardEvent::MTE2_S>(7);
    WaitFlag<HardEvent::MTE2_S>(7);
}
__aicore__ inline void CubePublish(uint16_t flag = 4)
{
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<4, PIPE_FIX>(flag);
    CrossCoreSetFlag<4, PIPE_FIX>(flag + 16);
}
__aicore__ inline void VectorWait(uint16_t flag = 4)
{
    CrossCoreWaitFlag<4, PIPE_MTE2>(flag);
    SetFlag<HardEvent::MTE2_S>(7);
    WaitFlag<HardEvent::MTE2_S>(7);
    SyncAll<true>();
}

#ifdef DEEPEP_MEGAMOE_TIMER
// P0-1 diagnostic: timestamp each 256x256 gradient tile publish completion.
struct GradientPublishTimer {
    MegaMoeTrainTimerDevice* timer = nullptr;
    MegaMoeTrainTimerDevice::MetadataContext before{};
    MegaMoeTrainTimer::DynamicTimingType type = MegaMoeTrainTimer::AIC_BW_DW1;
    int index = -1;
    __aicore__ inline GradientPublishTimer(MegaMoeTrainTimerDevice* t, bool dw2, uint32_t expert, uint32_t row,
                                           uint32_t col, uint32_t k, uint32_t columns)
        : timer(t != nullptr && t->Enabled() ? t : nullptr)
    {
        if (timer == nullptr) return;
        before = timer->SaveMetadataContext();
        type = dw2 ? MegaMoeTrainTimer::AIC_BW_DW2 : MegaMoeTrainTimer::AIC_BW_DW1;
        timer->SetSlice(expert, row, 256U);
        timer->SetTaskShape(256U, 256U, 0, k, columns);
        timer->SetTaskContext(-1, dw2 ? 0x4284 : 0x4283);
        index = timer->BeginPassiveInterval(type, col, 256U);
    }
    __aicore__ inline ~GradientPublishTimer()
    {
        if (timer == nullptr) return;
        timer->EndPassiveInterval(type, index);
        timer->RestoreMetadataContext(before);
    }
};
#endif

class FusedTrain {
public:
    __aicore__ inline FusedTrain(const TrainParams& args, MegaMoeTrainTimerDevice* timer,
                                 Catlass::Arch::Resource<Arch>* resource = nullptr)
        : a(args),
          timer_(timer),
          cubeResource_(resource),
          peer(args.world, args.maxTokens, args.hidden, args.topk, args.experts, MegaMoeFlexTrain::Fp32Topk(args))
    {
    }
    __aicore__ inline void Backward();

private:
    TrainParams a;
    // The fused launch validates the saved format and transport on the host.
    // Keep capability and shape selection (including split dX) dynamic.
    __aicore__ inline uint32_t SaveMode() const
    {
        return a.saveMode;
    }
    __aicore__ inline bool DispatchBf16() const
    {
        return !MegaMoeFlexTrain::kOnly && a.dispatchBf16;
    }
    MegaMoeBalance::GradientTiles gradientTiles_;
    MegaMoeBalance::MxReplica replica_;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    uint32_t bwdReplicaWeightWorkers_ = 0U;
    bool bwdW1Pending_ = false;
    uint64_t bwdW1PeersLo_ = 0ULL;
    uint64_t bwdW1PeersHi_ = 0ULL;
#endif
#ifdef DEEPEP_MEGAMOE_TIMER
    bool firstReplicaRelease_[2]{};
#endif

    __aicore__ inline uint64_t DgradExpert(uint32_t expert, uint32_t plane, uint64_t execution, uint64_t stride) const
    {
        if (a.homeWeights[plane] && expert < a.experts / 2) return a.homeWeights[plane] + expert * stride;
        return execution + (expert - a.dgradSlotBase) * stride;
    }

    __aicore__ inline GM_ADDR GradientOutput(uint32_t expert, uint32_t matrix) const
    {
        if (a.balanceMap && expert >= a.experts / 2) return gradientTiles_.Partial(a.rank, expert, matrix);
        const uint64_t bytes = uint64_t(a.ffn) * a.hidden * (matrix ? 1 : 2) * WeightGradBytes();
        return Addr((matrix ? a.dw2 : a.dw1) + expert * bytes);
    }

    __aicore__ inline void RecordReplicaRelease(uint32_t e, uint32_t matrix, uint32_t row, uint32_t col)
    {
#ifdef DEEPEP_MEGAMOE_TIMER
        // Sample the first visible 128-row replica tile per Cube and projection.
        if (timer_ && e >= a.experts / 2 && !firstReplicaRelease_[matrix]) {
            firstReplicaRelease_[matrix] = true;
            const auto before = timer_->SaveMetadataContext();
            {
                MegaMoeTrainTimerPassiveScope release(timer_, matrix ? MegaMoeTrainTimer::AIC_BW_DW2
                                                                     : MegaMoeTrainTimer::AIC_BW_DW1,
                                                      e, row, 128, col, 128, 256, 0, 256, 0x4250);
            }
            timer_->RestoreMetadataContext(before);
        }
#else
        (void)e;
        (void)matrix;
        (void)row;
        (void)col;
#endif
    }

    // Only live inside WaitDw2InputsWithDw1. The next ready tile may issue
    // before the previous FIX retires. No consumer sees a speculative flag.
    // FIX_S 5 is private to these borrowers (range drains use 6 and 7).
    struct BorrowedFix {
        __gm__ int32_t* dx = nullptr;
        __gm__ uint64_t* flags = nullptr;
        uint32_t expert, matrix, row, col;
    };
    __aicore__ inline void RetireBorrowedFix(BorrowedFix& pending)
    {
        if (!pending.dx && !pending.flags) return;
        WaitFlag<HardEvent::FIX_S>(EVENT_ID5);
        if (pending.dx) {
            DataSyncBarrier<MemDsbT::ALL>();
            AscendC::AtomicAdd(pending.dx, int32_t(1));
            DataSyncBarrier<MemDsbT::ALL>();
            pending.dx = nullptr;
        } else {
#ifdef DEEPEP_MEGAMOE_TIMER
            {
                const uint32_t k = (Rows(pending.expert) + 63U) / 64U * 64U;
                GradientPublishTimer publish(timer_, pending.matrix != 0U, pending.expert, pending.row, pending.col,
                                             k, gradientTiles_.OutputCols(pending.matrix));
                MegaMoeBalance::WriteGradientTilePairFlags(pending.flags, a.balanceEpoch, pending.row, pending.col,
                                                            gradientTiles_.OutputCols(pending.matrix));
                RecordReplicaRelease(pending.expert, pending.matrix, pending.row, pending.col);
            }
#else
            MegaMoeBalance::WriteGradientTilePairFlags(pending.flags, a.balanceEpoch, pending.row, pending.col,
                                                        gradientTiles_.OutputCols(pending.matrix));
            RecordReplicaRelease(pending.expert, pending.matrix, pending.row, pending.col);
#endif
            pending.flags = nullptr;
        }
    }

    __aicore__ inline void RunGradientJob(const Gemm::Params& params, uint32_t job, uint32_t e, uint32_t matrix,
                                          BorrowedFix* pending = nullptr)
    {
        // The dZ readiness checks, GEMM and owner publication share one weight-tile order.
        cubeGemm->RunWeightTile(params, job, a.transposeWeightGrad, MegaMoeFlexTrain::Fp32WeightGrad(a),
                                gradientTiles_.packedPartials && e >= a.experts / 2);
        if (pending) RetireBorrowedFix(*pending);
        if (!a.balanceMap || (e < a.experts / 2 && !gradientTiles_.SharedHome(e))) return;
        const auto coord = WeightBlockCoord(params.problemShape, job);
        const uint32_t row = (a.transposeWeightGrad ? coord.n() : coord.m()) * 256U;
        const uint32_t col = (a.transposeWeightGrad ? coord.m() : coord.n()) * 256U;
        const uint32_t columns = gradientTiles_.OutputCols(matrix);
        auto* flags = gradientTiles_.Flags(a.rank, e, matrix);
        if (pending && flags) {
            SetFlag<HardEvent::FIX_S>(EVENT_ID5);
            pending->flags = flags;
            pending->expert = e;
            pending->matrix = matrix;
            pending->row = row;
            pending->col = col;
            return;
        }
        // Publish both 128x256 owner reduction tiles from one 256x256 FIX tile under a single FIX_S + DSB.
#ifdef DEEPEP_MEGAMOE_TIMER
        {
            GradientPublishTimer publish(timer_, matrix != 0U, e, row, col, params.problemShape.k(), columns);
            MegaMoeBalance::PublishGradientTilePair(flags, a.balanceEpoch, row, col, columns);
            RecordReplicaRelease(e, matrix, row, col);
        }
#else
        MegaMoeBalance::PublishGradientTilePair(flags, a.balanceEpoch, row, col, columns);
        RecordReplicaRelease(e, matrix, row, col);
#endif
    }

    MegaMoeTrainTimerDevice* timer_;
    Catlass::Arch::Resource<Arch>* cubeResource_;
    PeerLayout peer;
    KernelGemm* cubeGemm = nullptr;
    Quant quant;
    struct HpTokenConsumer {
        static constexpr bool enabled = true;
        FusedTrain* owner;
        uint32_t expert, row, column;
        bool& carried;
        template <bool PreserveDUp = false>
        __aicore__ inline void operator()(LocalTensor<bfloat16_t> hp, uint32_t rows, uint32_t columns,
                                          uint32_t stride) const
        {
            carried = owner->QuantizeHpUb<PreserveDUp>(hp, stride, expert, row, column, rows, columns);
        }
    };
    template <bool PreserveDUp>
    __aicore__ inline bool QuantizeHpUb(LocalTensor<bfloat16_t> hp, uint32_t stride, uint32_t e, uint32_t row,
                                        uint32_t column, uint32_t rows, uint32_t columns);
    // Per-Cube cursor, initialized at backward entry before any use.
    bool priorityDw1_;
    bool ownerCubeSchedule_ = false;
    bool rotateCubeJobs_ = false;
    bool guestPipe_ = false;
    uint32_t guestWeightPhase_ = 0;
    LocalDw1Cursor localDw1_;
    __aicore__ inline uint32_t FirstWeightJob200B(uint32_t e, bool dw1) const;
    __aicore__ inline bool TryRunLocalDw1(MegaMoeBalance::GradientPoll& poll);
    __aicore__ inline void ComputeOwnerDx(uint32_t e, uint32_t rows, bool dzChecked);
    __aicore__ inline void SelectDw1Expert();
    __aicore__ inline uint32_t FirstDw1Job() const;
    __aicore__ inline uint32_t Dw1FirstForSlot(uint32_t slot) const;
    uint32_t dw1Expert_, dw1Job_, dw1GradReady_, dw1XReady_, dw1Phase_;
    __aicore__ inline uint32_t RotatedStart(uint32_t offset) const
    {
        const uint32_t w = GetBlockNum();
        return (GetBlockIdx() + w - (offset % w)) % w;
    }
    __aicore__ inline uint32_t ActiveExpertsBefore(uint32_t e) const
    {
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < e; ++i) {
            if (Rows(i)) ++cnt;
        }
        return cnt;
    }
    __aicore__ inline uint32_t Dw2Start(uint32_t e) const
    {
        const uint32_t jobs = ((a.hidden + 255U) / 256U) * ((a.ffn + 255U) / 256U);
        return RotatedStart(ActiveExpertsBefore(e) * jobs);
    }
    __aicore__ inline uint32_t Dw1Tiles() const
    {
        return ((2U * a.ffn + 255U) / 256U) * ((a.hidden + 255U) / 256U);
    }
    __aicore__ inline uint32_t Dw1Start(uint32_t e) const
    {
        // Borrowed tiles and the final drain must agree on ownership.
        return RotatedStart(dw1Phase_ + ActiveExpertsBefore(e) * Dw1Tiles());
    }
    __aicore__ inline uint32_t DxStart(uint32_t e) const
    {
        uint32_t tiles = 0;
        const uint32_t nTiles = (a.hidden + 255U) / 256U;
        for (uint32_t i = 0; i < e; ++i) {
            const uint32_t m = Rows(i);
            if (m) tiles += ((m + 255U) / 256U) * nTiles;
        }
        return RotatedStart(tiles);
    }
    __aicore__ inline bool CanRunReadyDw1Tile(bool priorityOnly = false);
    __aicore__ inline bool FindReadyDw1(bool priorityOnly);
    ReadyDw1State readyDw1_;
#ifdef DEEPEP_MEGAMOE_TIMER
    // Counts, never durations. Emit one record per Cube at final drain.
    uint32_t dw1BlockedX_ = 0, dw1BlockedDz_ = 0, dw1BeforeAggregate_ = 0;
#endif
    __aicore__ inline Gemm::Params MakeDw1Params(uint32_t expert, uint32_t k) const;
    __aicore__ inline void RunReadyDw1Tile(bool prefetch = true, bool borrowed = false, BorrowedFix* pending = nullptr);
    __aicore__ inline bool WaitDw2InputsWithDw1(uint32_t e);
    __aicore__ inline uint32_t WeightBytes() const
    {
        return MegaMoeFlexTrain::Fp32Topk(a) ? 4U : 2U;
    }
    __aicore__ inline uint32_t WeightGradBytes() const
    {
        return MegaMoeFlexTrain::Fp32WeightGrad(a) ? 4U : 2U;
    }
    __aicore__ inline uint32_t VCore() const
    {
        return GetBlockIdx();
    }
    __aicore__ inline uint32_t VCores() const
    {
        return GetBlockNum() * 2;
    }
    __aicore__ inline bool UsesBackwardUdma() const
    {
        if constexpr (MegaMoeFlexTrain::kOnly) return true;
        return a.udmaStages & (MegaMoeTransport::BackwardRedispatch | MegaMoeTransport::BackwardDispatch |
                               MegaMoeTransport::BackwardCombine);
    }
    __aicore__ inline bool HasRoutedFlexReplay() const
    {
        return a.balanceMap && a.flexbalFastPath && UsesWaveBackwardParams(a) &&
               a.replaySourceX && !DispatchBf16();
    }
    __aicore__ inline bool UsesReplicaSchedule() const
    {
        return !UsesBackwardUdma() ||
               (MegaMoeTransport::W8A8StageMask(a.udmaStages) == MegaMoeTransport::kW8A8Default &&
                a.balanceMap && a.homeWeights[0] &&
                (a.shared.f == 0U ||
                 (a.shared.mxDy.data &&
                  (a.shared.quantizeBackwardTokens || HasExternalSharedBackwardOperands(a.shared)))) &&
                a.replaySourceX && !DispatchBf16() &&
                UsesWaveBackwardParams(a) && a.tokens % 64U == 0 &&
                a.hidden % 256U == 0 && a.ffn % 256U == 0);
    }
#ifdef DEEPEP_MEGAMOE_UDMA
    __aicore__ inline uint32_t BackwardUdmaQueue() const
    {
        const auto qp = MegaMoeImpl::W8A8UdmaQueueForOwner(
            VCore() / 2, a.rank, a.world, a.ranksPerNode, GetBlockNum());
        if (MegaMoeTransport::SparseQpLanes(a.udmaStages) > 0U) return qp;
        return BackwardTokenQueue(qp, a.backwardTransportFlags);
    }
#endif
    __aicore__ inline bool OwnsDxCombine() const
    {
        // The replay/gradient producer can send completed rows between its tiles.
        bool useAiv1 = UsesWholeDxRows() && (a.shared.f || HasRoutedFlexReplay()) &&
                       UsesWaveBackwardParams(a) && a.replaySourceX;
#ifdef DEEPEP_MEGAMOE_UDMA
        useAiv1 = useAiv1 || (a.udmaStages & MegaMoeTransport::BackwardCombine);
#endif
        return VCore() % 2 == (useAiv1 ? 1U : 0U);
    }
    __aicore__ inline GM_ADDR Addr(uint64_t p) const
    {
        return reinterpret_cast<GM_ADDR>(p);
    }
    __aicore__ inline GM_ADDR Peer(uint32_t rank, uint64_t offset) const
    {
        auto peers = reinterpret_cast<__gm__ uint64_t*>(a.peers);
        return reinterpret_cast<GM_ADDR>(ReadGmByPassDCache(peers + rank) + offset);
    }
    __aicore__ inline int32_t I32(uint64_t p, uint64_t i) const
    {
        return ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(p) + i);
    }
    uint32_t cachedOffsets_[kMaxCachedExperts + 1]{};
    uint32_t cachedPadBegins_[kMaxCachedExperts + 1]{};
    bool hasCachedOffsets_ = false;
    uint32_t hotExpert_ = UINT32_MAX;
    uint32_t freeDxTiles_ = 0;
    bool readyGrad_ = false;
    SplitDyLayout splitDy_;
    __aicore__ inline void InitExpertOffsetCache()
    {
        if (a.experts <= kMaxCachedExperts) {
            cachedOffsets_[0] = static_cast<uint32_t>(I32(a.offsets, 0));
            uint32_t padSum = 0;
            for (uint32_t i = 0; i < a.experts; ++i) {
                cachedOffsets_[i + 1] = static_cast<uint32_t>(I32(a.offsets, i + 1));
                const uint32_t rows = cachedOffsets_[i + 1] - cachedOffsets_[i];
                padSum += (rows + 63U) / 64U * 64U;
                cachedPadBegins_[i + 1] = padSum;
            }
            // Keep logical K at 64-row granularity. Only the physical MX pitch
            // consumes extra rows, bounded by the actual allocation on the host.
            if (!a.tokenXProvided) {
                uint32_t extra = 0;
                for (uint32_t i = 0; i < a.experts; ++i) {
                    const uint32_t width = cachedPadBegins_[i + 1] - cachedPadBegins_[i];
                    cachedPadBegins_[i] += extra;
                    // Align the internal MX payload and its scale pitch without
                    // changing the reduction length or the caller's token layout.
                    const uint32_t add = (0U - width) & 255U;
                    if (uint64_t(padSum) + extra + add <= a.tokenCapacity) extra += add;
                }
                cachedPadBegins_[a.experts] += extra;
            }
            hasCachedOffsets_ = true;
            // Common to Cube and both Vector lanes. Do not gate this on
            // ownerCubeSchedule_, which is only set on Cube after dispatch.
            readyGrad_ = DEEPEP_MEGAMOE_W8A8_SPLIT_DW2_READY &&
                         FlexPipeline(MegaMoeTransport::kFlexGrad) &&
                         FitsReadyQueue(GetBlockNum(), a.experts, a.hidden, a.ffn) &&
                         UsesWholeDxRows();
            if (readyGrad_) {
                uint32_t largest = 0;
                uint32_t largestRows = Rows(0);
                uint32_t rowBits = largestRows;
                for (uint32_t e = 1; e < a.experts; ++e) {
                    const uint32_t rows = Rows(e);
                    rowBits |= rows;
                    if (rows > largestRows) {
                        largest = e;
                        largestRows = rows;
                    }
                }
                // Only the sender partition changes. All senders on this rank
                // use the same cached lengths; the remote row layout is fixed.
                static_assert(FlexDxWindow::teams * FlexDxWindow::teamSize == kFlexWorkers);
                if (!UsesUdmaDxHalves() && FlexDxWindow::CanUseTeams(rowBits, (a.backwardTransportFlags & kDxWide) != 0U) &&
                    FlexPipeline(MegaMoeTransport::kFlexDx))
                    a.backwardTransportFlags |= kDx32;
                splitDy_.Plan(a.capacity, Total(), a.hidden, a.experts, largest, largestRows, a.dyRowBytes);
            }
            // Guests have their own early-dX alias and weight-ready protocol.
            // Partial dX sends require the original scheduler tile order.
            if (UsesWaveBackwardParams(a) && !DispatchBf16() && a.experts > 1U &&
                (!a.balanceMap || (UsesWholeDxRows() && (readyGrad_ || !UsesUdmaDxHalves())))) {
                // Select at most one expert. Preserve the majority trigger for
                // small expert counts, otherwise require >2x the local mean.
                const uint32_t homes = a.balanceMap ? a.experts / 2U : a.experts;
                const uint32_t divisor = homes > 4U ? homes : 4U;
                uint32_t maxRows = uint32_t(2ULL * cachedOffsets_[a.experts] / divisor);
                for (uint32_t e = 0; e < homes; ++e) {
                    const uint32_t m = cachedOffsets_[e + 1U] - cachedOffsets_[e];
                    if (m <= maxRows || splitDy_.Contains(e)) continue;
                    maxRows = m;
                    // The tail stores dY including its physical padding. Only
                    // complete BF16 dX blocks before that tail may run early.
                    const uint32_t dyBytes = a.dyRowBytes ? a.dyRowBytes : a.hidden + a.hidden / 32U;
                    const uint32_t dxBytes = 2U * a.hidden;
                    freeDxTiles_ = uint32_t(uint64_t(m) * (dxBytes - dyBytes) / (256U * dxBytes));
                    if (freeDxTiles_) hotExpert_ = e;
                }
            }
        }
    }
    __aicore__ inline uint32_t Begin(uint32_t e) const
    {
        return hasCachedOffsets_ ? cachedOffsets_[e] : static_cast<uint32_t>(I32(a.offsets, e));
    }
    __aicore__ inline uint32_t Rows(uint32_t e) const
    {
        return Begin(e + 1) - Begin(e);
    }
    __aicore__ inline uint32_t Total() const
    {
        return Begin(a.experts);
    }
    __aicore__ inline uint64_t DqData(uint32_t e) const
    {
        if (splitDy_.Contains(e))
            return a.packedY + splitDy_.Offset(Total(), a.hidden, e, Begin(e));
        const uint32_t skip = e == hotExpert_ ? freeDxTiles_ * 256U : 0U;
        return a.packedY + (uint64_t(Begin(e)) + skip) * a.hidden * 2U;
    }
    __aicore__ inline uint64_t DqScale(uint32_t e) const
    {
        return DqData(e) + (a.dyRowBytes ? a.hidden : uint64_t(Rows(e)) * a.hidden);
    }
    __aicore__ inline uint32_t TokenPitch(uint32_t e) const
    {
        if (hasCachedOffsets_) return cachedPadBegins_[e + 1] - cachedPadBegins_[e];
        return (Rows(e) + 63U) / 64U * 64U;
    }
    __aicore__ inline uint32_t PadBegin(uint32_t e) const
    {
        if (hasCachedOffsets_) return cachedPadBegins_[e];
        uint32_t sum = 0;
        for (uint32_t i = 0; i < e; ++i) sum += (Rows(i) + 63) / 64 * 64;
        return sum;
    }

    __aicore__ inline void RankFence(uint32_t phase);
    __aicore__ inline void FenceReturnedDxDp();
    __aicore__ inline void SourceFenceForSharedReplay();
    __aicore__ inline bool PeerwiseSourceReady() const;
    __aicore__ inline void WaitReplaySource(uint32_t rank);
    __aicore__ inline bool UsesReplayRowReady(uint32_t expert) const;
    __aicore__ inline uint64_t ReplayRowsReadyAddress(uint32_t expert, uint32_t group) const;
    __aicore__ inline void PublishReplayRows(uint32_t expert, uint32_t first, uint32_t count);
    __aicore__ inline void WaitReplayRows(uint32_t expert, uint32_t group, uint32_t count);
    uint32_t sourceReady_[4]{};
    __aicore__ inline void Copy(uint64_t dst, uint64_t src, uint64_t bytes, bool cacheData = false);
    __aicore__ inline void Zero(uint64_t dst, uint64_t bytes);
    __aicore__ inline void StoreRouteProbabilities(LocalTensor<int32_t> maps, uint32_t first, uint32_t rows);
    __aicore__ inline void LoadBF(LocalTensor<bfloat16_t> dst, uint64_t src, uint32_t count);
    template <bool WaitForVector = true>
    __aicore__ inline void LoadBFMatrix(LocalTensor<bfloat16_t> dst, uint64_t src, uint32_t rows, uint32_t columns,
                                        uint32_t width);
    __aicore__ inline void PublishDy();
    __aicore__ inline uint32_t SharedInputGroups() const
    {
        constexpr uint32_t rows = MegaMoeImpl::kMxSharedBackwardRows;
        return (a.shared.m + rows - 1U) / rows;
    }
    __aicore__ inline bool StreamsSharedDy() const
    {
        return a.shared.quantizeBackwardTokens && a.shared.useRoutedQuantizedInput &&
               a.shared.m % MegaMoeImpl::kMxSharedBackwardRows == 0;
    }
    __aicore__ inline __gm__ int32_t* SharedDyReady(uint32_t group) const;
    __aicore__ inline __gm__ int32_t* SharedXReady() const { return SharedDyReady(SharedInputGroups()); }
    static constexpr uint32_t kReplayBatchRows = 32;
    template <bool WaitForCompletion = true>
    __aicore__ inline void FetchRows(LocalTensor<int32_t> records, uint32_t count, uint64_t peerOffset, uint64_t dst,
                                     uint32_t rowBytes,
                                     MegaMoeTransport::Stage stage = MegaMoeTransport::BackwardDispatch);
    struct ReplayWindow {
        uint32_t source = UINT32_MAX;
        uint32_t first = 0, end = 0, deferredDxChecks = 0;
        bool pending = false, more = false, started = false;
    };
    template <bool Prefetch = false>
    __aicore__ inline void ReplaySourceRows(uint32_t worker, uint32_t workers, uint32_t expert, bool wideRemote = false,
                                           uint32_t visit = 0, uint32_t* sendVisit = nullptr, uint32_t* sendSeq = nullptr,
                                           ReplayWindow* initial = nullptr);
    template <bool Dy = false, class Visit>
    __aicore__ inline void ForEachExpertPeerRange(uint32_t expert, uint32_t worker, uint32_t workers,
                                                  const Visit& visit) const;
    __aicore__ inline void QuantizeReplayRows(uint32_t first, uint32_t count);
    __aicore__ inline void PrepareRawRows(uint32_t worker, uint32_t workers);
    __aicore__ inline void ReplayBeforeDispatch();
    __aicore__ inline void ComputeSharedDhp();
    __aicore__ inline void ComputeStreamedSharedGradients(KernelGemm* sharedGemm);
    __aicore__ inline void PrepareSharedGradientInputs();
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    __aicore__ inline uint32_t BackwardReplicaWeightWorkers(bool w2Only = false);
    __aicore__ inline void SubmitBackwardReplicaGet(uint32_t matrix, uint32_t weightWorkers,
                                                    uint64_t& peerMaskLo, uint64_t& peerMaskHi);
    __aicore__ inline void RetireBackwardReplicaGet(uint32_t matrix, uint32_t weightWorkers,
                                                    uint64_t& peerMaskLo, uint64_t& peerMaskHi);
#endif
    __aicore__ inline void DispatchDy(uint32_t e, uint32_t first, uint32_t rows, uint32_t& ping, bool remote);
    __aicore__ inline uint32_t SourceRow(uint32_t e, uint32_t source) const;
    __aicore__ inline void Combine(bool backward);
    __aicore__ inline void CombinePipelined(bool backward, uint32_t worker, uint32_t workers, bool splitOwner = false);
    __aicore__ inline void CopyTopkGradient(uint32_t worker, uint32_t workers);
    __aicore__ inline void GradientTile(uint32_t e, uint32_t row, uint32_t col, uint32_t rows, uint32_t cols,
                                       bool publishEarlyDx);
    __aicore__ inline void PublishDzFeature(uint32_t e, uint32_t row, uint32_t rows, uint32_t col);
    __aicore__ inline __gm__ int32_t* HpStripeLine(uint32_t e, uint32_t stripe) const;
    __aicore__ inline void TokenQuantRows(uint64_t source, uint64_t q, uint64_t scale, uint32_t width, uint32_t worker,
                                          uint32_t workers, uint32_t rows, uint32_t firstRow, uint32_t paddedBefore,
                                          uint32_t pitch = 0);
    __aicore__ inline void TokenQuantRange(uint64_t source, uint64_t q, uint64_t scale, uint32_t width, uint32_t worker,
                                           uint32_t workers, uint32_t expert = 0xffffffffU);
    __aicore__ inline void DecodeRange(uint64_t q, uint64_t scale, uint64_t out, uint32_t width, uint32_t worker,
                                       uint32_t workers, uint32_t rows = 0xffffffffU);
    __aicore__ inline void RequantizeToken(uint64_t input, uint64_t inputScale, uint64_t output, uint64_t outputScale,
                                           uint32_t width, uint32_t worker, uint32_t workers,
                                           uint32_t expert = 0xffffffffU, bool gradient = false, bool waitReplay = false,
                                           uint32_t skipTasks = 0U, uint32_t taskLimit = UINT32_MAX);
    // Number of tasks already completed by this lane, never shared across lanes.
    static constexpr uint32_t kPrefixExperts = 2U;
    uint32_t dPrefix_[kPrefixExperts] = {};
    __aicore__ inline void PrepareDPrefix();
    template <uint32_t TileRows, uint32_t TileColumns, bool DyPipe = false>
    __aicore__ inline void RequantizeTokenTiles(uint64_t input, uint64_t inputScale, uint64_t output,
                                                uint64_t outputScale, uint32_t width, uint32_t worker,
                                                uint32_t workers, uint32_t expert, bool gradient, bool waitReplay);
    __aicore__ inline void PrepareXExpert(uint32_t e, bool forward);
    __aicore__ inline void TokenQuantTile(uint64_t source, uint64_t q, uint64_t scale, uint32_t width, uint32_t e,
                                          uint32_t row, uint32_t col, uint32_t rows, uint32_t cols);
    __aicore__ inline void QuantizeDzTokens(LocalTensor<bfloat16_t> gate, LocalTensor<bfloat16_t> up,
                                            uint32_t e, uint32_t row, uint32_t col, uint32_t rows, uint32_t cols,
                                            bool paired128, bool publishFeature);
    __aicore__ inline bool UsesFlexVectorPath() const
    {
        return a.balanceMap && a.flexbalFastPath && UsesWaveBackwardParams(a) &&
               (a.shared.f || !DispatchBf16()) &&
               a.replaySourceX && UsesBackwardUdma() && UsesReplicaSchedule();
    }
    __aicore__ inline bool FlexPipeline(uint32_t bit) const
    {
        return MegaMoeTransport::PipelineEnabled(a.udmaStages, bit) &&
               GetBlockNum() == kFlexWorkers && UsesFlexVectorPath();
    }
    __aicore__ inline bool UsesWholeDxRows() const
    {
        // FlexBal MTE can return completed columns while other Cubes finish a row group.
        return MegaMoeFlexTrain::kOnly || !a.balanceMap || (a.udmaStages & MegaMoeTransport::BackwardCombine);
    }
    __aicore__ inline bool UsesUdmaDxHalves() const
    {
#ifdef DEEPEP_MEGAMOE_UDMA
        // When FlexDx full-row replay is enabled, keep whole rows so H=7168 retains
        // DxTeamBurst, DxPutWindows, InitHomeOrder, HotDyMarks, and batched local copy.
        if (FlexPipeline(MegaMoeTransport::kFlexDx)) return false;
        return MegaMoeTransport::W8A8StageMask(a.udmaStages) == MegaMoeTransport::kW8A8Default && a.flexbalFastPath &&
               !MegaMoeTransport::SparseQpLanes(a.udmaStages) && UsesSplitDxRows(a.hidden) && UsesReplicaSchedule();
#else
        return false;
#endif
    }
    // Words 1 and 2 are independent half-row releases. Keep word 0
    // for dY and word 3 for the early dZ feature count.
    __aicore__ inline uint32_t DxDoneWord(uint32_t tileN) const
    {
        return 1U + uint32_t(UsesUdmaDxHalves() && tileN >= kDxHalfTiles);
    }
    // The FP32 owner GET schedule shares the link with dX. Keep its
    // whole-row sends in two alternating teams, including across experts.
    __aicore__ inline bool UsesDxTeam16() const
    {
        return (a.backwardTransportFlags & kOwnerDwGet) && UsesWholeDxRows() &&
               !UsesUdmaDxHalves() && FlexPipeline(MegaMoeTransport::kFlexDx);
    }
    // X stripes, dX teams and FIX publication depend on saved activations
    // and replay. Routing precision and clipping only affect their producers.
    __aicore__ inline bool UsesFlexTrainingProfile() const
    {
        if constexpr (MegaMoeFlexTrain::kOnly) return true;
        return UsesFlexVectorPath() && !DispatchBf16() &&
               (a.shared.f == 0U || a.shared.mxDy.data);
    }
    __aicore__ inline bool UsesAlignedFullDxReplay() const
    {
        return UsesFlexTrainingProfile() && a.tokens && a.tokens % 256U == 0U &&
               UsesWholeDxRows() && !UsesUdmaDxHalves() && a.hidden % 256U == 0U && a.ffn % 256U == 0U;
    }

    // Keep the explicit 32-row and wide diagnostic modes unchanged. Only
    // the full-row production path pairs rotating teams with larger submits.
    __aicore__ inline bool UsesDxTeamBurst() const
    {
#ifdef DEEPEP_MEGAMOE_UDMA
        return UsesAlignedFullDxReplay() && !(a.backwardTransportFlags & (kDx32 | kDxWide | kOwnerDwGet)) && FlexPipeline(MegaMoeTransport::kFlexDx);
#else
        return false;
#endif
    }
    __aicore__ inline bool UsesDxTeams() const
    {
        return (a.backwardTransportFlags & kDx32) || UsesDxTeam16() || UsesDxTeamBurst();
    }
    // The sender can issue one half early, then advances only after the other half.
    uint32_t dxSentHalf_ = 0;
    FlexDxWindow flexDx_;
    __aicore__ inline bool SendFlexDxGroup(uint32_t expert, uint32_t rows, uint32_t& head, bool wait);
    __aicore__ inline void SendTile(uint32_t e, uint32_t localRow, uint32_t col, uint32_t rows, uint32_t cols);
#ifdef DEEPEP_MEGAMOE_UDMA
    __aicore__ inline bool UsesDxPutWindows() const
    {
        return (MegaMoeTransport::UseW8A8UdmaTuning(a.udmaStages) ||
                FlexPipeline(MegaMoeTransport::kFlexDx)) && !UsesUdmaDxHalves();
    }
    struct DxPutWindow {
        int32_t peer = -1;
        uint32_t rows = 0;
#ifdef DEEPEP_MEGAMOE_TIMER
        uint32_t expert = 0, row = 0, column = 0, width = 0;
#endif
    };
    // Invariant for the whole launch, including replay-peer and final drains.
    // The wide window keeps the original 32 senders per 256-row group
    // (<=8 rows/band); it must never be combined with the 32-row teams.
    __aicore__ inline uint32_t DxWindowPeers() const
    {
        if (!UsesDxPutWindows()) return 1U;
        const bool wide = (a.backwardTransportFlags & (kDxWide | kDx32)) == kDxWide &&
                          FlexPipeline(MegaMoeTransport::kFlexDx);
        return wide ? FlexDxPeers::wide : FlexDxPeers::normal;
    }
    DxPutWindow pendingDx_[FlexDxPeers::wide];
    enum DxQuiet : uint32_t {
        ReplayPeer = 0x4270, PeerCapacity, PeerEviction, DpPage, FinalDrain
    };
    uint32_t dxVictim_ = 0;
    __aicore__ inline void RetireDxWindow(DxPutWindow& window, DxQuiet reason);
    __aicore__ inline void RetireDxPutForPeer(uint32_t peer);
    __aicore__ inline void RetireDxPut(DxQuiet reason = FinalDrain);
#endif
    __aicore__ inline void SendDxRows(uint32_t expert, uint32_t row, uint32_t rows, uint32_t col, uint32_t columns,
                                     bool drain);
    __aicore__ inline void ComputeDp(uint32_t worker, uint32_t workers, uint32_t* nextRow = nullptr,
                                        uint32_t readyRows = UINT32_MAX, uint32_t maxBatches = UINT32_MAX,
                                        __gm__ int32_t* dxReady = nullptr, int32_t dxColumns = 0);
    static constexpr uint32_t kDpMapBase = 131072U;
    static constexpr uint32_t kDpMapSlotBytes = 8U * 8U * sizeof(int32_t);
    __aicore__ inline LocalTensor<int32_t> DpMapSlot(uint32_t slot);
    __aicore__ inline void LoadDpMaps(uint32_t start, uint32_t rows, LocalTensor<int32_t> maps);
    __aicore__ inline void SendDpRows(uint32_t start, uint32_t rows, LocalTensor<float> sums, uint32_t dpSlot = 0U,
                                      bool mapsReady = false, uint32_t castMap = UINT32_MAX);
    FlexDpPages flexDpPages_{};
    MegaMoeBF16Impl::TopkGradReductionPlan flexDpPlan_{};
    struct OwnerDpPair {
        __gm__ int32_t* mine = nullptr;
        __gm__ int32_t* other = nullptr;
        OwnerDpTail tail;
    };
    __aicore__ inline void ComputeFlexDp(uint32_t worker, uint32_t workers, uint32_t* dxVisit = nullptr,
                                        uint32_t* dxSequence = nullptr, uint32_t page = UINT32_MAX,
                                        OwnerDpPair* pair = nullptr);
    __aicore__ inline void LoadFlexDpMaps(uint32_t start, uint32_t rows, uint32_t ubShift);
    __aicore__ inline void SendFlexDpRows(uint32_t rows, LocalTensor<float> sums, uint32_t dpSlot, uint32_t ubShift,
                                         bool compactReady = false);
    __aicore__ inline uint32_t RowFlagCount() const
    {
        return a.experts * ((a.capacity + 255) / 256);
    }
    __aicore__ inline uint32_t DzStripes() const
    {
        return UsesWaveBackwardParams(a) && a.ffn % 256 == 0 ? a.ffn / 256 : 0;
    }
    __aicore__ inline bool AggregatesDzDone() const
    {
        return true;  // One-shot atomic completion for every DZ_DONE producer.
    }
    __aicore__ inline ProducerReadyLines Dw2DzInputs(uint32_t expert) const
    {
        // With native replay, dY may be ready before dZ. Both ordinary and
        // borrowed dW2 must acquire the actual dZ producers in this case.
        if (!a.balanceMap && expert != hotExpert_ && UsesReplayRowReady(expert))
            return DzDoneLines(AggregatesDzDone(), VCores());
        return Dw2CubeDzLines(a, expert, VCores(), UsesFlexVectorPath(), AggregatesDzDone());
    }
    __aicore__ inline __gm__ int32_t* DzStripeReady(uint32_t expert, uint32_t stripe) const
    {
        const uint64_t base = uint64_t(RowFlagCount()) + 11ULL * a.experts * VCores();
        return reinterpret_cast<__gm__ int32_t*>(a.pipeline + (base + uint64_t(expert) * DzStripes() + stripe) * 64);
    }
    __aicore__ inline uint64_t FlagAddress(uint32_t section, uint32_t e, uint32_t worker) const;
    __aicore__ inline void PublishFlag(uint32_t section, uint32_t e, uint32_t worker, uint32_t value);
    __aicore__ inline void WaitFlagValue(uint32_t section, uint32_t e, uint32_t worker, uint32_t value);
    __aicore__ inline void WaitWorkers(uint32_t section, uint32_t e, uint32_t count, uint32_t value = 1);

    using WavePlan = MegaMoeImpl::StagedBackwardWavePlan<256>;
    struct ExpertPeerEnds {
        const FusedTrain& train;
        uint32_t expert;
        __aicore__ inline uint32_t Get(uint32_t peer) const
        {
            return train.SourceRow(expert, peer + 1);
        }
    };
    __aicore__ inline void PrepareWavePlans();
    __aicore__ inline WavePlan LoadWavePlan(uint32_t expert, uint32_t rows, uint32_t precedingTiles) const;
    __aicore__ inline uint32_t DispatchTiles(uint32_t firstVisit, uint32_t endVisit, uint32_t precedingTiles);
    __aicore__ inline void ConsumeGradientTile(uint32_t expert, uint32_t row, uint32_t rows, uint32_t col,
                                               uint32_t columns, bool publishEarlyDx);
    template <class BLayout>
    __aicore__ inline void RecomputeGateUpExpert(KernelGemmFor<BLayout>& gemm, uint32_t e, uint32_t visit,
                                                 bool waitForReplay, uint32_t& recomputePhase);
    template <class BLayout>
    __aicore__ inline void RecomputeGateUp(KernelGemmFor<BLayout>& gemm, bool waitForReplay);
    __aicore__ inline void ComputeOutputExpert(uint32_t e, bool dzChecked);
    __aicore__ inline Gemm::Params MakeOutputParams(bool backward, uint32_t e, uint32_t rows) const;
    __aicore__ inline bool UsesEarlyGuestDx(uint32_t e, uint32_t rows) const;
    __aicore__ inline bool SafeEarlyDx(uint32_t e, uint32_t rows, uint32_t group) const
    {
        if (splitDy_.Contains(e)) return uint64_t(group) * kEarlyDxRow < rows;
        return FlexDxAliasFree(rows, a.hidden, group, e == hotExpert_ ? freeDxTiles_ : 0U, a.dyRowBytes);
    }
    __aicore__ inline bool OwnerDxOrder(uint32_t e, uint32_t rows) const
    {
        return DEEPEP_MEGAMOE_W8A8_OWNER_DX && ownerCubeSchedule_ && rows >= 4096U &&
               e < a.experts / 2 && gradientTiles_.SharedHome(e);
    }
    __aicore__ inline bool TryRunEarlyGuestDx(uint32_t e, uint32_t rows, uint32_t& weightPrefix,
                                               MegaMoeBalance::GradientPoll& poll, BorrowedFix* pending = nullptr);
    EarlyDxCursor earlyDx_;
    uint32_t earlyDxJobs_ = 0;
    // Bit i owns both the MTE copy and stripe-ready publication of guest slot home + i.
    static_assert(MegaMoeBalance::kMaxReplicaSlots <= 32U);
    uint32_t w1MteSlots_ = 0U;
    uint32_t w1Row_ = 0;
    MegaMoeBalance::MxReplica::Source w1Source_{};
    __aicore__ inline void PullW1Chunk(uint32_t e, uint32_t stripes);
    __aicore__ inline uint32_t W1ReadyPrefix(uint32_t e, uint32_t known) const;
    __aicore__ inline uint32_t FirstDxDw2Job(uint32_t expert, bool dx) const;
    // FlexBal stores replicas in the second half. Visit that half first on
    // receiver ranks. Tensor offsets and per-expert flags always use physical IDs.
    uint32_t firstBackwardExpert_ = 0;
    // Cube and both Vector lanes choose the same home order after the
    // mask fence. Keep guests, holes and the dP/TailX suffix on owner
    // ranks fixed. dW ownership and per-expert flags use physical slots.
    uint64_t homeOrder_ = 0, homeInverse_ = 0;
    uint32_t orderPrefix_ = 0;
    __aicore__ inline void InitHomeOrder()
    {
        static_assert(kMaxCachedExperts <= 32U);  // Up to 16 homes, four bits per slot.
        if (!a.balanceMap || !readyGrad_ || !hasCachedOffsets_ || DispatchBf16() || UsesUdmaDxHalves()) return;
        const uint32_t homes = a.experts / 2U;
        const uint32_t shared = gradientTiles_.sharedHomes.bits[0];
        // Moving a hot replicated home to the front can expose the first
        // shifted-dY prefix wait. Preserve its original overlap with peers.
        if (hotExpert_ < homes && ((shared >> hotExpert_) & 1U) &&
            HotDyMarks(hotExpert_, Rows(hotExpert_))) return;
        const uint32_t stop = shared ? OwnerGradTail::Handoff(homes, cachedOffsets_) : homes;
        if (stop == UINT32_MAX || stop < 2U) return;
        // Prefer homes with mapped replicas, then more rows, then lower slot ID.
        uint32_t holes = 0;
        for (uint32_t e = 0; e < stop; ++e) {
            if (cachedOffsets_[e] == cachedOffsets_[e + 1U]) holes |= 1U << e;
        }
        uint64_t forward = 0, inverse = 0;
        for (uint32_t e = 0; e < stop; ++e) {
            uint32_t pos = e;
            if (!(holes & (1U << e))) {
                const uint32_t rows = cachedOffsets_[e + 1U] - cachedOffsets_[e];
                const uint32_t urgent = (shared >> e) & 1U;
                pos = 0;
                for (uint32_t other = 0; other < stop; ++other) {
                    const uint32_t n = cachedOffsets_[other + 1U] - cachedOffsets_[other];
                    const uint32_t first = (shared >> other) & 1U;
                    const bool longer = n > rows || (n == rows && other < e);
                    if (n && (first > urgent || (first == urgent && longer))) ++pos;
                }
                if (holes) {
                    for (uint32_t i = 0; i < stop && i <= pos; ++i) {
                        if (holes & (1U << i)) ++pos;
                    }
                }
            }
            forward |= uint64_t(e) << (4U * pos);
            inverse |= uint64_t(pos) << (4U * e);
        }
        homeOrder_ = forward;
        homeInverse_ = inverse;
        orderPrefix_ = stop;
    }
    __aicore__ inline uint32_t BackwardExpert(uint32_t visit) const
    {
        const uint32_t e = firstBackwardExpert_ + visit;
        const uint32_t pos = e < a.experts ? e : e - a.experts;
        return pos < orderPrefix_ ? uint32_t(homeOrder_ >> (4U * pos)) & 15U : pos;
    }
    __aicore__ inline uint32_t BackwardVisit(uint32_t e) const
    {
        const uint32_t pos = e < orderPrefix_ ? uint32_t(homeInverse_ >> (4U * e)) & 15U : e;
        return (pos + a.experts - firstBackwardExpert_) % a.experts;
    }
    static constexpr uint32_t kSharedComplete = 0x7fffffffU;
    bool borrowShared_ = false;
    uint32_t sharedGradientJob_ = 0;
    __aicore__ inline bool CanBorrowSharedGradient();
    __aicore__ inline void RunSharedGradient(bool borrowed = false);
    uint32_t dw2DonorVisit_ = 0;
    uint32_t dw2Job_ = 0;
    uint32_t dw2Producers_ = 0;
    // Per-Cube, indexed by ordinal within this Cube's rotated 32-stride range.
    uint32_t stripedDw2Done_ = 0;
    uint32_t lateGradFence_ = 0;
    uint32_t earlyDw1Done_ = 0;
    __aicore__ inline void RunExpertDw1(uint32_t e);
    __aicore__ inline uint32_t DxColumns() const { return a.hidden / 256U; }
    __aicore__ inline uint32_t Dw2Jobs() const { return DxColumns() * (a.ffn / 256U); }
    __aicore__ inline uint32_t HotDyMarks(uint32_t e, uint32_t rows) const
    {
        // This slot never uses DyStripeLine for feature stripes. readyGrad_
        // selects the 32-worker Flex path, with one full transpose per lane.
        return e == hotExpert_ && readyGrad_ && !UsesUdmaDxHalves() && MegaMoeFlexTrain::Fp32WeightGrad(a)
                   ? HotDyReads::Marks(rows, a.hidden, a.dyRowBytes) : 0U;
    }
    __aicore__ inline bool UsesDyStripes(uint32_t e, uint32_t rows) const
    {
        // Line zero is the final release, other lines belong to stripes.
        // Each Cube tracks at most 32 full-K tiles. Only the wide dY
        // transpose publishes stripe counters.
        return FlexPipeline(MegaMoeTransport::kFlexGrad) && rows >= 1024U &&
               a.hidden / 256U < VCores() && Dw2Jobs() <= 32U * GetBlockNum() &&
               (a.hidden / 256U) * ((rows + 127U) / 128U) >= GetBlockNum() &&
               e != hotExpert_ && Dw2DzInputs(e).count == 1U;
    }
    // The striped X reader and writer must agree before either starts.
    // Keep small slots on the evenly distributed row-major path.
    __aicore__ inline bool UsesXStripes(uint32_t e, uint32_t rows) const
    {
        // One line per full 256-column stripe and an aggregate at 0.
        const uint32_t stripes = a.hidden / 256U;
        return readyGrad_ && UsesFlexTrainingProfile() && !DispatchBf16() && a.flexbalFastPath &&
               !a.tokenXProvided && GetBlockNum() == kFlexWorkers && rows >= 2048U &&
               a.hidden % 256U == 0U && stripes < VCores() &&
               ((rows + 127U) / 128U) * stripes >= kFlexWorkers && UsesReplayRowReady(e);
    }
    __aicore__ inline __gm__ int32_t* XStripeLine(uint32_t e, uint32_t stripe) const;
    __aicore__ inline __gm__ int32_t* DyStripeLine(uint32_t e, uint32_t stripe) const;
    __aicore__ inline bool TryStripedDw2(uint32_t e, uint32_t rows, uint32_t first,
                                         MegaMoeBalance::GradientPoll& poll, BorrowedFix* pending = nullptr);
    __aicore__ inline Gemm::Params MakeDw2Params(uint32_t e, uint32_t k) const;
    __aicore__ inline bool CanBorrowDw2(uint32_t visit);
    __aicore__ inline void WaitDhpInput(uint32_t visit, uint32_t row, uint32_t rows);
    __aicore__ inline void ComputeEarlyDw2();
    __aicore__ inline void PrepareDExpert(uint32_t e, bool rowsReady = false);
    __aicore__ inline bool SendNextDxTile(uint32_t& visit, uint32_t& sequence, bool wait);
    struct DpDuringDxDrain {
        uint32_t nextRow = 0U;
        uint32_t rows = 0U;
        uint32_t readyProducers = 0U;
        uint32_t lastExpert = 0U;
    };
    __aicore__ inline bool SendNextDxRowGroup(uint32_t& expert, uint32_t& sequence, bool wait,
                                              DpDuringDxDrain* dp = nullptr);
    __aicore__ inline bool SendNextDx(uint32_t& visit, uint32_t& sequence, bool wait)
    {
        return UsesWholeDxRows() ? SendNextDxRowGroup(visit, sequence, wait) : SendNextDxTile(visit, sequence, wait);
    }
    __aicore__ inline void ComputeDBTiles();
    __aicore__ inline void ConsumeGradientTiles(uint32_t& combineExpert, uint32_t& combineSequence,
                                                bool replayPerExpert, MegaMoeBalance::GradientTiles::OwnerDrain* earlyDrain,
                                                bool ownerDp);
    __aicore__ inline void ComputeWgrad(uint32_t tailMask);
    __aicore__ inline void BackwardPipeline();
};

__aicore__ inline void FusedTrain::Copy(uint64_t dst, uint64_t src, uint64_t bytes, bool cacheData)
{
    GlobalTensor<uint8_t> gs, gd;
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(src));
    gd.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst));
    gs.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    gd.SetL2CacheHint(cacheData ? AscendC::CacheMode::CACHE_MODE_NORMAL : AscendC::CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint8_t> tmp{TPosition::VECIN, 0, 16384};
    // UB 0 may still contain scalar route counters or vector quantization
    // input. MTE3_MTE2 alone only retires DMA readers; it does not retire S/V
    // writers from the previous stage before this MTE2 fill.
    SyncFunc<HardEvent::S_MTE2>();
    SyncFunc<HardEvent::V_MTE2>();
    for (uint64_t off = 0; off < bytes; off += 16384) {
        const uint32_t n = bytes - off < 16384 ? bytes - off : 16384;
        SyncFunc<HardEvent::MTE3_MTE2>();
        DataCopyPad(tmp, gs[off], DataCopyExtParams{1, n, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        SyncFunc<HardEvent::MTE2_MTE3>();
        DataCopyPad(gd[off], tmp, DataCopyExtParams{1, n, 0, 0, 0});
    }
    SyncFunc<HardEvent::MTE3_S>();
}

__aicore__ inline void FusedTrain::Zero(uint64_t dst, uint64_t bytes)
{
    GlobalTensor<uint8_t> gd;
    gd.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst));
    gd.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint8_t> tmp{TPosition::VECOUT, 0, 16384};
    SyncFunc<HardEvent::MTE3_V>();
    Duplicate(tmp, uint8_t(0), 16384);
    SyncFunc<HardEvent::V_MTE3>();
    for (uint64_t off = uint64_t(VCore()) * 16384; off < bytes; off += uint64_t(VCores()) * 16384) {
        uint32_t n = bytes - off < 16384 ? bytes - off : 16384;
        DataCopyPad(gd[off], tmp, DataCopyExtParams{1, n, 0, 0, 0});
    }
    SyncFunc<HardEvent::MTE3_S>();
    DataSyncBarrier<MemDsbT::ALL>();
}

__aicore__ inline void FusedTrain::RankFence(uint32_t phase)
{
    MegaMoeTrainTimerWaitScope wait(timer_, MegaMoeTrainTimer::AIV_SYNC_WAIT);
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::ALL>();
    SyncAll<true>();
    {
        for (uint32_t rank = VCore(); rank < a.world; rank += VCores()) {
            auto signal = reinterpret_cast<__gm__ int32_t*>(Peer(rank, (uint64_t(phase) * a.world + a.rank) * 64));
            WriteGmByPassDCache(signal, int32_t(a.generation));
        }
        DataSyncBarrier<MemDsbT::ALL>();
        for (uint32_t rank = VCore(); rank < a.world; rank += VCores()) {
            auto signal = reinterpret_cast<__gm__ int32_t*>(Peer(a.rank, (uint64_t(phase) * a.world + rank) * 64));
            while (ReadGmByPassDCache(signal) < int32_t(a.generation)) {
            }
        }
    }
    DataSyncBarrier<MemDsbT::ALL>();
    SyncAll<true>();
}

__aicore__ inline void FusedTrain::LoadBF(LocalTensor<bfloat16_t> dst, uint64_t src, uint32_t count)
{
    GlobalTensor<bfloat16_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src));
    gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    SyncFunc<HardEvent::MTE3_MTE2>();
    DataCopyPad(dst, gm, DataCopyExtParams{1, count * 2, 0, 0, 0}, DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
    SyncFunc<HardEvent::MTE2_V>();
}

template <bool WaitForVector>
__aicore__ inline void FusedTrain::LoadBFMatrix(LocalTensor<bfloat16_t> dst, uint64_t src, uint32_t rows,
                                                uint32_t columns, uint32_t width)
{
    GlobalTensor<bfloat16_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src));
    gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    SyncFunc<HardEvent::MTE3_MTE2>();
    DataCopyPad(dst, gm, DataCopyExtParams{uint16_t(rows), columns * 2, (width - columns) * 2, 0, 0},
                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
    if constexpr (WaitForVector) SyncFunc<HardEvent::MTE2_V>();
}

__aicore__ inline __gm__ int32_t* FusedTrain::SharedDyReady(uint32_t group) const
{
    const uint32_t groups = SharedInputGroups();
    return reinterpret_cast<__gm__ int32_t*>(a.shared.waveFlags) +
           (2 * groups + group) * MegaMoeImpl::INT_CACHELINE;
}

__aicore__ inline void FusedTrain::PublishDy()
{
    const auto& s = a.shared;
    // Local MX operands are needed for BF16 transport or when the routed
    // layout cannot be shared. Empty producers also participate in the count.
    const auto publishLocal = [&](uint64_t source, MegaMoeImpl::SharedMXPair dst, __gm__ int32_t* ready) __aicore__ {
        MegaMoeSharedBF16::QuantizeFeatures(source, dst, s.m, s.h, VCore(), VCores());
        DataSyncBarrier<MemDsbT::ALL>();
        AscendC::AtomicAdd(ready, 1);
        DataSyncBarrier<MemDsbT::ALL>();
    };
    if (s.quantizeBackwardTokens && !s.useRoutedQuantizedInput)
        publishLocal(s.dy, s.mxDy, SharedDyReady(0));
    const bool rebuild = s.quantizeBackwardTokens && s.recompute;
    if (rebuild && s.mxX.data) publishLocal(s.x, s.mxX, SharedXReady());
    if (!DispatchBf16()) {
        const auto publish = [&](uint64_t source, uint64_t offset, uint32_t rowBytes) __aicore__ {
            const auto data = reinterpret_cast<uint64_t>(Peer(a.rank, offset));
            if (rowBytes) {
                MegaMoeSharedBF16::QuantizeFeatures<true>(source, {data, data + a.hidden}, a.tokens, a.hidden,
                                                         VCore(), VCores(), rowBytes);
            } else {
                MegaMoeSharedBF16::QuantizeFeatures(source, {data, data + uint64_t(a.maxTokens) * a.hidden}, a.tokens,
                                                    a.hidden, VCore(), VCores());
            }
        };
        publish(a.x, peer.xq, a.dyRowBytes);
        if (StreamsSharedDy()) {
            constexpr uint32_t groupRows = MegaMoeImpl::kMxSharedBackwardRows;
            // QuantizeFeatures partitions rows (packet) or 256-wide tiles.
            // Both own contiguous intervals with at least VCores() tiles per group.
            const uint32_t groups = a.shared.m / groupRows;
            const uint32_t first = VCore() * groups / VCores();
            const uint32_t last = ((VCore() + 1U) * groups - 1U) / VCores();
            DataSyncBarrier<MemDsbT::ALL>();
            for (uint32_t g = first; g <= last; ++g) AscendC::AtomicAdd(SharedDyReady(g), 1);
            DataSyncBarrier<MemDsbT::ALL>();
        } else if (s.quantizeBackwardTokens && s.useRoutedQuantizedInput) {
            // A partial final group invalidates the uniform group partition.
            DataSyncBarrier<MemDsbT::ALL>();
            AscendC::AtomicAdd(SharedDyReady(0), 1);
            DataSyncBarrier<MemDsbT::ALL>();
        }
        if (a.replaySourceX) publish(a.replaySourceX, peer.replayX, a.replayRowBytes);
        if (rebuild && !s.mxX.data) {
            DataSyncBarrier<MemDsbT::ALL>();
            AscendC::AtomicAdd(SharedXReady(), 1);
            DataSyncBarrier<MemDsbT::ALL>();
        }
        return;
    }
    const uint64_t bytes = uint64_t(a.tokens) * a.hidden * sizeof(bfloat16_t);
    for (uint64_t off = uint64_t(VCore()) * 16384; off < bytes; off += uint64_t(VCores()) * 16384) {
        const uint32_t count = bytes - off < 16384 ? bytes - off : 16384;
        Copy(reinterpret_cast<uint64_t>(Peer(a.rank, peer.xq)) + off, a.x + off, count);
        if (a.replaySourceX) {
            Copy(reinterpret_cast<uint64_t>(Peer(a.rank, peer.replayX)) + off, a.replaySourceX + off, count);
        }
    }
}

// A canonical interval may straddle peers; every row is addressed by its source token.
template <bool WaitForCompletion>
__aicore__ inline void FusedTrain::FetchRows(LocalTensor<int32_t> records, uint32_t count, uint64_t peerOffset,
                                             uint64_t dst, uint32_t rowBytes, MegaMoeTransport::Stage stage)
{
    for (uint32_t first = 0; first < count;) {
        const uint32_t rank = records.GetValue(first * a.mapStride);
        uint32_t end = first + 1;
        while (end < count && uint32_t(records.GetValue(end * a.mapStride)) == rank) ++end;
        WaitReplaySource(rank);
        auto sourceRow = [&](uint32_t row)
                             __aicore__ -> uint32_t { return records.GetValue((first + row) * a.mapStride + 1); };
#ifdef DEEPEP_MEGAMOE_UDMA
        if ((a.udmaStages & stage) &&
            MegaMoeUdmaPlan::UseUdmaForPeer(a.rank, rank, a.world, a.ranksPerNode,
                                            MegaMoeTransport::SparseQpLanes(a.udmaStages))) {
            RetireDxPutForPeer(rank);
            LocalTensor<uint8_t> wqe{TPosition::VECIN, 67 * 1024, 16 * 64};
            MegaMoeUrma::GetIndexedRows<16, WaitForCompletion>(
                Addr(dst + uint64_t(first) * rowBytes), Peer(a.rank, peerOffset), end - first, rowBytes, rank,
                BackwardUdmaQueue(), reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr()), EVENT_ID3, sourceRow);
        } else
#endif
        {
            const uint64_t src = reinterpret_cast<uint64_t>(Peer(rank, peerOffset));
            // Adaptive HBM-budgeted FetchRows: below 160 MiB/rank dispatch footprint, AIC has spare HBM
            // bandwidth so 2 x 64 KiB ping-pong accelerates transport; above 160 MiB/rank, gentle 32 KiB
            // single-buffering avoids throttling 92-94% MFU concurrent AIC GEMMs.
            const bool aggressivePingPong =
                (uint64_t(Total()) * a.hidden <= 160ULL * 1024ULL * 1024ULL) && (rowBytes <= 64U * 1024U) && (rowBytes % 32 == 0);
            constexpr uint32_t gatherBytes = 32U * 1024U;
            if (aggressivePingPong) {
                constexpr uint32_t ppBytes = 64U * 1024U;
                GlobalTensor<uint8_t> input, output;
                input.SetGlobalBuffer(Addr(src));
                output.SetGlobalBuffer(Addr(dst));
                input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                MegaMoeImpl::SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID4>();
                MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID4>();
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                const uint32_t maxBatch = ppBytes / rowBytes;
                uint32_t slot = 0U;
                for (uint32_t row = first; row < end; slot ^= 1U) {
                    const auto ev = slot ? EVENT_ID5 : EVENT_ID4;
                    LocalTensor<uint8_t> packed{TPosition::VECIN, slot * ppBytes, ppBytes};
                    const uint32_t batch = end - row < maxBatch ? end - row : maxBatch;
                    WaitFlag<HardEvent::MTE3_MTE2>(ev);
                    for (uint32_t i = 0; i < batch; ++i) {
                        const uint64_t offset = uint64_t(sourceRow(row - first + i)) * rowBytes;
                        DataCopy(packed[i * rowBytes], input[offset], rowBytes);
                    }
                    SetFlag<HardEvent::MTE2_MTE3>(ev);
                    WaitFlag<HardEvent::MTE2_MTE3>(ev);
                    DataCopy(output[uint64_t(row) * rowBytes], packed, batch * rowBytes);
                    SetFlag<HardEvent::MTE3_MTE2>(ev);
                    row += batch;
                }
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID4>();
            } else if (rowBytes > gatherBytes || (rowBytes % 32U && rank != a.rank)) {
                for (uint32_t row = first; row < end; ++row)
                    Copy(dst + uint64_t(row) * rowBytes, src + uint64_t(sourceRow(row - first)) * rowBytes, rowBytes);
            } else {
                GlobalTensor<uint8_t> input, output;
                input.SetGlobalBuffer(Addr(src));
                output.SetGlobalBuffer(Addr(dst));
                input.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                LocalTensor<uint8_t> packed{TPosition::VECIN, 0, gatherBytes};
                MegaMoeImpl::SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID4>();
                MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID4>();
                for (uint32_t row = first; row < end;) {
                    // For unaligned local MX scales, gather one padded UB row per
                    // token. MTE3 strips the final padding of each row in one copy.
                    const uint32_t pitch = (rowBytes + 31U) & ~31U;
                    const uint32_t batch = end - row < gatherBytes / pitch ? end - row : gatherBytes / pitch;
                    MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_MTE2, EVENT_ID4>();
                    for (uint32_t i = 0; i < batch; ++i) {
                        const uint64_t offset = uint64_t(sourceRow(row - first + i)) * rowBytes;
                        if (pitch == rowBytes) {
                            DataCopy(packed[i * pitch], input[offset], rowBytes);
                        } else {
                            DataCopyPad(packed[i * pitch], input[offset], DataCopyExtParams{1, rowBytes, 0, 0, 0},
                                        DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                        }
                    }
                    MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_MTE3, EVENT_ID4>();
                    if (pitch == rowBytes) {
                        DataCopy(output[uint64_t(row) * rowBytes], packed, batch * rowBytes);
                    } else {
                        DataCopyPad(output[uint64_t(row) * rowBytes], packed,
                                    DataCopyExtParams{uint16_t(batch), rowBytes, 0, 0, 0});
                    }
                    row += batch;
                }
                MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID4>();
            }
        }
        first = end;
    }
}

template <bool Prefetch>
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::ReplaySourceRows(uint32_t worker, uint32_t workers, uint32_t expert, bool wideRemote,
                                                   uint32_t visit, uint32_t* sendVisit, uint32_t* sendSeq, ReplayWindow* initial)
{
    constexpr uint32_t batchRows = kReplayBatchRows;
    constexpr uint32_t chunkBytes = 16 * 1024;
    GlobalTensor<int32_t> maps;
    maps.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(a.maps));
    maps.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<int32_t> records{TPosition::VECIN, 228 * 1024, batchRows * a.mapStride};
    const auto copyBatch = [&](uint32_t begin, uint32_t rows) __aicore__ {
        const DataCopyExtParams mapCopy{1, rows * a.mapStride * uint32_t(sizeof(int32_t)), 0, 0, 0};
        SyncFunc<HardEvent::S_MTE2>();
        DataCopyPad(records, maps[uint64_t(begin) * a.mapStride], mapCopy,
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        SyncFunc<HardEvent::MTE2_S>();
        if (DispatchBf16()) {
            FetchRows(records, rows, peer.replayX, a.replayRows + uint64_t(begin) * a.hidden * 2, a.hidden * 2,
                      MegaMoeTransport::BackwardRedispatch);
        } else if (a.replayRowBytes) {
            FetchRows(records, rows, peer.replayX, a.xq + uint64_t(begin) * a.replayRowBytes, a.replayRowBytes,
                      MegaMoeTransport::BackwardRedispatch);
        } else {
            const uint64_t offset = uint64_t(begin) * a.hidden;
            // The matching scale pass on each peer/QP retires both GET streams.
            FetchRows<false>(records, rows, peer.replayX, a.xq + offset, a.hidden,
                             MegaMoeTransport::BackwardRedispatch);
            FetchRows(records, rows, peer.replayX + uint64_t(a.maxTokens) * a.hidden, a.sx + offset / 32, a.hidden / 32,
                      MegaMoeTransport::BackwardRedispatch);
        }
    };
    if (expert < a.experts) {
        const uint32_t base = Begin(expert);
        // Prefetch and continuation must visit the same source and row range.
        const uint32_t owner =
            MegaMoeTransport::W8A8GetSourceWorker(a, worker, workers, MegaMoeTransport::BackwardRedispatch);
        ForEachExpertPeerRange(expert, owner, workers, [&](uint32_t source, uint32_t first, uint32_t end) __aicore__ {
#ifdef DEEPEP_MEGAMOE_UDMA
            if (wideRemote && !DispatchBf16() &&
                MegaMoeUdmaPlan::UseUdmaForPeer(a.rank, source, a.world, a.ranksPerNode,
                                                MegaMoeTransport::SparseQpLanes(a.udmaStages)) &&
                (a.udmaStages & MegaMoeTransport::BackwardRedispatch)) {
                if constexpr (Prefetch) {
                    if (initial->pending) {
                        initial->more = true;
                        return;
                    }
                } else if (initial && initial->source == source && initial->first == first) {
                    first = initial->end;
                }
                if (first < end) WaitReplaySource(source);
                // The owner already established one peer for [first,end). Keep that
                // peer's data and scale on one QP, with one local completion per window.
                const bool tuneWindow = MegaMoeTransport::UseW8A8UdmaTuning(a.udmaStages);
                const uint32_t maxRows = (tuneWindow && !Prefetch) ? 256U : 128U;
                constexpr uint32_t submitRows = 32;
                const uint32_t mapCapacity = (32 * 1024) / (a.mapStride * sizeof(int32_t));
                const uint32_t window = mapCapacity < maxRows ? mapCapacity : maxRows;
                LocalTensor<int32_t> wideRecords{TPosition::VECIN, 32 * 1024, window * a.mapStride};
                LocalTensor<uint8_t> wqe{TPosition::VECIN, 67 * 1024, submitRows * 64};
                auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(wqe.GetPhyAddr());
                for (uint32_t row = first; row < end; row += window) {
                    const uint32_t count = end - row < window ? end - row : window;
                    MegaMoeTrainTimerPassiveScope submit(Prefetch ? timer_ : nullptr, MegaMoeTrainTimer::AIV_BW_DISPATCH,
                                                         expert, row, count, UINT32_MAX, 256, 256, 0, 0, 0x2050, source);
                    const uint64_t begin = uint64_t(base) + row;
                    SyncFunc<HardEvent::S_MTE2>();
                    DataCopyPad(wideRecords, maps[begin * a.mapStride],
                                DataCopyExtParams{1, count * a.mapStride * uint32_t(sizeof(int32_t)), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    SyncFunc<HardEvent::MTE2_S>();
                    const auto sourceToken = [&](uint32_t i) __aicore__ -> uint32_t {
                        return wideRecords.GetValue(i * a.mapStride + 1);
                    };
                    const uint64_t offset = begin * a.hidden;
                    RetireDxPutForPeer(source);
                    if (a.replayRowBytes) {
                        MegaMoeUrma::GetIndexedRows<submitRows, !Prefetch>(
                            Addr(a.xq + begin * a.replayRowBytes), Peer(a.rank, peer.replayX), count, a.replayRowBytes,
                            source, BackwardUdmaQueue(), scratch, EVENT_ID3, sourceToken);
                    } else if (tuneWindow) {
                        MegaMoeUrma::GetIndexedMxRows<!Prefetch>(Addr(a.xq + offset), Addr(a.sx + offset / 32),
                            Peer(a.rank, peer.replayX), Peer(a.rank, peer.replayX + uint64_t(a.maxTokens) * a.hidden),
                            count, a.hidden, source, BackwardUdmaQueue(), scratch, EVENT_ID3, sourceToken);
                    } else {
                        MegaMoeUrma::GetIndexedRows<submitRows, false>(Addr(a.xq + offset), Peer(a.rank, peer.replayX),
                            count, a.hidden, source, BackwardUdmaQueue(), scratch, EVENT_ID3, sourceToken);
                        MegaMoeUrma::GetIndexedRows<submitRows, !Prefetch>(Addr(a.sx + offset / 32),
                            Peer(a.rank, peer.replayX + uint64_t(a.maxTokens) * a.hidden), count, a.hidden / 32,
                            source, BackwardUdmaQueue(), scratch, EVENT_ID3, sourceToken);
                    }
                    if constexpr (Prefetch) {
                        initial->source = source;
                        initial->first = row;
                        initial->end = row + count;
                        initial->pending = true;
                        initial->more = initial->end < end;
                        if (sendVisit && *sendVisit < visit && OwnsDxCombine())
                            ++initial->deferredDxChecks;
                        return;
                    }
                    PublishReplayRows(expert, row, count);
                    if (sendVisit && *sendVisit < visit && OwnsDxCombine())
                        SendNextDx(*sendVisit, *sendSeq, false);
                }
                return;
            }
#endif
            // Prefetch copied and published every synchronous range, including same-node peers.
            if (!Prefetch && initial) return;
            for (uint32_t row = first; row < end; row += batchRows) {
                copyBatch(base + row, end - row < batchRows ? end - row : batchRows);
                if (sendVisit && *sendVisit < visit && OwnsDxCombine()) {
                    if (Prefetch && initial->pending)
                        ++initial->deferredDxChecks;
                    else
                        SendNextDx(*sendVisit, *sendSeq, false);
                }
            }
            if (UsesReplayRowReady(expert)) {
                SyncFunc<HardEvent::MTE3_S>();
                PublishReplayRows(expert, first, end - first);
            }
            if (DispatchBf16() && SaveMode() == kSaveNone) {
                SyncFunc<HardEvent::MTE3_MTE2>();
                QuantizeReplayRows(base + first, end - first);
            }
        });
    } else {
        // The same worker copies and feature-quantizes each whole-rank replay batch.
        const uint32_t rows = Total();
        for (uint32_t row = worker * batchRows; row < rows; row += workers * batchRows) {
            copyBatch(row, rows - row < batchRows ? rows - row : batchRows);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void FusedTrain::QuantizeReplayRows(uint32_t first, uint32_t count)
{
    const uint64_t offset = uint64_t(first) * a.hidden;
    MegaMoeSharedBF16::QuantizeFeatures(a.replayRows + offset * sizeof(bfloat16_t),
                                        MegaMoeSharedBF16::Offset({a.xq, a.sx}, offset), count, a.hidden, 0, 1);
}

__aicore__ inline void FusedTrain::PrepareRawRows(uint32_t worker, uint32_t workers)
{
    if (a.replaySourceX) {
        MegaMoeTrainTimerFixedScope timer(timer_, MegaMoeTrainTimer::AIV_BW_REDISPATCH_X);
        // Whole-rank batches can cross a sparse QP boundary. Keep each
        // source and any feature quantization on its owning producer.
        if ((a.udmaStages & MegaMoeTransport::BackwardRedispatch) &&
            MegaMoeUdmaPlan::SparseActive(workers, MegaMoeTransport::SparseQpLanes(a.udmaStages))) {
            for (uint32_t e = 0; e < a.experts; ++e)
                if (Rows(e)) ReplaySourceRows(worker, workers, e, true);
            return;
        }
        ReplaySourceRows(worker, workers, UINT32_MAX);
    }
    if (!a.replayRows || (HasSavedGateUp(SaveMode()) && DispatchBf16())) return;
    // Keep each copied row batch on its producer until H-axis quantization finishes.
    const uint32_t activeRows = Total();
    for (uint32_t first = worker * kReplayBatchRows; first < activeRows; first += workers * kReplayBatchRows) {
        const uint32_t remaining = activeRows - first;
        const uint32_t count = remaining < kReplayBatchRows ? remaining : kReplayBatchRows;
        QuantizeReplayRows(first, count);
    }
}

// FP32 source p uses bounded raw-bit windows. Keep the 128 KiB source
// budget of BF16 routing, reusing it for each 32768-element window. Route
// batches may contain arbitrary source indices: do not assume sorted maps.
// Large BF16 p tables reuse the same 128 KiB source UB in raw-bit windows.
// Preserve route order and maps; no arithmetic or new GM allocation is added.
__aicore__ inline void FusedTrain::Combine(bool backward)
{
    CombinePipelined(backward, VCore(), VCores());
    return;
    LocalTensor<bfloat16_t> bf{TPosition::VECIN, 0, 32768};
    LocalTensor<float> sum{TPosition::VECCALC, 65536, 16384};
    LocalTensor<float> fp{TPosition::VECCALC, 131072, 16384};
    const uint32_t tiles = (a.hidden + 16383) / 16384;
    for (uint64_t task = VCore(); task < uint64_t(a.tokens) * tiles; task += VCores()) {
        uint32_t token = task / tiles, col = (task % tiles) * 16384;
        uint32_t n = a.hidden - col < 16384 ? a.hidden - col : 16384;
        SyncFunc<HardEvent::MTE3_V>();
        Duplicate(sum, 0.0f, n);
        for (uint32_t slot = 0; slot < a.topk; ++slot) {
            uint64_t off = (uint64_t(token) * a.topk + slot) * a.hidden + col;
            LoadBF(bf, reinterpret_cast<uint64_t>(Peer(a.rank, peer.result + off * 2)), n);
            Cast(fp, bf, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, fp, n);
            SyncFunc<HardEvent::V_MTE2>();
        }
        PipeBarrier<PIPE_V>();
        Cast(bf, sum, RoundMode::CAST_RINT, n);
        SyncFunc<HardEvent::V_MTE3>();
        GlobalTensor<bfloat16_t> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.output) + uint64_t(token) * a.hidden + col);
        DataCopyPad(output, bf, DataCopyExtParams{1, n * 2, 0, 0, 0});
        SyncFunc<HardEvent::MTE3_V>();
    }
    if (backward) {
        for (uint32_t t = VCore(); t < a.tokens; t += VCores()) {
            Copy(a.dpOutput + uint64_t(t) * a.topk * WeightBytes(),
                 reinterpret_cast<uint64_t>(Peer(a.rank, peer.dp + uint64_t(t) * a.topk * WeightBytes())),
                 a.topk * WeightBytes());
        }
    }
}

// Ordinary W8A8 keeps the entire K reduction in L0C. A completed matrix is
// published once, instead of exporting FP32 partials and syncing every strip.
__aicore__ inline void FusedTrain::Backward()
{
    int64_t oriCtrl = 0;
    if constexpr (g_coreType == AIV) {
        oriCtrl = GetCtrlSpr<60, 60>();
        if (oriCtrl != 0) SetCtrlSpr<60, 60>(0);
    }
    BackwardPipeline();
    if constexpr (g_coreType == AIV) {
        if (oriCtrl != 0) {
            SyncFunc<HardEvent::V_S>();
            SetCtrlSpr<60, 60>(oriCtrl);
        }
    }
}
#include "stage/mega_moe_w8a8_unpermute_backward.hpp"
#include "stage/mega_moe_w8a8_vector_backward.hpp"
#include "stage/mega_moe_w8a8_requantize_backward.hpp"
#include "stage/mega_moe_w8a8_send_backward.hpp"
#include "stage/mega_moe_w8a8_schedule_backward.hpp"
}  // namespace MegaMoeTrainW8A8
