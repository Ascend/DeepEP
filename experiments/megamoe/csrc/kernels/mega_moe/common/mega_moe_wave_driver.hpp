// Copyright (c) 2026, Lu Lu
#pragma once

#include "kernel_operator.h"
#include "ascend_timer_v2.hpp"
#include "mega_moe_constants.hpp"

namespace MegaMoeWave {

using namespace AscendC;
using MegaMoeImpl::OVERFLOW_MODE_CTRL;

// Keep the ordering of cross-core work in one place. Buffer layouts, input
// handshakes and tile kernels belong to the concrete policy. No function
// pointers or run-time backend checks are needed inside the wave loop.
struct Driver {
    template <class Stage, bool Timed, class Op>
    __aicore__ static inline void Finish(Op& op, int64_t savedOverflow)
    {
        SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(savedOverflow);
        op.exceptionDump_.UpdateStage(Stage::COMPLETE);
        if constexpr (Timed) {
            op.timer_.End(AscendTimer::KERNEL_TIMING);
            op.timer_.FlushDynamicCounts();
        }
    }

    // The rank barrier is required even for decode's epoch-based input path.
    template <class Stage, bool Timed, class Op>
    __aicore__ static inline void Output(Op& op)
    {
        if constexpr (g_coreType == AIV) {
            op.exceptionDump_.UpdateStage(Stage::CROSS_RANK_SYNC_OUTPUT);
            if constexpr (Timed) op.timer_.Start(AscendTimer::AIV_FINAL_CROSS_RANK_WAIT);
            CrossRankSyncInWorldSize(op.params_.peermemInfo.rankSyncInWorldPtr, op.rankId_, op.worldSize_, op.aivJob_);
            if constexpr (Timed) op.timer_.End(AscendTimer::AIV_FINAL_CROSS_RANK_WAIT);
            op.exceptionDump_.UpdateStage(Stage::UNPERMUTE);
            auto buffers = op.InitTokenUnpermuteBuffers();
            if constexpr (Timed) op.timer_.Start(AscendTimer::AIV_UNPERMUTE);
            op.UnpermuteOutput(buffers);
            if constexpr (Timed) op.timer_.End(AscendTimer::AIV_UNPERMUTE);
        }
    }

    template <class Stage, bool SupportsReplay, class Base, class Routed>
    __aicore__ static inline void RunA8W4(Base& op, Routed& routed)
    {
        op.timer_.Start(AscendTimer::KERNEL_TIMING);
        const int64_t saved = GetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>();
        SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(0);
        if constexpr (SupportsReplay) {
            if (op.computeReplay_) {
                op.ProcessReplay(routed);
                Finish<Stage, true>(op, saved);
                return;
            }
        }

        op.exceptionDump_.UpdateStage(Stage::INPUT_PREPARE);
        op.ProcessInputPreparationStage();
        if constexpr (g_coreType == AIV) {
            PipeBarrier<PIPE_ALL>();
        } else {
            op.timer_.Start(AscendTimer::AIC_WAIT_INPUT_PREP);
        }
        SyncAll<false>();
        if constexpr (g_coreType == AIC) op.timer_.End(AscendTimer::AIC_WAIT_INPUT_PREP);

        int32_t readySequence = 0;
        if (op.sharedExpertNum_ > 0U) {
            op.exceptionDump_.UpdateStage(Stage::SHARED_EXPERT_GMM1);
            op.ProcessSharedExpertGmm1(readySequence);
        }
        op.ProcessInputRouteHandshake();
        routed.ProcessMoeExpertStages(readySequence);
        // Let AIC/AIV0 enter the shared tail while AIV1 finishes Combine.
        if (op.sharedExpertNum_ > 0U) op.ProcessSharedExpertTail();
        if constexpr (g_coreType == AIV) {
            op.timer_.Start(AscendTimer::AIV_EXPORT_SYNC);
            ExportCompactExpertTokenCounts(op.commonConfig_, op.countWorkspace_, op.params_, op.tokenDispatchScratch_);
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
            op.timer_.End(AscendTimer::AIV_EXPORT_SYNC);
        }
        Output<Stage, true>(op);
        Finish<Stage, true>(op, saved);
    }

    template <class Stage, bool Timed, class Op>
    __aicore__ static inline void RunMx(Op& op)
    {
        if constexpr (Timed) op.timer_.Start(AscendTimer::KERNEL_TIMING);
        const int64_t saved = GetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>();
        SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(0);
        if constexpr (Timed && g_coreType == AIV) op.timer_.Start(AscendTimer::AIV_INPUT_BUFFER_INIT);
        op.SendAndQuantBuffInit();
        if constexpr (Timed && g_coreType == AIV) op.timer_.End(AscendTimer::AIV_INPUT_BUFFER_INIT);

        op.exceptionDump_.UpdateStage(Stage::INPUT_PREPARE);
        if constexpr (Timed && g_coreType == AIC) op.timer_.Start(AscendTimer::AIC_WAIT_INPUT_PREP);
        op.ProcessInputPreparationStage();
        SyncAll<false>();
        if constexpr (Timed && g_coreType == AIC) op.timer_.End(AscendTimer::AIC_WAIT_INPUT_PREP);
        op.ProcessGmmPipeline();
        Output<Stage, Timed>(op);
        Finish<Stage, Timed>(op, saved);
    }

    // AIV1 publishes the current wave before it can wait on its split rows.
    // Its dispatch cursor then stays one wave ahead of the GMM2 consumer.
    template <class Position, class Count, bool Timed, class Op, class GateUp, class Down, class Combine>
    __aicore__ static inline void RunMxWaves(Op& op, bool splitRows, bool advanceSkipped, GateUp gateUp, Down down,
                                             Combine combine)
    {
        Position begin{}, dispatch{};
        for (uint64_t wave = 0; begin.expertIdx < op.moeExpertPerRank_; ++wave) {
            const uint32_t start = op.startBlockIdx_;
            Position end = begin;
            if constexpr (Timed) op.timer_.SetWave(static_cast<int64_t>(wave));
            if constexpr (g_coreType == AIV) {
                if (GetSubBlockIdx() == 1U) {
                    if (wave == 0U) op.DispatchNextWave(dispatch);
                    end = dispatch;
                    if (end.expertIdx < op.moeExpertPerRank_) {
                        if constexpr (Timed) op.timer_.SetWave(static_cast<int64_t>(wave + 1U));
                        op.DispatchNextWave(dispatch);
                        if constexpr (Timed) op.timer_.SetWave(static_cast<int64_t>(wave));
                    }
                    if (advanceSkipped) op.AdvanceStartBlockIdxForSkippedGmm1(begin, end);
                }
            }
            if (g_coreType == AIC || GetSubBlockIdx() == 0U || splitRows) end = gateUp();
            UpdateGmmLoopCount(op.gmmLoopCount_, Count::GMM1, wave + 1U);
            const uint32_t gateEnd = op.startBlockIdx_;
            down(end);
            UpdateGmmLoopCount(op.gmmLoopCount_, Count::GMM2, wave + 1U);
            combine(end);
            if (end.expertIdx < op.moeExpertPerRank_ && op.startBlockIdx_ == start && gateEnd != start) {
                op.startBlockIdx_ = gateEnd;
            }
            begin = end;
        }
        if constexpr (Timed) op.timer_.SetWave(AscendTimer::NO_WAVE);
    }
};

}  // namespace MegaMoeWave
