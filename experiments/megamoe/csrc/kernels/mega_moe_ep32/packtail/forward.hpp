// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

// Dedicated EP32 E640 per-token INT8 MIX entry. BS and counts only control work ranges.
#include <kernel_operator.h>
#include <kernel_tiling/kernel_tiling.h>
#include "kernels/mega_moe/mc2_common/mc2_kernel_utils.hpp"
#include <kernel_operator_list_tensor_intf.h>
#include "kernels/mega_moe_common/common/mega_moe_types.hpp"
#include "kernels/mega_moe_common/common/mega_moe_workspace.hpp"
#include "kernels/mega_moe_common/common/mega_moe_utils.hpp"
#include "kernels/mega_moe_common/common/ascend_timer_v2_device.hpp"
#include "kernels/mega_moe/epilogue/activation/swiglu_activation.hpp"
#include "kernels/mega_moe/catlass_gmm/liquid_gemm.hpp"
#include "kernels/mega_moe/catlass_gmm/liquid_packtail.hpp"
#include "kernels/mega_moe/stage/mega_moe_gmm2_combine.hpp"
#include "kernels/mega_moe_ep32/packtail/input.hpp"
#include "kernels/mega_moe_ep32/packtail/reduce.hpp"
#include "kernels/mega_moe_ep32/packtail/return.hpp"
#include "kernels/mega_moe_ep32/packtail/dispatch.hpp"
#include "kernels/mega_moe_ep32/packtail/gmm.hpp"
#include "kernels/mega_moe_ep32/packtail/output.hpp"

namespace MegaMoeImpl
{
using namespace AscendC;

class PackTailForward
{
    Params params_{};
    ExpertWeightTensorListAddrs moeWeightTensorListAddrs_{};
    MoeStageCommonConfig commonConfig_{};
    BlockWorkspaceContext countWorkspace_{};
    HierarchicalCombineProgress hierarchicalCombine_{};
    AscendTimerDevice timer_;
    PackTailOutput tokenUnpermuteScratch_;
    AivJobContext aivJob_{}, waveCombineJob_{};
    uint32_t rankId_{};
    uint32_t blockIdx_ = GetBlockIdx() / GetTaskRation();
    uint32_t aivCoreIdx_ = GetBlockIdx();

    template <class Args> __aicore__ inline void Init(const Args& args, MegaMoeTilingData* tilingData)
    {
        timer_.Init(args.timer);
        auto* mc2Context_ = reinterpret_cast<__gm__ Mc2MoeContext*>(args.context);
        rankId_ = mc2Context_->epRankId;
        auto* localBase = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[rankId_]) + EXCEPTION_DUMP_REGION_SIZE;
        params_.aGmAddr = args.x;
        params_.inputScaleGmAddr = args.xScales;
        params_.expertIdxGmAddr = args.topkIds;
        moeWeightTensorListAddrs_ = {.weight1 = args.weight1,
                                     .weightScales1 = args.weightScales1,
                                     .weight2 = args.weight2,
                                     .weightScales2 = args.weightScales2};
        params_.y2GmAddr = args.output;
        params_.expertTokenNumsOutGmAddr = args.expertTokenNums;
        params_.probsGmAddr = args.topkWeights;
        params_.workspaceInfo = WorkspaceInfo(args.workspace, tilingData);
        params_.peermemInfo = PeermemInfo(localBase, tilingData, 1U);
#ifdef DEEPEP_MEGAMOE_TIMER
        static_assert(AscendTimer::N_CORE_COUNT >= 96 && AscendTimer::N_TIMING_COUNTER_PER_CORE_ALIGN >= 1400 * 8);
        params_.peermemInfo.flowTimer =
            args.timer ? args.timer + 84U * AscendTimer::N_TIMING_COUNTER_PER_CORE_ALIGN * 8U : nullptr;
#endif
        params_.tilingData = tilingData;
        // Repartition the existing scratch, without growing the symmetric arena.
        // The first 20 tile slots have registered inputs. The remaining inputs
        // use the original 131072-row GM pool, allocated by actual excess length.
        auto& ws = params_.workspaceInfo;
        constexpr unsigned span = 20U * 256U + 131072U;
        static_assert(uint64_t(span) * (3072U + 1536U + 48U + 128U + 32U) + 5120U * 8192U <= 131072UL * 6144U);
        if (tilingData->maxOutputSize < 131072U || ws.gmm2MmadResPtr - ws.gmm1MmadResPtr < 131072UL * 6144U)
            trap();
        ws.activationQuantDataPtr = ws.gmm1MmadResPtr + span * 3072U;
        ws.activationQuantScalePtr = ws.activationQuantDataPtr + span * 1536U;
        ws.dispatchRevScalePtr = ws.activationQuantScalePtr + span * 48U;
        ws.metaInfoPtr = ws.dispatchRevScalePtr + span * 128U;
        ws.gmm2MmadResPtr -= 5120U * 8192U;
        if constexpr (g_coreType == AIV) {
            if (UseHierarchicalRoce(tilingData)) {
                auto* count = reinterpret_cast<__gm__ int32_t*>(params_.peermemInfo.rankSyncInWorldPtr +
                                                                RANK_SYNC_COUNTER_OFFSET_BYTES +
                                                                aivCoreIdx_ * RANK_SYNC_COUNTER_SLOT_BYTES);
                const uint32_t previous = static_cast<uint32_t>(ReadGmByPassDCache(count));
                tilingData->hierarchicalSequence =
                    NextDomainSequence(previous, tilingData->arena.domain, tilingData->arena.domainBits);
                if (tilingData->hierarchicalSequence == 0U)
                    trap();
            }
        }

        commonConfig_ = {.rankId = rankId_,
                         .worldSize = 32U,
                         .moeExpertPerRank = 20U,
                         .sharedExpertNum = 0U,
                         .tokenNum = tilingData->bs,
                         .topK = 8U,
                         .tokenHiddenDim = 4096U,
                         .gmm1OutputDim = 3072U};
        countWorkspace_ = {.blockIdx = blockIdx_, .blockNum = 28U, .shared = false};
        aivJob_ = {.jobIndex = aivCoreIdx_, .totalJobs = 56U};
        waveCombineJob_ = {.jobIndex = blockIdx_, .totalJobs = 28U};
        for (unsigned i = 0; i < 32U; ++i) {
            GM_ADDR peerBase = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[i]);
            g_winRankAddr_[i] = peerBase == nullptr ? nullptr : peerBase + EXCEPTION_DUMP_REGION_SIZE;
        }
    }

    // G0/AIV1 publishes once. A diagnostic invocation may accumulate into an unaligned view.
    __aicore__ inline void ExportCounts()
    {
        if (aivCoreIdx_ != 1U)
            return;
        const auto& params = params_;
        const auto& common = commonConfig_;
        const auto& countWorkspace = countWorkspace_;
        LocalTensor<int32_t> counts(TPosition::VECCALC, 0U, 24U);
        uint64_t countOffset = GetExpertCountWorkspaceOffset(countWorkspace, common.moeExpertPerRank, 0U, true);
        GlobalTensor<int32_t> expertRevTokenNums;
        expertRevTokenNums.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.expertRevTokenNumsPtr));
        DataCopyPad(counts, expertRevTokenNums[countOffset],
                    {1U, common.moeExpertPerRank * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    {true, 0U, 0U, 0U});
        SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID2>();

        GlobalTensor<int32_t> expertTokenNumsOut;
        expertTokenNumsOut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.expertTokenNumsOutGmAddr));
#ifdef DEEPEP_EP32_ACCUMULATE
        if (reinterpret_cast<uint64_t>(params.expertTokenNumsOutGmAddr) % 32U) {
            SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
            auto* dst = reinterpret_cast<__gm__ int32_t*>(params.expertTokenNumsOutGmAddr);
            for (uint32_t i = 0; i < common.moeExpertPerRank; ++i)
                AscendC::AtomicAdd(dst + i, counts.GetValue(i));
            return;
        }
        AscendC::SetAtomicAdd<int32_t>();
#endif
        DataCopyPad(expertTokenNumsOut, counts,
                    {1U, common.moeExpertPerRank * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U});
#ifdef DEEPEP_EP32_ACCUMULATE
        AscendC::SetAtomicNone();
#endif
        SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
    }
    PackTailReturnPipeline combinePipeline_;
    // Reset on this core at the beginning of the invocation. No communication
    // scratch survives from the previous launch. Never inspect a peer's state.
    uint32_t openReturns_ = 0, returnCursor_ = 0, nextPage_[20]{};
    __aicore__ inline void BeginReturnTasks(unsigned worker)
    {
        const unsigned count = commonConfig_.moeExpertPerRank;
        if (!count || count >= 32U || count * 28U > 560U || worker >= 28U)
            trap();
        openReturns_ = (1U << count) - 1U;
        returnCursor_ = worker % count;
    }
    // Every source group is a disjoint run. Use the same layout for all
    // experts, with each group addressed by its actual slot range.
    unsigned localTurn_ = 0;
    unsigned held_ = 0, queued_[20]{};
#ifdef DEEPEP_MEGAMOE_TIMER
    uint64_t whenObserved_[20]{}, whenWon_[20]{};
#endif
#ifdef DEEPEP_MEGAMOE_TIMER
    unsigned localRetire_[2]{};
#endif
    __aicore__ inline void ReleaseGroup(unsigned bank)
    {
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(4U + bank));
#ifdef DEEPEP_MEGAMOE_TIMER
        if (localRetire_[bank]) {
            SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
            params_.peermemInfo.tick(localRetire_[bank], 7);
            localRetire_[bank] = 0;
        }
#endif
    }
    __aicore__ inline void ReleaseOutputGroups()
    {
        for (unsigned k = 0; k < 2U && k < localTurn_; ++k)
            ReleaseGroup(k);
        localTurn_ = 0;
    }
    __aicore__ inline bool DeliverLocal(unsigned e, unsigned s, unsigned n, unsigned left, unsigned worker,
                                        unsigned role, uint64_t observed, uint64_t won)
    {
        const auto& gm = params_.peermemInfo;
        const unsigned seq = params_.tilingData->hierarchicalSequence;
        const uint64_t descriptor =
            ReadGmByPassDCache(PackTailDispatch::word(HyMap(gm), 262144U + (e * 16U + s) * 64U));
        const unsigned count = unsigned(descriptor) >> 16U;
        if (!count)
            return false;
        const unsigned physical = unsigned(descriptor) & 65535U;
        if (physical < e * PackTailDispatch::pitch)
            trap();
        unsigned at = physical - e * PackTailDispatch::pitch;
        if (commonConfig_.rankId >= 16U) {
            if (at < PackTailDispatch::pitch - n + left)
                trap();
            at -= PackTailDispatch::pitch - n;
        } else if (at + count > left)
            trap();
        const unsigned dst = unsigned(descriptor >> 32U);
        if (at + count > n || dst + count > commonConfig_.tokenNum * 8U)
            trap();
        const unsigned peer = (commonConfig_.rankId & 16U) | s;
        const uint64_t offset = uint64_t(gm.combineSendPtr - gm.rankSyncInWorldPtr) + dst * 8192U;
        GlobalTensor<uint32_t> input, output;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(HeadBase(gm, e) + 262144U) + at * 2048U);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(GetRankWinAddrWithOffset(peer, offset)));
#ifdef DEEPEP_MEGAMOE_TIMER
        const unsigned rec = 13100U + e * 16U + s;
        gm.flow(rec, 0, seq);
        gm.flow(rec, 1, worker * 2U + role + 1U);
        gm.flow(rec, 2, at);
        gm.flow(rec, 3, count);
        gm.flow(rec, 4, observed);
        gm.flow(rec, 5, won);
        timer_.SetWave(e);
        timer_.SetSlice(e, at, count);
        const auto issue = timer_.IssueStart();
#endif
        // Keep one-shot peer reads on the original bounded half mesh.
        // Only AIV0's late work may lend a result. Other groups remain pushes.
        if (!role && (peer == commonConfig_.rankId || BorrowedResult(commonConfig_.rankId, peer))) {
            const unsigned delta = 655360U + 64U * (16U * e + (commonConfig_.rankId & 15U));
            const uint64_t slot = uint64_t(HyMap(gm) - gm.rankSyncInWorldPtr) + delta;
            WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(GetRankWinAddrWithOffset(peer, slot)),
                                (uint64_t(seq) << 32U) | (count << 16U) | at);
            DataSyncBarrier<MemDsbT::DDR>();
#ifdef DEEPEP_MEGAMOE_TIMER
            gm.tick(rec, 6);
            timer_.RecordIssue(AscendTimer::AIV_COMBINE, issue);
            timer_.ClearSlice();
            gm.tick(rec, 7);
#endif
            return true;
        }
        if (!role) {
            // AIV0 epilogue and weight buffers have drained. [0,128KiB),
            // descriptor 130KiB, remote ring 140KiB, metadata 200KiB.
            for (unsigned j = 0; j < count; j += 8U) {
                const unsigned bank = localTurn_ & 1U;
                if (localTurn_ >= 2U)
                    ReleaseGroup(bank);
                unsigned words = (count - j > 8U ? 8U : count - j) * 2048U;
                LocalTensor<uint32_t> slot(TPosition::VECCALC, bank * 65536U, 16384U);
                DataCopy(slot, input[j * 2048U], words);
                SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID2>();
                DataCopy(output[j * 2048U], slot, words);
                SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(4U + bank));
#ifdef DEEPEP_MEGAMOE_TIMER
                localRetire_[bank] = (j + 8 >= count) ? rec : 0;
#endif
                ++localTurn_;
            }
#ifdef DEEPEP_MEGAMOE_TIMER
            gm.tick(rec, 6);
            timer_.RecordIssue(AscendTimer::AIV_COMBINE, issue);
            timer_.ClearSlice();
#endif
            return true;
        }
        // [0,48KiB) after local routing buckets and the last gateway VF
        // have been consumed. The original remote row ring is above 140KiB.
        // Do not touch the SQ scratch, pending remote row credits or FIX.
        SyncFuncStatic<HardEvent::V_MTE2, SYNC_EVENT_ID2>();
        // Two 24 KiB buffers; remote row ring has its own MTE3->MTE2 IDs 0..3.
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
        unsigned turns = 0;
        for (unsigned j = 0; j < count; j += 3U) {
            const unsigned bank = turns & 1U;
            TEventID done = static_cast<TEventID>(4U + bank);
            if (turns >= 2U)
                WaitFlag<HardEvent::MTE3_MTE2>(done);
            LocalTensor<uint32_t> slot(TPosition::VECCALC, bank * 24576U, 3U * 2048U);
            const unsigned words = (count - j > 3U ? 3U : count - j) * 2048U;
            DataCopy(slot, input[j * 2048U], words);
            SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID2>();
            DataCopy(output[j * 2048U], slot, words);
            SetFlag<HardEvent::MTE3_MTE2>(done);
            ++turns;
        }
#ifdef DEEPEP_MEGAMOE_TIMER
        gm.tick(rec, 6);
        timer_.RecordIssue(AscendTimer::AIV_COMBINE, issue);
        timer_.ClearSlice();
#endif
        for (unsigned bank = 0; bank < turns && bank < 2U; ++bank)
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(4U + bank));
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();

#ifdef DEEPEP_MEGAMOE_TIMER
        gm.tick(rec, 7);
#endif
        return true;
    }
    __aicore__ inline bool OfferReturn(unsigned worker, unsigned role)
    {
        const unsigned count = commonConfig_.moeExpertPerRank;
        const unsigned seq = params_.tilingData->hierarchicalSequence;
        const auto& gm = params_.peermemInfo;
        auto home = HeadBase(gm, commonConfig_.rankId);
        unsigned candidates = openReturns_;
        while (candidates) {
            const unsigned suffix = candidates & (~0U << returnCursor_);
            const unsigned e = __builtin_ctz(suffix ? suffix : candidates);
            const unsigned bit = 1U << e;
            candidates ^= bit;
            returnCursor_ = (e + 1U == count) ? 0U : e + 1U;
            // A token count is only an input seal. An empty expert has no
            // epilogue and cannot be made to wait for any D notifications.
            const auto seal = ReadGmByPassDCache(PackTailDispatch::word(home, PackTailDispatch::sealOffset(e)));
            if (unsigned(seal >> 32) != seq)
                continue;
            const unsigned n = (unsigned(seal) & 65535U) + (unsigned(seal) >> 16U);
            if (!n) {
                openReturns_ &= ~bit;
                continue;
            }
            if (n > PackTailDispatch::pitch)
                trap();
            const unsigned left = unsigned(seal) & 65535U;
            const unsigned page = nextPage_[e];
            const auto ext = n == PackTailDispatch::pitch
                                 ? ReadGmByPassDCache(PackTailDispatch::word(home, PackTailDispatch::more(e)))
                                 : uint64_t(0);
            const unsigned extra = unsigned(ext >> 32);
            if (page) {
                if (uint32_t(ReadGmByPassDCache(PackTailDispatch::word(home, 60416U)) >> 32U) != seq)
                    continue;
                const unsigned start = (page - 1U) * PackTailDispatch::pitch;
                const unsigned take = extra - start > PackTailDispatch::pitch ? PackTailDispatch::pitch : extra - start;
                auto* ready = GetTokenCombineReadyCounter(params_, e, page * PackTailDispatch::pitch);
                if (ReadGmByPassDCache(ready) != 16)
                    continue;
                DataSyncBarrier<MemDsbT::DDR>();
                if (start + take == extra)
                    openReturns_ &= ~bit;
                else
                    ++nextPage_[e];
                const unsigned base = PackTailDispatch::firstRows + unsigned(ext) + start;
                const auto owned = GetRotatedBalancedTokenRange(take, worker, 28U, base);
                if (!owned.count)
                    continue;
                auto* q = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagActivationToGmm2Ptr) +
                          (ready - GetTokenCombineReadyCounter(params_, 0, 0));
                auto* claim = worker < 14U ? ready + 1U + worker : q + 2U + worker - 14U;
                const int prior = AscendC::AtomicAdd(claim, int32_t(1));
                if (prior > 1)
                    trap();
                if (prior)
                    continue;
                auto state = CreateExpertLoopState(commonConfig_);
                state.expertIdx = e;
                state.globalTokenStartIndex = base;
                combinePipeline_.IssueSlice(commonConfig_, params_, state, 0U, owned, 1);
                return true;
            }
            const unsigned far = commonConfig_.rankId < 16U ? n - left : left;
            const unsigned tasks = far < 16U ? 16U : (far < 28U ? far : 28U);
            auto* completed = GetTokenCombineReadyCounter(params_, e, 0U);
            const unsigned needed = GetTokenCombineProducerCount(commonConfig_, waveCombineJob_, n);
            if (needed != 16U)
                trap();
            if (unsigned(ReadGmByPassDCache(completed)) < needed)
                continue;
            // Every producer has retired its actual MTE3, executed DSB_DDR
            // and added one to the local count. Not an issue-side hint.
            DataSyncBarrier<MemDsbT::DDR>();
#ifdef DEEPEP_MEGAMOE_TIMER
            const uint64_t observed = AscendC::GetSystemCycle();
#endif
            const unsigned piece = (worker + 28U - (e * 12U) % 28U) % 28U;
            if (extra)
                nextPage_[e] = 1U;
            else
                openReturns_ &= ~bit;
            if (piece >= tasks)
                continue;
            auto* ticket = reinterpret_cast<__gm__ int32_t*>(HyMap(gm) + 327680U + (28U * e + piece) * 64U);
            if (unsigned(ReadGmByPassDCache(ticket + 1)) != seq)
                trap();
            const unsigned prior = unsigned(AscendC::AtomicAdd(ticket, int32_t(1)));
            if (prior > 1U)
                trap();
            if (prior)
                continue;
            // 'piece' is a logical residue, independent of the executing core.
            // Both directions use the same residue, so no valid row can be
            // omitted or selected twice. The signed step preserves identities.
            const int32_t step = commonConfig_.rankId < 16U ? -28 : 28;
#ifndef DEEPEP_MEGAMOE_TIMER
            constexpr uint64_t observed = 0;
#endif
#ifdef DEEPEP_MEGAMOE_TIMER
            const uint64_t won = AscendC::GetSystemCycle();
#else
            constexpr uint64_t won = 0;
#endif
            if (!role && piece < 16U) {
                // Defer only this lane's already-owned local work. No new
                // claims and no waits on the peer. Empty spans can retire.
                queued_[held_++] = e * 16U + ((piece + e * 5U) & 15U);
#ifdef DEEPEP_MEGAMOE_TIMER
                whenObserved_[e] = observed;
                whenWon_[e] = won;
#endif
                if (piece >= far)
                    continue;
            } else if (piece < 16U) {
                const bool localSent = DeliverLocal(e, (piece + e * 5U) & 15U, n, left, worker, role, observed, won);
                if (piece >= far) {
                    if (localSent)
                        return true;
                    continue;
                }
            }
            WorkRange owned{step < 0 ? n - 1U - piece : piece, 1U + (far - 1U - piece) / 28U};
            auto state = CreateExpertLoopState(commonConfig_);
            state.expertIdx = e;
            state.globalTokenStartIndex = e * PackTailDispatch::pitch;
            if (!combinePipeline_.Enabled(params_))
                trap();
#ifdef DEEPEP_MEGAMOE_TIMER
            const unsigned rec = 14600U + 28U * e + piece;
            gm.flow(rec, 0, seq);
            gm.flow(rec, 1, worker * 2U + role + 1U);
            gm.flow(rec, 2, owned.start);
            gm.flow(rec, 3, owned.count);
            gm.flow(rec, 4, observed);
            gm.flow(rec, 5, won);

            timer_.SetWave(e);
            timer_.SetSlice(e, owned.start, owned.count);
            const auto issue = timer_.IssueStart();
#endif
            combinePipeline_.IssueSlice(commonConfig_, params_, state, 0U, owned, step);
#ifdef DEEPEP_MEGAMOE_TIMER
            gm.tick(rec, 6);
            timer_.RecordIssue(AscendTimer::AIV_COMBINE, issue);
            timer_.ClearSlice();
#endif
            return true;
        }
        return false;
    }

    __aicore__ inline void DrainCombine()
    {
#if defined(DEEPEP_MEGAMOE_TIMER)
        if (!combinePipeline_.HasPending())
            return;
        const auto start = timer_.IssueStart();
#endif
        combinePipeline_.Drain();
#if defined(DEEPEP_MEGAMOE_TIMER)
        timer_.RecordIssue(AscendTimer::AIV_COMBINE_DRAIN, start);
#endif
    }
    __aicore__ inline void ProgressReturns()
    {
        bool hasCombine = openReturns_ != 0U;
        while (hasCombine) {
            if (hasCombine) {
                const unsigned lane = countWorkspace_.blockIdx;
                auto* local = PackTailDispatch::word(HyMap(params_.peermemInfo), 409600U + 64U * lane);
                if (ReadGmByPassDCache(local) ==
                    ((uint64_t(params_.tilingData->hierarchicalSequence) << 32U) | uint64_t(1))) {
                    // Stop competing after our local peer has finished compute.
                    // Its original pending set is independent. Neither producer
                    // needs a handshake to retire its own outstanding MTE3 credits.
#ifdef DEEPEP_MEGAMOE_TIMER
                    params_.peermemInfo.flow(14432U + lane, 2, openReturns_);
                    params_.peermemInfo.tick(14432U + lane, 1);
#endif
                    openReturns_ = 0U;
                    hasCombine = false;
                }
            }
            const bool issued = hasCombine && OfferReturn(countWorkspace_.blockIdx, 1U);
            hasCombine = openReturns_ != 0U;

            if (!UseAiv0CombineOwners(params_.tilingData) &&
                IsHierarchicalCombineOwner(params_.tilingData, aivJob_.jobIndex)) {
                const uint32_t lane = HierarchicalCombineLane(params_.tilingData, aivJob_.jobIndex);
                auto& progress = hierarchicalCombine_;
                auto* scratch = HierarchicalRoceScratch(params_);
                if (!combinePipeline_.Independent())
                    DrainCombine();
#ifdef DEEPEP_MEGAMOE_TIMER
                const auto progressStart = timer_.IssueStart();
#endif
                if (TryProgressHierarchicalReducedCombine(commonConfig_, params_, progress, lane, scratch, 1U,
                                                          issued ? 4U : 1U)) {
#ifdef DEEPEP_MEGAMOE_TIMER
                    timer_.RecordIssue(AscendTimer::AIV_GATEWAY_PROGRESS, progressStart);
#endif
                    continue;
                }
            }
            if (issued)
                continue;
            int64_t start = AscendC::GetSystemCycle();
            while (AscendC::GetSystemCycle() - start < GM_FLAG_POLL_BACKOFF_CYCLES) {
            }
        }
        DrainCombine();
        timer_.ClearSlice();
        timer_.SetWave(AscendTimer::NO_WAVE);
    }

    __aicore__ inline void RunExperts()
    {
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 1U) {
                BeginReturnTasks(countWorkspace_.blockIdx);
                auto send = [&](unsigned g) __aicore__ {
                    for (unsigned offer = 0; offer < 4U && openReturns_; ++offer)
                        if (!OfferReturn(g, 1U))
                            break;
                    DrainCombine();
                    PipeBarrier<PIPE_ALL>();
                    DataSyncBarrier<MemDsbT::DDR>();
                    timer_.SetWave(AscendTimer::NO_WAVE);
                };
                PackTailDispatch::run(params_, commonConfig_, countWorkspace_.blockIdx, g_winRankAddr_,
                                      hierarchicalCombine_, countWorkspace_, send);
                ProgressReturns();
                return;
            }
        }
        {
            // An individual first block can start before the rest of the seals.
            PackTailGmm::Plan plan{};
            auto& w = params_.workspaceInfo;
            plan.lane = blockIdx_;
            plan.links = &params_.peermemInfo;
            const unsigned bs = commonConfig_.tokenNum;
            if (!bs || bs > 512U || params_.tilingData->isPerExpertWeightTensor)
                trap();
            plan.home = HeadBase(params_.peermemInfo, commonConfig_.rankId);
            plan.seq = params_.tilingData->hierarchicalSequence;
            plan.strideQ = plan.strideD = plan.strideR =
                GetMGroupCountForRows(params_.tilingData->maxOutputSize, L1_TILE_M_256) * INT_CACHELINE;
            plan.up = reinterpret_cast<__gm__ int32_t*>(w.flagActivationToGmm2Ptr) + 1;
            plan.quant = reinterpret_cast<__gm__ int32_t*>(w.flagActivationToGmm2Ptr);
            plan.down = GetTokenCombineReadyCounter(params_, 0, 0);
            plan.x = HyBase(params_.peermemInfo);
            plan.extendedX = w.dispatchRevDataPtr;
            plan.sx = w.dispatchRevScalePtr;
            plan.act = w.gmm1MmadResPtr;
            plan.q = w.activationQuantDataPtr;
            plan.qs = w.activationQuantScalePtr;
            plan.y = w.gmm2MmadResPtr;
            plan.w1 = GetTensorAddr(0, moeWeightTensorListAddrs_.weight1);
            plan.sw1 = GetTensorAddr(0, moeWeightTensorListAddrs_.weightScales1);
            plan.w2 = GetTensorAddr(0, moeWeightTensorListAddrs_.weight2);
            plan.sw2 = GetTensorAddr(0, moeWeightTensorListAddrs_.weightScales2);
            plan.clamp = params_.tilingData->clampLimit;
#ifdef DEEPEP_MEGAMOE_TIMER
            plan.m = &params_.peermemInfo;
#endif

            if (plan.strideD != plan.strideQ || plan.strideQ != plan.strideR)
                trap();
            plan.units = 20;
            plan.lanes = 28;
            for (unsigned e = 0; e < 20U; ++e) {
                plan.rows[e] = e * PackTailDispatch::pitch;
                plan.expert[e] = e;
                plan.slot[e] = e * plan.strideQ;
            }
            PackTailGmm::run(plan);
            // Only the next M block needs the extension directory. E0 can run
            // before the other input seals. The directory is local to this rank.
            unsigned remaining = PackTailDispatch::await(plan.home, 60416U, plan.seq);
            unsigned e = 0U, offset = 0U;
            while (remaining) {
                plan.units = 0U;
                ++plan.packet;
                while (e < 20U && plan.units < 20U) {
                    unsigned total = unsigned(ReadGmByPassDCache(PackTailDispatch::counter(plan.home, e)));
                    if ((total & 65535U) + (total >> 16U) <= PackTailDispatch::pitch) {
                        ++e;
                        continue;
                    }
                    auto span = ReadGmByPassDCache(PackTailDispatch::word(plan.home, PackTailDispatch::more(e)));
                    unsigned extra = unsigned(span >> 32), b = plan.units++;
                    unsigned n = extra - offset > PackTailDispatch::pitch ? PackTailDispatch::pitch : extra - offset;
                    if (!n || n > remaining)
                        trap();
                    plan.live[b] = plan.left[b] = n;
                    plan.expert[b] = e;
                    plan.rows[b] = PackTailDispatch::firstRows + unsigned(span) + offset;
                    plan.slot[b] = e * plan.strideQ + (offset / PackTailDispatch::pitch + 1U) * INT_CACHELINE;
                    offset += n;
                    remaining -= n;
                    if (offset == extra) {
                        offset = 0U;
                        ++e;
                    }
                }
                if (!plan.units)
                    trap();
                plan.lanes = plan.units * 12U < 28U ? plan.units * 12U : 28U;
                if (plan.lane < plan.lanes)
                    PackTailGmm::run(plan);
            }
            // AIV0 only. The RV epilogue has relinquished the entire local UB and its
            // WBUF/FIX credits. The same PE cannot run the next generation until closure.
            if constexpr (g_coreType == AIV) {
                if (GetSubBlockIdx() != 0U)
                    trap();
                PipeBarrier<PIPE_ALL>();
                DataSyncBarrier<MemDsbT::DDR>();
                BeginReturnTasks(plan.lane);
                // Initialization of a local cursor, not a release of any data.
                // This lane observes the very same ordered residue set as its peer.
                // Once available it can finish every as-yet unclaimed job.
                auto* readyRole = PackTailDispatch::word(HyMap(params_.peermemInfo), 409600U + 64U * plan.lane);
                WriteGmByPassDCache(readyRole, (uint64_t(plan.seq) << 32U) | uint64_t(1));
                DataSyncBarrier<MemDsbT::DDR>();
#ifdef DEEPEP_MEGAMOE_TIMER
                params_.peermemInfo.tick(14432U + plan.lane, 0);
#endif
                while (openReturns_)
                    OfferReturn(plan.lane, 0U);
                DrainCombine();
                for (unsigned z = 0; z < held_; ++z) {
                    const unsigned item = queued_[z], e = item / 16U;
                    const auto frozen =
                        ReadGmByPassDCache(PackTailDispatch::word(plan.home, PackTailDispatch::sealOffset(e)));
                    if (unsigned(frozen >> 32U) != plan.seq)
                        trap();
                    const unsigned left = unsigned(frozen) & 65535U, n = left + (unsigned(frozen) >> 16U);
#ifdef DEEPEP_MEGAMOE_TIMER
                    const uint64_t observed = whenObserved_[e], won = whenWon_[e];
#else
                    constexpr uint64_t observed = 0, won = 0;
#endif
                    DeliverLocal(e, item & 15U, n, left, plan.lane, 0U, observed, won);
                }
                ReleaseOutputGroups();
                PipeBarrier<PIPE_ALL>();
                DataSyncBarrier<MemDsbT::DDR>();
                timer_.SetWave(AscendTimer::NO_WAVE);
            }
            return;
        }
    }

  public:
    template <class Args> __aicore__ inline void Run(const Args& args)
    {
        auto tiling = args.tiling;
        tiling.mGroupsPerWave = 1U;
        Init(args, &tiling);
        timer_.Start(AscendTimer::KERNEL_TIMING);
        int64_t oriOverflowMode = GetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>();
        SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(0);
        // EP32 only. One block-local handoff supplies the actual device epoch
        // even during graph replay. No mixed-core or all-vector startup barrier.
        auto home = HeadBase(params_.peermemInfo, rankId_);
        if constexpr (g_coreType == AIV) {
            timer_.Start(AscendTimer::AIV_INPUT_BUFFER_INIT);
            unsigned seq = params_.tilingData->hierarchicalSequence;
            if (aivJob_.jobIndex == 0U) {
                PublishHierarchicalLocalSignal(params_, HierarchicalSignal::Sequence);
                PackTailDispatch::init(params_, home, seq,
                                       GetMGroupCountForRows(params_.tilingData->maxOutputSize, L1_TILE_M_256) *
                                           INT_CACHELINE);
            }
            AdvanceInputEpochLocally(params_.peermemInfo.rankSyncInWorldPtr, aivJob_);
            timer_.End(AscendTimer::AIV_INPUT_BUFFER_INIT);
            timer_.Start(AscendTimer::AIV_QUANT);
            FirstPack(aivJob_, commonConfig_, params_);
            unsigned q = HierarchicalDispatchLane(aivJob_.jobIndex);
            if (q < 8) {
#ifdef DEEPEP_MEGAMOE_TIMER
                auto& m = params_.peermemInfo;
                m.tick(1024 + q, 0);
                m.flow(1024 + q, 2, aivJob_.jobIndex);
                m.flow(1024 + q, 3, commonConfig_.tokenNum * q / 8);
                m.flow(1024 + q, 4, commonConfig_.tokenNum * (q + 1) / 8 - commonConfig_.tokenNum * q / 8);
#endif
                PostHierarchicalPayloadLane(commonConfig_, params_, q);
#ifdef DEEPEP_MEGAMOE_TIMER
                m.tick(1024 + q, 1);
#endif
            }
            PipeBarrier<PIPE_ALL>();
            timer_.End(AscendTimer::AIV_QUANT);
#ifdef __DAV_C310_VEC__
            if (GetSubBlockIdx() == 0U) {
                WriteGmByPassDCache(PackTailDispatch::word(home, 51200U + blockIdx_ * 64U), uint64_t(seq));
                DataSyncBarrier<MemDsbT::DDR>();
                asc_sync_intra_arrive(PIPE_MTE3, 12);
            }
#endif
        } else {
            timer_.Start(AscendTimer::AIC_WAIT_INPUT_PREP);
#ifdef __DAV_C310_CUBE__
            asc_sync_intra_wait(PIPE_S, 12);
            asc_sync_data_barrier(DSB_DDR);
            params_.tilingData->hierarchicalSequence =
                uint32_t(ReadGmByPassDCache(PackTailDispatch::word(home, 51200U + blockIdx_ * 64U)));
#endif
            timer_.End(AscendTimer::AIC_WAIT_INPUT_PREP);
        }
        RunExperts();
        if constexpr (g_coreType == AIV) {
            // Producers release their own local stripes before blocking on any
            // returned token. The last AIV0 closes the host while AIV1 drains.
#ifdef DEEPEP_MEGAMOE_TIMER
            const auto& gateGm = params_.peermemInfo;
            const unsigned gateJob = aivJob_.jobIndex;
            gateGm.flow(14520U + gateJob, 0, params_.tilingData->hierarchicalSequence);
            gateGm.tick(14520U + gateJob, 1);
#endif
            PublishCoreClosure(params_, aivJob_.jobIndex, false);

            constexpr unsigned shards = 4U, fan = 4U, required = 56U / shards;
            static_assert(shards * required == 56U && 16U % fan == 0U);
            if (aivJob_.totalJobs != 56U || params_.tilingData->blockAivNum != 56U)
                trap();
            auto* joins = reinterpret_cast<__gm__ int32_t*>(HyMap(params_.peermemInfo) + 524288U);
            const unsigned producer = aivJob_.jobIndex;
            // PublishCoreClosure has executed PIPE_ALL + DSB_DDR. There is exactly
            // one contribution from each of these 56 actual jobs, including zero groups.
            if (unsigned(AscendC::AtomicAdd(joins + (producer % shards) * 16U, int32_t(1))) >= required)
                trap();

            // Only AIV0 lanes that already wait for slot 97 do this work. No
            // new dependency upon a communication owner or output consumer.
            if (GetSubBlockIdx() == 0U && blockIdx_ < fan) {
                const unsigned seq = params_.tilingData->hierarchicalSequence;
                for (unsigned k = 0; k < shards; ++k)
                    WaitUntilGmFlagEquals(joins + 16U * k, required);
                DataSyncBarrier<MemDsbT::DDR>();
#ifdef DEEPEP_MEGAMOE_TIMER
                gateGm.tick(14520U + gateJob, 2);
#endif
                const unsigned host = (rankId_ & 16U);
                const uint64_t off = params_.peermemInfo.closurePtr - params_.peermemInfo.rankSyncInWorldPtr +
                                     (80U + (rankId_ & 15U)) * HIERARCHICAL_FLAG_BYTES;
                for (unsigned pid = blockIdx_; pid < 16U; pid += fan)
                    WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(g_winRankAddr_[host + pid] + off),
                                        int32_t(seq));
#ifdef DEEPEP_MEGAMOE_TIMER
                gateGm.tick(14520U + gateJob, 3);
#endif
                // Poll exclusively local GM. One writer per remote epoch line.
                for (unsigned pid = blockIdx_; pid < 16U; pid += fan)
                    WaitUntilGmFlagEquals(ClosureSlot(params_, 80U + pid), seq);
                DataSyncBarrier<MemDsbT::DDR>();
                const unsigned last = unsigned(AscendC::AtomicAdd(joins + 16U * shards, int32_t(1)));
                if (last >= fan)
                    trap();
                if (last + 1U == fan) {
                    DataSyncBarrier<MemDsbT::DDR>();
                    WriteGmByPassDCache(ClosureSlot(params_, 97U), int32_t(seq));
                }
            }
#ifdef DEEPEP_MEGAMOE_TIMER
            gateGm.tick(14520U + gateJob, 4);
#endif
            if (IsHierarchicalCombineOwner(params_.tilingData, aivJob_.jobIndex)) {
                // Routed and shared producers have released their local L1/UB resources.
                // Finish this QP's reductions before export, including on BF16 AIV1 owners.
                PipeBarrier<PIPE_ALL>();
#if defined(DEEPEP_MEGAMOE_TIMER)
                const auto drainStart = timer_.IssueStart();
#endif
                DrainHierarchicalReducedCombine(commonConfig_, params_, hierarchicalCombine_,
                                                HierarchicalCombineLane(params_.tilingData, aivJob_.jobIndex),
                                                HierarchicalRoceScratch(params_));
#if defined(DEEPEP_MEGAMOE_TIMER)
                timer_.RecordIssue(AscendTimer::AIV_GATEWAY_DRAIN, drainStart);
#endif
            }
            timer_.Start(AscendTimer::AIV_EXPORT_SYNC);
            ExportCounts();
            PipeBarrier<PIPE_ALL>();
            timer_.End(AscendTimer::AIV_EXPORT_SYNC);
        }
        if constexpr (g_coreType == AIV) {
            timer_.Start(AscendTimer::AIV_FINAL_CROSS_RANK_WAIT);
            // QP1 alone closes the cross-host Dispatch reader lifetime. Other
            // queues complete independently, including lanes with no local rows.
            AdvanceInputEpochLocally(params_.peermemInfo.rankSyncInWorldPtr, aivJob_);
            // Non-owners acquire slot 97 inside UnpermuteTokens, just
            // before the first payload or local descriptor can be read.
            if (aivJob_.jobIndex == 1U) {
                WaitUntilGmFlagEquals(ClosureSlot(params_, 97U), params_.tilingData->hierarchicalSequence);
                DataSyncBarrier<MemDsbT::DDR>();
#ifdef DEEPEP_MEGAMOE_TIMER
                params_.peermemInfo.tick(14520U + aivJob_.jobIndex, 5);
#endif
            }
            if (aivJob_.jobIndex == 1U) {
                auto* scratch = HierarchicalRoceScratch(params_);
                auto* commit = params_.peermemInfo.combineReduceCommitPtr;
                RocePublishCommit(commit,
                                  reinterpret_cast<GM_ADDR>(
                                      HierarchicalSignalAddress(params_.peermemInfo, HierarchicalSignal::Sequence)),
                                  HierarchicalGateway(rankId_), scratch, 1U);
                RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(commit), params_.tilingData->hierarchicalSequence,
                               HierarchicalGateway(rankId_), scratch, 1U);
            }
            timer_.End(AscendTimer::AIV_FINAL_CROSS_RANK_WAIT);
            if (IsHierarchicalCombineOwner(params_.tilingData, aivJob_.jobIndex)) {
                // The existing output barrier has released every consumer. Retire
                // outgoing sources while the other AIVs unpermute disjoint output
                // rows; kernel completion still waits for both groups of work.
#if defined(DEEPEP_MEGAMOE_TIMER)
                const auto cqStart = timer_.IssueStart();
#endif
                RoceFinishOutstanding(HierarchicalGateway(rankId_), HierarchicalRoceScratch(params_),
                                      HierarchicalCombineLane(params_.tilingData, aivJob_.jobIndex) + 1U);

#if defined(DEEPEP_MEGAMOE_TIMER)
                timer_.RecordIssue(AscendTimer::AIV_RETURN_CQ, cqStart);
#endif
            } else {

                timer_.Start(AscendTimer::AIV_UNPERMUTE);
                AivJobContext outputJob{.jobIndex = blockIdx_, .totalJobs = 28U};
                tokenUnpermuteScratch_.store(outputJob, commonConfig_, params_);
                timer_.End(AscendTimer::AIV_UNPERMUTE);
            }
        }

#ifdef __DAV_C310_VEC__
        if (GetSubBlockIdx() == 0U) {
            PipeBarrier<PIPE_ALL>();
            DataSyncBarrier<MemDsbT::DDR>();
            const auto& m = params_.peermemInfo;
            const unsigned g = blockIdx_, dst = (rankId_ & 16U) | g;
            const unsigned seq = params_.tilingData->hierarchicalSequence;
            constexpr unsigned me = 720896U, ack = 724992U;
            auto* endReads = reinterpret_cast<__gm__ int32_t*>(HyMap(m) + me);
            if (!tokenUnpermuteScratch_.releasedInputs) {
                if (unsigned(AscendC::AtomicAdd(endReads, int32_t(1))) >= 28U)
                    trap();
            }
            DataSyncBarrier<MemDsbT::DDR>();
            if (g < 16U && BorrowedResult(rankId_, dst)) {
#ifdef DEEPEP_MEGAMOE_TIMER
                m.tick(15300U + g, 0);
#endif
                // Local readers only. No host-wide or cross-host SyncAll.
                WaitUntilGmFlagEquals(endReads, 28);
                DataSyncBarrier<MemDsbT::DDR>();
                LocalTensor<uint64_t> release(TPosition::VECCALC, 133120U, 4U);
                release.SetValue(0, uint64_t(seq) << 32U);
                GlobalTensor<uint64_t> out;
                auto offset = HyMap(m) - m.rankSyncInWorldPtr + ack + (rankId_ & 15U) * 64U;
                out.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(GetRankWinAddrWithOffset(dst, offset)));
                SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID2>();
                DataCopy(out, release, 4U);
                SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
#ifdef DEEPEP_MEGAMOE_TIMER
                m.tick(15300U + g, 1);
#endif
                (void)PackTailDispatch::await(HyMap(m), ack + g * 64U, seq);
#ifdef DEEPEP_MEGAMOE_TIMER
                m.tick(15300U + g, 2);
#endif
            }
        }
#endif
        // 恢复入口时的溢出模式。
        SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(oriOverflowMode);
        timer_.End(AscendTimer::KERNEL_TIMING);
        timer_.FlushDynamicCounts();
    }
};

} // namespace MegaMoeImpl
