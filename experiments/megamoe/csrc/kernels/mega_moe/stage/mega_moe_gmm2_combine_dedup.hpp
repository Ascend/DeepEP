// Copyright (c) 2026, Lu Lu

#ifndef MEGA_MOE_GMM2_COMBINE_DEDUP_HPP
#define MEGA_MOE_GMM2_COMBINE_DEDUP_HPP

#include "mega_moe_gmm2_combine.hpp"
#include "mega_moe_unpermute.hpp"
#include "../common/mega_moe_aiv0_tail.hpp"
#include "../common/mega_moe_mxfp8_utils.hpp"

namespace MegaMoeImpl {

struct DedupCombineSlot {
    uint32_t rank;
    uint32_t flat;
    uint32_t mask;
};

template <uint8_t CombineMode = COMBINE_NO_QUANT>
__aicore__ inline void WriteDedupCombineOutput(const MoeStageCommonConfig& common, GM_ADDR* winRankAddr,
                                               uint64_t peerOffset, const DedupCombineSlot& task,
                                               LocalTensor<bfloat16_t> row, uint32_t quantStrideBytes = 0U)
{
    GlobalTensor<bfloat16_t> dest;
    dest.SetGlobalBuffer(
        reinterpret_cast<__gm__ bfloat16_t*>(GetRankWinAddrWithOffset(winRankAddr, task.rank, peerOffset)));
    const uint32_t hidden = common.tokenHiddenDim;
    const uint32_t bytes =
        (CombineMode == COMBINE_NO_QUANT)
            ? hidden * sizeof(bfloat16_t)
            : (quantStrideBytes != 0U ? quantStrideBytes
                                      : static_cast<uint32_t>(CalcCombineTokenBytes(hidden, sizeof(bfloat16_t), true)));
    const uint32_t elems = bytes / sizeof(bfloat16_t);
    const uint64_t offset = uint64_t(task.flat) * elems;
    if (task.rank == common.rankId) {
        DataCopy(dest[offset], row, elems);
    } else {
        asc_copy_ub2gm_align(dest.GetPhyAddr(offset), reinterpret_cast<__ubuf__ bfloat16_t*>(row.GetPhyAddr()), 1U,
                             bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN, 0U, 0U);
    }
}

template <uint8_t CombineMode = COMBINE_NO_QUANT>
__aicore__ inline void IssueEp4PackedLoad(const MoeStageCommonConfig& common, DedupCombineSlot& task, uint64_t row,
                                          uint32_t flags, uint32_t rankWord, const GlobalTensor<bfloat16_t>& gmm2,
                                          LocalTensor<bfloat16_t> source, LocalTensor<int32_t> desc, TEventID event)
{
    const uint32_t hidden = common.tokenHiddenDim;
    if constexpr (CombineMode != COMBINE_NO_QUANT) {
        if (!(flags & DEDUP_GROUP)) {
            DataCopy(source, gmm2[row * hidden], hidden);
            SetFlag<HardEvent::MTE2_V>(event);
            return;
        }
    } else {
        (void)row;
    }
    const uint32_t token = task.flat / EP4_TOPK;
    task.mask = (flags >> EP4_MASK_SHIFT) & ((1U << EP4_TOPK) - 1U);
    bool first = true;
    for (uint32_t slot = 0; slot < EP4_TOPK; ++slot) {
        if (!(task.mask & (1U << slot))) continue;
        if (first) {
            task.flat = token * EP4_TOPK + slot;
            first = false;
        }
        const uint32_t pair = desc.GetValue(EP4_PAIR_BASE + slot / 2U);
        const uint32_t member = Ep4Member(pair, flags, rankWord, slot);
        DataCopy(source[slot * hidden], gmm2[uint64_t(member) * hidden], hidden);
    }
    SetFlag<HardEvent::MTE2_V>(event);
}

__aicore__ inline void AccumulateGroupedRows(const MoeStageCommonConfig& common, uint32_t mask,
                                             LocalTensor<bfloat16_t> source, LocalTensor<float> weight,
                                             LocalTensor<float> sum)
{
    const uint16_t pairs = common.tokenHiddenDim / 128U;
    auto* accum = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
    bool first = true;
    for (uint32_t slot = 0; slot < common.topK; ++slot) {
        if (!(mask & (1U << slot))) continue;
        auto* bf16 = reinterpret_cast<__ubuf__ uint16_t*>(source[slot * common.tokenHiddenDim].GetPhyAddr());
        const float scale = weight.GetValue(slot);
        if (first)
            asc_vf_call<AccumulateBf16InterleavedVF<true>>(bf16, accum, scale, pairs);
        else
            asc_vf_call<AccumulateBf16InterleavedVF<false>>(bf16, accum, scale, pairs);
        first = false;
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void LoadCombineBatch(LocalTensor<int32_t>& descriptors, const GlobalTensor<int32_t>& rowsGm,
                                        LocalTensor<float>& weightUb, const GlobalTensor<float>& weightsGm,
                                        uint64_t base, uint32_t count, uint32_t weightWords)
{
    SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
    DataCopy(descriptors, rowsGm[base * DEDUP_ROW_WORDS], count * DEDUP_ROW_WORDS);
    DataCopy(weightUb, weightsGm[base * weightWords], count * weightWords);
    SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
}

template <uint8_t CombineMode = COMBINE_NO_QUANT>
__aicore__ inline __attribute__((noinline)) void RunPipelinedDedupCombineSlice(
    const MoeStageCommonConfig& runtime, const Params& params, const WorkRange& owned, uint32_t expert,
    uint32_t expertRow, uint64_t firstRow, AscendTimerDevice& timer, bool multipleExperts = false)
{
    if constexpr (g_coreType == AIV) {
        if (owned.count == 0U) return;
        const auto common = Ep4StageConfig(runtime);
        const uint32_t hidden = common.tokenHiddenDim;
        const uint32_t sourceElems = hidden * common.topK;
        const uint32_t weightBytes = DedupWeightBytes(common.topK);
        const uint32_t weightWords = weightBytes / sizeof(float);
        constexpr uint32_t slots = DEDUP_COMBINE_SLOTS;
        constexpr uint32_t batchRows = DEDUP_COMBINE_BATCH_ROWS;
        uint32_t address = 0U;
        auto descriptors = LocalTensor<int32_t>(TPosition::VECCALC, address, batchRows * DEDUP_ROW_WORDS);
        address += batchRows * DEDUP_ROW_WORDS * sizeof(int32_t);
        auto weightUb = LocalTensor<float>(TPosition::VECCALC, address, batchRows * weightWords);
        address += batchRows * weightBytes;
        auto sourceUb = LocalTensor<bfloat16_t>(TPosition::VECCALC, address, sourceElems * slots);
        address += sourceElems * slots * sizeof(bfloat16_t);
        const uint32_t outStrideBytes = (CombineMode != COMBINE_NO_QUANT)
                                            ? Ep4Mxfp8CombineStrideBytes(static_cast<uint32_t>(
                                                  CalcCombineTokenBytes(hidden, sizeof(bfloat16_t), true)))
                                            : hidden * sizeof(bfloat16_t);
        const uint32_t outSlotBytes = Ops::Base::CeilAlign(outStrideBytes, static_cast<uint32_t>(ALIGN_256));
        const uint32_t outSlotElems = outSlotBytes / sizeof(bfloat16_t);
        constexpr uint32_t outSlots = EP4_DECOUPLED_COMBINE_OUT_SLOTS;
        auto resultUb = LocalTensor<bfloat16_t>(TPosition::VECCALC, address, outSlotElems * outSlots);
        address += outSlotElems * outSlots * sizeof(bfloat16_t);
        auto sum = LocalTensor<float>(TPosition::VECCALC, address, hidden);
        address += hidden * sizeof(float);
        LocalTensor<float> quantTemp;
        if constexpr (CombineMode != COMBINE_NO_QUANT) {
            quantTemp = LocalTensor<float>(TPosition::VECCALC, address, EP4_MXFP8_COMBINE_TEMP_FLOATS);
        }
        GlobalTensor<int32_t> rowsGm;
        GlobalTensor<float> weightsGm;
        GlobalTensor<bfloat16_t> gmm2;
        rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.dedupRowsPtr));
        weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.workspaceInfo.dispatchRevWeightsPtr));
        gmm2.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.gmm2MmadResPtr));
        const uint64_t peerOffset = params.peermemInfo.combineSendPtr - params.peermemInfo.rankSyncInWorldPtr;

        // Only a single span in one expert has a valid slice coordinate.
        if (!multipleExperts) {
            timer.SetSlice(expert, expertRow + owned.start, owned.count);
        } else {
            timer.ClearSlice();
        }
        const int timerSlot = timer.BeginInterval(AscendTimer::AIV_COMBINE);
#ifdef DEEPEP_MEGAMOE_TIMER
        uint32_t remoteRows = 0U;
#endif
        DedupCombineSlot tasks[slots]{};
        const auto retireDecoupled = [&](uint32_t ord, uint32_t wIdx) __aicore__ {
            const uint32_t inSlot = ord % slots;
            const uint32_t outSlot = ord % EP4_DECOUPLED_COMBINE_OUT_SLOTS;
            const TEventID inEv = static_cast<TEventID>(inSlot);
            const TEventID outEv = static_cast<TEventID>(outSlot);
            auto src = sourceUb[inSlot * sourceElems];
            auto res = resultUb[outSlot * outSlotElems];
            auto w = weightUb[wIdx * weightWords];
            const auto& task = tasks[inSlot];
            if constexpr (CombineMode == COMBINE_NO_QUANT) {
                if (task.mask == 0U) {
                    WaitFlag<HardEvent::MTE3_V>(outEv);
                    WaitFlag<HardEvent::MTE2_MTE3>(outEv);
                    WriteDedupCombineOutput<COMBINE_NO_QUANT>(common, g_winRankAddr_, peerOffset, task, res);
                } else {
                    WaitFlag<HardEvent::MTE2_V>(inEv);
                    WaitFlag<HardEvent::MTE3_V>(outEv);
                    WaitFlag<HardEvent::MTE3_MTE2>(outEv);
                    AccumulateGroupedRows(common, task.mask, src, w, sum);
                    Cast(res, sum, RoundMode::CAST_RINT, hidden);
                    PipeBarrier<PIPE_V>();
                    // Free the 50 KiB input slot immediately while MTE3 drains the 5 KiB output slot.
                    SetFlag<HardEvent::V_MTE2>(inEv);
                    SetFlag<HardEvent::V_MTE3>(outEv);
                    WaitFlag<HardEvent::V_MTE3>(outEv);
                    WriteDedupCombineOutput<COMBINE_NO_QUANT>(common, g_winRankAddr_, peerOffset, task, res);
                }
                SetFlag<HardEvent::MTE3_V>(outEv);
                SetFlag<HardEvent::MTE3_MTE2>(outEv);
            } else {
                WaitFlag<HardEvent::MTE2_V>(inEv);
                WaitFlag<HardEvent::MTE3_V>(outEv);
                if (task.mask != 0U) {
                    AccumulateGroupedRows(common, task.mask, src, w, sum);
                    Cast(src, sum, RoundMode::CAST_RINT, hidden);
                    PipeBarrier<PIPE_V>();
                }
                Mxfp8::QuantMxFp8<CombineMode, bfloat16_t>(res, src, quantTemp, static_cast<int32_t>(hidden));
                PipeBarrier<PIPE_V>();
                // Free sourceUb immediately so MTE2 can prefetch next group while MTE3 sends res.
                SetFlag<HardEvent::V_MTE2>(inEv);
                SetFlag<HardEvent::V_MTE3>(outEv);
                WaitFlag<HardEvent::V_MTE3>(outEv);
                WriteDedupCombineOutput<CombineMode>(common, g_winRankAddr_, peerOffset, task, res, outStrideBytes);
                SetFlag<HardEvent::MTE3_V>(outEv);
            }
        };
        for (uint32_t batch = 0; batch < owned.count; batch += batchRows) {
            const uint32_t count = owned.count - batch < batchRows ? owned.count - batch : batchRows;
            const uint64_t base = firstRow + owned.start + batch;
            LoadCombineBatch(descriptors, rowsGm, weightUb, weightsGm, base, count, weightWords);
            for (uint32_t s = 0U; s < slots; ++s) SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(s));
            for (uint32_t s = 0U; s < EP4_DECOUPLED_COMBINE_OUT_SLOTS; ++s) {
                SetFlag<HardEvent::MTE3_V>(static_cast<TEventID>(s));
                if constexpr (CombineMode == COMBINE_NO_QUANT) {
                    SetFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(s));
                }
            }
            uint32_t issued = 0U;
            uint32_t previousWeight = 0U;
            for (uint32_t i = 0; i < count; ++i) {
                const auto desc = descriptors[i * DEDUP_ROW_WORDS];
                const uint32_t flags = desc.GetValue(ROW_FLAGS);
                if ((flags & DEDUP_GROUP) && !(flags & DEDUP_LAST)) continue;
                const uint32_t d0 = desc.GetValue(ROW_RANK);
                const uint32_t rank = d0 & ((1U << EP4_RANK_BITS) - 1U);
#ifdef DEEPEP_MEGAMOE_TIMER
                remoteRows += (rank != common.rankId);
#endif
                const uint32_t slot = issued % slots;
                const TEventID event = static_cast<TEventID>(slot);
                tasks[slot] = {rank, Ep4Flat(d0), 0U};
                if constexpr (CombineMode == COMBINE_NO_QUANT) {
                    const uint32_t outSlot = issued % EP4_DECOUPLED_COMBINE_OUT_SLOTS;
                    const TEventID outEv = static_cast<TEventID>(outSlot);
                    if (!(flags & DEDUP_GROUP)) {
                        // PLAIN BF16 rows stream directly into the 6-slot output ring without touching sourceUb.
                        WaitFlag<HardEvent::MTE3_MTE2>(outEv);
                        DataCopy(resultUb[outSlot * outSlotElems], gmm2[(base + i) * hidden], hidden);
                        SetFlag<HardEvent::MTE2_MTE3>(outEv);
                    } else {
                        WaitFlag<HardEvent::V_MTE2>(event);
                        IssueEp4PackedLoad<CombineMode>(common, tasks[slot], base + i, flags, d0, gmm2,
                                                        sourceUb[slot * sourceElems], desc, event);
                    }
                } else {
                    WaitFlag<HardEvent::V_MTE2>(event);
                    IssueEp4PackedLoad<CombineMode>(common, tasks[slot], base + i, flags, d0, gmm2,
                                                    sourceUb[slot * sourceElems], desc, event);
                }
                if (issued > 0U) {
                    retireDecoupled(issued - 1U, previousWeight);
                }
                previousWeight = i;
                ++issued;
            }
            if (issued > 0U) {
                retireDecoupled(issued - 1U, previousWeight);
            }
            for (uint32_t s = 0U; s < slots; ++s) WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(s));
            for (uint32_t s = 0U; s < EP4_DECOUPLED_COMBINE_OUT_SLOTS; ++s) {
                WaitFlag<HardEvent::MTE3_V>(static_cast<TEventID>(s));
                if constexpr (CombineMode == COMBINE_NO_QUANT) {
                    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(s));
                }
            }
        }
        // AIV1 lends the same UB to Dispatch and SwiGLU between slices. Finish
        // both the stores and the descriptor reads before returning ownership.
        PipeBarrier<PIPE_ALL>();
        timer.EndInterval(AscendTimer::AIV_COMBINE, timerSlot);
#ifdef DEEPEP_MEGAMOE_TIMER
        timer.RecordCombineRemoteRows(timerSlot, remoteRows, !multipleExperts ? owned.count : 0U);
#endif
        timer.ClearSlice();
    }
}

}  // namespace MegaMoeImpl

#endif
