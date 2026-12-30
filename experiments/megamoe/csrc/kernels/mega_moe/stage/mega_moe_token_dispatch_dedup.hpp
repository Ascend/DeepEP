// Copyright (c) 2026, Lu Lu

#ifndef MEGA_MOE_TOKEN_DISPATCH_DEDUP_HPP
#define MEGA_MOE_TOKEN_DISPATCH_DEDUP_HPP

#include "mega_moe_token_dedup.hpp"

namespace MegaMoeImpl {

struct DedupDispatchRow {
    uint32_t row;
    uint32_t rank;
    uint32_t flatTopK;
    uint32_t flags;
    uint32_t readyTile;
    uint32_t readyCounter;
};

struct DedupReadyTiles {
    LocalTensor<int32_t> counts;
    LocalTensor<int32_t> counters;
    LocalTensor<int32_t> changed;
    uint32_t changedCount{0};

    __aicore__ inline void Record(uint32_t tile, uint32_t counter)
    {
        const int32_t previous = counts.GetValue(tile);
        if (previous == 0) {
            changed.SetValue(changedCount++, tile);
            counters.SetValue(tile, counter);
        }
        counts.SetValue(tile, previous + 1);
    }
};

template <typename ActivationType, typename QuantScaleType>
__aicore__ inline void StoreDedupDispatchMember(const Params& params, const TokenDispatchConfig& config,
                                                const TokenDispatchScratch<ActivationType>& dispatch,
                                                LocalTensor<ActivationType> input, uint32_t row)
{
    GlobalTensor<ActivationType> data;
    GlobalTensor<QuantScaleType> scales;
    data.SetGlobalBuffer(reinterpret_cast<__gm__ ActivationType*>(params.workspaceInfo.dispatchRevDataPtr));
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ QuantScaleType*>(params.workspaceInfo.dispatchRevScalePtr));
    DataCopyPad(data[uint64_t(row) * dispatch.revTokenElemCnt], input,
                {1U, static_cast<uint32_t>(dispatch.revTokenElemCnt * sizeof(ActivationType)), 0U, 0U, 0U});
    DataCopyPad(scales[uint64_t(row) * dispatch.revScaleElemCnt],
                input[config.quantTokenAlignBytes].template ReinterpretCast<QuantScaleType>(),
                {1U, static_cast<uint32_t>(dispatch.revScaleElemCnt * sizeof(QuantScaleType)), 0U, 0U, 0U});
}

template <typename ActivationType, typename QuantScaleType>
__aicore__ inline void RetireDedupDispatchRecord(const Params& params, const TokenDispatchConfig& config,
                                                 const TokenDispatchScratch<ActivationType>& dispatch,
                                                 const MoeStageCommonConfig& common, const DedupDispatchRow& desc,
                                                 LocalTensor<ActivationType> input, LocalTensor<int32_t> group,
                                                 TEventID event, DedupReadyTiles& ready)
{
    const bool first = (desc.flags & DEDUP_FIRST) != 0U;
    if (!first) {
        WaitFlag<HardEvent::MTE2_MTE3>(event);
        StoreDedupDispatchMember<ActivationType, QuantScaleType>(params, config, dispatch, input, desc.row);
        ready.Record(desc.readyTile, desc.readyCounter);
        SetFlag<HardEvent::MTE3_MTE2>(event);
        SetFlag<HardEvent::MTE3_S>(event);
        return;
    }
    WaitFlag<HardEvent::MTE2_S>(event);
    const uint32_t mask = static_cast<uint32_t>(group.GetValue(GROUP_MASK));
    // FIRST needs the MTE2 -> S -> MTE3 dependency for the input, group and weights.
    SetFlag<HardEvent::S_MTE3>(event);
    WaitFlag<HardEvent::S_MTE3>(event);
    for (uint32_t slot = 0; slot < common.topK; ++slot) {
        if (!(mask & (1U << slot))) continue;
        auto member = group[DEDUP_GROUP_HEADER_WORDS + slot * DEDUP_MEMBER_WORDS];
        StoreDedupDispatchMember<ActivationType, QuantScaleType>(params, config, dispatch, input,
                                                                 member.GetValue(MEMBER_ROW));
        ready.Record(member.GetValue(MEMBER_TILE), member.GetValue(MEMBER_COUNTER));
    }
    const uint32_t weightBytes = DedupWeightBytes(common.topK);
    GlobalTensor<float> weights;
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.workspaceInfo.dispatchRevWeightsPtr));
    const auto inputWeights =
        input[config.quantTokenAlignBytes + config.quantScaleAlignBytes].template ReinterpretCast<float>();
    DataCopy(weights[uint64_t(group.GetValue(GROUP_LAST_ROW)) * weightBytes / sizeof(float)], inputWeights,
             weightBytes / sizeof(float));
    SetFlag<HardEvent::MTE3_MTE2>(event);
    SetFlag<HardEvent::MTE3_S>(event);
}

template <typename ActivationType, typename QuantScaleType, uint32_t TileM>
__aicore__ __attribute__((noinline)) void DispatchDeepDedupRange(const Params& params,
                                                                 const MoeStageCommonConfig& runtime,
                                                                 const TokenDispatchConfig& config,
                                                                 const TokenDispatchScratch<ActivationType>& dispatch,
                                                                 const BlockJobContext& job, GM_ADDR* peerWindows,
                                                                 const ExpertTokenRange& range)
{
    if constexpr (g_coreType == AIV) {
        const auto common = Ep4StageConfig(runtime);
        constexpr uint32_t batchRows = DEDUP_DISPATCH_DEEP_BATCH;
        constexpr uint32_t slots = DEDUP_DISPATCH_DEEP_SLOTS;
        const uint32_t start = range.begin.globalTokenIndex;
        const uint32_t rows = range.end.globalTokenIndex - start;
        const auto owned = GetRotatedBalancedTokenRange(rows, job.jobIndex, job.totalJobs, start);
        if (owned.count == 0U) return;

        constexpr uint32_t recordBytes = EP4_PACKED_RECORD_BYTES;
        const uint32_t maxRows = params.tilingData->maxOutputSize;
        const uint32_t stride = DedupTokenCapacity(params.tilingData);
        const uint32_t groupWords = DedupGroupWords(common.topK);
        const uint32_t tileWordCount =
            Ops::Base::CeilAlign(Ops::Base::CeilDiv(maxRows, TileM) + common.moeExpertPerRank, 8U);
        uint32_t address = 0U;
        auto rowUb = LocalTensor<int32_t>(TPosition::VECCALC, address, batchRows * DEDUP_ROW_WORDS);
        address += batchRows * DEDUP_ROW_WORDS * sizeof(int32_t);
        auto dataUb = LocalTensor<ActivationType>(TPosition::VECCALC, address, slots * recordBytes);
        address += slots * recordBytes;
        auto groupUb = LocalTensor<int32_t>(TPosition::VECCALC, address, slots * groupWords);
        address += slots * groupWords * sizeof(int32_t);
        DedupReadyTiles ready{
            LocalTensor<int32_t>(TPosition::VECCALC, address, tileWordCount),
            LocalTensor<int32_t>(TPosition::VECCALC, address + tileWordCount * sizeof(int32_t), tileWordCount),
            LocalTensor<int32_t>(TPosition::VECCALC, address + 2U * tileWordCount * sizeof(int32_t), tileWordCount)};
        Duplicate(ready.counts, int32_t{0}, tileWordCount);
        SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID2>();

        GlobalTensor<int32_t> rowsGm, groupsGm;
        rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.dedupRowsPtr));
        groupsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.dedupGroupsPtr));
        auto* flagsGm = reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.flagDispatchToGmm1Ptr);
        DedupDispatchRow pending[slots];
        const auto retire = [&](uint32_t ordinal) __aicore__ {
            const uint32_t slot = ordinal % slots;
            RetireDedupDispatchRecord<ActivationType, QuantScaleType>(
                params, config, dispatch, common, pending[slot], dataUb[slot * recordBytes], groupUb[slot * groupWords],
                static_cast<TEventID>(slot), ready);
        };
        const uint32_t begin = start + owned.start;
        const uint32_t end = begin + owned.count;
        for (uint32_t batch = begin; batch < end; batch += batchRows) {
            const uint32_t count = end - batch < batchRows ? end - batch : batchRows;
            // The preceding batch retires all slots before this descriptor copy reuses its event.
            SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID6>();
            DataCopy(rowUb, rowsGm[uint64_t(batch) * DEDUP_ROW_WORDS], count * DEDUP_ROW_WORDS);
            SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID6>();
            uint32_t issued = 0U, retired = 0U;
            for (uint32_t i = 0; i < count; ++i) {
                const auto desc = rowUb[i * DEDUP_ROW_WORDS];
                const uint32_t flags = desc.GetValue(ROW_FLAGS);
                if ((flags & DEDUP_GROUP) && !(flags & DEDUP_FIRST)) continue;
                const uint32_t slot = issued % slots;
                const auto event = static_cast<TEventID>(slot);
                if (issued >= slots) {
                    WaitFlag<HardEvent::MTE3_MTE2>(event);
                    WaitFlag<HardEvent::MTE3_S>(event);
                }
                const uint32_t d0 = desc.GetValue(ROW_RANK);
                const uint32_t d1 = desc.GetValue(ROW_TOPK);
                const uint32_t rank = d0 & ((1U << EP4_RANK_BITS) - 1U);
                const uint32_t flat = Ep4Flat(d0);
                const uint32_t tile = d1 & ((1U << EP4_TILE_BITS) - 1U);
                const uint32_t counter = Ep4Counter(d1);
                const uint32_t token = flat / common.topK;
                GlobalTensor<ActivationType> input;
                input.SetGlobalBuffer(
                    reinterpret_cast<__gm__ ActivationType*>(peerWindows[rank] + config.quantWinOffset));
                DataCopy(dataUb[slot * recordBytes], input[uint64_t(token) * recordBytes], recordBytes);
                if (flags & DEDUP_FIRST) {
                    const uint64_t group = uint64_t(rank) * stride + token;
                    DataCopy(groupUb[slot * groupWords], groupsGm[group * groupWords], groupWords);
                    SetFlag<HardEvent::MTE2_S>(event);
                } else {
                    SetFlag<HardEvent::MTE2_MTE3>(event);
                }
                pending[slot] = {batch + i, rank, flat, flags, tile, counter};
                ++issued;
                if (issued - retired == slots) retire(retired++);
            }
            while (retired < issued) retire(retired++);
            for (uint32_t slot = 0; slot < slots && slot < issued; ++slot) {
                WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
                WaitFlag<HardEvent::MTE3_S>(static_cast<TEventID>(slot));
            }
            // Only publish counts after data, scales and group weights arrive.
            for (uint32_t i = 0; i < ready.changedCount; ++i) {
                const uint32_t tile = ready.changed.GetValue(i);
                AtomicAdd(flagsGm + ready.counters.GetValue(tile), ready.counts.GetValue(tile));
                ready.counts.SetValue(tile, 0);
            }
            ready.changedCount = 0U;
        }
    }
}

}  // namespace MegaMoeImpl

#endif
