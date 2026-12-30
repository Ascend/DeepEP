// Copyright (c) 2026, Lu Lu
#ifndef MEGA_MOE_HIERARCHICAL_REDUCE_H
#define MEGA_MOE_HIERARCHICAL_REDUCE_H

#include "mega_moe_hierarchical_combine.hpp"
#include "mega_moe_combine_packet.hpp"
#include "mega_moe_combine_vf.hpp"

namespace MegaMoeImpl {

// Acquire EVERY selected packet: MTE has no cross-packet SO guarantee. One
// strided DMA per contiguous selected-row run gathers 32B packet tails. Queue
// every run before a single MTE2_V / VF / V_S round trip for this token.
// Main UB is free after the owner's foreground work; reduction may overwrite
// it only after this function returns the ready mask in a scalar register.
__aicore__ inline uint32_t GatewayCombinePacketReadyMask(const Params& params, uint32_t token, uint32_t mask)
{
    if (mask == 0U) return 0U;
    constexpr uint32_t blockBytes = 32U;
#ifdef DEEPEP_EP32_DIRECT96
    constexpr uint32_t rowBytes = (NATIVE_H * 2U + GATEWAY_DATA_BYTES - 1U) / GATEWAY_DATA_BYTES * RAIL_PACKET_BYTES;
    uint32_t topK = DEEPEP_EP32_NATIVE_T;
#else
    const uint32_t rowBytes = CalcGatewayCombinePacketRowBytes(params.tilingData->h);
    uint32_t topK = params.tilingData->topK;
#endif
    uint32_t packets = rowBytes / RAIL_PACKET_BYTES;
    const uint32_t snapshotBytes = topK * packets * blockBytes;
    GlobalTensor<uint32_t> tails;
    tails.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(params.peermemInfo.gatewayCombinePtr +
                                                             static_cast<uint64_t>(token) * topK * rowBytes +
                                                             RAIL_PACKET_BYTES - blockBytes));
    LocalTensor<uint32_t> snapshot(TPosition::VECCALC, 0U, snapshotBytes / sizeof(uint32_t));
    LocalTensor<uint32_t> result(TPosition::VECCALC, snapshotBytes, blockBytes / sizeof(uint32_t));
    SyncFuncStatic<HardEvent::V_MTE2, MEGAMOE_ROCE_EVENT_ID>();
    const uint32_t selected = mask;
#if defined(DEEPEP_EP32_TOKEN_PIPELINE) && !defined(DEEPEP_EP32_SPLIT_REDUCE)
    // Token66 consumes only a whole row. Every valid route needs all
    // seventeen tails. Coalesce the snapshot only, never the payload or the
    // original TopK coefficients. This path is incompatible with partial sums.
    uint32_t total=0;
    for (uint32_t bits=mask; bits;) {
        uint32_t first;
        const uint32_t count=TakeSlotRun(bits,first);
        DataCopy(snapshot[total*(blockBytes/sizeof(uint32_t))],
                 tails[first*packets*RAIL_PACKET_WORDS],
                 DataCopyParams{static_cast<uint16_t>(count*packets),1U,15U,0U});
        total+=count*packets;
    }
    packets=total;
    topK=mask=1U;
#else
    uint32_t start;
    if (const uint32_t run = ConsecutiveSlots(mask, start)) {
        // One contiguous snapshot, one all-ready bit. Retain the original coefficient positions.
        DataCopy(snapshot, tails[start * packets * RAIL_PACKET_WORDS],
                 DataCopyParams{static_cast<uint16_t>(run * packets), 1U, 15U, 0U});
        packets *= run;
        topK = mask = 1U;
    } else
    for (uint32_t bits = mask; bits;) {
        uint32_t first;
        const uint32_t count = TakeSlotRun(bits, first);
        DataCopy(snapshot[first * packets * (blockBytes / sizeof(uint32_t))],
                 tails[first * packets * RAIL_PACKET_WORDS],
                 DataCopyParams{static_cast<uint16_t>(count * packets), 1U,
                                static_cast<uint16_t>(RAIL_PACKET_BYTES / blockBytes - 1U), 0U});
    }
#endif
    SyncFuncStatic<HardEvent::MTE2_V, MEGAMOE_ROCE_EVENT_ID>();
    asc_vf_call<CheckGatewayCombinePacketsVF>(reinterpret_cast<__ubuf__ uint32_t*>(snapshot.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ uint32_t*>(result.GetPhyAddr()), packets, topK,
                                              mask, params.tilingData->hierarchicalSequence);
    SyncFuncStatic<HardEvent::V_S, MEGAMOE_ROCE_EVENT_ID>();
    const uint32_t ready = result.GetValue(0U);
    // Reduction's MTE2 may reuse the status bytes as input immediately.
    SyncFuncStatic<HardEvent::S_MTE2, MEGAMOE_ROCE_EVENT_ID>();
    if (topK == 1U) return ready ? selected : 0U;
    return ready;
}

__aicore__ inline uint32_t CombineMaskCount(uint32_t mask)
{
    return __builtin_popcount(mask);
}

__aicore__ inline void InitializeHierarchicalReducedCombine(const MoeStageCommonConfig& common, const Params& params,
                                                            HierarchicalCombineProgress& progress, uint32_t lane)
{
    if (progress.initialized) {
        return;
    }
    const uint32_t owners = HierarchicalCombineOwnerCount(params.tilingData);
#ifndef DEEPEP_EP32_NATIVE
    if (!params.peermemInfo.compactPtr) {
        const uint32_t first = common.tokenNum * lane / owners, end = common.tokenNum * (lane + 1U) / owners;
        InitializeHierarchicalCombineProgressRange(common, params, progress, first, end);
        progress.nextRow = 0U;
        for (uint32_t t = first; t < end; ++t) progress.tokens[progress.owned++] = t;
        return;
    }
#endif
#ifdef DEEPEP_EP32_DIRECT96
    // Payload and return posts on each paired QP share one AIV1 in program order.
    auto* ready = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.closurePtr + RETURN_PLAN_SLOT * HIERARCHICAL_FLAG_BYTES);
    if (static_cast<uint32_t>(ReadGmByPassDCache(ready)) != params.tilingData->hierarchicalSequence) return;
    DataSyncBarrier<MemDsbT::DDR>();
    // This plan follows the peer's next full rail. Its prior kernel acquired every posted
    // partial before exit. Empty rows have no WQE, and input tickets use a disjoint ring.
    progress.sourcesReady = true;
#endif
#ifdef DEEPEP_EP32_NATIVE
    // Take one coherent snapshot after the count (or independent return-plan) acquire.
    // The low UB is free until the next packet probe. Never keep UB pointers across probes.
    const uint32_t words = ReturnPlanWords(common.tokenNum);
    LocalTensor<uint32_t> snapshot(TPosition::VECCALC, 0, words);
    GlobalTensor<uint32_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(params.peermemInfo.compactPtr));
    SyncFuncStatic<HardEvent::V_MTE2, MEGAMOE_ROCE_EVENT_ID>();
    SyncFuncStatic<HardEvent::S_MTE2, MEGAMOE_ROCE_EVENT_ID>();
    DataCopy(snapshot, source, words);
    SyncFuncStatic<HardEvent::MTE2_S, MEGAMOE_ROCE_EVENT_ID>();
    auto load = [&](uint32_t offset) __aicore__ { return snapshot.GetValue(offset); };
#else
    auto* plan = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.compactPtr);
    auto load = [&](uint32_t offset) __aicore__ { return static_cast<uint32_t>(ReadGmByPassDCache(plan + offset)); };
#endif
    const uint32_t count = load(0);
    if (count > common.tokenNum) trap();
#ifdef DEEPEP_EP32_PACK_GROUP
    constexpr bool contiguous = true;
#else
    const bool contiguous = UseAiv0CombineOwners(params.tilingData);
#endif
    const uint32_t begin = contiguous ? count * lane / owners : lane;
    const uint32_t end = contiguous ? count * (lane + 1U) / owners : count;
    auto insert = [&](uint32_t j, uint32_t token, uint32_t mask, uint32_t i) __aicore__ {
        while (j && (progress.tokens[j - 1] >> 16U) > (token >> 16U)) {
            progress.tokens[j] = progress.tokens[j - 1];
#ifdef DEEPEP_EP32_NATIVE
            progress.pendingTopkMasks[j] = progress.pendingTopkMasks[j - 1];
#ifdef DEEPEP_EP32_DIRECT96
            progress.sourceSlots[j] = progress.sourceSlots[j - 1];
#endif
#endif
            --j;
        }
        progress.tokens[j] = token;
#ifdef DEEPEP_EP32_NATIVE
        progress.pendingTopkMasks[j] = mask;
#ifdef DEEPEP_EP32_DIRECT96
        // The original compact ordinal is slot * owners + lane, independent of sorting.
        progress.sourceSlots[j] = i;
#endif
#else
        progress.pendingTopkMasks[token & 65535U] = mask;
#endif
    };
    for (uint32_t i = begin; i < end; i += contiguous ? 1U : owners) {
#ifdef DEEPEP_EP32_NATIVE
        const uint32_t id = load(1U + 2U * i), bits = load(2U + 2U * i);
        const bool narrow = common.topK <= 8U;
        const uint32_t token = (narrow ? id : (id & 255U)) | (((narrow ? bits : id) >> 8U) << 16U);
        const uint32_t mask = narrow ? bits & 255U : bits;
        if (!mask || (common.topK < 32U && (mask >> common.topK))) trap();
#else
        const uint32_t token = load(1U + common.tokenNum + i);
#endif
        if ((token & 65535U) >= common.tokenNum || progress.owned >= progress.capacity) trap();
#ifndef DEEPEP_EP32_NATIVE
        const uint32_t mask = load(1U + (token & 65535U));
#endif
        const uint32_t j = progress.owned++;
#ifdef DEEPEP_EP32_DIRECT96
        progress.tokens[j] = token;
        progress.pendingTopkMasks[j] = mask;
        progress.sourceSlots[j] = i;
#else
#if defined(DEEPEP_EP32_PACK_GROUP) && !defined(DEEPEP_EP32_READY_RETURN)
        // Retain token order. Compact slots belonging to this QP may have holes.
        insert(j, token & 65535U, mask, i);
#else
        insert(j, token, mask, i);
#endif
#endif
        progress.expectedRows += CombineMaskCount(mask);
    }
#ifdef DEEPEP_EP32_DIRECT96
    // Release the snapshot before sorting. Keep each original stripe slot with its mask.
    SyncFuncStatic<HardEvent::S_MTE2, MEGAMOE_ROCE_EVENT_ID>();
    for (uint32_t j = 1; j < progress.owned; ++j)
        insert(j, progress.tokens[j], progress.pendingTopkMasks[j], progress.sourceSlots[j]);
#endif
    for (uint32_t i = 0; i < progress.owned; ++i) progress.tokens[i] &= 65535U;
#if defined(DEEPEP_EP32_NATIVE) && !defined(DEEPEP_EP32_DIRECT96)
    SyncFuncStatic<HardEvent::S_MTE2, MEGAMOE_ROCE_EVENT_ID>();
#endif
    progress.initialized = true;
}

// One complete token is a nonpreemptible task. AIV0 owners finish all routed
// and shared prologues before entering at a drained UB/event boundary.
// Preserve the original BF16 expert outputs and FP32 multiply/add ordering within
// this host's top-k subset. Only the final source-rank output is cast to BF16.
__aicore__ inline void ReduceAndPostHierarchicalToken(const MoeStageCommonConfig& common, const Params& params,
                                                      uint32_t token, uint32_t mask, uint32_t lane,
                                                      __ubuf__ uint8_t* roceScratch, uint32_t sourceSlot)
{
    if (!mask) return;
#ifdef DEEPEP_EP32_READY_RETURN
    const uint32_t desired = 8U;
#else
    const uint32_t desired = (mask & (mask >> 1U)) ? CombineMaskCount(mask) : 2U;
#endif
#ifdef DEEPEP_EP32_DIRECT96
    // MakeTiling reserves the full six physical rows before RoCE scratch.
    constexpr uint32_t hidden = NATIVE_H, top = DEEPEP_EP32_NATIVE_T, sumBytes = hidden * sizeof(float);
    constexpr uint32_t inputStride = (hidden * 2U + GATEWAY_DATA_BYTES - 1U) / GATEWAY_DATA_BYTES * 256U;
    static_assert(top <= 8U && inputStride * 2U * top + sumBytes + 32U <= 96U * 1024U);
    const uint32_t inputBuffers = desired;
#else
    const uint32_t hidden = common.tokenHiddenDim, top = common.topK;
    const uint32_t inputStride = CalcGatewayCombineInputUbRowBytes(params.tilingData) / sizeof(bfloat16_t);
    const uint32_t sumBytes = CalcGatewayCombineSumUbBytes(params.tilingData);
    const uint32_t limit = params.tilingData->roceScratchUbOffset < 98304U ?
        params.tilingData->roceScratchUbOffset : 98304U;
    const uint32_t fixed = sumBytes + Ops::Base::CeilAlign(top, 8U) * 4U;
    const uint32_t fit = limit > fixed ? (limit - fixed) / (inputStride * 2U) : 0U;
    if (fit < 2U) trap();
    const uint32_t inputBuffers = fit < desired ? fit : desired;
#endif
    const uint64_t firstRow = static_cast<uint64_t>(token) * top;
    const uint32_t inputBytes = inputStride * inputBuffers * sizeof(bfloat16_t);
    LocalTensor<bfloat16_t> input(TPosition::VECCALC, 0U, inputStride * inputBuffers);
    LocalTensor<float> sum(TPosition::VECCALC, inputBytes, sumBytes / sizeof(float));
    LocalTensor<float> weights(TPosition::VECCALC, inputBytes + sumBytes, Ops::Base::CeilAlign(top, 8U));
    GlobalTensor<float> weightGm, partialGm;
    const uint32_t sourceHost = HierarchicalHost(HierarchicalGateway(common.rankId));
    weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.peermemInfo.railTopkIdsRecvPtr +
                                                             sourceHost * CalcRailTopkIdsSlotBytes(params.tilingData) -
                                                             HierarchicalMetadataPrefixBytes(params.tilingData)));
    partialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.peermemInfo.combinePartialSendPtr));
    GlobalTensor<bfloat16_t> rows;
    rows.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.gatewayCombinePtr));
    {
        DataCopyPad(weights, weightGm[firstRow], {1U, top * 4U, 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
#ifdef DEEPEP_EP32_NATIVE
        uint32_t start = 0;
        const uint32_t run = ConsecutiveSlots(mask, start);
        if (run > 1U && run <= inputBuffers) {
            LoadGatewayCombineRow(input, rows, firstRow + start, hidden, run);
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            constexpr uint32_t stride = (NATIVE_H * 2U + 479U) / 480U * 240U;
            auto* data = reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr());
            auto* coeff = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()) + start;
            auto* out = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
#ifdef DEEPEP_EP32_DIRECT96
            switch (run) {
                case 2: asc_vf_call<DedicatedGatewaySumVF<2, stride, NATIVE_H>>(data, coeff, out); break;
                case 3: asc_vf_call<DedicatedGatewaySumVF<3, stride, NATIVE_H>>(data, coeff, out); break;
                case 4: asc_vf_call<DedicatedGatewaySumVF<4, stride, NATIVE_H>>(data, coeff, out); break;
                case 5: asc_vf_call<DedicatedGatewaySumVF<5, stride, NATIVE_H>>(data, coeff, out); break;
                case 6: asc_vf_call<DedicatedGatewaySumVF<6, stride, NATIVE_H>>(data, coeff, out); break;
                case 7: asc_vf_call<DedicatedGatewaySumVF<7, stride, NATIVE_H>>(data, coeff, out); break;
                case 8: asc_vf_call<DedicatedGatewaySumVF<8, stride, NATIVE_H>>(data, coeff, out); break;
                default: trap();
            }
            // No more low-UB loads here. V_MTE3 -> MTE3_S retires the VF before post;
            // the next packet probe also acquires V_MTE2 before touching the snapshot.
#else
            asc_vf_call<SumConsecutiveVF>(data, coeff, out, run, stride);
            SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
#endif
        } else
#endif
#ifdef DEEPEP_EP32_READY_RETURN
        if (inputBuffers == 8U && inputStride == 17U * 256U && hidden == 4096U && top == 8U) {
            for (uint32_t bits = mask; bits; bits &= bits - 1U) {
                const uint32_t k = __builtin_ctz(bits);
                LoadGatewayCombineRow(input[k * inputStride], rows, firstRow + k, hidden);
            }
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            asc_vf_call<TokenSumVF>(reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
                                   reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()),
                                   reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()), mask);
            SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
        } else
#endif
        if ((mask & (mask >> 1U)) && !(hidden & 63U)) {
            uint32_t remaining = mask;
            bool first = true;
            const uint32_t packed = (inputStride / 256U) * (GATEWAY_DATA_BYTES / 2U);
            const uint32_t stride = packed % 16U ? inputStride : packed;
            while (remaining) {
                uint32_t k;
                const uint32_t take = TakeSlotRun(remaining, k, inputBuffers);
                const uint64_t row = firstRow + k;
                if (stride == packed) LoadGatewayCombineRow(input, rows, row, hidden, take);
                else for (uint32_t j = 0; j < take; ++j)
                    LoadGatewayCombineRow(input[j * stride], rows, row + j, hidden);
                SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
                // Share the Direct96 reduction with the eight-slot prefill case.
                // The ordinary wire format pads each H4096 row to 17 packets.
                constexpr uint32_t rowStride = 17U * RAIL_PACKET_BYTES / sizeof(bfloat16_t);
                if (top == 8U && take == 8U && hidden == 4096U && stride == rowStride) {
                    asc_vf_call<DedicatedGatewaySumVF<8, rowStride, 4096U>>(
                        reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()));
                    first = false;
                } else for (uint32_t j = 0; j < take; j += 6U) {
                    if (!first) PipeBarrier<PIPE_V>();
                    asc_vf_call<GatewaySegmentVF>(
                        reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()) + j * stride,
                        reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()) + k + j,
                        reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()),
                        take - j < 6U ? take - j : 6U, stride, hidden, first);
                    first = false;
                }
                SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
            }
        } else {
            // The first row's MTE2_V also acquires these weights. No Scalar weight
            // read or per-row S_V handoff is needed by the fused row VF.
            bool first = true;
            uint32_t consumed = 0U;

            // The caller supplies a nonempty ready mask. Seed one load, then
            // prefetch only the next selected expert in the original top-k order.
            uint32_t topk = __builtin_ctz(mask);
            LoadGatewayCombineRow(input, rows, firstRow + topk, hidden);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            for (uint32_t bits = mask; bits;) {
                bits &= bits - 1U;
                const uint32_t slot = consumed & 1U;
                const uint32_t next = bits ? __builtin_ctz(bits) : top;
                if (next < top) {
                    const uint32_t nextSlot = slot ^ 1U;
                    if (consumed != 0U) {
                        WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(nextSlot));
                    }
                    LoadGatewayCombineRow(input[nextSlot * inputStride], rows,
                                          firstRow + next, hidden);
                    SetFlag<HardEvent::MTE2_V>(static_cast<TEventID>(nextSlot));
                }
                WaitFlag<HardEvent::MTE2_V>(static_cast<TEventID>(slot));

                auto* rowUb = reinterpret_cast<__ubuf__ bfloat16_t*>(input[slot * inputStride].GetPhyAddr());
                auto* sumUb = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
                auto* weightUb = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()) + topk;
                if (first) {
                    asc_vf_call<AccumulateGatewayCombineRowVF<true>>(rowUb, sumUb, weightUb, hidden);
                    first = false;
                } else {
                    asc_vf_call<AccumulateGatewayCombineRowVF<false>>(rowUb, sumUb, weightUb, hidden);
                }
                // Order sum stores before the next VF's sum loads. Within the VF,
                // conversion/product stay in registers instead of a temporary UB row.
                PipeBarrier<PIPE_V>();

                SetFlag<HardEvent::V_MTE2>(static_cast<TEventID>(slot));
                topk = next;
                ++consumed;
            }

            // Consume the last release event of each used slot before returning
            // to a caller that may reuse UB for ready scans or local Combine.
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            if (consumed > 1U) WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(1U));
        }

#if defined(DEEPEP_EP32_PACKTAIL) && !defined(DEEPEP_EP32_FP32_RETURN)
        PipeBarrier<PIPE_V>();
        asc_vf_call<EncodeReturnVF>(reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ int8_t*>(input.GetPhyAddr()));
        SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
        DataCopy(partialGm[static_cast<uint64_t>(sourceSlot) * PartialStride(hidden)],
                 input.ReinterpretCast<float>(), RETURN_BYTES / sizeof(float));
#else
        SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
        DataCopy(partialGm[static_cast<uint64_t>(sourceSlot) * PartialStride(hidden)], sum, hidden);
#endif
        SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID0>();
    }
#if defined(DEEPEP_EP32_BALANCED_PACKTAIL) && defined(DEEPEP_MEGAMOE_TIMER)
    params.peermemInfo.tick(token,2);
#endif
    // The same AIV produced this GM row and owns this QP. No cross-core ready
    // flag or separate sender is needed. Each row stays immutable until local completion.
    const uint64_t offset = static_cast<uint64_t>(sourceSlot) * PartialStride(hidden) * sizeof(float);
    const uint64_t target = static_cast<uint64_t>(token) * PartialStride(hidden) * sizeof(float);
#if defined(DEEPEP_EP32_PACKTAIL) && !defined(DEEPEP_EP32_FP32_RETURN)
    uint32_t bytes = RETURN_BYTES;
#else
    uint32_t bytes = hidden * sizeof(float);
#endif
#ifdef DEEPEP_EP32_NATIVE
    WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.combinePartialSendPtr + offset + bytes),
                        static_cast<int32_t>(params.tilingData->hierarchicalSequence));
    DataSyncBarrier<MemDsbT::DDR>();
    bytes += sizeof(uint32_t);
#endif
#ifdef DEEPEP_EP32_TOKEN_EPOCH
    // The last of eight replicated scales is spare. Put the full sequence
    // in that word, then issue one aligned Write per token (including its epoch).
    WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(
        params.peermemInfo.combinePartialSendPtr + offset + RETURN_BYTES - sizeof(uint32_t)),
        static_cast<int32_t>(params.tilingData->hierarchicalSequence));
    DataSyncBarrier<MemDsbT::DDR>();
#endif
#if !defined(DEEPEP_EP32_PACK_GROUP) || defined(DEEPEP_EP32_TOKEN_EPOCH)
    RocePutBytes(params.peermemInfo.combinePartialRecvPtr + target, params.peermemInfo.combinePartialSendPtr + offset,
                 bytes, HierarchicalGateway(common.rankId), roceScratch, lane + 1U);
#if defined(DEEPEP_EP32_BALANCED_PACKTAIL) && defined(DEEPEP_MEGAMOE_TIMER)
    params.peermemInfo.tick(token,3);
#endif
#endif
}

#ifdef DEEPEP_EP32_READY_RETURN
// Collect only payloads completed in *this* bounded scan. Never retain an
// incomplete group between calls. Sorting has no effect on TopK arithmetic.
struct ReadyReturns {
    uint32_t token[4], used = 0;
    __aicore__ inline void Add(uint32_t t)
    {
        uint32_t i = used++;
        while (i && token[i-1] > t) {
            token[i] = token[i-1];
            --i;
        }
        token[i] = t;
    }
    __aicore__ inline void Flush(const Params& p, uint32_t lane, uint32_t peer, __ubuf__ uint8_t* scratch)
    {
        auto& mem = p.peermemInfo;
        for (uint32_t i = 0; i < used;) {
            const uint32_t first = token[i];
            uint32_t count = 1;
            while (i + count < used && token[i + count] == first + count) ++count;
            if (count == 3U) count = 2U;
            const uint32_t offset = first * RETURN_BYTES;
            RocePutBytes(mem.combinePartialRecvPtr + offset, mem.combinePartialSendPtr + offset,
                         count * RETURN_BYTES, peer, scratch, lane + 1U);
            i += count;
        }
        used = 0;
    }
};
#elif defined(DEEPEP_EP32_PACK_GROUP)
// Only the last completion for a group posts its rows. No empty-token data
// or uninitialized gaps may leave the rank. All members have a single owner.
__aicore__ inline void PostReturnGroup(const Params& p, const HierarchicalCombineProgress& progress,
                                      uint32_t index, uint32_t lane, uint32_t peer, __ubuf__ uint8_t* scratch)
{
    const uint32_t begin = index & ~3U;
    const uint32_t end = begin + 4U < progress.owned ? begin + 4U : progress.owned;
    for (uint32_t i=begin; i<end; ++i)
        if (progress.pendingTopkMasks[progress.tokens[i]]) return;
    for (uint32_t i=begin; i<end;) {
        const uint32_t token = progress.tokens[i++];
        uint32_t count = 1;
        while (i<end && progress.tokens[i]==token+count) { ++i; ++count; }
        const uint32_t offset = token * RETURN_BYTES;
        RocePutBytes(p.peermemInfo.combinePartialRecvPtr+offset,p.peermemInfo.combinePartialSendPtr+offset,
                     count*RETURN_BYTES,peer,scratch,lane+1U);
    }
}
#endif

enum ReturnProgress : uint8_t { ReturnIdle, ReturnPosted, ReturnYielded };

__aicore__ inline ReturnProgress TryProgressHierarchicalReducedCombine(const MoeStageCommonConfig& common, const Params& params,
                                                             HierarchicalCombineProgress& progress, uint32_t lane,
                                                             __ubuf__ uint8_t* roceScratch, uint32_t maxPosts = 1U,
                                                             uint32_t checks = 1U,
                                                             __gm__ int32_t* activation = nullptr, int32_t sequence = 0)
{
    if constexpr (g_coreType == AIC) {
        return ReturnIdle;
    }
    if (!UseHierarchicalCombineReduction(params.tilingData) || lane >= HierarchicalCombineOwnerCount(params.tilingData) || !maxPosts || !checks) {
        return ReturnIdle;
    }
    InitializeHierarchicalReducedCombine(common, params, progress, lane);
    if (!progress.initialized || progress.sentRows == progress.expectedRows) {
        return ReturnIdle;
    }
#if defined(DEEPEP_EP32_READY_RETURN) && !defined(DEEPEP_EP32_TOKEN_EPOCH)
    ReadyReturns batch;
#endif
    uint32_t cursor = progress.nextRow;
    uint32_t posts = 0U;
    const bool bounded = maxPosts <= 2U;
#ifdef DEEPEP_EP32_DIRECT96
    // The budget counts positions visited, including retired slots. Drain still takes a full turn.
    const uint32_t limit = bounded && checks < progress.owned ? checks : progress.owned;
#else
    const uint32_t limit = progress.owned;
    const bool skipDone = params.tilingData->bf16Decode && bounded;
#endif
    for (uint32_t checked = 0U; checked < limit && posts < maxPosts; ++checked) {
#ifdef DEEPEP_EP32_NATIVE
        const uint32_t candidate = cursor;
#endif
        const uint32_t token = progress.tokens[cursor];
        if (++cursor == progress.owned) cursor = 0U;
#ifdef DEEPEP_EP32_NATIVE
        auto& pending = progress.pendingTopkMasks[candidate];
#else
        auto& pending = progress.pendingTopkMasks[token];
#endif
        const uint32_t mask = pending;
#ifdef DEEPEP_EP32_DIRECT96
        if (!mask) continue;
#else
#ifdef DEEPEP_EP32_PACK_GROUP
        if (!mask) continue;
#else
        if (skipDone && !mask) continue;
#endif
#endif
        const uint32_t observed = GatewayCombinePacketReadyMask(params, token, mask);

        if (mask && observed == mask) {
#if defined(DEEPEP_EP32_NATIVE) || defined(DEEPEP_EP32_TOKEN_PIPELINE)
            if (activation && ReadGmByPassDCache(activation) > sequence) {
#ifdef DEEPEP_EP32_TOKEN_PIPELINE
                progress.nextRow = cursor ? cursor - 1U : progress.owned - 1U;
#else
                progress.nextRow = candidate;
#endif
#ifdef DEEPEP_EP32_DIRECT96
                // Hold the ready candidate, but count a turn without a post toward the next CQ poll.
                if (posts) return ReturnPosted;
                if (progress.missed < progress.owned) ++progress.missed;
#endif
                return ReturnYielded;
            }
#endif
#ifdef DEEPEP_EP32_DIRECT96
            const uint32_t sourceSlot = progress.sourceSlots[candidate];
#else
            const uint32_t sourceSlot = token;
#endif
#if defined(DEEPEP_EP32_BALANCED_PACKTAIL) && defined(DEEPEP_MEGAMOE_TIMER)
            params.peermemInfo.tick(token,1);
#endif
            ReduceAndPostHierarchicalToken(common, params, token, mask, lane, roceScratch, sourceSlot);
#if defined(DEEPEP_EP32_BALANCED_PACKTAIL) && defined(DEEPEP_MEGAMOE_TIMER)
            params.peermemInfo.flow(token,0,params.tilingData->hierarchicalSequence);
            params.peermemInfo.flow(token,4,lane+1U);
            params.peermemInfo.flow(token,5,mask);
#endif

#ifdef DEEPEP_EP32_NATIVE
            progress.missed = 0U;
#endif
            pending = 0U;
#ifdef DEEPEP_EP32_TOKEN_EPOCH
            // The final fragment already carries the completion word.
#elif defined(DEEPEP_EP32_READY_RETURN)
            batch.Add(token);
            if (batch.used == 4U) batch.Flush(params, lane, HierarchicalGateway(common.rankId), roceScratch);
#elif defined(DEEPEP_EP32_PACK_GROUP)
            PostReturnGroup(params,progress,cursor ? cursor-1 : progress.owned-1,lane,
                            HierarchicalGateway(common.rankId),roceScratch);
#endif
            progress.sentRows += CombineMaskCount(mask);
            ++posts;
        }
#ifndef DEEPEP_EP32_DIRECT96
        if (bounded && --checks == 0U) break;
#endif
    }
#ifdef DEEPEP_EP32_NATIVE
    if (!posts && progress.missed < progress.owned) ++progress.missed;
#endif
#if defined(DEEPEP_EP32_READY_RETURN) && !defined(DEEPEP_EP32_TOKEN_EPOCH)
    if (batch.used) batch.Flush(params, lane, HierarchicalGateway(common.rankId), roceScratch);
#endif
    progress.nextRow = cursor;
    return posts ? ReturnPosted : ReturnIdle;
}

// Each AIV0 owner may drain after ALL its prologues: AIV1 producers make
// progress independently and publish each row without waiting for this AIV0.
// Commits still require the host barrier, including lanes with no remote rows.
__aicore__ inline void DrainHierarchicalReducedCombine(const MoeStageCommonConfig& common, const Params& params,
                                                       HierarchicalCombineProgress& progress, uint32_t lane,
                                                       __ubuf__ uint8_t* roceScratch)
{
    InitializeHierarchicalReducedCombine(common, params, progress, lane);
    RoceWaitState wait{};
    while (!progress.initialized || progress.sentRows < progress.expectedRows) {
        if (!TryProgressHierarchicalReducedCombine(common, params, progress, lane, roceScratch, 8U)) {
            RoceCheckWait(wait, HierarchicalGateway(common.rankId), roceScratch, RoceWaitKind::CombineRows,
                          progress.expectedRows, progress.sentRows, nullptr, lane + 1U);
        } else {
            wait = {};
        }
    }
}

}  // namespace MegaMoeImpl
#endif
