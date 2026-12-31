// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

// QP owners consume all 17 fragments of every selected contribution in the original TopK order.
#include "kernels/mega_moe_ep32/stage/mega_moe_hierarchical_combine.hpp"
#include "kernels/mega_moe_ep32/stage/mega_moe_combine_packet.hpp"
#include "kernels/mega_moe_ep32/stage/mega_moe_combine_vf.hpp"

namespace MegaMoeImpl
{
using namespace AscendC;

// strided DMA per contiguous selected-row run gathers 32B packet tails. Queue
// every run before a single MTE2_V / VF / V_S round trip for this token.
// Main UB is free after the owner's foreground work; reduction may overwrite
// it only after this function returns the ready mask in a scalar register.
__aicore__ inline uint32_t GatewayCombinePacketReadyMask(const Params& params, uint32_t token, uint32_t mask)
{
    if (mask == 0U)
        return 0U;
    constexpr uint32_t blockBytes = 32U;
    const uint32_t rowBytes = CalcGatewayCombinePacketRowBytes(params.tilingData->h);
    uint32_t topK = params.tilingData->topK;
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
    // A token becomes eligible as a whole. Every valid route needs all
    // seventeen tails. Coalesce the snapshot only, never the payload or the
    // original TopK coefficients. This path is incompatible with partial sums.
    uint32_t total = 0;
    for (uint32_t bits = mask; bits;) {
        uint32_t first;
        const uint32_t count = TakeSlotRun(bits, first);
        DataCopy(snapshot[total * (blockBytes / sizeof(uint32_t))], tails[first * packets * RAIL_PACKET_WORDS],
                 DataCopyParams{static_cast<uint16_t>(count * packets), 1U, 15U, 0U});
        total += count * packets;
    }
    packets = total;
    topK = mask = 1U;
    SyncFuncStatic<HardEvent::MTE2_V, MEGAMOE_ROCE_EVENT_ID>();
    asc_vf_call<CheckGatewayCombinePacketsVF>(reinterpret_cast<__ubuf__ uint32_t*>(snapshot.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ uint32_t*>(result.GetPhyAddr()), packets, topK,
                                              mask, params.tilingData->hierarchicalSequence);
    SyncFuncStatic<HardEvent::V_S, MEGAMOE_ROCE_EVENT_ID>();
    const uint32_t ready = result.GetValue(0U);
    // Reduction's MTE2 may reuse the status bytes as input immediately.
    SyncFuncStatic<HardEvent::S_MTE2, MEGAMOE_ROCE_EVENT_ID>();
    if (topK == 1U)
        return ready ? selected : 0U;
    return ready;
}

__aicore__ inline uint32_t CombineMaskCount(uint32_t mask)
{
    return __builtin_popcount(mask);
}

// Preserve the original BF16 expert outputs and FP32 multiply/add ordering within
// this host's top-k subset. Only the final source-rank output is cast to BF16.
__aicore__ inline void ReduceAndPostHierarchicalToken(const MoeStageCommonConfig& common, const Params& params,
                                                      uint32_t token, uint32_t mask, uint32_t lane,
                                                      __ubuf__ uint8_t* roceScratch, uint32_t sourceSlot)
{
    if (!mask)
        return;
    const uint32_t desired = 8U;
    const uint32_t hidden = common.tokenHiddenDim, top = common.topK;
    const uint32_t inputStride = CalcGatewayCombineInputUbRowBytes(params.tilingData) / sizeof(bfloat16_t);
    const uint32_t sumBytes = CalcGatewayCombineSumUbBytes(params.tilingData);
    const uint32_t limit =
        params.tilingData->roceScratchUbOffset < 98304U ? params.tilingData->roceScratchUbOffset : 98304U;
    const uint32_t fixed = sumBytes + Ops::Base::CeilAlign(top, 8U) * 4U;
    const uint32_t fit = limit > fixed ? (limit - fixed) / (inputStride * 2U) : 0U;
    if (fit < 8U)
        trap();
    const uint32_t inputBuffers = fit < desired ? fit : desired;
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
        DataCopyPad(weights, weightGm[firstRow], {1U, top * 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        if (inputStride != 17U * 256U)
            trap();
        {
#ifdef DEEPEP_MEGAMOE_TIMER
            params.peermemInfo.flow(token, 6, params.tilingData->hierarchicalSequence);
            params.peermemInfo.flow(token, 7, mask);
#endif
            unsigned ids = 0, used = 0;
            for (uint32_t bits = mask; bits; bits &= bits - 1U) {
                const unsigned k = __builtin_ctz(bits);
                ids |= k << (3U * used);
                LoadGatewayCombineRow(input[used * inputStride], rows, firstRow + k, hidden);
                ++used;
            }
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            auto* data = reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr());
            auto* coeff = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr());
            auto* out = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
            switch (used) {
            case 1:
                asc_vf_call<SparseRemoteVF<1U>>(data, coeff, out, ids);
                break;
            case 2:
                asc_vf_call<SparseRemoteVF<2U>>(data, coeff, out, ids);
                break;
            case 3:
                asc_vf_call<SparseRemoteVF<3U>>(data, coeff, out, ids);
                break;
            case 4:
                asc_vf_call<SparseRemoteVF<4U>>(data, coeff, out, ids);
                break;
            case 5:
                asc_vf_call<SparseRemoteVF<5U>>(data, coeff, out, ids);
                break;
            case 6:
                asc_vf_call<SparseRemoteVF<6U>>(data, coeff, out, ids);
                break;
            case 7:
                asc_vf_call<SparseRemoteVF<7U>>(data, coeff, out, ids);
                break;
            case 8:
                asc_vf_call<SparseRemoteVF<8U>>(data, coeff, out, ids);
                break;
            default:
                trap();
            }
            SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
        }

        PipeBarrier<PIPE_V>();
        asc_vf_call<EncodeReturnVF>(reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ int8_t*>(input.GetPhyAddr()));
        SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
        DataCopy(partialGm[static_cast<uint64_t>(sourceSlot) * PartialStride(hidden)], input.ReinterpretCast<float>(),
                 RETURN_BYTES / sizeof(float));
        SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID0>();
    }
    // The same AIV produced this GM row and owns this QP. No cross-core ready
    // flag or separate sender is needed. Each row stays immutable until local completion.
    const uint64_t offset = static_cast<uint64_t>(sourceSlot) * PartialStride(hidden) * sizeof(float);
    const uint64_t target = static_cast<uint64_t>(token) * PartialStride(hidden) * sizeof(float);
    uint32_t bytes = RETURN_BYTES;
    // The last of eight replicated scales is spare. Put the full sequence
    // in that word, then issue one aligned Write per token (including its epoch).
    WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.combinePartialSendPtr + offset +
                                                          RETURN_BYTES - sizeof(uint32_t)),
                        static_cast<int32_t>(params.tilingData->hierarchicalSequence));
    DataSyncBarrier<MemDsbT::DDR>();
    RocePutBytes(params.peermemInfo.combinePartialRecvPtr + target, params.peermemInfo.combinePartialSendPtr + offset,
                 bytes, HierarchicalGateway(common.rankId), roceScratch, lane + 1U);
}
enum ReturnProgress : uint8_t { ReturnIdle, ReturnPosted };

__aicore__ inline ReturnProgress TryProgressHierarchicalReducedCombine(const MoeStageCommonConfig& common,
                                                                       const Params& params,
                                                                       HierarchicalCombineProgress& progress,
                                                                       uint32_t lane, __ubuf__ uint8_t* roceScratch,
                                                                       uint32_t maxPosts = 1U, uint32_t checks = 1U)
{
    if constexpr (g_coreType == AIC) {
        return ReturnIdle;
    }
    if (!UseHierarchicalCombineReduction(params.tilingData) ||
        lane >= HierarchicalCombineOwnerCount(params.tilingData) || !maxPosts || !checks) {
        return ReturnIdle;
    }
    if (!progress.initialized)
        trap();
    if (progress.sentRows == progress.expectedRows) {
        return ReturnIdle;
    }
    uint32_t cursor = progress.nextRow;
    uint32_t posts = 0U;
    const bool bounded = maxPosts <= 2U;
    const uint32_t limit = progress.owned;

    for (uint32_t checked = 0U; checked < limit && posts < maxPosts; ++checked) {
        const uint32_t token = progress.tokens[cursor];
        if (++cursor == progress.owned)
            cursor = 0U;
        auto& pending = progress.pendingTopkMasks[token];
        const uint32_t mask = pending;
        if (!mask)
            continue;
        bool plausible = true;
        auto* rows = reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.gatewayCombinePtr);
        for (uint32_t bits = mask; bits; bits &= bits - 1U) {
            const unsigned k = __builtin_ctz(bits);
            if (unsigned(ReadGmByPassDCache(rows + (token * 8U + k) * 2176U + 2175U)) !=
                params.tilingData->hierarchicalSequence) {
                plausible = false;
                break;
            }
        }
        const uint32_t observed = plausible ? GatewayCombinePacketReadyMask(params, token, mask) : 0U;

        if (mask && observed == mask) {
            const uint32_t sourceSlot = token;
            ReduceAndPostHierarchicalToken(common, params, token, mask, lane, roceScratch, sourceSlot);

            pending = 0U;
            // The final fragment already carries the completion word.
            progress.sentRows += CombineMaskCount(mask);
            ++posts;
        }
        if (bounded && --checks == 0U)
            break;
    }
    progress.nextRow = cursor;
    return posts ? ReturnPosted : ReturnIdle;
}

__aicore__ inline void DrainHierarchicalReducedCombine(const MoeStageCommonConfig& common, const Params& params,
                                                       HierarchicalCombineProgress& progress, uint32_t lane,
                                                       __ubuf__ uint8_t* roceScratch)
{
    if (!progress.initialized)
        trap();
    RoceWaitState wait{};
    while (progress.sentRows < progress.expectedRows) {
        if (!TryProgressHierarchicalReducedCombine(common, params, progress, lane, roceScratch, 8U)) {
            RoceCheckWait(wait, HierarchicalGateway(common.rankId), roceScratch, RoceWaitKind::CombineRows,
                          progress.expectedRows, progress.sentRows, nullptr, lane + 1U);
        } else {
            wait = {};
        }
    }
}

} // namespace MegaMoeImpl
