// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

// AIV0 performs the final TopK-ordered merge. Only the local commit line is polled.

namespace MegaMoeImpl
{
using namespace AscendC;

#if defined(__DAV_C310_VEC__) || defined(__DAV_C310_CUBE__)
// A borrowed span can cover only the registered first block. At most one
// non-retried MTE2 reads a peer per effective local contribution. Later M
// blocks always land in the dense local buffer, even within the same group.
__aicore__ inline GM_ADDR LocateResult(const PeermemInfo& gm, unsigned rank, unsigned seq, unsigned key, unsigned& row)
{
    const unsigned e = (key >> 12U) & 31U, peer = (rank & 16U) | ((key >> 17U) & 15U), j = key >> 21U;
    if (e >= 20U || j >= 512U)
        trap();
    if (peer == rank || BorrowedResult(rank, peer)) {
        const unsigned off = 655360U + 64U * (16U * e + (peer & 15U));
        auto* local = reinterpret_cast<__gm__ uint64_t*>(HyMap(gm) + off);
        const uint64_t span = ReadGmByPassDCache(local);
        const unsigned first = unsigned(span) & 65535U, len = unsigned(span) >> 16U;
        if (unsigned(span >> 32U) == seq && j < len) {
            if (first + len > 256U)
                trap();
            row = first + j;
            return GetRankWinAddrWithOffset(peer, HeadOffset(gm, e) + 262144U);
        }
    }
    row = key & 4095U;
    return gm.combineSendPtr;
}
#endif

struct PackTailOutput {
    bool releasedInputs = false;
    uint32_t localMasks[28]{};
    int32_t incomingQp[28]{};

    __aicore__ inline void store(const AivJobContext& job, const MoeStageCommonConfig& common, const Params& params)
    {
        auto& scratch = *this;
        WorkRange tokenRange = TilingByJobContext(common.tokenNum, job.jobIndex, job.totalJobs, 1U);
        if (tokenRange.count == 0U) {
            WaitUntilGmFlagEquals(ClosureSlot(params, 97U), params.tilingData->hierarchicalSequence);
            DataSyncBarrier<MemDsbT::DDR>();
#ifdef DEEPEP_MEGAMOE_TIMER
            params.peermemInfo.tick(14520U + GetBlockIdx(), 5);
#endif
            return;
        }

        if (tokenRange.count > 28U || job.jobIndex >= 28U)
            trap();
        {
#ifdef DEEPEP_MEGAMOE_TIMER
            params.peermemInfo.flow(15456U + job.jobIndex, 0, params.tilingData->hierarchicalSequence);
            params.peermemInfo.flow(15456U + job.jobIndex, 1, tokenRange.start);
            params.peermemInfo.flow(15456U + job.jobIndex, 2, tokenRange.count);
#endif
            LocalTensor<uint32_t> ids(TPosition::VECCALC, 0U, 3U * 28U * 8U);
            constexpr uint32_t batch = 28U;
            uint32_t count = 0;
            // The local epoch check consumes only the sign of incomingQp.
            const uint32_t stop = tokenRange.start + tokenRange.count;
            for (uint32_t first = tokenRange.start; first < stop; first += batch) {
                const uint32_t rows = stop - first < batch ? stop - first : batch;
                const uint32_t words = rows * common.topK;
                auto masks = ids[(words + 7U) / 8U * 8U];
                auto signedIds = ids.template ReinterpretCast<int32_t>();
                LoadWideRouteIds(signedIds, signedIds[(words + 7U) / 8U * 8U], params.expertIdxGmAddr,
                                 first * common.topK, words);
                const uint32_t width = common.moeExpertPerRank * HIERARCHICAL_RANKS_PER_HOST;
                auto* ptr = reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr());
                auto* out = reinterpret_cast<__ubuf__ uint32_t*>(masks.GetPhyAddr());
                asc_vf_call<RouteHostMasksVF<false>>(ptr, out, nullptr, nullptr, rows, common.topK,
                                                     (1U - HierarchicalHost(common.rankId)) * width, width, 0U, 0U);
                SyncFuncStatic<HardEvent::V_S, EVENT_ID0>();
                for (uint32_t j = 0; j < rows; ++j) {
                    const uint32_t t = first + j;
                    const uint32_t remoteMask = masks.GetValue(j);
                    const bool remote = remoteMask != 0U;
                    if (t >= tokenRange.start && t < tokenRange.start + tokenRange.count) {
                        scratch.incomingQp[t - tokenRange.start] = remote ? static_cast<int32_t>(count) : -1;
                        scratch.localMasks[t - tokenRange.start] = masks.GetValue((rows + 7U) / 8U * 8U + j);
                    }
                    count += remote;
                }
                SyncFuncStatic<HardEvent::S_MTE2, EVENT_ID0>();
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataSyncBarrier<MemDsbT::DDR>();
        GlobalTensor<float> localWeights;
        localWeights.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.probsGmAddr));
        LocalTensor<float> cached(TPosition::VECCALC, 189632U, 28U * 8U);
        DataCopy(cached, localWeights[tokenRange.start * 8U], tokenRange.count * 8U);
        WaitUntilGmFlagEquals(ClosureSlot(params, 97U), params.tilingData->hierarchicalSequence);
        DataSyncBarrier<MemDsbT::DDR>();
#ifdef DEEPEP_MEGAMOE_TIMER
        params.peermemInfo.tick(14520U + GetBlockIdx(), 5);
#endif
        int32_t jobLen = static_cast<int32_t>(tokenRange.count);
        int32_t jobOffset = static_cast<int32_t>(tokenRange.start);
        GlobalTensor<bfloat16_t> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));
        // The normal MTE2_V input event includes the prefetched local coefficients.
        constexpr unsigned banks = 2U, pitch = 94816U;
        static_assert(2U * pitch + 28U * 32U <= 192U * 1024U);
        const auto& gm = params.peermemInfo;
        const unsigned seq = params.tilingData->hierarchicalSequence;
        GlobalTensor<float> part;

        part.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gm.combinePartialRecvPtr));
        LocalTensor<float> weights(TPosition::VECCALC, 2U * pitch, 28U * 8U);
        static_assert(2U * pitch == 189632U);

        unsigned used = 0;
#ifdef DEEPEP_MEGAMOE_TIMER
        unsigned localRows = 0, reads = 0, arrivals = 0;
        const unsigned rec = 15400U + job.jobIndex;
        gm.flow(rec, 0, seq);
        gm.tick(rec, 1);
#endif
        for (unsigned off = 0; off < unsigned(jobLen);) {
            const unsigned left = unsigned(jobLen) - off;
            const unsigned count = left > 28U ? 28U : left;
            if (!count)
                trap();
            unsigned deferred = 0;
            for (unsigned it = 0; it < 2U * count; ++it) {
                const bool first = it < count;
                const unsigned j = first ? it : it - count, i = j + off, t = unsigned(jobOffset) + i;
                auto* commit = reinterpret_cast<__gm__ int32_t*>(gm.combinePartialRecvPtr) + t * PartialStride(4096U) +
                               RETURN_BYTES / 4U - 1U;
                // Local suffix is a hint. Always use the original commit acquire below.
                if (first) {
                    if (uint32_t(ReadGmByPassDCache(commit)) != seq) {
                        deferred |= 1U << j;
                        continue;
                    }
                } else if (!(deferred & (1U << j)))
                    continue;
                const unsigned bank = used % banks, base = bank * pitch;
                const auto event = static_cast<TEventID>(bank);
                if (used >= banks)
                    WaitFlag<HardEvent::V_MTE2>(event);
                LocalTensor<bfloat16_t> rows(TPosition::VECCALC, base, 4128U * 9U);
                LocalTensor<float> remote(TPosition::VECCALC, base + 74304U, 4096U);
                LocalTensor<float> codes(TPosition::VECCALC, base + 90688U, RETURN_BYTES / 4U);
                const unsigned mask = scratch.localMasks[i];
                const bool incoming = scratch.incomingQp[i] >= 0;
                unsigned positions = 0U, rowCount = 0U;
                for (unsigned bits = mask; bits; bits &= bits - 1U) {
                    const unsigned k = __builtin_ctz(bits), idx = t * 8U + k;
                    positions |= k << (3U * rowCount);
                    auto dst = rows[(1U + rowCount) * 4128U];
                    ++rowCount;
                    const uint64_t desc = ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(HyMap(gm) + idx * 64U));
                    const unsigned key = unsigned(desc);
                    if (unsigned(desc >> 32U) != seq)
                        trap();
                    GlobalTensor<bfloat16_t> mapped;
                    unsigned location;
                    auto base = LocateResult(gm, common.rankId, seq, key, location);
                    mapped.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base));
#ifdef DEEPEP_MEGAMOE_TIMER
                    reads += base != gm.combineSendPtr;
#endif
                    DataCopy(dst, mapped[location * 4096U], 4096U);
#ifdef DEEPEP_MEGAMOE_TIMER
                    ++localRows;
#endif
                }
                if (incoming) {
                    RoceWaitCommit(commit, seq, HierarchicalGateway(common.rankId), nullptr, ~0U, t);
                    DataCopy(codes, part[uint64_t(t) * PartialStride(4096U)], RETURN_BYTES / 4U);
#ifdef DEEPEP_MEGAMOE_TIMER
                    ++arrivals;
#endif
                }
                SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID2>();
                if (used >= banks)
                    WaitFlag<HardEvent::MTE3_V>(event);
                auto* partial = reinterpret_cast<__ubuf__ float*>(remote.GetPhyAddr());
                if (incoming) {
                    asc_vf_call<DecodeReturnVF>(reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr()), partial);
                    PipeBarrier<PIPE_V>();
                }
                auto* rowPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(rows.GetPhyAddr());
                auto* wPtr = reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()) + i * 8U;
                auto* codePtr = reinterpret_cast<__ubuf__ int8_t*>(codes.GetPhyAddr());
                switch (rowCount + 9U * unsigned(incoming)) {
                case 0:
                    asc_vf_call<CompactFinishVF<0U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 1:
                    asc_vf_call<CompactFinishVF<1U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 2:
                    asc_vf_call<CompactFinishVF<2U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 3:
                    asc_vf_call<CompactFinishVF<3U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 4:
                    asc_vf_call<CompactFinishVF<4U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 5:
                    asc_vf_call<CompactFinishVF<5U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 6:
                    asc_vf_call<CompactFinishVF<6U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 7:
                    asc_vf_call<CompactFinishVF<7U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 8:
                    asc_vf_call<CompactFinishVF<8U, 4128U, false>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 9:
                    asc_vf_call<CompactFinishVF<0U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 10:
                    asc_vf_call<CompactFinishVF<1U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 11:
                    asc_vf_call<CompactFinishVF<2U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 12:
                    asc_vf_call<CompactFinishVF<3U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 13:
                    asc_vf_call<CompactFinishVF<4U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 14:
                    asc_vf_call<CompactFinishVF<5U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 15:
                    asc_vf_call<CompactFinishVF<6U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 16:
                    asc_vf_call<CompactFinishVF<7U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                case 17:
                    asc_vf_call<CompactFinishVF<8U, 4128U, true>>(rowPtr, wPtr, partial, codePtr, positions);
                    break;
                default:
                    trap();
                }
                SetFlag<HardEvent::V_MTE2>(event);
                SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID3>();
                DataCopy(output[uint64_t(t) * 4096U], rows, 4096U);
                SetFlag<HardEvent::MTE3_V>(event);
                ++used;
            }
            off += count;
        }
        // No iteration after this point can issue an input read.
        // Synchronize the final input DMA to Scalar, independently of
        // the V and output MTE3 drains below. The descriptor consumer and
        // all peer Y reads have finished. Empty jobs use the original exit.
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
        DataSyncBarrier<MemDsbT::DDR>();
        auto* readers = reinterpret_cast<__gm__ int32_t*>(HyMap(gm) + 720896U);
        if (unsigned(AscendC::AtomicAdd(readers, int32_t(1))) >= 28U)
            trap();
        scratch.releasedInputs = true;
#ifdef DEEPEP_MEGAMOE_TIMER
        gm.tick(14520U + GetBlockIdx(), 6);
#endif
        for (unsigned k = 0; k < banks && k < used; ++k) {
            WaitFlag<HardEvent::V_MTE2>(static_cast<TEventID>(k));
            WaitFlag<HardEvent::MTE3_V>(static_cast<TEventID>(k));
        }
        if (used != unsigned(jobLen))
            trap();
        PipeBarrier<PIPE_ALL>();
        DataSyncBarrier<MemDsbT::DDR>();
#ifdef DEEPEP_MEGAMOE_TIMER
        gm.tick(rec, 2);
        gm.flow(rec, 3, jobOffset);
        gm.flow(rec, 4, used);
        gm.flow(rec, 5, localRows);
        gm.flow(rec, 6, reads);
        gm.flow(rec, 7, arrivals);
#endif
    }
};

} // namespace MegaMoeImpl
