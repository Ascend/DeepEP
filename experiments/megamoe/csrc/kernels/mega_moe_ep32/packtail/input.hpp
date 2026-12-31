// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

// Pack each token once in its earliest nonempty remote group. Each QP owns its own epoch markers.
#include "kernels/mega_moe_ep32/common/mega_moe_roce.hpp"
#include "kernels/mega_moe_ep32/stage/mega_moe_route_host_masks.hpp"

namespace MegaMoeImpl
{
using namespace AscendC;

__aicore__ inline __ubuf__ uint8_t* HierarchicalRoceScratch(const Params& params)
{
    return reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uint64_t>(params.tilingData->roceScratchUbOffset));
}

__aicore__ inline void PublishHierarchicalLocalSignal(const Params& params, HierarchicalSignal signal)
{
    WriteGmByPassDCache(HierarchicalSignalAddress(params.peermemInfo, signal),
                        static_cast<int32_t>(params.tilingData->hierarchicalSequence));
}

// Host-only tokens move to local bucket 5 and have no RDMA image.
__simd_vf__ inline void FirstOrderVF(__ubuf__ uint32_t* raw, __ubuf__ int32_t* tokens, __ubuf__ int32_t* sizes,
                                     uint32_t width, uint32_t first)
{
    using namespace AscendC::Reg;
    auto full = CreateMask<uint32_t, MaskPattern::ALL>();
    auto active = UpdateMask<uint32_t>(width);
    RegTensor<int32_t> ix, offset, shift;
    Arange(ix, 0);
    Muls(offset, ix, 8, full);
    Duplicate(shift, 20, full);
    RegTensor<uint32_t> limit, best;
    Duplicate(limit, 4U, full);
    Duplicate(best, 5U, full);
    for (uint32_t k = 0; k < 8; ++k) {
        RegTensor<uint32_t> id, local, div, prod, expert, valid;
        Gather(id, raw + k, reinterpret_cast<RegTensor<uint32_t>&>(offset), active);
        Adds(local, id, 0U - first, active);
        MaskReg match;
        Compares<uint32_t, AscendC::CMPMODE::LT>(match, local, 320U, active);
        Muls(prod, local, 52429U, active);
        ShiftRight(div, prod, shift, active);
        Muls(prod, div, 20U, active);
        Sub(expert, local, prod, active);
        RegTensor<uint32_t> skip;
        Duplicate(skip, 5U, full);
        Min(expert, expert, limit, active);
        Select(valid, expert, skip, match);
        Min(best, best, valid, full);
    }
    RegTensor<int32_t> one;
    Duplicate(one, 1, full);
    for (uint32_t k = 0; k < 6; ++k) {
        MaskReg match;
        Compares<uint32_t, AscendC::CMPMODE::EQ>(match, best, k, active);
        RegTensor<int32_t> flags, sum, packed;
        Duplicate(flags, 0, full);
        Add<int32_t, MaskMergeMode::MERGING>(flags, flags, one, match);
        Reduce<ReduceType::SUM>(sum, flags, full);
        GatherMask<int32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(packed, ix, match);
        StoreAlign(tokens + 64 * k, packed, full);
        StoreAlign(sizes + 64 * k, sum, full);
    }
}
struct FirstOrder {
    LocalTensor<int32_t> ids, wide, order, sizes;
    __aicore__ inline void init()
    {
        ids = LocalTensor<int32_t>(TPosition::VECCALC, 0U, 512U);
        wide = LocalTensor<int32_t>(TPosition::VECCALC, 2048U, 1024U);
        order = LocalTensor<int32_t>(TPosition::VECCALC, 6144U, 384U);
        sizes = LocalTensor<int32_t>(TPosition::VECCALC, 7680U, 384U);
    }
    __aicore__ inline void sort(uint32_t n, uint32_t first)
    {
        PipeBarrier<PIPE_V>();
        asc_vf_call<FirstOrderVF>(reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ int32_t*>(order.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ int32_t*>(sizes.GetPhyAddr()), n, first);
        SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID3>();
    }
};
// Reserved in this card's unused receive-from-self row region, after 8 x 512 B
// completion lines. Only the local packing workers own these ready records.
__aicore__ inline __gm__ uint64_t* FirstReady(const PeermemInfo& m, uint32_t rank, uint32_t lane, uint32_t group,
                                              uint32_t worker)
{
    return reinterpret_cast<__gm__ uint64_t*>(HeadBase(m, rank) + 8192U + ((lane * 6U + group) * 6U + worker) * 64U);
}
// RoCE line = 4096 B contiguous data, 512 B scale/routing trailer.
// Each per-PE code carries the original top-k slot, token and compact position.
// Repeated destinations are expanded from the slot mask on the receiving producer.
__aicore__ inline void PackRouteRows(const WorkRange& a, const Params& p, LocalTensor<int32_t> ids,
                                     LocalTensor<int32_t> order, unsigned lo, unsigned cursor, unsigned rank)
{
    static_assert(DISPATCH_PACKET_DATA == 480U && HEAD_ROW == 4608U);
    GlobalTensor<uint8_t> src, sf, wt, wire;
    src.SetGlobalBuffer(p.aGmAddr);
    sf.SetGlobalBuffer(p.inputScaleGmAddr);
    wt.SetGlobalBuffer(p.probsGmAddr);
    wire.SetGlobalBuffer(HyTx(p.peermemInfo));
    for (unsigned i = 0; i < a.count; ++i) {
        const unsigned phys = a.start + i, idx = order.GetValue(phys - cursor), token = lo + idx;
        const unsigned bank = 98304U + (i & 1) * 16384U;
        auto ev = static_cast<TEventID>(i & 1);
        if (i >= 2) {
            WaitFlag<HardEvent::MTE3_MTE2>(ev);
            WaitFlag<HardEvent::MTE3_S>(ev);
            WaitFlag<HardEvent::MTE3_V>(ev);
        }
        LocalTensor<uint8_t> buf(TPosition::VECCALC, bank, HEAD_ROW);
        auto codes = buf[4352].template ReinterpretCast<uint32_t>();
        auto head = buf[4224].template ReinterpretCast<uint32_t>();
        DataCopy(buf, src[token * 4096U], 4096U);
        DataCopyPad(buf[4096], sf[token * 4U], {1U, 4U, 0U, 0U, 0U}, {true, 0U, 0U, 0U});
        DataCopy(buf[4256], wt[token * 32U], 32U);
        Duplicate<uint32_t>(codes, 0U, 64U);
        SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID3>();
        unsigned per[8] = {};
        unsigned all = 0, first = 0, rem = 0, a3 = 0, a9 = 0, ids0 = 0, ids1 = 0;
        for (unsigned k = 0; k < 8; ++k) {
            unsigned id = uint32_t(ids.GetValue(idx * 8U + k));
            const unsigned pe = id / 20U, e = id % 20U;
            if (id >= 640U)
                trap();
            per[pe >> 2] |= 1U << ((pe & 3U) * 8U + k);
            codes.SetValue(pe, (((all >> pe) & 1U) << 31U) | (phys << 17U) | ((e + 1U) << 12U) | (token << 3U) | k);
            if (k < 4)
                ids0 |= e << (5U * k);
            else
                ids1 |= e << (5U * (k - 4U));
            all |= 1U << pe;
            if (!e)
                first |= 1U << pe;
            if (e < 4)
                a3 |= 1U << pe;
            if (e < 10)
                a9 |= 1U << pe;
            if ((pe ^ rank) & 16U) {
                rem |= 1U << k;
            }
        }
        for (unsigned i = 0; i < 8; ++i)
            head.SetValue(i, per[i]);
        head.SetValue(16, token | (rank << 9) | (phys << 14));
        head.SetValue(17, ids0);
        head.SetValue(18, all);
        head.SetValue(19, first);
        head.SetValue(20, rem | (ids1 << 8));
        head.SetValue(21, a3);
        head.SetValue(22, a9);
        head.SetValue(23, p.tilingData->hierarchicalSequence);
        buf.template ReinterpretCast<uint32_t>().SetValue(1151U, p.tilingData->hierarchicalSequence);
        SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID3>();
        SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID3>();
        DataCopy(wire[phys * HEAD_ROW], buf, HEAD_ROW);
        SetFlag<HardEvent::MTE3_MTE2>(ev);
        SetFlag<HardEvent::MTE3_S>(ev);
        SetFlag<HardEvent::MTE3_V>(ev);
    }
    for (unsigned j = 0; j < a.count && j < 2; ++j) {
        auto ev = static_cast<TEventID>(j);
        WaitFlag<HardEvent::MTE3_MTE2>(ev);
        WaitFlag<HardEvent::MTE3_S>(ev);
        WaitFlag<HardEvent::MTE3_V>(ev);
    }
}

__aicore__ inline void FirstPack(const AivJobContext& job, const MoeStageCommonConfig& c, const Params& p)
{
    const unsigned id = job.jobIndex;
    if (id == 0 || HierarchicalDispatchLane(id) < 8)
        return;
    const unsigned worker = id >= 16U ? id - 16U : 40U + (id / 2U - 1U);
    const unsigned q = worker % 8U, part = worker / 8U, workers = q == 7U ? 5U : 6U;
    const unsigned lo = HierarchicalPayloadTokenBegin(c.tokenNum, q);
    const unsigned width = HierarchicalPayloadTokenBegin(c.tokenNum, q + 1U) - lo;
    if (!width)
        return;
    const auto& m = p.peermemInfo;
    FirstOrder x;
    x.init();
    LoadWideRouteIds(x.ids, x.wide, p.expertIdxGmAddr, lo * 8, width * 8);
    x.sort(width, (1U - c.rankId / 16U) * 320U);
    unsigned cursor = lo;
    for (unsigned g = 0; g < 6; ++g) {
        unsigned count = x.sizes.GetValue(g * 64);
        if (count > width || count + cursor > lo + width)
            trap();
        WorkRange a = GetBalancedTokenRange(count, part, workers);
        if (a.count) {
            a.start += cursor;
            PackRouteRows(a, p, x.ids, x.order[g * 64U], lo, cursor, c.rankId);
            SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID3>();
            DataSyncBarrier<MemDsbT::DDR>();
        }
        // One immutable publication per nonempty worker. Worker 0 also
        // certifies empty groups. Different workers never share a cacheline.
        if (a.count || !part) {
#ifdef DEEPEP_MEGAMOE_TIMER
            m.tick(13600 + q * 6 + g, part);
#endif
            WriteGmByPassDCache(FirstReady(m, c.rankId, q, g, part),
                                (uint64_t(p.tilingData->hierarchicalSequence) << 32) | count);
        }
        cursor += count;
    }
    if (cursor != lo + width)
        trap();
    SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID3>();
}

// All stamps are immutable for this invocation. SQ owner is the same AIV1
// for the early seal, the final seal and the subsequent Return QP.
__aicore__ inline void PostPriorityRuns(const MoeStageCommonConfig& c, const Params& p, unsigned lane, unsigned begin,
                                        unsigned end)
{
    const auto& m = p.peermemInfo;
    const unsigned peer = c.rankId ^ 16U, workers = lane == 7 ? 5 : 6;
    const unsigned seq = p.tilingData->hierarchicalSequence;
    // Only the transmitting AIV1 owns this region. Row buckets and return
    // buffers finish below 192 KiB. Reserve all five batches until QP quiet.
    constexpr unsigned base = 208U * 1024U, stride = 384U;
    static_assert(stride >= 64U + 128U * 2U && ACLSHMEM_ROCE_QP_AGGREGATE_MAX_OPS >= 2U);
    if (base + 5U * stride > p.tilingData->roceScratchUbOffset)
        trap();
    auto home = HeadBase(m, c.rankId);
    auto dst = HeadBase(m, peer);
    unsigned cursor = begin;
    for (unsigned g = 0; g < 6; ++g) {
        unsigned count = 0;
        RoceWaitState wait;
        for (unsigned j = 0; begin < end && j < workers && (!j || j < count); ++j) {
            auto* f = FirstReady(m, c.rankId, lane, g, j);
            uint64_t word;
            while (uint32_t((word = ReadGmByPassDCache(f)) >> 32) != seq)
                RoceCheckWait(wait, c.rankId, nullptr, RoceWaitKind::LocalReadiness, seq, uint32_t(word >> 32));
            count = uint32_t(word);
        }
        if (cursor + count > end)
            trap();
        DataSyncBarrier<MemDsbT::DDR>();
        const unsigned start = cursor;
        cursor += count;
        if (g < 5U) {
#ifdef DEEPEP_MEGAMOE_TIMER
            const unsigned event = 12500U + lane * 5U + g;
            m.tick(event, 0);
#endif
            const unsigned off = g * 8U + lane;
            auto* tx = home + 65536U + off * 512U;
            WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(tx), (uint64_t(seq) << 32) | (cursor - begin));
            DataSyncBarrier<MemDsbT::DDR>();
            LocalTensor<uint8_t> area(TPosition::VECCALC, base + g * stride, stride);
            auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(area.GetPhyAddr());
            if (count) {
                aclshmemx_submit_state_t batch{};
                aclshmemx_roce_qp_put_nbi<uint8_t>(HyRx(m) + start * HEAD_ROW, HyTx(m) + start * HEAD_ROW, scratch,
                                                    count * HEAD_ROW, peer, lane + 1U, MEGAMOE_ROCE_EVENT_ID,
                                                    aclshmemx_defer_t(batch));
                aclshmemx_roce_qp_put_nbi<uint8_t>(dst + 90112U + off * 512U, tx, scratch, 8U, peer, lane + 1U,
                                                    MEGAMOE_ROCE_EVENT_ID, aclshmemx_submit_t(batch));
            } else {
                RocePutBytes(dst + 90112U + off * 512U, tx, 8U, peer, scratch, lane + 1U);
            }
#ifdef DEEPEP_MEGAMOE_TIMER
            m.tick(event, 1);
            m.flow(event, 2, count);
            m.flow(event, 3, count ? 1U : 0U);
            m.flow(event, 4, GetBlockIdx());
#endif
        }
    }
    if (cursor != end)
        trap();
    WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(home + 49152U + lane * 64U),
                        (uint64_t(seq) << 32) | (end - begin));
}
__aicore__ inline void PostHierarchicalPayloadLane(const MoeStageCommonConfig& common, const Params& params,
                                                   uint32_t lane)
{
    const uint32_t begin = HierarchicalPayloadTokenBegin(common.tokenNum, lane);
    const uint32_t end = HierarchicalPayloadTokenBegin(common.tokenNum, lane + 1U);
    PostPriorityRuns(common, params, lane, begin, end);
}
__aicore__ inline __gm__ int32_t* ClosureSlot(const Params& params, uint32_t slot)
{
    return reinterpret_cast<__gm__ int32_t*>(params.peermemInfo.closurePtr + slot * HIERARCHICAL_FLAG_BYTES);
}

__aicore__ inline void PublishCoreClosure(const Params& params, uint32_t block, bool producers)
{
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::DDR>();
    WriteGmByPassDCache(ClosureSlot(params, block + (producers ? 32U : 0U)),
                        static_cast<int32_t>(params.tilingData->hierarchicalSequence));
}

} // namespace MegaMoeImpl
