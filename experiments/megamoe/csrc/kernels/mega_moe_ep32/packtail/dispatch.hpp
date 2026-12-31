// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

// The first M block lands at opposite ends of the registered tile.
// Additional rows claim only their actual length in the shared pool.
// Local epoch notices certify each non-retried peer payload read.

namespace MegaMoeImpl
{
using namespace AscendC;

namespace PackTailDispatch
{
using U64 = __gm__ uint64_t*;
using I32 = __gm__ int32_t*;
constexpr unsigned pitch = 256, inbox = 131072, rowBytes = 4608;
static_assert(inbox + 2U * 32U * 28U * 512U <= HEAD_CAP * HEAD_ROW);
__aicore__ inline U64 word(GM_ADDR local, unsigned offset)
{
    return reinterpret_cast<U64>(local + offset);
}
__aicore__ inline I32 counter(GM_ADDR local, unsigned e)
{
    return reinterpret_cast<I32>(local + 55296U + e * 64U);
}
__aicore__ inline unsigned await(GM_ADDR home, unsigned off, unsigned seq)
{
    // home is always the local HeadBase. Only the sender computes a peer window.
    uint64_t value;
    do {
        value = ReadGmByPassDCache(word(home, off));
    } while (uint32_t(value >> 32) != seq);
    DataSyncBarrier<MemDsbT::DDR>();
    return uint32_t(value);
}
__aicore__ inline unsigned sealOffset(unsigned ep)
{
    return 57344U + ep * 64U;
}
__aicore__ inline unsigned msg(unsigned phase, unsigned src, unsigned g)
{
    return inbox + (((phase ? 28U : 0U) + g) * 32U + src) * 512U + (phase ? (phase - 1U) * 8U : 0U);
}
__aicore__ inline void init(const Params& p, GM_ADDR home, unsigned seq, unsigned strideQ)
{
    // Published once, before any of the receivers can claim a row.
    for (unsigned i = 0; i < 3; ++i)
        WriteGmByPassDCache(reinterpret_cast<I32>(home + 60032U + i * 64U), int32_t(0));
    WriteGmByPassDCache(reinterpret_cast<I32>(HyMap(p.peermemInfo) + 720896U), int32_t(0));
    // Unused local map page between handoff state and descriptor offers.
    for (unsigned s = 0; s < 5U; ++s)
        WriteGmByPassDCache(reinterpret_cast<I32>(HyMap(p.peermemInfo) + 524288U + 64U * s), int32_t(0));
    for (unsigned e = 0; e < 20; ++e) {
        WriteGmByPassDCache(counter(home, e), int32_t(0));
        WriteGmByPassDCache(reinterpret_cast<I32>(p.workspaceInfo.flagActivationToGmm2Ptr) + e * strideQ + 1,
                            int32_t(0));
        WriteGmByPassDCache(reinterpret_cast<I32>(p.workspaceInfo.flagActivationToGmm2Ptr) + e * strideQ, int32_t(0));
        WriteGmByPassDCache(GetTokenCombineReadyCounter(p, e, 0U), int32_t(0));
    }
    for (unsigned i = 0; i < 20; ++i)
        WriteGmByPassDCache(reinterpret_cast<I32>(home + 115200U + i * 64U), int32_t(0));
    DataSyncBarrier<MemDsbT::DDR>();
    WriteGmByPassDCache(word(home, 55040U), uint64_t(seq) << 32);
}
// Local-only polling. 16 producer lanes, 12 consumer lanes. Each producer
// owns BOTH origins on one physical PE, and the only UD SQ for that PE.

constexpr unsigned reqBase = 352U * 1024U, grantBase = 384U * 1024U;
constexpr unsigned stride = 512U;
__aicore__ inline unsigned ctrl(unsigned e, unsigned s)
{
    return (32U * e + s) * stride;
}
__aicore__ inline unsigned request(unsigned s)
{
    return reqBase + s * stride;
}
__aicore__ inline unsigned grant(unsigned d, unsigned side)
{
    return grantBase + (2U * d + side) * stride;
}
__aicore__ inline bool direct(unsigned rank, unsigned s, unsigned e)
{
    return (rank & 15U) != (s & 15U) && e >= (((rank ^ s) & 16U) ? 4U : 6U);
}
__aicore__ inline void txRecord(const PeermemInfo& m, GM_ADDR* peers, unsigned d, unsigned off,
                                LocalTensor<uint64_t> data, unsigned count)
{
    GlobalTensor<uint64_t> out;
    out.SetGlobalBuffer(reinterpret_cast<U64>(peers[d] + (HyCtl(m) - m.rankSyncInWorldPtr) + off));
    SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID2>();
    DataCopy(out, data, (count + 3U) & ~3U);
    SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
}
__aicore__ inline bool rxReady(const PeermemInfo& m, unsigned off, unsigned seq)
{
    return uint32_t(ReadGmByPassDCache(word(HyCtl(m), off)) >> 32) == seq;
}
// For MTE control messages, each participating 64-bit word is tagged
// independently. Polling is restricted to receiver-owned GM.
__aicore__ inline unsigned rxValue(const PeermemInfo& m, unsigned off, unsigned seq, unsigned i)
{
    return await(HyCtl(m), off + 8U * i, seq);
}
__aicore__ inline unsigned tail(const PeermemInfo& m, GM_ADDR home, unsigned phase, unsigned lane, unsigned start,
                                unsigned prev, unsigned width, unsigned seq)
{
    uint64_t v = ReadGmByPassDCache(word(home, 90112U + (phase * 8U + lane) * 512U));
    if (uint32_t(v >> 32) != seq)
        return 1024U;
    unsigned end = uint32_t(v);
    if (end < prev || end > width)
        trap();
    if (end > prev &&
        ReadGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(HyRx(m) + (start + end) * rowBytes - 4U)) != seq)
        return 1024U;
    DataSyncBarrier<MemDsbT::DDR>();
    return end;
}
// The group descriptor carries the registered slot of the first local result.
constexpr unsigned firstRows = 5120U;
__aicore__ inline unsigned keysAt(unsigned e, unsigned s)
{
    return 2U * HM + (32U * e + s) * 4096U;
}
static_assert(2U * HM + 20U * 32U * 4096U <= 5U * HM);
__aicore__ inline unsigned more(unsigned e)
{
    return 61056U + e * 64U;
}
__aicore__ inline I32 allocWord(GM_ADDR h, unsigned i)
{
    return reinterpret_cast<I32>(h + 60032U + i * 64U);
}
struct Producer {
    const Params& p;
    const PeermemInfo& m;
    GM_ADDR* peers;
    GM_ADDR home;
    unsigned rank, d, seq, bs;
    unsigned num[40]{}, cursor[8]{}, output[20];
    __aicore__ inline LocalTensor<uint32_t> bucket(unsigned side, unsigned e)
    {
        // [64,144) KiB. Duplicate and long groups use the same identity format.
        return LocalTensor<uint32_t>(TPosition::VECCALC, 65536U + (20U * side + e) * 2048U, 512U);
    }
    __aicore__ inline void put(unsigned side, unsigned e, unsigned x)
    {
        unsigned k = num[side * 20U + e]++;
        if (k >= 512U)
            trap();
        bucket(side, e).SetValue(k, x);
    }
    __aicore__ inline void allocateOutput()
    {
        unsigned total = 0;
        for (unsigned e = 0; e < 20U; ++e) {
            output[e] = total;
            total += num[e];
        }
        (void)await(home, 55040U, seq);
        unsigned origin = total ? unsigned(AtomicAdd(allocWord(home, 0U), int32_t(total))) : 0U;
        if (origin + total > bs * 8U)
            trap();
        for (unsigned e = 0; e < 20U; ++e)
            output[e] += origin;
    }
    __aicore__ inline unsigned sizeWord(unsigned side, unsigned e)
    {
        return num[side * 20U + e] | (side ? 0U : output[e] << 16U);
    }
    __aicore__ inline void append(unsigned side, unsigned begin, unsigned n, unsigned phase)
    {
        if (!n)
            return;
        GlobalTensor<uint32_t> bytes;
        bytes.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint32_t*>((side ? HyRx(m) : HyTx(m)) + begin * rowBytes + 4352U + (d >> 3) * 32U));
        LocalTensor<uint32_t> keys(TPosition::VECCALC, 0U, 4096U);
        DataCopy(keys, bytes, DataCopyParams{uint16_t(n), 1U, 143U, 0U});
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID1>();
        for (unsigned j = 0; j < n; ++j) {
            const unsigned x = keys.GetValue(j * 8U + (d & 7U));
            if (!x)
                continue;
            if (!(x & 0x80000000U)) {
                const unsigned e = ((x >> 12) & 31) - 1U;
                if (e < phase || e >= 20U || (x >> 17) != begin + j)
                    trap();
                put(side, e, x);
                continue;
            }
            // One compact record per token, not per destination expert.
            // All eight original slots are in this card's already-acquired trailer.
            const unsigned pos = begin + j;
            auto* hdr = reinterpret_cast<__gm__ uint32_t*>((side ? HyRx(m) : HyTx(m)) + pos * rowBytes + 4224U);
            unsigned bits = (ReadGmByPassDCache(hdr + (d >> 2)) >> ((d & 3U) * 8U)) & 255U;
            unsigned low = ReadGmByPassDCache(hdr + 17), high = ReadGmByPassDCache(hdr + 20) >> 8;
            for (; bits; bits &= bits - 1U) {
                unsigned k = __builtin_ctz(bits), e = ((k < 4U ? low : high) >> ((k & 3U) * 5U)) & 31U;
                if (e >= 20U || e < phase)
                    trap();
                put(side, e, (pos << 17U) | ((e + 1U) << 12U) | (x & 4088U) | k);
            }
        }
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID1>();
    }
    unsigned classified[8]{}, asked = 0U;
    __aicore__ inline void ask(unsigned side)
    {
        const unsigned s = rank ^ (side << 4);
        if (rank == d || (asked & (1U << side)))
            return;
        LocalTensor<uint64_t> sizes(TPosition::VECCALC, 24576U, 64U);
        for (unsigned e = 4; e < 20; ++e)
            sizes.SetValue(e - 4U, (uint64_t(seq) << 32) | (direct(d, s, e) ? sizeWord(side, e) : 0U));
        txRecord(m, peers, d, request(s), sizes, 16U);
        asked |= 1U << side;
#ifdef DEEPEP_MEGAMOE_TIMER
        m.tick(14300U + (d & 15U), side);
#endif
    }
    // A later WQE cannot certify an earlier one. At most one probe per pending
    // phase per lane in a turn. Append a contiguous prefix only after every
    // individual nonempty WQE is locally certified. No repeated TopK lookup.
    __aicore__ inline void ahead()
    {
        if (asked & 2U)
            return;
        unsigned done = 0;
        for (unsigned q = 0; q < 8; ++q) {
            unsigned k = classified[q], lo = bs * q / 8U, sz = bs * (q + 1) / 8U - lo, limit = cursor[q];
            while (k < 5U) {
                unsigned end = tail(m, home, k, q, lo, limit, sz, seq);
                if (end > sz)
                    break;
                limit = end;
                ++k;
            }
            if (k > classified[q]) {
                append(1, lo + cursor[q], limit - cursor[q], classified[q]);
                cursor[q] = limit;
                classified[q] = k;
            }
            done += k == 5U;
        }
        if (done == 8U)
            ask(1U);
    }
    __aicore__ inline void advance(unsigned phase)
    {
        unsigned pending = 255U;
        while (pending) {
            unsigned scan = pending;
            while (scan) {
                unsigned q = __builtin_ctz(scan);
                scan &= scan - 1;
                unsigned lo = bs * q / 8U, sz = bs * (q + 1U) / 8U - lo;
                if (classified[q] > phase) {
                    pending &= ~(1U << q);
                    continue;
                }
                if (classified[q] != phase)
                    trap();
                unsigned end = tail(m, home, phase, q, lo, cursor[q], sz, seq);
                if (end > sz)
                    continue;
                append(1U, lo + cursor[q], end - cursor[q], phase);
                classified[q] = phase + 1U;
                cursor[q] = end;
                pending &= ~(1U << q);
            }
        }
    }
    __aicore__ inline void tell(unsigned side, unsigned e)
    {
        const unsigned n = num[side * 20U + e], s = rank ^ (side << 4);
        auto rows = bucket(side, e);
        LocalTensor<uint64_t> record(TPosition::VECCALC, 24576U, 64U);
        if (n > 16U) {
            LocalTensor<uint64_t> payload(TPosition::VECCALC, 28672U, 512U);
            for (unsigned j = 0; j < n; ++j)
                payload.SetValue(j, (uint64_t(seq) << 32) | rows.GetValue(j));
            txRecord(m, peers, d, keysAt(e, s), payload, n);
        } else
            for (unsigned j = 0; j < n; ++j)
                record.SetValue(j + 1U, (uint64_t(seq) << 32) | rows.GetValue(j));
        record.SetValue(0, (uint64_t(seq) << 32) | sizeWord(side, e));
        DataSyncBarrier<MemDsbT::DDR>();
        txRecord(m, peers, d, ctrl(e, s), record, n > 16U ? 1U : n + 1U);
    }
    // RO(s0) -> SO(s0) -> RO(s1) -> SO(s1), with no DB in between.
    // 16+16 SGE worst case: two (3+3+1) BB chains and one CQE.
    unsigned localSent = 6U;
    bool verified = false;
    __aicore__ inline void checkOwner()
    {
        if (verified)
            return;
        auto id = aclshmemx_udma_qp_identity(d, 0U);
        if (!id)
            trap();
        for (unsigned i = 0; i < 16; ++i) {
            unsigned pe = (rank & 16U) | i;
            if (pe != d && pe != rank && aclshmemx_udma_qp_identity(pe, 0U) == id)
                trap();
        }
        verified = true;
    }
    __aicore__ inline void submit(unsigned e, unsigned sides)
    {
        const unsigned group = d & 15U;
        constexpr unsigned base = 49152U;
        LocalTensor<uint32_t> h(TPosition::VECCALC, base, 16U);
        LocalTensor<uint32_t> desc(TPosition::VECCALC, base + 64U, 224U);
        LocalTensor<uint32_t> meta(TPosition::VECCALC, base + 1024U, 128U);
        LocalTensor<uint32_t> scale(TPosition::VECCALC, base + 1536U, 128U);
        unsigned bb = 0;
        aclshmemx_udma_qp_context_t ctx;
        aclshmemx_udma_qp_prepare_put(ctx, reinterpret_cast<__ubuf__ uint8_t*>(h.GetPhyAddr()), HyBase(m), d, 0U);
        for (unsigned remote = 0; remote < 2U; ++remote) {
            if (!(sides & (1U << remote)))
                continue;
            const unsigned s = rank ^ (16U * remote), li = e * 32U + s, count = num[remote * 20U + e];
            const unsigned permit = rxValue(m, grant(d, remote), seq, e - 4U);
            const unsigned start = permit & 65535U;
            if ((permit >> 16) != count)
                trap();
            if (count > 16U || (start & 32768U)) {
                tell(remote, e);
                continue;
            }
            if (start < e * pitch || start + count > (e + 1U) * pitch)
                trap();
            if (!count)
                continue;
            auto index = bucket(remote, e);
            for (unsigned j = 0; j < count; j += 8U) {
                const unsigned n = count - j > 8U ? 8U : count - j, at = bb * 16U;
                for (unsigned i = 0; i < 10; ++i)
                    desc.SetValue(at + i, h.GetValue(i));
                desc.SetValue(at + 2U, (h.GetValue(2U) & 0xFFFFFFU) | (n << 24));
                uint64_t dest = (uint64_t(h.GetValue(11U)) << 32) + h.GetValue(10U) + uint64_t(start + j) * 4096U;
                desc.SetValue(at + 10U, uint32_t(dest));
                desc.SetValue(at + 11U, uint32_t(dest >> 32));
                for (unsigned a = 0; a < n; ++a) {
                    unsigned id = index.GetValue(j + a), t = (id >> 3U) & 511U;
                    auto src = (remote ? HyRx(m) : HyTx(m)) + (id >> 17U) * rowBytes;
                    const unsigned field = at + 12U + 4U * a;
                    auto va = reinterpret_cast<uint64_t>(src);
                    desc.SetValue(field, 4096U);
                    desc.SetValue(field + 1U, 0U);
                    desc.SetValue(field + 2U, uint32_t(va));
                    desc.SetValue(field + 3U, uint32_t(va >> 32));
                    GlobalTensor<uint32_t> scales;
                    scales.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(src + 4096U));
                    DataCopy(scale[(j + a) * 8U], scales, 8U);
                    meta.SetValue((j + a) * 8U + RANK_ID, s);
                    meta.SetValue((j + a) * 8U + TOKEN_ID, t);
                    meta.SetValue((j + a) * 8U + TOPK_INDEX, id & 7U);
                }
                bb += (12U + n * 4U + 15U) / 16U;
            }
            SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
            for (unsigned i = 0; i < count; ++i)
                meta.SetValue(i * 8U + 4U, scale.GetValue(i * 8U));
            meta.SetValue(125U, start);
            meta.SetValue(126U, count);
            meta.SetValue(127U, seq);
            auto* srcControl = HyCtl(m) + HM + (e * 32U + remote * 16U + group) * 512U;
            GlobalTensor<uint32_t> send;
            send.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(srcControl));
            SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID2>();
            DataCopy(send, meta, 128U);
            SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
            DataSyncBarrier<MemDsbT::DDR>();
            if (bb >= 14U)
                trap();
            const uint32_t at = bb * 16U;
            static_assert(ACLSHMEMX_UDMA_ODR_RO == 5U && ACLSHMEMX_UDMA_ODR_SO == 6U);
            desc.SetValue(at, (h.GetValue(0) & ~(7U << 16)) | (uint32_t(ACLSHMEMX_UDMA_ODR_SO) << 16));
            for (uint32_t i = 1; i < 10; ++i)
                desc.SetValue(at + i, h.GetValue(i));
            const uint64_t ctrlDst =
                ((uint64_t(h.GetValue(11)) << 32) | h.GetValue(10)) + uint64_t(HyCtl(m) - HyBase(m)) + li * 512U;
            const uint64_t ctrlSrc = reinterpret_cast<uint64_t>(srcControl);
            desc.SetValue(at + 10, uint32_t(ctrlDst));
            desc.SetValue(at + 11, uint32_t(ctrlDst >> 32));
            desc.SetValue(at + 12, 512U);
            desc.SetValue(at + 13, 0U);
            desc.SetValue(at + 14, uint32_t(ctrlSrc));
            desc.SetValue(at + 15, uint32_t(ctrlSrc >> 32));
            ++bb;
            SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID3>();
        }
        if (bb) {
            if (bb > 14U)
                trap();
            aclshmemx_udma_qp_submit_put_batch(ctx, reinterpret_cast<__ubuf__ uint8_t*>(desc.GetPhyAddr()), bb, 5U,
                                               true, bb - 1U);
        }
    }

    // No wait for a grant here. A posted SO always has its immutable
    // source control, even if the other side has yet to be classified.
    __aicore__ inline void aheadSubmit(unsigned budget)
    {
        if (rank == d || !(asked & 1U))
            return;
        for (unsigned turn = 0; turn < budget && localSent < 20U; ++turn) {
            if (!rxReady(m, grant(d, 0U) + (localSent - 4U) * 8U, seq))
                break;
            checkOwner();
            submit(localSent, 1U);
            ++localSent;
        }
    }
    __aicore__ inline void recordOutputSlots()
    {
        for (unsigned e = 0; e < 20U; ++e) {
            auto keys = bucket(0, e);
            for (unsigned j = 0; j < num[e]; ++j) {
                const unsigned idx = keys.GetValue(j) & 4095U;
                // Low 12 bits always name a valid push slot. The remaining fields
                // name a compact read descriptor, never a remotely polled flag.
                const unsigned key = (output[e] + j) | (e << 12U) | ((d & 15U) << 17U) | (j << 21U);
                WriteGmByPassDCache(word(HyMap(m), idx * 64U), (uint64_t(seq) << 32U) | key);
            }
        }
        DataSyncBarrier<MemDsbT::DDR>();
    }
    __aicore__ inline void late()
    {
        for (unsigned side = 0; side < 2; ++side) {
            const unsigned s = rank ^ (side << 4);
            if (d != rank) {
                if (side)
                    for (unsigned i = 0; i < 8; ++i)
                        if (classified[i] != 5U)
                            trap();
                ask(side);
            } else {
                for (unsigned e = 4; e < 20; ++e)
                    tell(side, e);
            }
        }
        if (rank == d)
            return;
        checkOwner();
        for (unsigned e = 4; e < 20; ++e)
            submit(e, e < localSent ? 2U : 3U);
        // Quiet is performed by the same owner below after the MTE-only burst.
    }
};
struct Consumer {
    const Params& p;
    const PeermemInfo& m;
    GM_ADDR* peers;
    GM_ADDR home;
    unsigned rank, seq, g;
    // 3 sources per consumer at most. Row reservations stay private and
    // valid until their per-source SO and metadata have been consumed.
    unsigned ranges[48]{};
    // A local atomic returns both host counts. Each reservation owns a
    // disjoint low/high interval in the first tile. Extra rows follow the
    // atomic order, in a shared pool whose allocation is fixed at seal time.
    unsigned spill[60]{}, deferred[3]{};
    __aicore__ inline unsigned reserveAndRecord(unsigned s, unsigned e, unsigned requestWord)
    {
        const unsigned n = requestWord & 65535U, dst = requestWord >> 16U;
        if (n > p.tilingData->bs)
            trap();
        unsigned pos = e * pitch, front = n;
        if (n) {
            const unsigned shift = (s >> 4U) * 16U;
            unsigned cur = unsigned(AtomicAdd(counter(home, e), int32_t(n << shift)));
            unsigned l = cur & 65535U, r = cur >> 16U, at = l + r;
            if (at + n > pitch) {
                front = at < pitch ? pitch - at : 0U;
                const unsigned bank = s / 12U;
                spill[bank * 20U + e] = (n << 16U) | at;
                deferred[bank] |= 1U << e;
                if (at <= pitch)
                    WriteGmByPassDCache(reinterpret_cast<I32>(home + more(e) + 16U), int32_t(l + (shift ? 0U : front)));
                pos |= 32768U;
            }
            if (front)
                pos += shift ? pitch - r - front : l;
        }
        if (((rank ^ s) & 16U) == 0U)
            WriteGmByPassDCache(word(HyMap(m), 262144U + (e * 16U + (s & 15U)) * 64U),
                                (uint64_t(dst) << 32U) | (front << 16U) | (pos & 32767U));
        return pos;
    }
    __aicore__ inline void publish(unsigned e)
    {
        for (unsigned k = g - 16U; k < 28U; k += 12U) {
            WriteGmByPassDCache(word(HyMap(m), 327680U + (28U * e + k) * 64U), uint64_t(seq) << 32U);
        }
        // Last MTE3 retires before any bank is reused or any row is counted.
        SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID3>();
        SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID3>();
        DataSyncBarrier<MemDsbT::DDR>();
        unsigned done = unsigned(AtomicAdd(reinterpret_cast<I32>(home + 115200U + 64U * e), int32_t(1)));
        if (done > 11U)
            trap();
        if (done != 11U)
            return;
#ifdef DEEPEP_MEGAMOE_TIMER
        m.tick(14100 + e, 0);
#endif
        DataSyncBarrier<MemDsbT::DDR>();
        unsigned both = ReadGmByPassDCache(counter(home, e));
        unsigned n = (both & 65535U) + (both >> 16);
        unsigned extra = n > pitch ? n - pitch : 0U;
        unsigned first = 0;
        if (extra) {
            first = unsigned(AtomicAdd(allocWord(home, 1U), int32_t(extra)));
            if (first + extra > 131072U)
                trap();
            unsigned l = unsigned(ReadGmByPassDCache(reinterpret_cast<I32>(home + more(e) + 16U)));
            if (l > pitch)
                trap();
            both = l | ((pitch - l) << 16U);
        }
        if (n >= pitch)
            WriteGmByPassDCache(word(home, more(e)), (uint64_t(extra) << 32U) | first);
        DataSyncBarrier<MemDsbT::DDR>();
        WriteGmByPassDCache(word(home, sealOffset(e)), (uint64_t(seq) << 32) | both);
#ifdef DEEPEP_MEGAMOE_TIMER
        m.tick(14100 + e, 1);
        m.flow(14100 + e, 2, n);
        m.flow(14100 + e, 3, g);
        m.flow(14100 + e, 4, both & 65535U);
        m.flow(14100 + e, 5, both >> 16);
#endif
    }
    __aicore__ inline void move(unsigned s, unsigned e, unsigned from, unsigned total, unsigned start, unsigned count,
                                unsigned outputStart, bool extension)
    {
        const bool remote = ((s ^ rank) & 16U) != 0;
        const unsigned sender = remote ? s ^ 16U : s;
        const unsigned bank = s / 12U;
        auto delta = (remote ? HyRx(m) : HyTx(m)) - m.rankSyncInWorldPtr;
        for (unsigned off = 0; off < count; off += 12U) {
            if (off) {
                SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID3>();
                SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID3>();
            }
            const unsigned n = count - off > 12U ? 12U : count - off;
            LocalTensor<int32_t> labels(TPosition::VECCALC, 8192U + bank * 512U, 128U);
            LocalTensor<uint8_t> rows(TPosition::VECCALC, 16384U + bank * 12U * 4352U, 12U * 4352U);
            GlobalTensor<uint8_t> actsIn, acts, sf;
            GlobalTensor<int32_t> meta;
            const unsigned keyStart = total > 16U ? keysAt(e, s) : ctrl(e, s) + 8U;
            for (unsigned i = 0; i < n; ++i) {
                const unsigned j = from + off + i, id = rxValue(m, keyStart, seq, j);
                const unsigned pos = id >> 17U, token = (id >> 3U) & 511U;
                if (((id >> 12U) & 31U) != e + 1U || token >= p.tilingData->bs || pos >= p.tilingData->bs)
                    trap();
                // The tagged local record certifies this immutable input. No peer retries.
                actsIn.SetGlobalBuffer(peers[sender] + delta + pos * rowBytes);
                DataCopy(rows[i * 4352U], actsIn, 4128U);
                labels.SetValue(i * 8U + RANK_ID, s);
                labels.SetValue(i * 8U + TOKEN_ID, token);
                labels.SetValue(i * 8U + TOPK_INDEX, id & 7U);
                if (extension)
                    labels.SetValue(i * 8U + 7U, outputStart + j);
            }
            SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID3>();
            SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID3>();
            const unsigned row = start + off;
            acts.SetGlobalBuffer(extension ? p.workspaceInfo.dispatchRevDataPtr + (row - firstRows) * 4096U
                                           : HyBase(m) + row * 4096U);
            sf.SetGlobalBuffer(p.workspaceInfo.dispatchRevScalePtr + row * 128U);
            meta.SetGlobalBuffer(reinterpret_cast<I32>(p.workspaceInfo.metaInfoPtr) + row * 8U);
            DataCopy(acts, rows, DataCopyParams{uint16_t(n), 128U, 8U, 0U});
            DataCopy(sf, rows[4096U], DataCopyParams{uint16_t(n), 1U, 135U, 3U});
            DataCopy(meta, labels, n * 8U);
        }
    }
    __aicore__ inline void copy(unsigned s, unsigned e, unsigned reserved = ~0U)
    {
        const unsigned info = rxValue(m, ctrl(e, s), seq, 0), total = info & 65535U;
        const unsigned start = reserved == ~0U ? reserveAndRecord(s, e, info) : reserved;
        unsigned n = total;
        if (start & 32768U) {
            const unsigned at = spill[s / 12U * 20U + e] & 65535U;
            n = at < pitch ? pitch - at : 0U;
        }
        if (n)
            move(s, e, 0U, total, start & 32767U, n, info >> 16U, false);
    }
    __aicore__ inline void extend()
    {
        // No shape vote. Spill traffic starts after the first-tile releases,
        // and only the contributing consumers reload the immutable descriptors.
        for (unsigned bank = 0; bank < 3U; ++bank) {
            const unsigned s = g - 16U + bank * 12U;
            for (unsigned hits = deferred[bank]; hits; hits &= hits - 1U) {
                const unsigned e = __builtin_ctz(hits), record = spill[bank * 20U + e];
                const unsigned at = record & 65535U, n = record >> 16U, skip = at < pitch ? pitch - at : 0U;
                (void)await(home, sealOffset(e), seq);
                const uint64_t interval = ReadGmByPassDCache(word(home, more(e)));
                if (at + n - pitch > uint32_t(interval >> 32U))
                    trap();
                const unsigned start = firstRows + uint32_t(interval) + (at + skip - pitch);
                unsigned out = rxValue(m, ctrl(e, s), seq, 0) >> 16U;
                move(s, e, skip, n, start, n - skip, out, true);
                SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID3>();
                SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID3>();
            }
        }
        // Each participant resets distinct local counter lines before the last
        // release. No reader can touch the extension until this generation is live.
        {
            for (unsigned e = g - 16U; e < 20U; e += 12U) {
                unsigned both = await(home, sealOffset(e), seq);
                if ((both & 65535U) + (both >> 16U) != pitch)
                    continue;
                const unsigned n = unsigned(ReadGmByPassDCache(word(home, more(e))) >> 32);
                for (unsigned j = 0; j < n; j += pitch) {
                    auto* flags = GetTokenCombineReadyCounter(p, e, j + pitch);
                    auto* q = reinterpret_cast<I32>(p.workspaceInfo.flagActivationToGmm2Ptr) +
                              (flags - GetTokenCombineReadyCounter(p, 0, 0));
                    for (unsigned k = 0; k < 16U; ++k) {
                        WriteGmByPassDCache(flags + k, int32_t(0));
                        WriteGmByPassDCache(q + k, int32_t(0));
                    }
                }
            }
        }
        DataSyncBarrier<MemDsbT::DDR>();
        if (unsigned(AtomicAdd(allocWord(home, 2U), int32_t(1))) == 11U) {
            DataSyncBarrier<MemDsbT::DDR>();
            WriteGmByPassDCache(word(home, 60416U),
                                (uint64_t(seq) << 32U) | uint32_t(ReadGmByPassDCache(allocWord(home, 1U))));
        }
    }
    __aicore__ inline unsigned mask()
    {
        unsigned pending = 0;
        for (unsigned s = g - 16U; s < 32U; s += 12U)
            pending |= 1U << s;
        return pending;
    }
    __aicore__ inline void early(unsigned e)
    {
        unsigned pending = mask();
        while (pending) {
            unsigned scan = pending;
            while (scan) {
                unsigned s = __builtin_ctz(scan);
                scan &= scan - 1;
                if (!rxReady(m, ctrl(e, s), seq))
                    continue;
                copy(s, e);
                pending &= ~(1U << s);
            }
            if (requests && pending && !(++round & 7U))
                grantOne();
        }
        publish(e);
        if (requests)
            grantOne();
    }
    unsigned requests = 0U, round = 0U;
    __aicore__ inline void grantOne()
    {
        if (!requests)
            return;
        // One useful request per turn, at most three sources inspected. A
        // partial 128B transfer is skipped; no consumer stalls for a peer.
        unsigned todo = requests;
        while (todo) {
            unsigned s = __builtin_ctz(todo);
            todo &= todo - 1U;
            if ((rank & 15U) == (s & 15U)) {
                requests &= ~(1U << s);
                continue;
            }
            if (!rxReady(m, request(s), seq))
                continue;
            LocalTensor<uint64_t> in(TPosition::VECCALC, 512U, 16U), reply(TPosition::VECCALC, 1024U, 16U);
            GlobalTensor<uint64_t> src;
            src.SetGlobalBuffer(word(HyCtl(m), request(s)));
            SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID1>();
            DataCopy(in, src, 16U);
            SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID1>();
            bool valid = true;
            for (unsigned i = 0; i < 16; ++i)
                valid &= uint32_t(in.GetValue(i) >> 32) == seq;
            if (!valid)
                continue;
            for (unsigned e = 4; e < 20; ++e) {
                const unsigned info = unsigned(in.GetValue(e - 4U)), n = info & 65535U;
                if (!direct(rank, s, e) && n)
                    trap();
                unsigned r = (direct(rank, s, e) ? reserveAndRecord(s, e, info) : e * pitch) | (n << 16);
                ranges[(s / 12U) * 16U + e - 4U] = r;
                reply.SetValue(e - 4U, (uint64_t(seq) << 32) | r);
            }
            unsigned side = (s ^ rank) >> 4U;
            txRecord(m, peers, s ^ (side << 4U), grant(rank, side), reply, 16U);
            requests &= ~(1U << s);
#ifdef DEEPEP_MEGAMOE_TIMER
            m.tick(14320U + s, 0);
            m.flow(14320U + s, 1, g);
#endif
            return;
        }
    }
    __aicore__ inline void allocate()
    {
        while (requests)
            grantOne();
    }
    __aicore__ inline bool complete(unsigned s, unsigned e)
    {
        if (!direct(rank, s, e)) {
            if (!rxReady(m, ctrl(e, s), seq))
                return false;
            copy(s, e);
            return true;
        }
        const unsigned r = ranges[(s / 12U) * 16U + e - 4U], n = r >> 16U, start = r & 65535U;
        if (!n)
            return true;
        if (n > 16U || (start & 32768U)) {
            if (!rxReady(m, ctrl(e, s), seq))
                return false;
            copy(s, e, start);
            return true;
        }
        auto src = HyCtl(m) + ctrl(e, s);
        if (ReadGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(src + 508U)) != seq)
            return false;
        DataSyncBarrier<MemDsbT::DDR>();
        LocalTensor<uint32_t> record(TPosition::VECCALC, 2048U, 128U), scales(TPosition::VECCALC, 2560U, 128U);
        GlobalTensor<uint32_t> in, meta, sf;
        in.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(src));
        DataCopy(record, in, 128U);
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
        if (record.GetValue(127U) != seq || record.GetValue(125U) != start || record.GetValue(126U) != n)
            trap();
        meta.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p.workspaceInfo.metaInfoPtr + start * 32U));
        sf.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p.workspaceInfo.dispatchRevScalePtr + start * 128U));
        for (unsigned j = 0; j < n; ++j)
            scales.SetValue(j * 8U, record.GetValue(j * 8U + 4U));
        SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID2>();
        DataCopy(meta, record, n * 8U);
        DataCopy(sf, scales, DataCopyParams{uint16_t(n), 1U, 0U, 3U});
        SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
        SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID2>();
        return true;
    }
    __aicore__ inline void finish()
    {
        for (unsigned e = 4; e < 20; ++e) {
            unsigned pending = mask();
            while (pending) {
                unsigned scan = pending;
                while (scan) {
                    unsigned s = __builtin_ctz(scan);
                    scan &= scan - 1;
                    if (complete(s, e))
                        pending &= ~(1U << s);
                }
            }
            publish(e);
        }
    }
};

// Recover the original return QP partition and mask from the already-local
// RoCE packet. Weight and mask ownership is identical to the baseline.
__aicore__ inline void returns(const Params& p, HierarchicalCombineProgress& prog, unsigned rank, unsigned g)
{
    const auto& m = p.peermemInfo;
    const unsigned seq = p.tilingData->hierarchicalSequence, bs = p.tilingData->bs, base = g % 4U;
    const unsigned capacity0 = bs * (base + 1U) / 8U - bs * base / 8U;
    // Striping changes only the owner of each token in the local return list.
    // The send QP is still the physical owner's own lane, not either input QP.
    for (unsigned half = 0; half < 2; ++half) {
        const unsigned q = base + 4U * half, lo = bs * q / 8U, width = bs * (q + 1) / 8U - lo;
        const unsigned step = 7, part = (g / 4U + 7U - (half * capacity0) % 7U) % 7U;
        unsigned end = await(HeadBase(m, rank), 90112U + (32U + q) * 512U, seq);
        if (end > width)
            trap();
        for (unsigned j = part; j < end; j += step) {
            const unsigned phys = lo + j;
            auto src = HyRx(m) + phys * rowBytes;
            while (ReadGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(src + 4604U)) != seq) {
            }
            DataSyncBarrier<MemDsbT::DDR>();
            LocalTensor<uint32_t> hdr(TPosition::VECCALC, 0U, 24U);
            GlobalTensor<uint32_t> info, weights;
            info.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(src + 4224U));
            DataCopy(hdr, info, 24U);
            SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID1>();
            const unsigned identity = hdr.GetValue(16), token = identity & 511U, source = (identity >> 9) & 31U,
                           mask = hdr.GetValue(20) & 255U;
            if (token >= bs || source != (rank ^ 16U) || (identity >> 14) != phys || hdr.GetValue(23) != seq || !mask ||
                prog.owned >= prog.capacity)
                trap();
            prog.tokens[prog.owned++] = token;
            prog.pendingTopkMasks[token] = mask;
            prog.expectedRows += CombineMaskCount(mask);
            weights.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(
                m.railTopkIdsRecvPtr + (source / 16U) * CalcRailTopkIdsSlotBytes(p.tilingData) -
                HierarchicalMetadataPrefixBytes(p.tilingData)));
            SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID1>();
            DataCopy(weights[token * 8U], hdr[8U], 8U);
            SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID1>();
            SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID1>();
        }
    }
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::DDR>();
    prog.initialized = true;
}
#ifdef DEEPEP_MEGAMOE_TIMER
#define PACKTAIL_MARK(i) m.tick(14000U + g, i)
#else
#define PACKTAIL_MARK(i) ((void)0)
#endif
template <typename Send>
__aicore__ inline void run(const Params& p, const MoeStageCommonConfig& c, unsigned g, GM_ADDR* peers,
                           HierarchicalCombineProgress& prog, const BlockWorkspaceContext& workspace, Send& send)
{
    const auto& m = p.peermemInfo;
    unsigned rank = c.rankId, seq = p.tilingData->hierarchicalSequence;
    auto home = HeadBase(m, rank);
    PACKTAIL_MARK(0);
    if (g < 16U) {
        unsigned d = (rank & 16U) | g;
        Producer tx{p, m, peers, home, rank, d, seq, c.tokenNum};
        for (unsigned q = 0; q < 8; ++q)
            (void)await(home, 49152U + q * 64U, seq);
        tx.append(0, 0, c.tokenNum, 0);
        tx.allocateOutput();
        PACKTAIL_MARK(1);
        tx.tell(0, 0);
        PACKTAIL_MARK(2);
        tx.ask(0U);
        tx.advance(0);
        PACKTAIL_MARK(3);
        tx.tell(1, 0);
        PACKTAIL_MARK(4);
        tx.aheadSubmit(2U);
        unsigned inform = 4U;
        for (unsigned e = 1; e < 4; ++e) {
            tx.tell(0, e);
            tx.advance(e);
            tx.tell(1, e);
            if (e < 3U) {
                tx.aheadSubmit(6U);
            }
            if (d != rank)
                while (inform < 4U + ((6U - 4U) * e + 2U) / 3U)
                    tx.tell(0U, inform++);
        }
        if (d != rank && inform != 6U)
            trap();
        tx.advance(4);
        PACKTAIL_MARK(5);
#ifdef DEEPEP_MEGAMOE_TIMER
        m.flow(14300 + g, 2, tx.localSent - 6U);
#endif
        tx.late();
        // Before a return can reuse any low-UB bytes. All outstanding URMA
        // descriptors refer to registered GM, not the local routing buckets.
        tx.recordOutputSlots();
        // No Wait/Prepare/Publish is outstanding. All RO/SO were published.
        (void)await(home, 55040U, seq);
        PipeBarrier<PIPE_ALL>();
#ifdef DEEPEP_MEGAMOE_TIMER
        m.tick(15360U + g, 0);
#endif
        send(g);
#ifdef DEEPEP_MEGAMOE_TIMER
        m.tick(15360U + g, 1);
#endif
        if (rank != d)
            aclshmemx_udma_qp_quiet(int(d), 0U);
        PACKTAIL_MARK(6);
    } else {
        Consumer rx{p, m, peers, home, rank, seq, g};
        (void)await(home, 55040U, seq);
        PACKTAIL_MARK(1);
        for (unsigned k = g - 16U; k < 28U; k += 12U)
            WriteGmByPassDCache(word(HyMap(m), 409600U + k * 64U), uint64_t(seq) << 32U);
        DataSyncBarrier<MemDsbT::DDR>();
        rx.requests = rx.mask();
        rx.early(0U);
        PACKTAIL_MARK(2);
        for (unsigned e = 1; e < 4; ++e)
            rx.early(e);
        PACKTAIL_MARK(3);
        rx.allocate();
        PACKTAIL_MARK(4);
        rx.finish();
        rx.extend();
        PACKTAIL_MARK(5);
        PipeBarrier<PIPE_ALL>();
        PACKTAIL_MARK(6);
    }
    PipeBarrier<PIPE_ALL>();
    returns(p, prog, rank, g);
    if (workspace.shared)
        trap();
    auto* counts = reinterpret_cast<I32>(p.workspaceInfo.expertRevTokenNumsPtr) +
                   GetExpertCountWorkspaceOffset(workspace, 20U, 0U, true);
    for (unsigned e = 0; e < 20; ++e) {
        unsigned both = await(home, sealOffset(e), seq);
        unsigned count = (both & 65535U) + (both >> 16);
        if (count == pitch)
            count += unsigned(ReadGmByPassDCache(word(home, more(e))) >> 32U);
        WriteGmByPassDCache(counts + e, int32_t(count));
    }
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::DDR>();
    PACKTAIL_MARK(7);
}
#undef PACKTAIL_MARK

} // namespace PackTailDispatch

} // namespace MegaMoeImpl
