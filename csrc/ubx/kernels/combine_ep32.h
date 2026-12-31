#pragma once

#include <kernel_operator.h>
#include <shmem.h>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <simt_api/device_warp_functions.h>
#include <ubx/kernels/combine_ep32_codec.h>
#include <ubx/kernels/dispatch_server_dedup_magic.h>
#include <ubx/kernels/ll_transport.h>

namespace UbxCombine::Ep32 {
using namespace AscendC;
namespace wire = deep_ep::ep32_roce;
using L = wire::ReduceLayout;

// Each scatter core works on disjoint contiguous expert rows. Issue
// remote-node members first to start the return path as soon as possible.
__simt_vf__ __launch_bounds__(256) inline void ScatterJobs(__ubuf__ const int32_t* triples, __ubuf__ uint32_t* jobs,
                                                           uint32_t rank, uint32_t phase, uint32_t a, uint32_t b,
                                                           uint32_t c, uint32_t d, uint32_t strips)
{
    const uint32_t i = threadIdx.x;
    const uint32_t strip = (i & 128U) ? ((i & 64U) ? d : c) : ((i & 64U) ? b : a);
    const uint32_t n = strip & 255U, lane = i & 63U;
    const uint32_t offset = lane + ((n * phase) >> 3U);
    const uint32_t row = offset < n ? offset : offset - n;
    const uint32_t pos = ((i & ~63U) + row) * 3U;
    const uint32_t owner = lane < n ? uint32_t(triples[pos]) : rank;
    const uint32_t token = lane < n ? uint32_t(triples[pos + 1U]) : 0U;
    const uint32_t far = asc_ballot(((owner ^ rank) & 16U) != 0U);
    const uint32_t warp = i / 32U, bit = i & 31U;
    auto* masks = jobs + 256U;
    // Each warp writes one word per wave. The three ballots split the
    // remote set by source token without sorting or moving any payload.
    if (strips == 4U) {
        const uint32_t lo = asc_ballot((token & 64U) != 0U);
        const uint32_t mid = asc_ballot((token & 128U) != 0U);
        const uint32_t hi = asc_ballot((token & 256U) != 0U);
        if (bit < 8U)
            masks[bit * 8U + warp] =
                far & ((bit & 1U) ? lo : ~lo) & ((bit & 2U) ? mid : ~mid) & ((bit & 4U) ? hi : ~hi);
    } else if (!bit) {
        masks[warp] = far;
    }
    if (!bit) {
        const uint32_t left = n > lane ? n - lane : 0U;
        const uint32_t valid = left >= 32U ? ~0U : (1U << left) - 1U;
        masks[(strips == 4U ? 64U : 2U) + warp] = valid & ~far;
    }
    if (lane < n)
        jobs[i] = (((strip >> 8U) + row) << 17U) | ((owner & 7U) << 14U) | (((rank ^ owner) >> 3U) << 12U) |
                  (token << 3U) | uint32_t(triples[pos + 2U]);
}

template <uint32_t Experts, uint32_t UbBytes, uint32_t Hidden, uint32_t Offset>
class PairedReduce {
    static constexpr uint32_t slots = 3U;
    static constexpr uint32_t columns = Hidden - Offset < 4096U ? Hidden - Offset : 4096U;
    static constexpr uint32_t stride = Hidden * 2U;
    static constexpr uint32_t h = WaveCodec::Row::elements, rawBytes = h * 2U;
    static constexpr uint32_t rawFrames = WaveCodec::rawFrames;

    static_assert(columns <= h && columns % 32U == 0U);
    const __gm__ UbxTransport::Args* args_;
    uint32_t rank_, epoch_, issued_ = 0U;
    uint64_t bank_;
    GM_ADDR expert_;
    GM_ADDR output_;
    GM_ADDR folds_;
    GM_ADDR triples_;
    GM_ADDR counts_;
    uint32_t capacity_, lengths_[4] = {};
    LocalTensor<uint8_t> ub_, scratch_;
    LocalTensor<uint32_t> status_;

    template <HardEvent E>
    __aicore__ inline void Fence()
    {
        UbxTransport::Sync<E>(0U);
    }

    __aicore__ inline GlobalTensor<uint8_t> Gm(uint32_t peer, uint64_t off)
    {
        return UbxTransport::Tensor(args_->peerMems[peer] + bank_ + off, true);
    }
    // Poll control lines uncached. Payload is immutable once its tag is visible.
    __aicore__ inline GlobalTensor<uint8_t> Payload(uint32_t peer, uint64_t off)
    {
        return UbxTransport::Tensor(args_->peerMems[peer] + bank_ + off);
    }
    __aicore__ inline __ubuf__ uint8_t* Ptr(LocalTensor<uint8_t> x)
    {
        return reinterpret_cast<__ubuf__ uint8_t*>(x.GetPhyAddr());
    }
    __aicore__ inline LocalTensor<uint32_t> Format(uint32_t s)
    {
        return status_[8U * (s + 1U)];
    }
    __aicore__ inline uint32_t ExpertRows()
    {
        auto count = status_.template ReinterpretCast<int32_t>();
        GlobalTensor<int32_t> prefix;
        prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts_));
        DataCopyPad(count, prefix[Experts - 1U], {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
        // Start the existing source metadata DMA alongside the row count.
        DataCopy(status_[8U].template ReinterpretCast<uint8_t>(), UbxTransport::Tensor(folds_), wire::foldHeaderBytes);
        Fence<HardEvent::MTE2_S>();
        for (uint32_t role = 0; role < 4U; ++role) lengths_[role] = status_.GetValue(8U + role * 8U) - 1U;
        return uint32_t(count.GetValue(0));
    }
    __aicore__ inline bool Single(uint32_t mask)
    {
        return mask && !(mask & (mask - 1U));
    }
    __aicore__ __attribute__((noinline)) void PostReturn(uint32_t slot, uint32_t bytes)
    {
        const uint32_t off = slot * L::returnStride;
        const uint32_t peer = rank_ ^ 16U;
        auto* src = args_->peerMems[rank_] + bank_ + L::tx + slot * L::txStride;
        auto* dst = UbxTransport::RemoteAddress(args_, peer, bank_ + L::rx + off);
        auto* work = Ptr(scratch_[issued_]);
        issued_ += 128U;
        // HNS 1825, SHMEM b41a8fa5. The public PUT builds its WQE in
        // independent UB, copies it to the SQ with MTE3, then waits for
        // MTE3 before ringing the doorbell. Order the two transfers on
        // that pipe without stalling Scalar before WQE construction.
        PipeBarrier<PIPE_MTE3>();
        aclshmemx_roce_qp_put_nbi(dst, src, work, bytes, peer, GetBlockIdx(), 7U);
    }

    // The same frame format is used for member traffic, inter-group
    // partials and inter-node returns. Slots are indexed by source token.
    static constexpr uint32_t packetPitch = 10368U;
    static_assert(WaveCodec::body + WaveCodec::Row::width + 512U + 32U <= packetPitch);
    static constexpr uint32_t probeBase = 60416U, pagePitch = 2688U;
    // Scatter pages are retired before the first local FP32 accumulator.
    // The two working sets share the upper arena, keeping the per-QP
    // control area and all live input/output frames disjoint.
    static constexpr uint32_t planBase = 65792U, planSpan = 2048U;
    static constexpr uint32_t pendingBase = 69888U, sqBase = 70144U;
    static constexpr uint32_t statusBase = 72192U, sumBase = 73728U;
    static constexpr uint32_t sumBytes = 4U * h;
    static constexpr uint32_t arenaBytes = UbBytes < 240U * 1024U ? UbBytes : 240U * 1024U;
    static constexpr uint32_t kept = (arenaBytes - sumBase) / sumBytes;
    static_assert(kept >= 2U && pendingBase + 32U * 4U <= sqBase && statusBase + 256U <= sumBase);
    static constexpr uint32_t halfBit = 256U, peerBit = 512U;
    static constexpr uint64_t partialBase = L::member;
    static_assert(probeBase + 2U * pagePitch <= planBase && planBase + planSpan * 2 <= pendingBase);
    static constexpr uint32_t listMax = 32U;
    static_assert(listMax * 64U <= planSpan && planBase + 2U * planSpan <= pendingBase);
    static_assert(5U * packetPitch + rawBytes <= probeBase && 16U * 128U <= statusBase - sqBase);
    uint32_t outputTurn_ = 0U, outputLive_ = 0U, readTurn_ = 0U, readLive_ = 0U;
    __aicore__ inline LocalTensor<uint8_t> WireSlot(uint32_t slot)
    {
        return ub_[slot * packetPitch];
    }
    __aicore__ inline uint32_t WireLength(uint32_t s)
    {
        WaitFlag<HardEvent::V_S>(s + 1U);
        const uint32_t n = Format(s).GetValue(0);
        return n;
    }
    __aicore__ inline void WireEncode(LocalTensor<uint8_t> src, LocalTensor<uint8_t> packet, uint32_t s)
    {
        WaveCodec::Encode(Ptr(src), Ptr(packet), reinterpret_cast<__ubuf__ uint32_t*>(Format(s).GetPhyAddr()), epoch_);
        SetFlag<HardEvent::V_S>(s + 1U);
        SetFlag<HardEvent::V_MTE3>(s + 1U);
    }
    __aicore__ inline void PadInput(LocalTensor<uint8_t> src)
    {
        if constexpr (columns < h) {
            Duplicate(src.template ReinterpretCast<uint16_t>()[columns], uint16_t(0), h - columns);
            PipeBarrier<PIPE_V>();
        }
    }
    template <bool Raw>
    __aicore__ inline void SendWireRow(uint32_t job, uint32_t s)
    {
        const uint32_t peer = (rank_ & ~7U) | (job >> 14U);
        const uint32_t bytes = 512U * (Raw ? rawFrames : WireLength(s));
        WaitFlag<HardEvent::V_MTE3>(s + 1U);
        DataCopy(Gm(peer, L::frames + uint64_t(job & 16383U) * L::frameStride), WireSlot(s), bytes);
        if constexpr (Raw)
            SetFlag<HardEvent::MTE3_MTE2>(s);
        else
            SetFlag<HardEvent::MTE3_V>(s);
    }
    static constexpr uint32_t tileRows = 64U;
    static constexpr uint32_t pageRows = 4U * tileRows;
    static constexpr uint32_t workBase = sumBase + 2U * pageRows * 12U;
    static_assert(workBase + (pageRows + 9U * 8U) * 4U <= arenaBytes);

    __aicore__ inline void ReadSlice(uint32_t start, uint32_t n, uint32_t segment)
    {
        DataCopyPad(ub_[sumBase + segment * tileRows * 12U], UbxTransport::Tensor(triples_ + 12U * start),
                    DataCopyExtParams{1U, n * 12U, 0U, 0U, 0U}, DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
    }
    struct Page {
        uint32_t strip[4];
        uint32_t count;
    };
    __aicore__ inline void ReadPage(Page& p, uint32_t start, uint32_t n, uint32_t worker, uint32_t team, uint32_t page)
    {
        p.count = n > team * tileRows ? 4U : 1U;
        for (uint32_t j = 0U; j < p.count; ++j) {
            const auto span = wire::ScatterStrip(n, worker, team, j, p.count);
            const uint32_t rows = span.end - span.begin;
            p.strip[j] = (span.begin << 8U) | rows;
            if (rows) ReadSlice(start + span.begin, rows, page * 4U + j);
        }
    }
    template <bool Raw>
    __aicore__ inline void EncodeNext(LocalTensor<uint32_t> targets, uint32_t& encoded, uint32_t& sent)
    {
        const uint32_t s = encoded % slots;
        if constexpr (Raw) {
            WaitFlag<HardEvent::MTE2_V>(s);
            PadInput(WireSlot(s));
            WaveCodec::StampRaw(Ptr(WireSlot(s)), epoch_);
            SetFlag<HardEvent::V_MTE3>(s + 1U);
            SendWireRow<true>(targets.GetValue(s), s);
            ++encoded;
            ++sent;
        } else {
            if (encoded >= slots) WaitFlag<HardEvent::MTE3_V>(s);
            WaitFlag<HardEvent::MTE2_V>(s);
            PadInput(WireSlot(slots + s));
            WireEncode(WireSlot(slots + s), WireSlot(s), s);
            SetFlag<HardEvent::V_MTE2>(s);
            ++encoded;
            if (encoded - sent >= 2U) {
                SendWireRow<false>(targets.GetValue(sent % slots), sent % slots);
                ++sent;
            }
        }
    }
    __aicore__ inline uint32_t RowTarget(LocalTensor<int32_t> rows, uint32_t i, uint32_t src)
    {
        return ((src & 7U) << 14U) |
               L::Slot(wire::Role(rank_, src), rows.GetValue(3U * i + 1U), rows.GetValue(3U * i + 2U));
    }
    template <bool Raw>
    __aicore__ inline void SendOneRow(uint32_t row)
    {
        // The input address is known before the route arrives. Queue both
        // reads and start the codec before resolving the target on Scalar.
        ReadSlice(row, 1U, 0U);
        SetFlag<HardEvent::MTE2_S>(0U);
        DataCopy(WireSlot(Raw ? 0U : slots), UbxTransport::Tensor(expert_ + uint64_t(row) * stride), columns * 2U);
        Fence<HardEvent::MTE2_V>();
        if constexpr (Raw) {
            PadInput(WireSlot(0U));
            WaveCodec::StampRaw(Ptr(WireSlot(0U)), epoch_);
            SetFlag<HardEvent::V_MTE3>(1U);
        } else {
            PadInput(WireSlot(slots));
            WireEncode(WireSlot(slots), WireSlot(0U), 0U);
        }
        WaitFlag<HardEvent::MTE2_S>(0U);
        auto table = ub_[sumBase].template ReinterpretCast<int32_t>();
        SendWireRow<Raw>(RowTarget(table, 0U, table.GetValue(0U)), 0U);
        if constexpr (Raw)
            WaitFlag<HardEvent::MTE3_MTE2>(0U);
        else
            WaitFlag<HardEvent::MTE3_V>(0U);
    }
    template <bool Raw>
    __aicore__ inline void WireScatter(uint32_t rows, uint32_t worker, uint32_t team)
    {
        const auto first = wire::Producer(rows, worker, team);
        if (first.begin == first.end) return;
        if (first.end == first.begin + 1U) {
            SendOneRow<Raw>(first.begin);
            return;
        }
        const uint32_t span = team * pageRows;
        Page page{};
        ReadPage(page, 0U, rows < span ? rows : span, worker, team, 0U);
        auto jobs = ub_[workBase].template ReinterpretCast<uint32_t>();
        auto masks = jobs[pageRows].template ReinterpretCast<uint64_t>();
        auto targets = status_[32U];
        uint32_t launched = 0U, packed = 0U, sent = 0U;
        for (uint32_t start = 0U, bank = 0U; start < rows; start += span, bank ^= 1U) {
            auto table = ub_[sumBase + bank * pageRows * 12U].template ReinterpretCast<int32_t>();
            const uint32_t strips = page.count;
            // The encoder can have an input in flight on any of events 0..2.
            UbxTransport::Sync<HardEvent::MTE2_V>(slots);
            asc_vf_call<ScatterJobs>(
                dim3(tileRows * strips), reinterpret_cast<__ubuf__ const int32_t*>(table.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(jobs.GetPhyAddr()), rank_, (worker + rank_) & 7U, page.strip[0],
                page.strip[1], page.strip[2], page.strip[3], strips);
            if (start + span < rows) {
                const uint32_t next = rows - start - span;
                ReadPage(page, start + span, next < span ? next : span, worker, team, bank ^ 1U);
            }
            Fence<HardEvent::V_S>();
            // One 64-bit word per strip. Waves only select issue order.
            // The input, codec and send slots stay live across boundaries.
            const uint32_t words = strips == 4U ? 9U * 4U : 2U;
            for (uint32_t w = 0U; w < words; ++w) {
                const uint32_t firstJob = (w & (strips - 1U)) * tileRows;
                for (uint64_t bits = masks.GetValue(w); bits; bits &= bits - 1U) {
                    const uint32_t entry = jobs.GetValue(firstJob + __builtin_ctzll(bits));
                    const uint32_t row = entry >> 17U, job = entry & 0x1ffffU;
                    const uint32_t s = launched % slots;
                    if (launched >= slots) {
                        if constexpr (Raw)
                            WaitFlag<HardEvent::MTE3_MTE2>(s);
                        else
                            WaitFlag<HardEvent::V_MTE2>(s);
                    }
                    DataCopy(WireSlot(Raw ? s : slots + s),
                             UbxTransport::Tensor(expert_ + uint64_t(start + row) * stride), columns * 2U);
                    SetFlag<HardEvent::MTE2_V>(s);
                    targets.SetValue(s, job);
                    ++launched;
                    if (launched - packed >= 2U) EncodeNext<Raw>(targets, packed, sent);
                }
            }
        }
        if (launched != packed) EncodeNext<Raw>(targets, packed, sent);
        if constexpr (!Raw) {
            if (sent != packed) SendWireRow<false>(targets.GetValue(sent % slots), sent % slots);
        }
        for (uint32_t s = 0U; s < slots && s < packed; ++s) {
            if constexpr (Raw)
                WaitFlag<HardEvent::MTE3_MTE2>(s);
            else {
                WaitFlag<HardEvent::V_MTE2>(s);
                WaitFlag<HardEvent::MTE3_V>(s);
            }
        }
    }
    // Rows separated by 64 tokens have the same fold lane. Gather just
    // our task rows into aligned 64-byte records, interleaving the lanes.
    __aicore__ inline LocalTensor<uint32_t> PlanRow(uint32_t role, uint32_t index)
    {
        return ub_[planBase + (role & 1U) * planSpan + index * 64U].template ReinterpretCast<uint32_t>();
    }
    __aicore__ inline void QueuePlan(uint32_t role, uint32_t begin, uint32_t end, uint32_t step)
    {
        const uint32_t n = lengths_[role];
        const bool strided = n > 32U && !(64U % step);
        const uint32_t period = strided ? 64U / step : listMax;
        for (uint32_t i = 0U; i < period && begin + i * step < end; ++i) {
            const uint32_t t = begin + i * step;
            const uint32_t blocks = strided ? (end - t + 63U) / 64U : 1U;
            const uint32_t offset = wire::FoldRow(capacity_, role, n, t);
            auto dst = PlanRow(role, i).template ReinterpretCast<uint8_t>();
            DataCopyPad(dst, UbxTransport::Tensor(folds_ + offset),
                        DataCopyExtParams{uint16_t(blocks), 40U, 280U, 2U * (period - 1U), 0U},
                        DataCopyPadExtParams<uint8_t>{false, 0U, 0U, 0U});
        }
    }
    __aicore__ inline uint32_t Dependencies(uint32_t map, uint32_t role)
    {
        const uint32_t local = map >> (8U * role);
        if (role & 1U) return local & 255U;
        return (local & 255U) | ((local & 65280U) ? halfBit : 0U) | (!role && (map >> 16U) ? peerBit : 0U);
    }
    __aicore__ inline uint64_t Inbox(uint32_t role, uint32_t t, uint32_t k)
    {
        if (k < 8U) return L::frames + uint64_t(L::Slot(role, t, k)) * L::frameStride;
        if (k == 8U) return partialBase + uint64_t((role >> 1U) * L::rows + t) * L::frameStride;
        return L::rx + uint64_t(t) * L::returnStride;
    }
    __aicore__ inline LocalTensor<uint64_t> FlagPage(uint32_t page)
    {
        return ub_[probeBase + page * pagePitch].template ReinterpretCast<uint64_t>();
    }
    __aicore__ inline void ProbeWire(uint32_t task, uint32_t page)
    {
        const uint32_t t = task & 511U, role = (task >> 9U) & 3U;
        const auto flags = FlagPage(page);
        // Pack just the requested K slots in ascending order. Each produces
        // one 32-bit bitmap even when fewer than 32 frames are present.
        uint32_t used = 0U;
        for (uint32_t bits = (task >> 11U) & 1023U; bits; bits &= bits - 1U) {
            const uint32_t k = __builtin_ctz(bits);
            GlobalTensor<uint64_t> in;
            in.SetGlobalBuffer(
                reinterpret_cast<__gm__ uint64_t*>(args_->peerMems[rank_] + bank_ + Inbox(role, t, k) + 504U));
            in.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad<uint64_t, PaddingMode::Compact>(flags[used], in,
                                                        DataCopyExtParams{uint16_t(rawFrames), 8U, 504U, 0U, 0U},
                                                        DataCopyPadExtParams<uint64_t>{false, 0U, 0U, 0U});
            used += 32U;
        }
        // Compare this page before the scalar consumer reaches it. Each
        // page owns a separate bitmap and completion event.
        SetFlag<HardEvent::MTE2_V>(page + 4U);
        WaitFlag<HardEvent::MTE2_V>(page + 4U);
        auto matches = ub_[probeBase + page * pagePitch + 2560U];
        Compares(matches, flags, (uint64_t(~epoch_) << 32U) | epoch_, CMPMODE::EQ, used);
        SetFlag<HardEvent::V_S>(page + 4U);
    }
    __aicore__ inline uint32_t WireReady(uint32_t task, uint32_t page, uint32_t& sizes, uint32_t& high)
    {
        const uint32_t remaining = (task >> 11U) & 1023U;
        auto flags = FlagPage(page);
        auto matches = ub_[probeBase + page * pagePitch + 2560U];
        WaitFlag<HardEvent::V_S>(page + 4U);
        uint32_t ready = 0U, index = 0U;
        for (uint32_t bits = remaining; bits; bits &= bits - 1U) {
            const uint32_t k = __builtin_ctz(bits);
            const uint64_t word = flags.GetValue(32U * index);
            const uint32_t n = uint32_t(word >> 32U) ^ ~epoch_;
            if (uint32_t(word) != epoch_ || n < WaveCodec::firstFrame || n > rawFrames) break;
            const uint32_t seen = matches.template ReinterpretCast<uint32_t>().GetValue(index++);
            const uint32_t mask = (1U << n) - 2U;
            if ((seen & mask) != mask) break;
            ready |= 1U << k;
            if (k < 6U)
                sizes |= n << (k * 5U);
            else
                high |= n << ((k - 6U) * 5U);
        }
        return ready;
    }
    __aicore__ inline uint32_t WireSize(uint32_t k, uint32_t lo, uint32_t hi)
    {
        return (k < 6U ? lo >> (5U * k) : hi >> (5U * (k - 6U))) & 31U;
    }
    __aicore__ inline void ReadWire(uint32_t role, uint32_t t, uint32_t k, uint32_t n, uint32_t s)
    {
        if (readLive_ & (1U << s)) WaitFlag<HardEvent::V_MTE2>(s);
        DataCopy(WireSlot(s), Payload(rank_, Inbox(role, t, k)), n * 512U);
        SetFlag<HardEvent::MTE2_V>(s);
        readLive_ |= 1U << s;
    }
    __aicore__ inline void ReadContribution(uint32_t role, uint32_t token, uint32_t bits, uint32_t low, uint32_t high,
                                            uint32_t seq)
    {
        const uint32_t k = __builtin_ctz(bits);
        ReadWire(role, token, k, WireSize(k, low, high), seq % 3U);
    }
    __aicore__ inline void RetirePacket(uint32_t slot)
    {
        if (outputLive_ & (1U << slot)) WaitFlag<HardEvent::MTE3_V>(slot + 3U);
    }
    __aicore__ inline void CompletePacket(uint32_t slot)
    {
        SetFlag<HardEvent::MTE3_V>(slot + 3U);
        outputLive_ |= 1U << slot;
        outputTurn_ ^= 1U;
    }
    uint32_t pendingReturn_ = 0U;
    __aicore__ inline void IssueReturn()
    {
        const uint32_t t = pendingReturn_ >> 8U;
        PostReturn(t, (pendingReturn_ & 255U) * 512U);
        pendingReturn_ = 0U;
    }
    __aicore__ inline void Deliver(uint32_t role, uint32_t t, uint32_t n)
    {
        const uint32_t bytes = n * 512U;
        auto packet = WireSlot(3U + outputTurn_);
        if (role == 2U) {
            DataCopy(Payload(rank_, L::tx + uint64_t(t) * L::txStride), packet, bytes);
            CompletePacket(outputTurn_);
            pendingReturn_ = (t << 8U) | n;
            if (!issued_) IssueReturn();
        } else {
            DataCopy(Gm(rank_ ^ 8U, Inbox(role ^ 1U, t, 8U)), packet, bytes);
            CompletePacket(outputTurn_);
        }
    }

    __aicore__ inline float WireGate(LocalTensor<uint32_t> row, uint32_t map, uint32_t role, uint32_t k)
    {
        if (k < 8U) return row.template ReinterpretCast<float>().GetValue(k);
        const uint32_t gates = k == 8U ? (map >> (8U * (role + 1U))) & 255U : ((map >> 16U) | (map >> 24U)) & 255U;
        return Single(gates) ? row.template ReinterpretCast<float>().GetValue(__builtin_ctz(gates)) : 1.0f;
    }
    // Submit as soon as the next independent reads have been issued. No
    // subsequent arrival or reduction is required to release a packet.
    __aicore__ inline void AfterInputIssue()
    {
        if (pendingReturn_) {
            IssueReturn();
        }
    }
    // K order is fixed. Task state changes only for a consumed prefix.
    // A one-contribution subtotal keeps the exact original BF16 and gate.
    __aicore__ __attribute__((noinline)) void ConsumeTask(uint32_t task, uint32_t take, uint32_t lo, uint32_t hi,
                                                          uint32_t index)
    {
        const uint32_t t = task & 511U, role = (task >> 9U) & 3U;
        const uint32_t remaining = (task >> 11U) & 1023U;
        auto row = PlanRow(role, task >> 26U);
        const uint32_t map = row.GetValue(8U), initial = Dependencies(map, role);
        bool fresh = remaining == initial;
        const bool done = take == remaining;
        if (role && Single(initial)) {
            const uint32_t k = __builtin_ctz(initial), n = WireSize(k, lo, hi);
            if (outputLive_ & (1U << outputTurn_)) {
                WaitFlag<HardEvent::MTE3_V>(outputTurn_ + 3U);
                UbxTransport::Sync<HardEvent::V_MTE2>(7U);
            }
            DataCopy(WireSlot(3U + outputTurn_), Payload(rank_, Inbox(role, t, k)), n * 512U);
            AfterInputIssue();
            Fence<HardEvent::MTE2_MTE3>();
            Deliver(role, t, n);
            return;
        }
        auto acc = ub_[sumBase + index * sumBytes];
        // Keep short half sums in their final packet. The same-card
        // cross-host link still uses compression for multi-token loads.
        const bool raw = role && lengths_[role] <= ((role & 1U) ? 32U : 1U);
        const uint32_t dst = role && !raw ? 5U : 3U + outputTurn_;
        auto result = WireSlot(dst);
        uint32_t ahead = take;
        for (uint32_t depth = 0U; depth < 2U && ahead; ++depth) {
            ReadContribution(role, t, ahead, lo, hi, readTurn_ + depth);
            ahead &= ahead - 1U;
        }
        AfterInputIssue();
        if ((!role || raw) && done) RetirePacket(outputTurn_);
        auto* sum = reinterpret_cast<__ubuf__ float*>(Ptr(acc));
        auto* out = reinterpret_cast<__ubuf__ uint16_t*>(Ptr(result));
        for (uint32_t bits = take; bits;) {
            const uint32_t k = __builtin_ctz(bits);
            const uint32_t n = WireSize(k, lo, hi);
            const uint32_t s = readTurn_ % 3U;
            if (ahead) {
                ReadContribution(role, t, ahead, lo, hi, readTurn_ + 2U);
                ahead &= ahead - 1U;
            }
            ++readTurn_;
            bits &= bits - 1U;
            const float weight = WireGate(row, map, role, k);
            auto* input = Ptr(WireSlot(s));
            WaitFlag<HardEvent::MTE2_V>(s);
            // Pair equal-length ready inputs without delaying a prefix.
            if (bits && WireSize(__builtin_ctz(bits), lo, hi) == n) {
                const uint32_t k2 = __builtin_ctz(bits);
                bits &= bits - 1U;
                const uint32_t s2 = readTurn_++ % 3U;
                const float w2 = WireGate(row, map, role, k2);
                auto* next = Ptr(WireSlot(s2));
                WaitFlag<HardEvent::MTE2_V>(s2);
                // Keep the restore indices out of the decode VF's parameter
                // block. Both contributions still share one FP32 accumulator.
                WaveCodec::RestoreWirePair(input, next, n);
                PipeBarrier<PIPE_V>();
                if (n == rawFrames) {
                    if (done && !bits) {
                        if (fresh)
                            WaveCodec::FinishPair<false, false, true>(input, next, sum, weight, w2, out);
                        else
                            WaveCodec::FinishPair<false, false, false>(input, next, sum, weight, w2, out);
                    } else {
                        if (fresh)
                            WaveCodec::DecodeAddPair<false, false, true>(input, next, sum, weight, w2);
                        else
                            WaveCodec::DecodeAddPair<false, false, false>(input, next, sum, weight, w2);
                    }
                } else if (done && !bits) {
                    if (fresh)
                        WaveCodec::FinishPair<true, true, true>(input, next, sum, weight, w2, out);
                    else
                        WaveCodec::FinishPair<true, true, false>(input, next, sum, weight, w2, out);
                } else {
                    if (fresh)
                        WaveCodec::DecodeAddPair<true, true, true>(input, next, sum, weight, w2);
                    else
                        WaveCodec::DecodeAddPair<true, true, false>(input, next, sum, weight, w2);
                }
                SetFlag<HardEvent::V_MTE2>(s);
                SetFlag<HardEvent::V_MTE2>(s2);
                if (ahead) {
                    ReadContribution(role, t, ahead, lo, hi, readTurn_ + 1U);
                    ahead &= ahead - 1U;
                }
            } else {
                if (done && !bits) {
                    if (fresh)
                        WaveCodec::ConsumeWire<true, true>(input, sum, weight, n, out);
                    else
                        WaveCodec::ConsumeWire<false, true>(input, sum, weight, n, out);
                } else {
                    if (fresh)
                        WaveCodec::ConsumeWire<true, false>(input, sum, weight, n, out);
                    else
                        WaveCodec::ConsumeWire<false, false>(input, sum, weight, n, out);
                }
                SetFlag<HardEvent::V_MTE2>(s);
            }
            fresh = false;
        }
        if (!done) return;
        if (raw) {
            PipeBarrier<PIPE_V>();
            WaveCodec::StampRaw(Ptr(result), epoch_);
            Fence<HardEvent::V_MTE3>();
            Deliver(role, t, rawFrames);
        } else if (role) {
            RetirePacket(outputTurn_);
            PipeBarrier<PIPE_V>();
            WireEncode(result, WireSlot(3U + outputTurn_), outputTurn_);
            const uint32_t n = WireLength(outputTurn_);
            WaitFlag<HardEvent::V_MTE3>(outputTurn_ + 1U);
            Deliver(role, t, n);
        } else {
            Fence<HardEvent::V_MTE3>();
            DataCopy(UbxTransport::Tensor(output_ + t * stride), result, columns * 2U);
            CompletePacket(outputTurn_);
        }
    }
    __aicore__ inline LocalTensor<uint32_t> Waiting()
    {
        return ub_[pendingBase].template ReinterpretCast<uint32_t>();
    }
    __aicore__ inline void Admit(uint32_t role, uint32_t t, uint32_t index, uint32_t& count)
    {
        const uint32_t map = PlanRow(role, index).GetValue(8U);
        const uint32_t deps = Dependencies(map, role);
        if (deps)
            Waiting().SetValue(count, t | (role << 9U) | (deps << 11U) | (count << 21U) | (index << 26U));
        else if (!role) {
            RetirePacket(outputTurn_);
            auto out = WireSlot(3U + outputTurn_);
            Duplicate(out.template ReinterpretCast<uint16_t>(), uint16_t(0), h);
            Fence<HardEvent::V_MTE3>();
            DataCopy(UbxTransport::Tensor(output_ + t * stride), out, columns * 2U);
            CompletePacket(outputTurn_);
        }
        count += deps != 0U;
    }
    // Keep two independent flag reads in flight. Reuse a consumed page
    // before decoding the selected data. Compact only unfinished tasks.
    __aicore__ __attribute__((noinline)) void ProgressWire(uint32_t count)
    {
        auto pending = Waiting();
        // Keep a private UB sum for every short-list task. On a long list
        // reserve the last sum for complete rows and the rest for the first
        // cross-host owners. Compaction never changes the original index.
        const bool fits = count <= kept;
        uint32_t singleton = count == 1U ? pending.GetValue(0U) : 0U;
        while (count) {
            const uint32_t depth = count < 2U ? 1U : 2U;
            uint32_t left = 0U;
            for (uint32_t i = 0U; i < depth; ++i) ProbeWire(count == 1U ? singleton : pending.GetValue(i), i);
            for (uint32_t i = 0U; i < count; ++i) {
                const uint32_t task = count == 1U ? singleton : pending.GetValue(i), page = i & 1U;
                const uint32_t mask = (task >> 11U) & 1023U;
                const uint32_t role = (task >> 9U) & 3U;
                uint32_t lo = 0U, hi = 0U;
                const uint32_t take = WireReady(task, page, lo, hi);
                if (i + depth < count) {
                    Fence<HardEvent::S_MTE2>();
                    ProbeWire(pending.GetValue(i + depth), page);
                }
                const uint32_t row = task >> 26U;
                const bool resident = fits || (role == 2U && row < kept - 1U);
                const bool advance = take && (resident || take == mask);
                if (advance) {
                    const uint32_t index = fits ? (task >> 21U) & 31U : resident ? row : kept - 1U;
                    ConsumeTask(task, take, lo, hi, index);
                } else if (pendingReturn_) {
                    IssueReturn();
                }
                if (!advance || take != mask) {
                    const uint32_t next = advance ? task ^ (take << 11U) : task;
                    if (count == 1U)
                        singleton = next;
                    else
                        pending.SetValue(left, next);
                    ++left;
                }
            }
            if (pendingReturn_) IssueReturn();
            if (left) Fence<HardEvent::S_MTE2>();
            if (left == 1U && count > 1U) singleton = pending.GetValue(0U);
            count = left;
        }
    }
    __aicore__ inline void PairSchedule(uint32_t rows)
    {
        const uint32_t core = GetBlockIdx();
        const uint32_t far = lengths_[2] > lengths_[3] ? lengths_[2] : lengths_[3];
        const uint32_t owners = far < 32U ? far : 32U;
        const uint32_t senders = 56U - owners;
        const uint32_t id = core < owners ? senders + core : core - owners;
        // When the slices fit on disjoint cores, the opposite group's
        // half does not need to share a core with a QP owner or output.
        const bool disjoint = rows + lengths_[3] + lengths_[1] + lengths_[0] <= senders;
        scratch_ = ub_[sqBase];
        status_ = ub_[statusBase].template ReinterpretCast<uint32_t>();
        uint32_t count = 0U;
        if (core < owners) {
            const uint32_t relay = disjoint ? lengths_[3] : (core + owners / 2U) % owners;
            if (core < lengths_[2]) QueuePlan(2U, core, lengths_[2], owners);
            if (relay < lengths_[3]) QueuePlan(3U, relay, lengths_[3], owners);
            Fence<HardEvent::MTE2_S>();
            for (uint32_t t = 0U, j = 0U; t < far; t += owners, ++j) {
                if (t + relay < lengths_[3]) Admit(3U, t + relay, j, count);
                if (t + core < lengths_[2]) Admit(2U, t + core, j, count);
            }
            ProgressWire(count);
        } else {
            if (far <= 32U && lengths_[0] <= 32U && lengths_[1] <= 32U && rows <= senders * 64U)
                WireScatter<true>(rows, id, senders);
            else
                WireScatter<false>(rows, id, senders);
        }

        // All lanes can relay once their own first job ends. The two
        // half reductions only read independently produced member rows.
        const uint32_t remote = id - rows;
        const bool spare = disjoint && remote < lengths_[3];
        const uint32_t role = spare ? 3U : 1U;
        const uint32_t n = lengths_[role];
        const uint32_t step = n > 56U ? 56U : senders;
        const uint32_t begin = disjoint ? (spare ? remote : remote - lengths_[3]) : id;
        if (begin < n && begin < step) {
            if (core < owners) Fence<HardEvent::S_MTE2>();
            QueuePlan(role, begin, n, step);
            Fence<HardEvent::MTE2_S>();
            count = 0U;
            for (uint32_t t = begin, j = 0U; t < n; t += step, ++j) Admit(role, t, j, count);
            ProgressWire(count);
        }

        const uint32_t first = disjoint ? remote - lengths_[3] - lengths_[1] : lengths_[0] * id / 56U;
        const uint32_t last = disjoint ? first + (first < lengths_[0]) : lengths_[0] * (id + 1U) / 56U;
        if (first < last) {
            Fence<HardEvent::S_MTE2>();
            QueuePlan(0U, first, last, 1U);
            Fence<HardEvent::MTE2_S>();
            count = 0U;
            for (uint32_t t = first; t < last; ++t) Admit(0U, t, t - first, count);
            ProgressWire(count);
        }
        for (uint32_t bits = readLive_; bits; bits &= bits - 1U)
            WaitFlag<HardEvent::V_MTE2>(uint32_t(__builtin_ctz(bits)));
        for (uint32_t bits = outputLive_; bits; bits &= bits - 1U)
            WaitFlag<HardEvent::MTE3_V>(uint32_t(__builtin_ctz(bits)) + 3U);
    }

public:
    __aicore__ inline void Run(const __gm__ UbxTransport::Args* args, GM_ADDR expert, GM_ADDR triples, GM_ADDR counts,
                               GM_ADDR folds, GM_ADDR output, uint32_t capacity, uint32_t epoch)
    {
        args_ = args;
        rank_ = args->rank;
        epoch_ = epoch;
        expert_ = expert + Offset * 2U;
        output_ = output + Offset * 2U;
        triples_ = triples;
        counts_ = counts;
        folds_ = folds;
        capacity_ = capacity;
        bank_ = UbxDispatch::DispatchServerDedupWindowOffset(epoch) + (Offset / 4096U) * L::bytes;
        TPipe pipe;
        TBuf<> arena;
        pipe.InitBuffer(arena, arenaBytes);
        ub_ = arena.Get<uint8_t>();
        status_ = ub_[statusBase].template ReinterpretCast<uint32_t>();
        PairSchedule(ExpertRows());
    }
};

template <uint32_t Experts, uint32_t UbBytes, uint32_t Hidden>
__aicore__ inline void Run(GM_ADDR comm, GM_ADDR expert, GM_ADDR triples, GM_ADDR counts, GM_ADDR folds, GM_ADDR output,
                           uint32_t capacity)
{
    auto* args = reinterpret_cast<const __gm__ UbxTransport::Args*>(comm);
    util_set_ffts_config(args->fftsVal);
    uint32_t epoch;
    {
        TPipe pipe;
        epoch = UbxDispatch::RotateDispatchServerDedupMagic(args, GetBlockIdx(), &pipe);
    }
    PairedReduce<Experts, UbBytes, Hidden, 0U> first;
    first.Run(args, expert, triples, counts, folds, output, capacity, epoch);
    if constexpr (Hidden > 4096U) {
        PairedReduce<Experts, UbBytes, Hidden, 4096U> second;
        second.Run(args, expert, triples, counts, folds, output, capacity, epoch);
    }
}
}  // namespace UbxCombine::Ep32
