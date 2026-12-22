// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <shmem.h>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <ubx/kernels/combine_payload_probe.h>
#include <ubx/kernels/combine_pair8_reduce.h>
#include <ubx/kernels/dispatch_server_dedup_magic.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/reg_compute/store/storealign.h>
namespace UbxCombine::Pair8 {
using namespace AscendC;
constexpr uint32_t rowHidden = DEEPEP_PAIR8_ROW_HIDDEN, hidden = PayloadProbe::tileWidth;
constexpr uint32_t slots = Pair8Layout::slots, packetBytes = Pair8Layout::PacketBytes(hidden);
static_assert(rowHidden > 0 && rowHidden <= 8192 && rowHidden % 32U == 0);
constexpr uint32_t senders = 24, receivers = 32;
static_assert(senders + receivers == 56);
// Compact fallback for masks, uneven lengths and non-wave shapes. Each
// worker decodes just its strided slice, never a complete global plan.
constexpr uint32_t routeK = EP16_TOPK;
static_assert(routeK && routeK <= slots);
__simt_vf__ __launch_bounds__(32) inline void CompactRouteMasks(__ubuf__ const uint32_t* ids,
                                                                __ubuf__ uint32_t* records, uint32_t count,
                                                                uint32_t owner)
{
    const uint32_t i = threadIdx.x;
    if (i >= count) return;
    uint32_t bits = 0U;
#pragma unroll
    for (uint32_t j = 0; j < routeK; ++j) {
        const uint32_t id = ids[i * (routeK <= 4U ? 8U : 16U) + 2U * j];
        const uint32_t remote = (id >= EP16_EXPERTS / 2U) ^ (owner >> 3U);
        bits |= uint32_t(id < EP16_EXPERTS) << (j + 8U * remote);
    }
    records[16U * i] = bits;
}
constexpr uint32_t maxTokens = deep_ep::kEp16MaxTokens, fragments = PayloadProbe::blocksPerSlot,
                   wire = PayloadProbe::stride;
constexpr uint32_t relayRow = maxTokens * slots, partialRow = 2 * relayRow;
constexpr uint32_t kWaves = DEEPEP_PAIR8_WAVES;
static_assert(kWaves >= 1U && kWaves <= (maxTokens + 31U) / 32U);
constexpr uint32_t maskClasses = kWaves + 1U;
// Each 32 resident descriptors contributes one stable bitmap per class.
__simd_vf__ inline void SendRowMasks(__ubuf__ uint32_t* out, __ubuf__ uint32_t* routes, uint32_t n, uint32_t groupKey,
                                     uint32_t plainClasses)
{
    vector_int32_t lane = asc_arange(0);
    for (uint16_t half = 0; half < (n + 31U) / 32U; ++half) {
        uint32_t count = n - 32U * half;
        if (count > 32U) count = 32U;
        const auto live = asc_update_mask_b32(count);
        vector_uint32_t indices, ones, bits, zeros, selected, sum;
        asc_mul_scalar(indices, reinterpret_cast<vector_uint32_t&>(lane), 3U, live);
        auto owner = asc_gather(routes + 96U * half, indices, live);
        vector_uint32_t ownerHalf;
        asc_shiftright_scalar(ownerHalf, owner, int16_t(3), live);
        vector_uint32_t group;
        if constexpr (kWaves > 1U) {
            asc_add_scalar(indices, indices, 1U, live);
            auto token = asc_gather(routes + 96U * half, indices, live);
            asc_shiftright_scalar(group, token, int16_t(5), live);
        }
        asc_duplicate_scalar(ones, 1U, live);
        asc_duplicate_scalar(zeros, 0U, live);
        asc_shiftleft(bits, ones, lane, live);
        if constexpr (kWaves > 1U) {
            for (uint16_t p = 0; p < plainClasses; ++p) {
                asc_select(selected, bits, zeros, asc_eq_scalar(group, p, live));
                asc_reduce_sum(sum, selected, live);
                uint32_t one = 1;
                asc_storealign(out + (maskClasses * half + p) * 8U, sum, asc_update_mask_b32(one));
            }
        }
        // Only the final source-token wave has distinct member and DIRECT masks.
        vector_uint32_t tailBits;
        if constexpr (kWaves == 1U)
            tailBits = bits;
        else
            asc_select(tailBits, bits, zeros, asc_not(asc_lt_scalar(group, plainClasses, live), live));
        auto direct = asc_eq_scalar(ownerHalf, groupKey, live);
        uint32_t one = 1U;
        const auto firstLane = asc_update_mask_b32(one);
        auto* tail = out + (maskClasses * half + plainClasses) * 8U;
        asc_select(selected, zeros, tailBits, direct);
        asc_reduce_sum(sum, selected, live);
        asc_storealign(tail, sum, firstLane);
        asc_select(selected, tailBits, zeros, direct);
        asc_reduce_sum(sum, selected, live);
        asc_storealign(tail + 8U, sum, firstLane);
    }
}
class Kernel {
    // Senders reuse the receiver arena. Four outstanding stores may
    // target different peers without changing row or notification order.
    static constexpr uint32_t txLanes = Pair8Layout::txLanes;
    static constexpr uint32_t txMask = txLanes - 1U;
    static_assert(txLanes >= 2U && (txLanes & txMask) == 0U && txLanes <= 4U);
    // Four independent accumulators, two payloads, one TX frame, four private
    // metadata frames, and one shared probe. All offsets are 32-byte aligned.
    static constexpr uint32_t inputs = 4 * hidden * 4;
    static constexpr uint32_t frame = inputs + 2 * hidden * 2;
    static constexpr uint32_t outputScratch = frame + packetBytes;
    static constexpr uint32_t meta = outputScratch + hidden * 2;
    static constexpr uint32_t flags = meta + 4 * 512;
    static constexpr uint32_t compare = flags + slots * fragments * 32;
    static constexpr uint32_t zeros = compare + 256;
    // ReadyRows writes one word at compare. Reserve a separate aligned
    // line in its padding until the final PIPE_ALL drains the bank update.
    static constexpr uint32_t bankScratch = zeros - 32U;
    static_assert(bankScratch >= compare + 32U);
    static constexpr uint32_t bytes = Pair8Layout::ArenaBytes(hidden, kWaves);
    static_assert(zeros + fragments * 32 <= bytes);
    static constexpr uint32_t arena = bytes;
    static_assert(arena <= 128 * 1024);
    struct Context {
        uint32_t token, remaining, planIndex;
        bool needPartial, done;
    };
    Pair8Layout::Schedule schedule_;
    uint32_t entryRows_;

public:
    __aicore__ Kernel(Pair8Layout::Schedule schedule, uint32_t rows) : schedule_(schedule), entryRows_(rows) {}
    __aicore__ static inline LocalTensor<uint32_t> BankState()
    {
        static_assert(bankScratch >= 384U && bankScratch + 32U <= arena);
        return LocalTensor<uint32_t>(TPosition::VECCALC, bankScratch, 8U);
    }
    // Preserve the other transport's generation in the same counter line.
    __aicore__ static inline void PrefetchBank(GM_ADDR local, uint32_t core)
    {
        auto state = BankState();
        GlobalTensor<uint32_t> counter;
        counter.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(local + Pair8Layout::CounterOffset(core)));
        DataCopy(state, counter, 8U);
    }
    __aicore__ inline void Run(GM_ADDR comm, GM_ADDR expert, GM_ADDR destinations, GM_ADDR ids, GM_ADDR output,
                               uint32_t bs, uint32_t peerBs, GM_ADDR weights)
    {
        const auto* args = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
        rank_ = args->rank;
        util_set_ffts_config(args->fftsVal);
        const uint32_t core = GetBlockIdx();
        ub_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, arena);
        // Each core owns its counter. Only the next invocation reads it.
        auto state = BankState();
        GlobalTensor<uint32_t> counter;
        counter.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint32_t*>(args->peerMems[rank_] + Pair8Layout::CounterOffset(core)));
        generation_ = state.GetValue(0U) + 1U;
        if (!generation_) generation_ = 2U;
        const uint32_t bank = generation_ & 1U;
        state.SetValue(0U, generation_);
        UbxTransport::Sync<HardEvent::S_MTE3>(7);
        DataCopy(counter, state, 8U);
        base_ = Pair8Layout::BankOffset(bank);
        args_ = args;
        routes_ = base_ + 4U * deep_ep::kPair8ShapeStripe;
        ids_ = ids;
        weights_ = weights;
        if (!core && bs) PublishRoutes(bs);
        if (core < senders) {
            const uint32_t rows = entryRows_;
            for (uint32_t i = 0; i < Pair8Layout::Tiles(rowHidden); ++i) {
                column_ = i * hidden;
                if (schedule_.prefetch)
                    Send<true>(core, expert, destinations, rows);
                else
                    Send<false>(core, expert, destinations, rows);
                base_ += deep_ep::kPair8ShapeStripe;
            }
        } else {
            if (bs) output_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
            for (uint32_t i = 0; i < Pair8Layout::Tiles(rowHidden); ++i) {
                column_ = i * hidden;
                Receive(core - senders, bs, peerBs);
                if (i + 1U < Pair8Layout::Tiles(rowHidden)) PipeBarrier<PIPE_ALL>();
                base_ += deep_ep::kPair8ShapeStripe;
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline uint32_t ValidWidth() const
    {
        if constexpr (rowHidden % hidden == 0) return hidden;
        return rowHidden - column_ < hidden ? rowHidden - column_ : hidden;
    }
    __aicore__ inline GM_ADDR Address(uint32_t rank, uint32_t offset) const
    {
        return args_->peerMems[rank] + base_ + offset;
    }
    struct PendingRow {
        uint32_t peer, row, lane;
    };
    PendingRow pending_;
    bool hasPending_ = false;
    uint32_t nextLane_ = 0;
    __aicore__ inline void PutPending()
    {
        const auto p = pending_;
        WaitFlag<HardEvent::MTE2_V>(p.lane);
        auto packet = ub_[p.lane * packetBytes];
        PayloadProbe::PadTile(packet, ValidWidth());
        PayloadProbe::Put(args_, p.peer, CompactOffset(p.row), packet);
        SetFlag<HardEvent::MTE3_MTE2>(p.lane);
    }
    template <bool prefetch, bool classKnown = false>
    __aicore__ inline void IssueExpertRow(LocalTensor<int32_t>& table, GlobalTensor<uint16_t>& expert, uint32_t index,
                                          uint32_t expertRow, uint32_t lane, bool classIsMember = false)
    {
        const uint32_t owner = table.GetValue(3 * index), t = table.GetValue(3 * index + 1),
                       k = table.GetValue(3 * index + 2);
        const bool relay = classKnown ? classIsMember : (owner / 8 != rank_ / 8);
        const uint32_t peer = relay ? owner ^ 8U : owner;
        const uint32_t row = (relay ? relayRow : 0) + t * slots + k;
        if constexpr (prefetch) {
            // Issue the next GM read before encoding/storing the previous row. Keep emission
            // order across class, route-tile and tail boundaries; drain also handles a single row.
            lane = nextLane_;
            nextLane_ = (lane + 1U) & txMask;
            WaitFlag<HardEvent::MTE3_MTE2>(lane);
            DataCopy(ub_[lane * packetBytes].ReinterpretCast<uint16_t>(),
                     expert[uint64_t(expertRow) * rowHidden + column_], ValidWidth());
            SetFlag<HardEvent::MTE2_V>(lane);
            if (hasPending_) PutPending();
            pending_ = {peer, row, lane};
            hasPending_ = true;
        } else {
            auto packet = ub_[lane * packetBytes];
            WaitFlag<HardEvent::MTE3_MTE2>(lane);
            PayloadProbe::CopyAndPut(args_, peer, CompactOffset(row), packet,
                                     expert[uint64_t(expertRow) * rowHidden + column_], lane, ValidWidth());
            SetFlag<HardEvent::MTE3_MTE2>(lane);
        }
    }
    template <bool prefetch, bool classKnown = false>
    __aicore__ inline void IssueBandPart(LocalTensor<uint32_t>& bandMasks, LocalTensor<int32_t>& table,
                                         GlobalTensor<uint16_t>& expert, uint32_t band, uint32_t part, uint32_t tile,
                                         uint32_t pivot, uint32_t& sent, bool isMember = false)
    {
        uint32_t rowsInBand = bandMasks.GetValue((maskClasses * part + band) * 8U);
        // Stagger simultaneous sends without changing the row or its destination.
        rowsInBand = (rowsInBand >> pivot) | (rowsInBand << ((0U - pivot) & 31U));
        while (rowsInBand) {
            const uint32_t index = part * 32U + ((__builtin_ctz(rowsInBand) + pivot) & 31U);
            rowsInBand &= rowsInBand - 1U;
            IssueExpertRow<prefetch, classKnown>(table, expert, index, tile + index, sent++ & txMask, isMember);
        }
    }
    template <bool prefetch>
    __aicore__ inline void Send(uint32_t core, GM_ADDR input, GM_ADDR route, uint32_t rows)
    {
        const uint32_t begin = core * rows / senders, end = (core + 1) * rows / senders;
        if (begin == end) return;
        GlobalTensor<uint16_t> expert;
        GlobalTensor<int32_t> destinations;
        expert.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input));
        destinations.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(route));
        auto table = ub_[txLanes * packetBytes].ReinterpretCast<int32_t>();
        const uint32_t lanes = end - begin < txLanes ? end - begin : txLanes;
        for (uint32_t lane = 0; lane < lanes; ++lane) SetFlag<HardEvent::MTE3_MTE2>(lane);
        constexpr uint32_t tileRows = prefetch ? Pair8Layout::tileRows : Pair8Layout::SendTileRows(kWaves);
        static_assert(txLanes * packetBytes + 12U * tileRows + (tileRows / 32U) * maskClasses * 32U <= bankScratch);
        const uint32_t activeClasses = schedule_.waves ? schedule_.waves - 1U : 0U;
        const uint32_t groupKey = rank_ / 8U;
        auto bandMasks = ub_[txLanes * packetBytes + 12U * tileRows].ReinterpretCast<uint32_t>();
        for (uint32_t tile = begin; tile < end; tile += tileRows) {
            const uint32_t n = end - tile < tileRows ? end - tile : tileRows;
            if (tile != begin) {
                UbxTransport::Sync<HardEvent::S_MTE2>(7);
            }
            DataCopyPad(table, destinations[3 * tile], {1U, n * 12, 0U, 0U, 0U}, {false, 0U, 0U, 0});
            if (schedule_.waves && n > 1U) {
                const uint32_t pivot = activeClasses ? 0U : (((core + 3U * rank_) & 7U) * (n < 32U ? n : 32U)) >> 3U;
                UbxTransport::Sync<HardEvent::MTE2_V>(7);
                SendRowMasks(reinterpret_cast<__ubuf__ uint32_t*>(bandMasks.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr()), n, groupKey, activeClasses);
                UbxTransport::Sync<HardEvent::V_S>(7);
                uint32_t sent = tile - begin;
                const uint32_t parts = (n + 31U) / 32U;
                for (uint32_t band = 0; band < activeClasses; ++band) {
                    for (uint32_t part = 0; part < parts; ++part)
                        IssueBandPart<prefetch>(bandMasks, table, expert, band, part, tile, pivot, sent);
                }
                for (uint32_t part = 0; part < parts; ++part)
                    IssueBandPart<prefetch, true>(bandMasks, table, expert, activeClasses, part, tile, pivot, sent,
                                                  true);
                for (uint32_t part = 0; part < parts; ++part)
                    IssueBandPart<prefetch, true>(bandMasks, table, expert, activeClasses + 1U, part, tile, pivot, sent,
                                                  false);
                continue;
            }
            UbxTransport::Sync<HardEvent::MTE2_S>(7);
            for (uint32_t i = 0; i < n; ++i) {
                IssueExpertRow<prefetch>(table, expert, i, tile + i, (tile + i - begin) & txMask);
            }
        }
        if constexpr (prefetch) {
            if (hasPending_) PutPending();
            hasPending_ = false;
        }
        for (uint32_t lane = 0; lane < lanes; ++lane) WaitFlag<HardEvent::MTE3_MTE2>(lane);
    }
    __aicore__ inline uint64_t CompactOffset(uint32_t row) const
    {
        return base_ + uint64_t(row) * wire;
    }
    __aicore__ inline void Receive(uint32_t worker, uint32_t ownBs, uint32_t peerBs)
    {
        const bool relayOnly = worker < schedule_.relays;
        const uint32_t bs = relayOnly ? peerBs : ownBs;
        if (!relayOnly) worker -= schedule_.relays;
        if (worker >= bs) return;
        Duplicate(ub_[zeros].ReinterpretCast<float>(), 0.0f, fragments * 8);
        UbxTransport::Sync<HardEvent::V_MTE3>(7);
        if (relayOnly)
            ReceiveIndependent<true>(worker, bs);
        else
            ReceiveIndependent<false>(worker, bs);
        queue_.Drain();
    }
    // Four resident contexts share one worker; each token keeps its own accumulator for its lifetime.
    template <bool relay>
    __aicore__ inline void ReceiveIndependent(uint32_t worker, uint32_t bs)
    {
        // The split keeps both roles within 32 plans per worker, including
        // an eight-worker role paired with a much longer rank.
        static_assert(flags - meta >= 32U * 64U);
        const uint32_t workers = relay ? schedule_.relays : receivers - schedule_.relays;
        const uint16_t count = uint16_t(1U + (bs - 1U - worker) / workers);
        ReadRoutes<relay>(worker, workers, count);
        constexpr uint32_t live = 4U;
        Context ctx[live];
        for (uint32_t c = 0; c < live; ++c) ctx[c] = {worker + c * workers, 0U, c, false, true};
        bool pending;
        do {
            pending = false;
            for (uint32_t c = 0; c < live; ++c) {
                auto& x = ctx[c];
                if (x.token >= bs) continue;
                // Each context advances independently. Retrying an incomplete
                // token must keep the same cached plan even if its peers finish.
                const uint32_t offset = x.planIndex * 64U;
                if (x.done) {
                    auto record = ub_[meta + offset].ReinterpretCast<int32_t>();
                    const uint32_t masks = record.ReinterpretCast<uint32_t>().GetValue(0);
                    x.remaining = relay ? masks >> 8U : masks & 255U;
                    x.needPartial = !relay && (masks >> 8U) != 0;
                    x.done = relay && !x.remaining;
                    if (!x.done) {
                        Duplicate(ub_[c * hidden * 4].ReinterpretCast<float>(), 0.0f, hidden);
                        PipeBarrier<PIPE_V>();
                    }
                }
                if (!x.done) Advance(x, c, relay, offset);
                if (x.done) {
                    x.token += 4U * workers;
                    x.planIndex += 4U;
                }
                pending |= x.token < bs;
            }
        } while (pending);
    }
    // One strided transfer snapshots all marker words for the consecutive rows.
    __aicore__ inline void Probe(GM_ADDR start, uint32_t blocks)
    {
        // Scalar consumed the old escape bitmaps before the snapshot is reused.
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        DataCopy(ub_[flags], UbxTransport::Tensor(start + PayloadProbe::witness, true),
                 {uint16_t(blocks), 1U, 15U, 0U});
        UbxTransport::Sync<HardEvent::MTE2_V>(7);
        Pair8Reduce::ReadyRows(reinterpret_cast<__ubuf__ uint32_t*>(ub_[compare].GetPhyAddr()),
                               reinterpret_cast<__ubuf__ uint32_t*>(ub_[flags].GetPhyAddr()), blocks / fragments);
        UbxTransport::Sync<HardEvent::V_S>(7);
    }
    // Final workers have no outgoing relay packet. Use that space for a
    // second probe without overwriting the DIRECT recovery records.
    static constexpr uint32_t partialReady = compare + 32U;
    static_assert(frame + fragments * 32U <= outputScratch && partialReady + 32U <= bankScratch);
    __aicore__ inline void StartSubtotal(uint32_t token)
    {
        auto src = Address(rank_, (partialRow + token) * wire);
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        DataCopy(ub_[frame], UbxTransport::Tensor(src + PayloadProbe::witness, true),
                 {uint16_t(fragments), 1U, 15U, 0U});
        UbxTransport::Sync<HardEvent::MTE2_V>(7);
        Pair8Reduce::ReadyRows(reinterpret_cast<__ubuf__ uint32_t*>(ub_[partialReady].GetPhyAddr()),
                               reinterpret_cast<__ubuf__ uint32_t*>(ub_[frame].GetPhyAddr()), 1U);
        SetFlag<HardEvent::V_S>(6);
    }
    template <uint32_t snapshot = flags>
    __aicore__ inline uint32_t Load(GM_ADDR addr, uint32_t snapshotRow = 0)
    {
        const uint32_t lane = queue_.Acquire();
        auto input = ub_[inputs + lane * hidden * 2].ReinterpretCast<uint16_t>();
        PayloadProbe::Load(input, UbxTransport::Tensor(addr, true), ub_[snapshot].ReinterpretCast<float>(), snapshotRow,
                           ub_[zeros].ReinterpretCast<float>());
        queue_.Loaded(lane);
        return lane;
    }
    __aicore__ inline void AddRow(uint32_t c, uint32_t lane, float w)
    {
        queue_.WaitLoaded(lane);
        auto* sum = reinterpret_cast<__ubuf__ float*>(ub_[c * hidden * 4].GetPhyAddr());
        auto* row = reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(ub_[inputs + lane * hidden * 2].GetPhyAddr());
        Pair8Reduce::WeightedAdd(sum, row, w);
        PipeBarrier<PIPE_V>();
        queue_.Release(lane);
    }
    __aicore__ inline void Advance(Context& x, uint32_t c, bool relay, uint32_t offset)
    {
        auto info = ub_[meta + offset];
        GM_ADDR start = Address(rank_, ((relay ? relayRow : 0U) + x.token * slots) * wire);
        if (x.remaining) {
            // Only the first..last outstanding slots can participate. Escape
            // records use window-relative snapshot rows, weights use original k.
            const uint32_t firstRow = __builtin_ctz(x.remaining);
            const uint32_t rowCount = 32U - __builtin_clz(x.remaining) - firstRow;
            Probe(start + firstRow * wire, rowCount * fragments);
            const uint32_t ready = ub_[compare].ReinterpretCast<uint32_t>().GetValue(0) << firstRow;
            const uint32_t missing = x.remaining & ~ready;
            uint32_t prefix = x.remaining & ((missing & (0U - missing)) - 1U);
            x.remaining ^= prefix;
            // Probe while consuming the last ready DIRECT prefix. Accumulate
            // the subtotal last to preserve the original FP32 addition order.
            if (!x.remaining && x.needPartial) StartSubtotal(x.token);
            auto weights = info[32].ReinterpretCast<float>();
            while (prefix) {
                const uint32_t a = __builtin_ctz(prefix);
                prefix &= prefix - 1U;
                const uint32_t al = Load(start + a * wire, a - firstRow);
                if (!prefix) {
                    AddRow(c, al, weights.GetValue(a));
                    break;
                }
                const uint32_t b = __builtin_ctz(prefix);
                prefix &= prefix - 1U;
                const uint32_t bl = Load(start + b * wire, b - firstRow);
                queue_.WaitLoaded(al);
                queue_.WaitLoaded(bl);
                auto* sum = reinterpret_cast<__ubuf__ float*>(ub_[c * hidden * 4].GetPhyAddr());
                auto* lhs =
                    reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(ub_[inputs + al * hidden * 2].GetPhyAddr());
                auto* rhs =
                    reinterpret_cast<__ubuf__ Pair8Reduce::Element*>(ub_[inputs + bl * hidden * 2].GetPhyAddr());
                Pair8Reduce::AddTwo(sum, lhs, rhs, weights.GetValue(a), weights.GetValue(b));
                PipeBarrier<PIPE_V>();
                queue_.Release(al);
                queue_.Release(bl);
            }
            if (x.remaining) return;
        } else if (x.needPartial) {
            StartSubtotal(x.token);
        }
        if (x.needPartial) {
            WaitFlag<HardEvent::V_S>(6);
            if (!(ub_[partialReady].ReinterpretCast<uint32_t>().GetValue(0) & 1U)) {
                return;
            }
            auto partial = Address(rank_, (partialRow + x.token) * wire);
            AddRow(c, Load<frame>(partial), 1.0f);
        }
        auto sum = ub_[c * hidden * 4].ReinterpretCast<float>();
        auto out = ub_[relay ? frame : outputScratch].ReinterpretCast<Pair8Reduce::Element>();
        UbxTransport::Sync<HardEvent::MTE3_V>(7);
        Cast(out, sum, RoundMode::CAST_RINT, hidden);
        if (relay) {
            PipeBarrier<PIPE_V>();
            PayloadProbe::Put(args_, rank_ ^ 8U, CompactOffset(partialRow + x.token), ub_[frame]);
        } else {
            UbxTransport::Sync<HardEvent::V_MTE3>(7);
            DataCopy(output_[uint64_t(x.token) * rowHidden + column_], out.ReinterpretCast<uint16_t>(), ValidWidth());
        }
        x.done = true;
    }
    const __gm__ UbxDispatch::CommArgs* args_;
    Pair8Reduce::RowQueue queue_;
    LocalTensor<uint8_t> ub_;
    GM_ADDR ids_;
    GM_ADDR weights_;
    uint64_t routes_;
    uint32_t generation_;
    static constexpr uint32_t weightOffset = maxTokens * slots * 8U;
    static constexpr uint32_t readyOffset = weightOffset + maxTokens * slots * 4U;
    static_assert(4ULL * deep_ep::kPair8ShapeStripe + deep_ep::kEpServerDedupControlBytes + readyOffset + 512U <=
                  deep_ep::kEp16CombineMemBankBytes);
    __aicore__ inline GlobalTensor<uint32_t> Words(GM_ADDR p)
    {
        GlobalTensor<uint32_t> t;
        t.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p));
        t.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        return t;
    }
    __aicore__ inline void PublishRoutes(uint32_t n)
    {
        GM_ADDR peer = args_->peerMems[rank_ ^ 8U] + routes_;
        // The sender arena may be smaller than a full route table at small H.
        constexpr uint32_t chunk = bankScratch / (12U * 32U) * 32U;
        static_assert(chunk >= 32U);
        auto data = ub_.ReinterpretCast<uint32_t>();
        for (uint32_t off = 0; off < n * routeK; off += chunk) {
            const uint32_t size = n * routeK - off < chunk ? n * routeK - off : chunk;
            const DataCopyExtParams ids{1U, size * 8U, 0U, 0U, 0U};
            const DataCopyExtParams weights{1U, size * 4U, 0U, 0U, 0U};
            DataCopyPad(data, Words(ids_)[off * 2U], ids, {false, 0U, 0U, 0U});
            DataCopyPad(data[chunk * 2U], Words(weights_)[off], weights, {false, 0U, 0U, 0U});
            UbxTransport::Sync<HardEvent::MTE2_MTE3>(7);
            DataCopyPad(Words(peer)[off * 2U], data, ids);
            DataCopyPad(Words(peer + weightOffset)[off], data[chunk * 2U], weights);
            UbxTransport::Sync<HardEvent::MTE3_MTE2>(7);
        }
        // Both writes precede the marker on the same MTE3 pipe.
        UbxTransport::Sync<HardEvent::MTE3_S>(7);
        DataCopy(Words(peer + readyOffset), ub_[bankScratch].ReinterpretCast<uint32_t>(), 8U);
    }
    template <bool Relay>
    __aicore__ inline void ReadRoutes(uint32_t worker, uint32_t workers, uint16_t count)
    {
        static_assert(meta >= 32U * 64U);
        auto ids = ub_.ReinterpretCast<uint32_t>();
        GM_ADDR inbox = args_->peerMems[rank_] + routes_;
        if constexpr (Relay) {
            do {
                UbxTransport::Sync<HardEvent::S_MTE2>(7);
                DataCopy(ids, Words(inbox + readyOffset), 8U);
                UbxTransport::Sync<HardEvent::MTE2_S>(7);
            } while (ids.GetValue(0U) != generation_);
        }
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        auto metaUb = ub_[meta].ReinterpretCast<uint32_t>();
        const DataCopyExtParams idStride{count, routeK * 8U, (workers - 1U) * routeK * 8U, 0U, 0U};
        const DataCopyExtParams wtStride{count, routeK * 4U, (workers - 1U) * routeK * 4U, 1U, 0U};
        DataCopyPad(ids, Words(Relay ? inbox : ids_)[worker * routeK * 2U], idStride, {false, 0U, 0U, 0U});
        DataCopyPad(metaUb[8U], Words(Relay ? inbox + weightOffset : weights_)[worker * routeK], wtStride,
                    {false, 0U, 0U, 0U});
        UbxTransport::Sync<HardEvent::MTE2_V>(7);
        asc_vf_call<CompactRouteMasks>(dim3(32), reinterpret_cast<__ubuf__ const uint32_t*>(ids.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ uint32_t*>(metaUb.GetPhyAddr()), count,
                                       Relay ? rank_ ^ 8U : rank_);
        UbxTransport::Sync<HardEvent::V_S>(7);
        UbxTransport::Sync<HardEvent::V_MTE2>(7);
    }
    GlobalTensor<uint16_t> output_;
    uint64_t base_;
    uint32_t rank_, column_;
};
}  // namespace UbxCombine::Pair8
