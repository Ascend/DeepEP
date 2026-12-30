// Copyright (c) 2026, FlexBal contributors
#pragma once
#include "mega_moe_peer_slots.hpp"
#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "shmem.h"
#include "timer/ascend_timer_device.hpp"

namespace MegaMoeBalance {
using namespace AscendC;

// Each AIV owns disjoint DMA chunks and one monotonic cache line per
// (projection, replica). A Cube can use a completed stripe immediately.
struct MxReplica {
    ReplicaDescriptor desc;
    MegaMoeTrainTimerDevice* timer = nullptr;
    uint32_t weightSlotBase = 0;

    __aicore__ inline void Bind(const ReplicaDescriptor& descriptor) { desc = descriptor; }

    __aicore__ inline uint32_t WeightSlot(uint32_t physicalSlot) const
    {
        return physicalSlot >= weightSlotBase ? physicalSlot - weightSlotBase : physicalSlot;
    }

    struct Source {
        GM_ADDR data;
        GM_ADDR scale;
    };

    // GET receives the local symmetric address; MTE uses the translated peer address.
    __aicore__ inline Source WeightSource(uint32_t matrix, uint32_t expert,
                                          uint64_t plane, int32_t peer = -1) const
    {
        const auto slot = uint64_t(expert % desc[kHomeExperts]);
        auto* data = reinterpret_cast<GM_ADDR>(desc[matrix ? kSymW2 : kSymW1]) + slot * plane;
        auto* scale = reinterpret_cast<GM_ADDR>(desc[matrix ? kSymS2 : kSymS1]) + slot * (plane / 32);
        if (peer >= 0) {
            data = reinterpret_cast<GM_ADDR>(aclshmem_ptr(data, peer));
            scale = reinterpret_cast<GM_ADDR>(aclshmem_ptr(scale, peer));
        }
        return {data, scale};
    }

    __aicore__ inline void ResetReady(uint32_t worker) const
    {
        if (!desc) return;
        for (uint32_t slot = desc[kHomeExperts]; slot < desc[kPhysicalExperts]; ++slot) {
            WriteGmByPassDCache(Line(0, slot, worker), int32_t{0});
            WriteGmByPassDCache(Line(1, slot, worker), int32_t{0});
        }
    }
    __aicore__ inline __gm__ int32_t* Line(uint32_t matrix, uint32_t slot, uint32_t worker) const
    {
        return reinterpret_cast<__gm__ int32_t*>(desc[kReady]) +
               ((matrix * desc[kPhysicalExperts] + slot) * desc[kAicWorkers] + worker) * kReadyLineInts;
    }
    __aicore__ inline bool IsReplicaSlot(uint32_t slot) const
    {
        return desc && slot >= desc[kHomeExperts];
    }
    __aicore__ inline bool AllStripesReady(uint32_t matrix, uint32_t slot, uint32_t stripes) const
    {
        if (!IsReplicaSlot(slot)) return true;
        for (uint32_t worker = 0; worker < desc[kAicWorkers]; ++worker) {
            if (ReadGmByPassDCache(Line(matrix, slot, worker)) < static_cast<int32_t>(stripes)) return false;
        }
        return true;
    }
    __aicore__ inline uint32_t Wait(uint32_t matrix, uint32_t slot, uint32_t stripes) const
    {
        if (!IsReplicaSlot(slot)) return UINT32_MAX;
        uint32_t prefix = UINT32_MAX;
        for (uint32_t w = 0; w < desc[kAicWorkers]; ++w) {
            int32_t ready;
            do {
                ready = ReadGmByPassDCache(Line(matrix, slot, w));
            } while (ready < int32_t(stripes));
            if (uint32_t(ready) < prefix) prefix = uint32_t(ready);
        }
        DataSyncBarrier<MemDsbT::ALL>();
        return prefix;
    }
    __aicore__ inline void Move(GM_ADDR dst, GM_ADDR src, uint32_t bytes, uint32_t ub,
                                uint32_t worker, uint32_t workers, bool localSource = false,
                                uint32_t scratchBytes = 1024) const
    {
        // Keep every worker active on the short scale planes. The caller owns
        // at least scratchBytes of UB until both DMA pipes retire this stripe.
        // 2-slot UB ping-pong overlaps MTE2 remote read with MTE3 local HBM write.
        const uint32_t perWorker = ((bytes + workers * 32 - 1) / (workers * 32)) * 32;
        GlobalTensor<uint8_t> input, output;
        input.SetGlobalBuffer(src);
        output.SetGlobalBuffer(dst);
        input.SetL2CacheHint(localSource ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                         : AscendC::CacheMode::CACHE_MODE_DISABLE);
        output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        const uint32_t halfScratch = (scratchBytes / 2U) & ~31U;
        if (halfScratch >= 1024U && perWorker > halfScratch) {
            const uint32_t chunk = halfScratch;
            LocalTensor<uint8_t> slots[2] = {
                LocalTensor<uint8_t>(TPosition::VECCALC, ub, chunk),
                LocalTensor<uint8_t>(TPosition::VECCALC, ub + chunk, chunk),
            };
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            uint32_t slot = 0U;
            for (uint32_t i = worker * chunk; i < bytes; i += workers * chunk, slot ^= 1U) {
                const uint32_t count = bytes - i < chunk ? bytes - i : chunk;
                const auto ev = slot ? EVENT_ID1 : EVENT_ID0;
                DataCopyExtParams cp{1, count, 0, 0, 0};
                WaitFlag<HardEvent::MTE3_MTE2>(ev);
                DataCopyPad(slots[slot], input[i], cp, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_MTE3>(ev);
                WaitFlag<HardEvent::MTE2_MTE3>(ev);
                DataCopyPad(output[i], slots[slot], cp);
                SetFlag<HardEvent::MTE3_MTE2>(ev);
            }
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            return;
        }
        const uint32_t chunk = perWorker < scratchBytes ? perWorker : scratchBytes;
        LocalTensor<uint8_t> tmp(TPosition::VECCALC, ub, chunk);
        for (uint32_t i = worker * chunk; i < bytes; i += workers * chunk) {
            const uint32_t count = bytes - i < chunk ? bytes - i : chunk;
            DataCopyExtParams cp{1, count, 0, 0, 0};
            DataCopyPad(tmp, input[i], cp, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyPad(output[i], tmp, cp);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

    // Backward, 256 x depth (depth % 256 == 0), 32 workers. Each lane transfers
    // contiguous data+scale chunks (<= 28 KiB data + <= 896 B scale) inside UB[0,32768).
    __aicore__ inline void MoveMxStripe(GM_ADDR data, GM_ADDR scale, GM_ADDR src, GM_ADDR srcScale,
                                         uint32_t worker, uint32_t depth = 3584U) const
    {
        const uint32_t totalBytes = (256U * depth) / 32U;
        constexpr uint32_t maxChunk = 28U * 1024U;
        static_assert(maxChunk + maxChunk / 32U <= 32U * 1024U && (maxChunk / 32U) % 32U == 0U);
        const uint64_t laneBase = uint64_t(totalBytes) * worker;
        for (uint32_t off = 0U; off < totalBytes; off += maxChunk) {
            const uint32_t bytes = totalBytes - off < maxChunk ? totalBytes - off : maxChunk;
            const uint32_t scales = bytes / 32U;
            LocalTensor<uint8_t> payload{TPosition::VECCALC, 0U, bytes};
            LocalTensor<uint8_t> factors{TPosition::VECCALC, bytes, scales};
            GlobalTensor<uint8_t> x, sx, y, sy;
            x.SetGlobalBuffer(src + laneBase + off);
            sx.SetGlobalBuffer(srcScale + (laneBase + off) / 32U);
            y.SetGlobalBuffer(data + laneBase + off);
            sy.SetGlobalBuffer(scale + (laneBase + off) / 32U);
            x.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            sx.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            y.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            sy.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            const DataCopyExtParams cp{1, bytes, 0, 0, 0}, sp{1, scales, 0, 0, 0};
            const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
            DataCopyPad(payload, x, cp, pad);
            DataCopyPad(factors, sx, sp, pad);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopyPad(y, payload, cp);
            DataCopyPad(sy, factors, sp);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

    // Negative W1 encodes an inbox descriptor. During forward the replica's
    // symmetric BF16 partial plane is idle. The MX bytes, E8M0 scales and a
    // cache line per producer fit in that plane; backward uses separate weights.
    __aicore__ inline bool OwnerPush() const { return desc && desc[kWeight1Offset] < 0; }

    __aicore__ inline GM_ADDR Inbox(GM_ADDR window, uint32_t matrix, uint32_t replica, uint64_t plane) const
    {
        const uint64_t offset = matrix ? desc[kWeight2Offset] : -desc[kWeight1Offset];
        return window + desc[kBaseOffset] + offset + uint64_t(replica) * 2 * plane;
    }

    __aicore__ inline __gm__ int32_t* InboxLine(GM_ADDR inbox, uint64_t plane, uint32_t worker) const
    {
        return reinterpret_cast<__gm__ int32_t*>(inbox + plane + plane / 32) + worker * kReadyLineInts;
    }

    __aicore__ inline void ResetInbox(GM_ADDR window, uint32_t h, uint32_t f) const
    {
        const uint32_t worker = GetBlockIdx() / 2;
        for (uint32_t m = 0; m < 2; ++m) {
            const uint64_t plane = uint64_t(h) * f * (m ? 1 : 2);
            for (uint32_t s = 0; s < desc[kPhysicalExperts] - desc[kHomeExperts]; ++s)
                WriteGmByPassDCache(InboxLine(Inbox(window, m, s, plane), plane, worker), int32_t(0));
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }

    __aicore__ inline void Push(GM_ADDR const* windows, uint32_t rank, uint32_t world,
                                uint32_t h, uint32_t f, GM_ADDR w1, GM_ADDR s1, GM_ADDR w2,
                                GM_ADDR s2, uint32_t ub) const
    {
        const uint32_t home = desc[kHomeExperts], slots = desc[kPhysicalExperts];
        const uint32_t worker = GetBlockIdx() / 2, workers = GetBlockNum();
        const auto map = reinterpret_cast<__gm__ int32_t*>(desc[kPhysicalMap]);
        PeerSlots targets;
        targets.Init(windows[rank] + desc[kBaseOffset], WindowLayout(world, h, f, home, slots - home), worker);
        uint32_t count = 0;
        for (uint32_t peer = 0; peer < world; ++peer) {
            for (uint32_t r = 0; r < slots - home; ++r) {
                const int32_t local = ReadGmByPassDCache(map + peer * slots + home + r) - int32_t(rank * home);
                if (local >= 0 && uint32_t(local) < home)
                    targets.Set(count++, (peer << 16) | (r << 8) | uint32_t(local));
            }
        }
        if (!count) return;
        PipeBarrier<PIPE_ALL>();
        for (uint32_t m = 0; m < 2; ++m) {
            const uint32_t rows = m ? h : f, depth = m ? f : h, halves = m ? 1 : 2;
            const uint64_t plane = uint64_t(rows) * depth * halves;
            for (uint32_t row = 0; row < rows; row += 256) {
                for (uint32_t i = 0; i < count; ++i) {
                    const auto dst = targets.Get(i);
                    const uint32_t peer = dst >> 16, r = (dst >> 8) & 255, expert = dst & 255;
                    MegaMoeTrainTimerPassiveScope transfer(timer, m ? MegaMoeTrainTimer::AIV_OWNER_W2_PUSH
                                                                    : MegaMoeTrainTimer::AIV_OWNER_W1_PUSH,
                                                            home + r, row, 256, 0, 256, 256, depth, depth, 0, peer);
                    const auto inbox = Inbox(windows[peer], m, r, plane);
                    for (uint32_t half = 0; half < halves; ++half) {
                        const uint64_t off = uint64_t(half * rows + row) * depth;
                        const uint64_t src = uint64_t(expert) * plane + off;
                        // These planes were copied from the quantizer into local tensors
                        // on this stream. Observe any local producer cache lines.
                        Move(inbox + off, (m ? w2 : w1) + src, 256 * depth, ub, worker, workers, true);
                        Move(inbox + plane + off / 32, (m ? s2 : s1) + src / 32, 8 * depth, ub, worker, workers, true);
                    }
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    DataSyncBarrier<MemDsbT::ALL>();
                    WriteGmByPassDCache(InboxLine(inbox, plane, worker), int32_t(row / 256 + 1));
                    DataSyncBarrier<MemDsbT::ALL>();
                }
            }
        }
    }

    __aicore__ inline void Pull(GM_ADDR const* windows, uint64_t base, uint32_t rank, uint32_t h, uint32_t f,
                                GM_ADDR w1, GM_ADDR s1, GM_ADDR w2, GM_ADDR s2, uint32_t ub, bool backward, uint32_t projection = 2,
                                uint32_t scratchBytes = 1024, uint32_t firstRow = 0,
                                uint32_t limitRow = UINT32_MAX, bool pairedMx = false,
                                uint32_t firstSlot = 0, uint32_t limitSlot = UINT32_MAX) const
    {
        if (!desc) return;
        PipeBarrier<PIPE_ALL>();
        const uint32_t home = desc[kHomeExperts], slots = desc[kPhysicalExperts];
        const uint32_t worker = GetBlockIdx() / 2, workers = GetBlockNum();
        auto* map = reinterpret_cast<__gm__ int32_t*>(desc[kPhysicalMap]);
        // Physical slot IDs remain absolute for the map, weights and ready lines.
        const uint32_t endSlot = limitSlot < slots ? limitSlot : slots;
        for (uint32_t slot = firstSlot > home ? firstSlot : home; slot < endSlot; ++slot) {
            const int expert = ReadGmByPassDCache(map + rank * slots + slot);
            if (expert < 0) continue;
            for (uint32_t pass = 0; pass < 2; ++pass) {
                const uint32_t m = backward ? 1 - pass : pass;
                if (projection < 2 && projection != m) continue;
                const uint32_t depth = backward ? (m ? h : 2 * f) : (m ? f : h);
                const uint32_t rows = backward ? (m ? f : h) : (m ? h : f);
                const uint32_t halves = !m && !backward ? 2 : 1;
                const uint64_t plane = uint64_t(halves) * rows * depth;
                const bool pushed = !backward && OwnerPush();
                // Inbox readiness is per sender lane. Match Push's byte ownership
                // when consuming a partially published stripe.
                const uint32_t transferBytes = pushed ? 1024 : scratchBytes;
                const auto inbox = pushed ? Inbox(windows[rank], m, slot - home, plane) : nullptr;
                const auto source = pushed ? Source{inbox, inbox + plane}
                                           : WeightSource(m, expert, plane, expert / home);
                const uint64_t offset = (slot - weightSlotBase) * plane;
                const auto data = (m ? w2 : w1) + offset;
                const auto scale = (m ? s2 : s1) + offset / 32;
                const uint32_t end = rows < limitRow ? rows : limitRow;
                uint32_t row = firstRow;
                for (; row < end; row += 256) {
                    if (pushed) {
                        while (ReadGmByPassDCache(InboxLine(inbox, plane, worker)) < int32_t(row / 256 + 1)) {}
                        DataSyncBarrier<MemDsbT::ALL>();
                    }
                    MegaMoeTrainTimerPassiveScope transfer(timer, m ? MegaMoeTrainTimer::AIV_REPLICA_W2
                                                                    : MegaMoeTrainTimer::AIV_REPLICA_W1,
                                                            slot, row, 256, 0, 256, 256, depth, depth);
                    for (uint32_t half = 0; half < halves; ++half) {
                        const uint64_t offset = uint64_t(half * rows + row) * depth;
                        if (pairedMx && backward && !ub && depth % 256U == 0U && workers == 32U) {
                            MoveMxStripe(data + offset, scale + offset / 32U, source.data + offset,
                                         source.scale + offset / 32U, worker, depth);
                        } else {
                            Move(data + offset, source.data + offset, 256 * depth, ub, worker, workers, false, transferBytes);
                            Move(scale + offset / 32, source.scale + offset / 32, 8 * depth, ub, worker, workers, false, transferBytes);
                        }
                    }
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
                    DataSyncBarrier<MemDsbT::ALL>();
                    WriteGmByPassDCache(Line(m, slot, worker), int32_t(row / 256 + 1));
                    DataSyncBarrier<MemDsbT::ALL>();
                }
            }
        }
    }
};
}
#endif
