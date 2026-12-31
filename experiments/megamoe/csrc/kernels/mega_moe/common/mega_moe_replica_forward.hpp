// Copyright (c) 2026, DeepEP contributors.
// Bounded replica-weight service for the BF16 Wave forward.

#pragma once

#include <cstdint>
#include "runtime/megamoe_udma_plan.hpp"
#include "mega_moe_bf16_wave_plan.hpp"
#include "mega_moe_peer_slots.hpp"

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGA_MOE_REPLICA_HOST_DEVICE __host_aicore__
#else
#define MEGA_MOE_REPLICA_HOST_DEVICE
#endif

#if defined(__NPU_DEVICE__)
#include "shmem.h"
#include "timer/ascend_timer_device.hpp"
#ifdef DEEPEP_MEGAMOE_UDMA
#include "mega_moe_utils.hpp"
#endif
#endif

namespace MegaMoeReplicaForward {

constexpr uint32_t kDescriptorWords = MegaMoeBalance::kForwardDescriptorWords;
constexpr uint32_t kReadyLineWords = MegaMoeBalance::kReadyLineInts;
constexpr uint32_t kCopyElements = MegaMoeBalance::kCopyElements;  // One bounded 8 KiB BF16 transfer.

// The existing AIV1 Dispatch, Combine, index and TopK-weight scratch remain
// live. Reserve our copy buffer after all of them, below the metadata region.
MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint64_t CopyUbBase(uint32_t hidden)
{
    return 8ULL * ((hidden + 31U) / 32U * 32U) + MegaMoeBF16Impl::Wave::kWeightUbBytes;
}

MEGA_MOE_REPLICA_HOST_DEVICE constexpr bool ScratchFits(uint32_t hidden, uint32_t world, uint32_t experts)
{
    return MegaMoeBF16Impl::Wave::ScratchFits(hidden, world, experts) &&
           CopyUbBase(hidden) + kCopyElements * sizeof(uint16_t) <=
           MegaMoeBF16Impl::Wave::MetadataUbBase(world, experts);
}

// Shared with the CPU protocol test. Each worker owns disjoint strided
// chunks, and advancing is independent of Dispatch/Combine ring credits.
constexpr uint32_t kStripeColumns = 256;

struct CopyCursor {
    uint32_t physical, firstExpert, worker, workers, matrix, hidden, ffn;
    uint32_t ordinal = 0, stripe = 0;
    uint64_t chunk;

    MEGA_MOE_REPLICA_HOST_DEVICE constexpr CopyCursor(uint32_t slots, uint32_t first, uint32_t workerIndex,
                                                       uint32_t workerCount, uint32_t h, uint32_t f, uint32_t projection)
        : physical(slots), firstExpert(slots ? first % slots : 0U), worker(workerIndex), workers(workerCount),
          matrix(projection), hidden(h), ffn(f), chunk(workerIndex) {}
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr bool Pending() const { return ordinal < physical; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Slot() const { return (firstExpert + ordinal) % physical; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Columns() const { return matrix ? hidden : ffn; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Depth() const { return matrix ? ffn : hidden; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Width() const {
        const uint32_t left = Columns() - stripe * kStripeColumns;
        return left < kStripeColumns ? left : kStripeColumns;
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint64_t Plane() const { return uint64_t(hidden) * ffn; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint64_t HalfElements() const { return uint64_t(Width()) * Depth(); }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint64_t HalfChunks() const {
        return (HalfElements() + kCopyElements - 1) / kCopyElements;
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint32_t Count() const {
        if (chunk >= HalfChunks() * (matrix ? 1U : 2U)) return 0;
        const uint64_t left = HalfElements() - (chunk % HalfChunks()) * kCopyElements;
        return left < kCopyElements ? static_cast<uint32_t>(left) : kCopyElements;
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr uint64_t Offset() const {
        return (chunk / HalfChunks()) * Plane() + uint64_t(stripe) * kStripeColumns * Depth()
               + (chunk % HalfChunks()) * kCopyElements;
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr void AdvanceChunk() { chunk += workers; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr void AdvanceMatrix() { ++ordinal; stripe = 0; chunk = worker; }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr void SkipHome(uint32_t home) {
        while (Pending() && Slot() < home) AdvanceMatrix();
    }
    MEGA_MOE_REPLICA_HOST_DEVICE constexpr void AdvanceStripe() {
        ++stripe;
        chunk = worker;
        if (stripe * kStripeColumns >= Columns()) AdvanceMatrix();
    }
};

struct WeightGetSlice {
    uint32_t offset, bytes;
};

MEGA_MOE_REPLICA_HOST_DEVICE constexpr WeightGetSlice SplitWeightGet(
    uint32_t bytes, uint32_t worker, uint32_t workers)
{
    const uint32_t blocks = bytes / 32U;
    const uint32_t count = blocks / workers, extra = blocks % workers;
    return {(worker * count + (worker < extra ? worker : extra)) * 32U,
            (count + (worker < extra ? 1U : 0U)) * 32U};
}

#if defined(__NPU_DEVICE__)

// BalancePlan owns the descriptor ABI. All descriptor words are immutable for a
// forward: base offset, W1 offset, W2 offset, physical-map pointer, ready
// pointer, home experts, physical experts, AIV1 workers. Offsets are bytes;
// W1/W2 offsets are relative to the appended balance region at base offset.
struct Descriptor {
    uint64_t inboxReadyOffset = 0, baseOffset = 0, weightOffset[2] = {0, 0};
    __gm__ int32_t* map = nullptr;
    __gm__ int32_t* ready = nullptr;
    __gm__ uint64_t* peerHomeWeights = nullptr;
    uint32_t home = 0, physical = 0, workers = 0;

    __aicore__ inline explicit Descriptor(GM_ADDR address)
    {
        if (address == nullptr) return;
        auto* words = reinterpret_cast<__gm__ uint64_t*>(address);
        baseOffset = words[MegaMoeBalance::kBaseOffset];
        inboxReadyOffset = words[MegaMoeBalance::kInboxReadyOffset];
        weightOffset[0] = words[MegaMoeBalance::kWeight1Offset];
        weightOffset[1] = words[MegaMoeBalance::kWeight2Offset];
        map = reinterpret_cast<__gm__ int32_t*>(words[MegaMoeBalance::kPhysicalMap]);
        ready = reinterpret_cast<__gm__ int32_t*>(words[MegaMoeBalance::kReady]);
        peerHomeWeights = reinterpret_cast<__gm__ uint64_t*>(words[MegaMoeBalance::kPeerHomeWeights]);
        home = static_cast<uint32_t>(words[MegaMoeBalance::kHomeExperts]);
        physical = static_cast<uint32_t>(words[MegaMoeBalance::kPhysicalExperts]);
        workers = static_cast<uint32_t>(words[MegaMoeBalance::kAicWorkers]);
    }

    __aicore__ inline __gm__ int32_t* InboxReady(GM_ADDR window, uint32_t matrix, uint32_t replica, uint32_t worker) const
    {
        return reinterpret_cast<__gm__ int32_t*>(window + baseOffset + inboxReadyOffset) +
               ((uint64_t(matrix) * (physical - home) + replica) * workers + worker) * kReadyLineWords;
    }

    __aicore__ inline __gm__ int32_t* Ready(uint32_t matrix, uint32_t slot, uint32_t worker) const
    {
        return ready + ((uint64_t(matrix) * physical + slot) * workers + worker) * kReadyLineWords;
    }
};

__aicore__ inline bool IsReplica(GM_ADDR address, uint32_t slot)
{
    if (address == nullptr) return false;
    auto* words = reinterpret_cast<__gm__ uint64_t*>(address);
    return slot >= words[MegaMoeBalance::kHomeExperts];
}

__aicore__ inline void WaitWeight(GM_ADDR address, uint32_t matrix, uint32_t slot, uint32_t stripe)
{
    if (address == nullptr) return;
    const Descriptor descriptor(address);
    if (slot < descriptor.home) return;  // The caller materialized home weights before launch.
    for (uint32_t worker = 0; worker < descriptor.workers; ++worker) {
        while (AscendC::ReadGmByPassDCache(descriptor.Ready(matrix, slot, worker)) < static_cast<int32_t>(stripe + 1)) {
        }
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    AscendC::SyncFunc<AscendC::HardEvent::S_MTE2>();
}

// Shared worker slice & 2-slot UB ping-pong transfer for OwnerPush and CopyService.
// Both sender and receiver compute the exact same contiguous 32B-aligned worker slice
// per stripe half so per-worker InboxReady remains race-free without cross-core barriers.
struct StripeSlice {
    uint64_t begin;
    uint64_t count;
};

__aicore__ inline StripeSlice WorkerStripeSlice(uint64_t halfElements, uint32_t worker, uint32_t workers)
{
    const uint64_t blocks = (halfElements + 15ULL) / 16ULL;
    const uint64_t base = blocks / workers;
    const uint64_t extra = blocks % workers;
    const uint64_t firstBlock = uint64_t(worker) * base + (worker < extra ? worker : extra);
    const uint64_t numBlocks = base + (worker < extra ? 1ULL : 0ULL);
    const uint64_t begin = firstBlock * 16ULL;
    if (begin >= halfElements || numBlocks == 0ULL) return {halfElements, 0ULL};
    const uint64_t end = begin + numBlocks * 16ULL;
    return {begin, (end < halfElements ? end : halfElements) - begin};
}

__aicore__ inline uint32_t PingPongSlotElements(uint32_t hidden, uint32_t world, uint32_t physical)
{
    const uint32_t ubBase = static_cast<uint32_t>(CopyUbBase(hidden));
    const uint32_t ubEnd = MegaMoeBF16Impl::Wave::MetadataUbBase(world, physical);
    if (ubEnd <= ubBase) return 0U;
    const uint32_t availBytes = ubEnd - ubBase;
    const uint32_t halfElements = ((availBytes / 2U) / static_cast<uint32_t>(sizeof(bfloat16_t))) & ~15U;
    constexpr uint32_t kMaxPingElements = 32768U;  // 64 KiB per slot (2 x 64 KiB = 128 KiB)
    return halfElements > kMaxPingElements ? kMaxPingElements : halfElements;
}

// Uses EVENT_ID4 / EVENT_ID5 (unused on Forward AIV1) and drains completely before returning.
__aicore__ inline void CopyStripePingPong(GM_ADDR dstBase, GM_ADDR srcBase, uint64_t planeElements,
                                          uint64_t stripeOffset, uint64_t halfElements, uint32_t halves,
                                          uint32_t worker, uint32_t workers, uint32_t hidden, uint32_t world,
                                          uint32_t physical, bool localSource)
{
    const StripeSlice slice = WorkerStripeSlice(halfElements, worker, workers);
    if (slice.count == 0ULL) return;
    AscendC::GlobalTensor<bfloat16_t> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(srcBase));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dstBase));
    input.SetL2CacheHint(localSource ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                     : AscendC::CacheMode::CACHE_MODE_DISABLE);
    output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    const uint32_t ubBase = static_cast<uint32_t>(CopyUbBase(hidden));
    const uint32_t pingElements = PingPongSlotElements(hidden, world, physical);
    if (pingElements >= 1024U) {
        AscendC::LocalTensor<bfloat16_t> slots[2] = {
            AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECIN, ubBase, pingElements),
            AscendC::LocalTensor<bfloat16_t>(
                AscendC::TPosition::VECIN, ubBase + pingElements * static_cast<uint32_t>(sizeof(bfloat16_t)),
                pingElements),
        };
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        uint32_t slot = 0U;
        for (uint32_t half = 0U; half < halves; ++half) {
            const uint64_t baseOff = uint64_t(half) * planeElements + stripeOffset + slice.begin;
            for (uint64_t pos = 0ULL; pos < slice.count; pos += pingElements, slot ^= 1U) {
                const uint32_t count = static_cast<uint32_t>(
                    slice.count - pos < pingElements ? (slice.count - pos) : pingElements);
                const auto ev = slot ? EVENT_ID5 : EVENT_ID4;
                AscendC::DataCopyExtParams cp{1U, count * static_cast<uint32_t>(sizeof(bfloat16_t)), 0U, 0U, 0U};
                AscendC::DataCopyPadExtParams<bfloat16_t> pad{false, 0U, 0U, 0U};
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
                AscendC::DataCopyPad(slots[slot], input[baseOff + pos], cp, pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
                AscendC::DataCopyPad(output[baseOff + pos], slots[slot], cp);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
    } else {
        AscendC::LocalTensor<bfloat16_t> scratch{AscendC::TPosition::VECIN, ubBase, kCopyElements};
        for (uint32_t half = 0U; half < halves; ++half) {
            const uint64_t baseOff = uint64_t(half) * planeElements + stripeOffset + slice.begin;
            for (uint64_t pos = 0ULL; pos < slice.count; pos += kCopyElements) {
                const uint32_t count = static_cast<uint32_t>(
                    slice.count - pos < kCopyElements ? (slice.count - pos) : kCopyElements);
                AscendC::DataCopyExtParams cp{1U, count * static_cast<uint32_t>(sizeof(bfloat16_t)), 0U, 0U, 0U};
                AscendC::DataCopyPadExtParams<bfloat16_t> pad{false, 0U, 0U, 0U};
                AscendC::DataCopyPad(scratch, input[baseOff + pos], cp, pad);
                AscendC::SyncFunc<AscendC::HardEvent::MTE2_MTE3>();
                AscendC::DataCopyPad(output[baseOff + pos], scratch, cp);
                AscendC::SyncFunc<AscendC::HardEvent::MTE3_MTE2>();
            }
        }
    }
    AscendC::SyncFunc<AscendC::HardEvent::MTE3_S>();
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
}

// High-throughput 2-slot UB ping-pong contiguous BF16 copy on Forward AIV1
// (uses CopyUbBase + EVENT_ID4/5, drained completely before returning).
__aicore__ inline void CopyContiguousPingPong(GM_ADDR dstBase, GM_ADDR srcBase, uint64_t elements, uint32_t hidden,
                                              uint32_t world, uint32_t physical, bool localSource)
{
    if (elements == 0ULL) return;
    AscendC::GlobalTensor<bfloat16_t> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(srcBase));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dstBase));
    input.SetL2CacheHint(localSource ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                     : AscendC::CacheMode::CACHE_MODE_DISABLE);
    output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    const uint32_t ubBase = static_cast<uint32_t>(CopyUbBase(hidden));
    const uint32_t pingElements = PingPongSlotElements(hidden, world, physical);
    if (pingElements >= 1024U) {
        AscendC::LocalTensor<bfloat16_t> slots[2] = {
            AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECIN, ubBase, pingElements),
            AscendC::LocalTensor<bfloat16_t>(
                AscendC::TPosition::VECIN, ubBase + pingElements * static_cast<uint32_t>(sizeof(bfloat16_t)),
                pingElements),
        };
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        uint32_t slot = 0U;
        for (uint64_t pos = 0ULL; pos < elements; pos += pingElements, slot ^= 1U) {
            const uint32_t count = static_cast<uint32_t>(
                elements - pos < pingElements ? (elements - pos) : pingElements);
            const auto ev = slot ? EVENT_ID5 : EVENT_ID4;
            AscendC::DataCopyExtParams cp{1U, count * static_cast<uint32_t>(sizeof(bfloat16_t)), 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<bfloat16_t> pad{false, 0U, 0U, 0U};
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
            AscendC::DataCopyPad(slots[slot], input[pos], cp, pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
            AscendC::DataCopyPad(output[pos], slots[slot], cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
    } else {
        AscendC::LocalTensor<bfloat16_t> scratch{AscendC::TPosition::VECIN, ubBase, kCopyElements};
        for (uint64_t pos = 0ULL; pos < elements; pos += kCopyElements) {
            const uint32_t count = static_cast<uint32_t>(
                elements - pos < kCopyElements ? (elements - pos) : kCopyElements);
            AscendC::DataCopyExtParams cp{1U, count * static_cast<uint32_t>(sizeof(bfloat16_t)), 0U, 0U, 0U};
            AscendC::DataCopyPadExtParams<bfloat16_t> pad{false, 0U, 0U, 0U};
            AscendC::DataCopyPad(scratch, input[pos], cp, pad);
            AscendC::SyncFunc<AscendC::HardEvent::MTE2_MTE3>();
            AscendC::DataCopyPad(output[pos], scratch, cp);
            AscendC::SyncFunc<AscendC::HardEvent::MTE3_MTE2>();
        }
    }
}

// AIV1 writes directly from canonical owner weights to a symmetric inbox at
// each participating destination. Its local copy service retains per-call
// weights for reverse-order backward. The grad planes are idle until backward.
class OwnerPush {
public:
    __aicore__ inline OwnerPush(GM_ADDR address, GM_ADDR localWindow, uint32_t rank, uint32_t world, uint32_t worker,
                                uint32_t hidden, uint32_t ffn, uint64_t w1, uint64_t w2,
                                MegaMoeTrainTimerDevice* timer)
        : desc_(address), world_(world), worker_(worker), hidden_(hidden), ffn_(ffn), timer_(timer)
    {
        weights_[0] = w1;
        weights_[1] = w2;
        if (!desc_.inboxReadyOffset) return;
        const MegaMoeBalance::WindowLayout layout(world, hidden, ffn, desc_.home, desc_.physical - desc_.home);
        targets_.Init(localWindow + desc_.baseOffset, layout, worker);
        for (uint32_t peer = 0; peer < world; ++peer) {
            for (uint32_t slot = desc_.home; slot < desc_.physical; ++slot) {
                const int32_t id = AscendC::ReadGmByPassDCache(desc_.map + peer * desc_.physical + slot);
                if (id < static_cast<int32_t>(rank * desc_.home) ||
                    id >= static_cast<int32_t>((rank + 1) * desc_.home)) continue;
                targets_.Set(count_++, (peer << 16) | ((slot - desc_.home) << 8) | (id - rank * desc_.home));
            }
        }
    }

    __aicore__ inline bool Pending() const { return count_ && matrix_ < 2; }
    __aicore__ inline bool PendingW1() const { return count_ && matrix_ == 0; }

    __aicore__ inline bool Step(GM_ADDR const* windows)
    {
        if (!Pending()) return false;
        const uint32_t target = targets_.Get(index_);
        const uint32_t peer = target >> 16, slot = (target >> 8) & 255U, expert = target & 255U;
        CopyCursor cursor(1, 0, worker_, desc_.workers, hidden_, ffn_, matrix_);
        cursor.stripe = stripe_;
        const uint64_t elements = cursor.Plane() * (matrix_ ? 1U : 2U);
        const uint32_t column = stripe_ * kStripeColumns;
        MegaMoeTrainTimerPassiveScope capture(timer_, matrix_ ? MegaMoeTrainTimer::AIV_OWNER_W2_PUSH :
            MegaMoeTrainTimer::AIV_OWNER_W1_PUSH, desc_.home + slot, 0, 1, column, 1, kStripeColumns,
            cursor.Depth(), cursor.Width(), 0, peer);
        GM_ADDR srcBase = reinterpret_cast<GM_ADDR>(weights_[matrix_]) +
                          uint64_t(expert) * elements * sizeof(bfloat16_t);
        GM_ADDR dstBase = windows[peer] + desc_.baseOffset + desc_.weightOffset[matrix_] +
                          uint64_t(slot) * elements * sizeof(bfloat16_t);
        const uint64_t stripeOffset = uint64_t(stripe_) * kStripeColumns * cursor.Depth();
        CopyStripePingPong(dstBase, srcBase, cursor.Plane(), stripeOffset,
                           cursor.HalfElements(), matrix_ ? 1U : 2U, worker_, desc_.workers, hidden_, world_,
                           desc_.physical, true);
        // On multi-node fabrics, fence posted remote MTE3 stripe writes in peer
        // HBM with a non-posted readback before publishing InboxReady via Scalar.
        const StripeSlice slice = WorkerStripeSlice(cursor.HalfElements(), worker_, desc_.workers);
        if (slice.count > 0ULL) {
            const uint64_t lastHalf = matrix_ ? 0ULL : 1ULL;
            const uint64_t lastElem =
                (lastHalf * cursor.Plane() + stripeOffset + slice.begin + slice.count - 1ULL) & ~1ULL;
            const uint32_t fence =
                AscendC::ReadGmByPassDCache(reinterpret_cast<__gm__ uint32_t*>(dstBase) + (lastElem / 2ULL));
            if (fence == 0x5a5a5a5aU) AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AscendC::WriteGmByPassDCache(desc_.InboxReady(windows[peer], matrix_, slot, worker_), int32_t(stripe_ + 1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        // First Gate+Up stripe at every destination before the second stripe;
        // W2 is not on the first replica Gate/Up dependency chain.
        if (++index_ == count_) {
            index_ = 0;
            if (++stripe_ * kStripeColumns >= cursor.Columns()) {
                ++matrix_;
                stripe_ = 0;
            }
        }
        return true;
    }
private:
    Descriptor desc_;
    uint32_t world_, worker_, hidden_, ffn_;
    MegaMoeTrainTimerDevice* timer_;
    uint64_t weights_[2];
    // The owner-push path is selected by the online MoonEP planner.
    MegaMoeBalance::PeerSlots targets_;
    uint32_t count_ = 0, index_ = 0, stripe_ = 0, matrix_ = 0;
};

// Every AIV1 worker has its own cursor and 64-byte completion line. No service
// step waits for another core, an AIC, or an activation/slot credit. This is
// essential when the first rotated Wave is a replica or the X ring is full.
// AIV1 services W1 and W2. Each producer line is a monotonic stripe watermark.
// W1 publishes a stripe only after both Gate and Up retire.
class CopyService {
public:
    __aicore__ inline CopyService(GM_ADDR address, uint32_t rank, uint32_t hidden, uint32_t ffn,
                                  uint32_t worker, uint32_t firstExpert, uint32_t matrix,
                                  MegaMoeTrainTimerDevice* timer, uint32_t world = MegaMoeBalance::kMaxWorld)
        : descriptor_(address), rank_(rank), world_(world), hidden_(hidden), worker_(worker), timer_(timer),
          cursor_(descriptor_.physical, firstExpert, worker, descriptor_.workers, hidden, ffn, matrix)
    {
    }

    __aicore__ inline bool Pending() const
    {
        return descriptor_.ready != nullptr && cursor_.Pending();
    }

    __aicore__ inline bool Step(GM_ADDR const* peerWindows, GM_ADDR weight1, GM_ADDR weight2,
                                uint32_t replicaWeightOffset = 0U)
    {
        if (!Pending()) return false;
        const uint32_t matrix = cursor_.matrix;
        const uint32_t slot = cursor_.Slot();
        if (slot < descriptor_.home) {
            cursor_.AdvanceMatrix();
            return true;
        }
        const int32_t logical = AscendC::ReadGmByPassDCache(
            descriptor_.map + uint64_t(rank_) * descriptor_.physical + slot);
        if (logical < 0) {
            cursor_.AdvanceMatrix();
            return true;
        }
        const uint64_t elements = cursor_.Plane() * (matrix ? 1U : 2U);
        const bool pushed = descriptor_.inboxReadyOffset != 0;
        if (pushed && AscendC::ReadGmByPassDCache(descriptor_.InboxReady(
                peerWindows[rank_], matrix, slot - descriptor_.home, worker_)) < static_cast<int32_t>(cursor_.stripe + 1)) {
            return false;  // The caller can dispatch, push or release credits meanwhile.
        }
        if (pushed) {
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            AscendC::SyncFunc<AscendC::HardEvent::S_MTE2>();
        }
        const auto stage = matrix ? MegaMoeTrainTimer::AIV_W2_STRIPE_READY : MegaMoeTrainTimer::AIV_W1_STRIPE_READY;
        const uint32_t stripeStart = cursor_.stripe * kStripeColumns;
        const uint32_t source = static_cast<uint32_t>(logical) / descriptor_.home;
        const uint32_t expert = static_cast<uint32_t>(logical) % descriptor_.home;
        {
            MegaMoeTrainTimerPassiveScope stripeScope(timer_, stage, slot, 0, 1, stripeStart, 1, kStripeColumns,
                                                      cursor_.Depth(), cursor_.Width(), 0, source);
            GM_ADDR sourceBase =
                (!pushed && descriptor_.peerHomeWeights != nullptr)
                    ? reinterpret_cast<GM_ADDR>(aclshmem_ptr(
                          reinterpret_cast<GM_ADDR>(AscendC::ReadGmByPassDCache(
                              descriptor_.peerHomeWeights + static_cast<uint64_t>(matrix) * MegaMoeBalance::kMaxWorld)),
                          static_cast<int>(source)))
                    : (peerWindows[pushed ? rank_ : source] + descriptor_.baseOffset + descriptor_.weightOffset[matrix]);
            GM_ADDR srcSlot = sourceBase + uint64_t(pushed ? slot - descriptor_.home : expert) * elements * sizeof(bfloat16_t);
            GM_ADDR dstSlot = (matrix == 0U ? weight1 : weight2) +
                              uint64_t(slot - replicaWeightOffset) * elements * sizeof(bfloat16_t);
            // Remote OwnerPush writes into our local symmetric inbox bypassing
            // local L2 cache; always read pushed stripes with CACHE_MODE_DISABLE.
            CopyStripePingPong(dstSlot, srcSlot, cursor_.Plane(),
                               uint64_t(cursor_.stripe) * kStripeColumns * cursor_.Depth(), cursor_.HalfElements(),
                               matrix ? 1U : 2U, worker_, descriptor_.workers, hidden_, world_, descriptor_.physical,
                               !pushed && source == rank_);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
            AscendC::WriteGmByPassDCache(descriptor_.Ready(matrix, slot, worker_),
                                         static_cast<int32_t>(cursor_.stripe + 1));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        }
        cursor_.AdvanceStripe();
        return true;
    }

private:
    Descriptor descriptor_;
    uint32_t rank_, world_, hidden_, worker_;
    MegaMoeTrainTimerDevice* timer_;
    CopyCursor cursor_;
};

#ifdef DEEPEP_MEGAMOE_UDMA
// One stripe of one projection and replica per worker is outstanding. The
// token QP may make progress between submission and retirement of the weight QP.
class AsyncGetService {
public:
    __aicore__ inline AsyncGetService(GM_ADDR address, uint32_t rank, uint32_t hidden, uint32_t ffn,
                                      uint32_t block, uint32_t blocks, uint32_t workers, uint32_t firstExpert,
                                      uint32_t offset, MegaMoeTrainTimerDevice* timer,
                                      uint32_t world = 0, uint32_t ranksPerNode = 0, uint32_t sparseLanes = 0)
        : desc_(address), rank_(rank), block_(block), blocks_(blocks), qp_(blocks + block), workers_(workers),
          offset_(offset), world_(world), ranksPerNode_(ranksPerNode), sparseLanes_(sparseLanes), timer_(timer),
          w1_(desc_.physical, firstExpert, block, workers, hidden, ffn, 0),
          w2_(desc_.physical, firstExpert, block, workers, hidden, ffn, 1)
    {}

    __aicore__ inline bool Pending() const
    {
        return block_ < workers_ && (w1_.Pending() || w2_.Pending());
    }

    __aicore__ inline bool Step(GM_ADDR localWindow, GM_ADDR weight1, GM_ADDR weight2)
    {
        if (!Pending()) return false;
        if (inFlight_) {
            auto& active = w1_.Pending() ? w1_ : w2_;
            retireReplica(active);
            // Immediately issue the next stripe so the weight UDMA QP stays
            // continuously in flight behind the next DispatchWave / CombineSlice.
            if (!Pending()) return true;
        }
        auto& cursor = w1_.Pending() ? w1_ : w2_;
        // Home weights are already resident. Do not consume one dispatch
        // opportunity per local slot before posting the first replica stripe.
        cursor.SkipHome(desc_.home);
        if (!cursor.Pending()) return true;
        const auto slot = cursor.Slot();
        const auto expert = AscendC::ReadGmByPassDCache(desc_.map + uint64_t(rank_) * desc_.physical + slot);
        if (expert < 0) {
            cursor.AdvanceMatrix();
            return true;
        }
        peer_ = uint32_t(expert) / desc_.home;
        activeUdma_ = MegaMoeUdmaPlan::UseUdmaForPeer(rank_, peer_, world_, ranksPerNode_, sparseLanes_);
        activeLane_ = block_;
        activeLanes_ = workers_;
        if (sparseLanes_ > 0U && activeUdma_) {
            uint32_t lane = 0U;
            if (!MegaMoeUdmaPlan::WeightPeerLane(rank_, peer_, qp_, world_, ranksPerNode_,
                                                 blocks_, blocks_ + workers_, sparseLanes_, lane)) {
                cursor.AdvanceStripe();
                return true;
            }
            activeLane_ = lane;
            activeLanes_ = MegaMoeUdmaPlan::SparseWeightLanes(sparseLanes_);
        }
        timerStage_ = cursor.matrix ? MegaMoeTrainTimer::AIV_W2_STRIPE_READY : MegaMoeTrainTimer::AIV_W1_STRIPE_READY;
        if (timer_ != nullptr && timer_->Enabled()) {
            timer_->SetSlice(slot, 0, 1);
            timer_->SetTaskShape(1, kStripeColumns, 0, cursor.Depth(), cursor.Width());
            timer_->SetTaskContext(-1, 0);
            timerIndex_ = timer_->BeginPassiveInterval(timerStage_, cursor.stripe * kStripeColumns, kStripeColumns);
        }
        SubmitForwardReplicaGet(cursor, uint32_t(expert) % desc_.home, localWindow,
                                cursor.matrix ? weight2 : weight1);
        inFlight_ = true;
        return true;
    }

private:
    __aicore__ inline void SubmitForwardReplicaGet(const CopyCursor& cursor, uint32_t expert, GM_ADDR localWindow,
                                                  GM_ADDR weights)
    {
        constexpr uint32_t elementBytes = sizeof(bfloat16_t);
        const uint64_t plane = cursor.Plane() * elementBytes;
        const uint64_t expertBytes = plane * (cursor.matrix ? 1U : 2U);
        const uint64_t stripeOffset = uint64_t(cursor.stripe) * kStripeColumns * cursor.Depth() * elementBytes;
        GM_ADDR symBase = (desc_.peerHomeWeights != nullptr)
                              ? reinterpret_cast<GM_ADDR>(AscendC::ReadGmByPassDCache(
                                    desc_.peerHomeWeights +
                                    static_cast<uint64_t>(cursor.matrix) * MegaMoeBalance::kMaxWorld))
                              : (localWindow + desc_.baseOffset + desc_.weightOffset[cursor.matrix]);
        auto* src = symBase + expert * expertBytes;
        auto* dst = weights + uint64_t(cursor.Slot() - offset_) * expertBytes;
        if (!activeUdma_) {
            // The shared MTE implementation bounds both UB slots and fences
            // the final store before any worker publishes stripe readiness.
            GM_ADDR localSrc = peer_ == rank_ ? src : reinterpret_cast<GM_ADDR>(aclshmem_ptr(src, static_cast<int>(peer_)));
            CopyStripePingPong(dst, localSrc, cursor.Plane(), stripeOffset / elementBytes, cursor.HalfElements(),
                               cursor.matrix ? 1U : 2U, activeLane_, activeLanes_, cursor.hidden, world_,
                               desc_.physical, peer_ == rank_);
            return;
        }
        const auto part = SplitWeightGet(cursor.Width() * cursor.Depth() * elementBytes, activeLane_, activeLanes_);
        for (uint32_t half = 0; half < (cursor.matrix ? 1U : 2U); ++half) {
            const uint64_t begin = half * plane + stripeOffset + part.offset;
            if (part.bytes == 0U) continue;
            aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(dst + begin, src + begin, nullptr, part.bytes, peer_, qp_);
        }
    }

    __aicore__ inline void PublishForwardReplicaGet(const CopyCursor& cursor)
    {
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        for (uint32_t line = activeLane_; line < desc_.workers; line += activeLanes_)
            AscendC::WriteGmByPassDCache(desc_.Ready(cursor.matrix, cursor.Slot(), line),
                                          static_cast<int32_t>(cursor.stripe + 1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    }

    __aicore__ inline void retireReplica(CopyCursor& cursor)
    {
        if (activeUdma_) aclshmemx_udma_qp_quiet(peer_, qp_);
        PublishForwardReplicaGet(cursor);
        if (timer_ != nullptr && timerIndex_ >= 0) timer_->EndPassiveInterval(timerStage_, timerIndex_);
        timerIndex_ = -1;
        cursor.AdvanceStripe();
        inFlight_ = false;
    }

    Descriptor desc_;
    uint32_t rank_, block_, blocks_, qp_, workers_, offset_, world_, ranksPerNode_, sparseLanes_, peer_ = 0;
    uint32_t activeLane_ = 0, activeLanes_ = 1;
    bool activeUdma_ = false;
    MegaMoeTrainTimerDevice* timer_;
    CopyCursor w1_, w2_;
    bool inFlight_ = false;
    int timerIndex_ = -1;
    MegaMoeTrainTimer::DynamicTimingType timerStage_ = MegaMoeTrainTimer::AIV_W1_STRIPE_READY;
};
#endif

#endif  // __NPU_DEVICE__

}  // namespace MegaMoeReplicaForward

#undef MEGA_MOE_REPLICA_HOST_DEVICE
