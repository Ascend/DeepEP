// Copyright (c) 2026, FlexBal contributors
// Tile publication and FP32 Owner SUM, adapted from FlexBal's mega_moe_gradient_pipe.h.
#pragma once
#include "runtime/megamoe_udma_plan.hpp"
#include "mega_moe_peer_slots.hpp"
#include "mega_moe_flexbal_training.hpp"

namespace MegaMoeBalance {
// One writer (AIV0) decides both the remaining SUM suffix and the second
// fold. AIV1 requests the suffix only after completing its own fold.
enum OwnerReply : int32_t { AssistSum = 1, OwnerComplete = 2, OwnerBusy = 3 };

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr int32_t OwnerReplyFor(bool share, bool dualFold)
{
    return share ? AssistSum : dualFold ? OwnerBusy : OwnerComplete;
}

// One unit is one plane of one ready 128x256 tile. A helper that must
// still fold dX/dP cannot start SUM immediately. Leave short suffixes
// on the owner to overlap that second fold and avoid rebuilding the queue.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr bool WorthOwnerAssist(uint64_t planes, bool secondFold)
{
    return planes >= (secondFold ? 10U : 4U);
}

// One round-robin over all active (projection, home) queues. The exact
// strided head, including the rotation, is preserved by OwnerAssistCut.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint32_t OwnerQueueStart(uint32_t worker, uint64_t preceding)
{
    return (worker + 32U - uint32_t(preceding % 32U)) % 32U;
}

// Ownership stays worker-strided. Keep the first unresolved tile and any
// out-of-order completions on lane 0. The helper gets a contiguous suffix
// of at most half the still-live work (or all unstarted rounds when AIV0
// has no UDMA GET channel while AIV1 has an idle token QP), without
// inheriting a stale bitmap.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint64_t OwnerAssistCut(uint64_t head, uint64_t limit,
                                  uint32_t completed, uint32_t workers,
                                  bool donateAllUnstarted = false)
{
    if (head >= limit || !workers) return limit;
    const uint64_t rounds = (limit - head + workers - 1U) / workers;
    uint32_t used = 0, keep = 1;
    for (uint32_t i = 0; completed; ++i, completed >>= 1U) {
        used += completed & 1U;
        keep = i + 1U;
    }
    if (rounds <= keep || used >= rounds) return limit;
    if (donateAllUnstarted) return head + uint64_t(keep) * workers;
    const uint64_t half = (rounds - used) / 2U;
    if (!half) return limit;
    return head + (rounds - half < keep ? keep : rounds - half) * workers;
}

// 56-way UDMA-engine-weighted bijection over [0, tileCount) across 32 worker
// pairs: pairs [0, laneLimit) have 2 UDMA engines (AIV0 weight QP + AIV1 token
// QP) and receive 2 tiles per (workers + laneLimit)-tile block; pairs
// [laneLimit, workers) have 1 UDMA engine (AIV1 token QP) and receive 1 tile
// per block. Every tile is interleaved across Cube waves and visited once.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint64_t WeightedOwnerCount(uint32_t worker, uint64_t tileCount,
                                      uint32_t workers = 32U, uint32_t laneLimit = 24U)
{
    const uint64_t block = uint64_t(workers) + laneLimit;
    const uint64_t full = tileCount / block;
    const uint64_t rem = tileCount % block;
    if (worker < laneLimit) {
        const uint64_t slot = uint64_t(worker) * 2U;
        return full * 2U + (rem > slot ? 1U : 0U) + (rem > slot + 1U ? 1U : 0U);
    }
    const uint64_t slot = uint64_t(laneLimit) * 2U + (worker - laneLimit);
    return full + (rem > slot ? 1U : 0U);
}

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr uint64_t WeightedOwnerTile(uint32_t worker, uint64_t pos,
                                     uint32_t workers = 32U, uint32_t laneLimit = 24U)
{
    const uint64_t block = uint64_t(workers) + laneLimit;
    if (worker < laneLimit) {
        return (pos >> 1U) * block + uint64_t(worker) * 2U + (pos & 1U);
    }
    return pos * block + uint64_t(laneLimit) * 2U + (worker - laneLimit);
}
}  // namespace MegaMoeBalance

#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "timer/ascend_timer_device.hpp"

namespace MegaMoeBalance {
using namespace AscendC;

#if defined(__DAV_C310_VEC__)
// Each 64-element slice reads the home (or +0) and one or two BF16
// contributors. Preserve contributor order and round exactly once.
static constexpr Reg::CastTrait kReplicaExpandTrait{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                    Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait kReplicaRoundTrait{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <bool Local, bool TwoReplicas = false>
__simd_vf__ inline void AddReplicaInRegisters(__ubuf__ bfloat16_t* value, __ubuf__ bfloat16_t* other)
{
    for (uint16_t i = 0; i < 128U * 256U / 64U; ++i) {
        const uint32_t col = uint32_t(i) * 64U;
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<bfloat16_t> a, b, out;
        Reg::RegTensor<float> x, y, sum;
        if constexpr (Local) {
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(a, value + col);
            Reg::Cast<float, bfloat16_t, kReplicaExpandTrait>(x, a, mask);
        } else {
            Reg::Duplicate(x, 0.0f, mask);
        }
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b, other + col);
        Reg::Cast<float, bfloat16_t, kReplicaExpandTrait>(y, b, mask);
        Reg::Add(sum, x, y, mask);
        if constexpr (TwoReplicas) {
            Reg::RegTensor<bfloat16_t> c;
            Reg::RegTensor<float> z, result;
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(c, other + 128U * 256U + col);
            Reg::Cast<float, bfloat16_t, kReplicaExpandTrait>(z, c, mask);
            Reg::Add(result, sum, z, mask);
            Reg::Cast<bfloat16_t, float, kReplicaRoundTrait>(out, result, mask);
        } else {
            Reg::Cast<bfloat16_t, float, kReplicaRoundTrait>(out, sum, mask);
        }
        Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(value + col, out, mask);
    }
}
#endif

// The producer writes directly to its final local dW plane or its symmetric
// replica partial plane. A unique cache line releases that tile after FIX.
__aicore__ inline void PublishGradientTile(__gm__ uint64_t* flags, uint64_t epoch,
                                          uint32_t row, uint32_t col, uint32_t columns)
{
    if (flags == nullptr) return;
    SetFlag<HardEvent::FIX_S>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_S>(EVENT_ID0);
    DataSyncBarrier<MemDsbT::ALL>();
    WriteGmByPassDCache(flags + GradientTileIndex(row, col, columns) * kEpochLineWords, epoch);
    DataSyncBarrier<MemDsbT::ALL>();
}

// Publish two vertically adjacent 128x256 owner reduction tiles from one 256x256 W8A8 FIX tile
// under a single FIX_S + DSB pair (cutting synchronization overhead in half).
__aicore__ inline void PublishGradientTilePair(__gm__ uint64_t* flags, uint64_t epoch,
                                               uint32_t row, uint32_t col, uint32_t columns)
{
    if (flags == nullptr) return;
    SetFlag<HardEvent::FIX_S>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_S>(EVENT_ID0);
    DataSyncBarrier<MemDsbT::ALL>();
    WriteGmByPassDCache(flags + GradientTileIndex(row, col, columns) * kEpochLineWords, epoch);
    WriteGmByPassDCache(flags + GradientTileIndex(row + 128U, col, columns) * kEpochLineWords, epoch);
    DataSyncBarrier<MemDsbT::ALL>();
}

// Caller has already waited on FIX_S (e.g., via 1-tile ping-pong EVENT_ID6/7).
__aicore__ inline void WriteGradientTilePairFlags(__gm__ uint64_t* flags, uint64_t epoch,
                                                  uint32_t row, uint32_t col, uint32_t columns)
{
    if (flags == nullptr) return;
    DataSyncBarrier<MemDsbT::ALL>();
    WriteGmByPassDCache(flags + GradientTileIndex(row, col, columns) * kEpochLineWords, epoch);
    WriteGmByPassDCache(flags + GradientTileIndex(row + 128U, col, columns) * kEpochLineWords, epoch);
    DataSyncBarrier<MemDsbT::ALL>();
}

// One interval for a continuous polling spell, even when a producer is
// many scans away. Stop before borrowing work or entering tile service.
struct GradientPoll {
#ifdef DEEPEP_MEGAMOE_TIMER
    int index = -1;
    MegaMoeTrainTimerDevice* active = nullptr;
    MegaMoeTrainTimer::DynamicTimingType stage{};
#endif
    __aicore__ inline void Start(MegaMoeTrainTimerDevice* timer, MegaMoeTrainTimer::DynamicTimingType type,
                                 uint32_t expert, uint32_t row, uint32_t rows, uint32_t flags)
    {
#ifdef DEEPEP_MEGAMOE_TIMER
        if (active || !timer || !timer->Enabled()) return;
        active = timer;
        stage = type;
        const auto saved = timer->SaveMetadataContext();
        timer->SetScopedTask(expert, row, rows, UINT32_MAX, 0, 0, flags);
        index = timer->BeginPassiveInterval(stage, UINT32_MAX, 256);
        timer->RestoreMetadataContext(saved);
#endif
    }
    __aicore__ inline void Stop()
    {
#ifdef DEEPEP_MEGAMOE_TIMER
        if (active) active->EndPassiveInterval(stage, index);
        active = nullptr;
#endif
    }
};

struct GradientTiles {
    GM_ADDR regions[kMaxWorld]{};
    __gm__ int32_t* map = nullptr;
    uint32_t rank = 0, world = 0, home = 0, slots = 0, hidden = 0, ffn = 0;
    uint64_t epochOffset = 0, activeOffset = 0, flagOffset = 0, partialOffset[2]{};
    uint64_t tileCount[2]{};
    HomeMask sharedHomes;
    bool prefetchRemote = false, fp32 = false, packedPartials = false;
    bool transposedOutput = false;
    __aicore__ inline uint32_t OutputCols(uint32_t matrix) const
    {
        return transposedOutput ? (matrix ? hidden : 2U * ffn) : (matrix ? ffn : hidden);
    }
    bool singleRemoteBf16 = false;
    bool ownerPrefetch = false;
    bool balanceOwner = false;
    bool reuseAssistContributors = false;
    bool bf16RegisterSum = false;
    bool weightedOwnerDrain = false;
    static constexpr uint32_t kOwnerWeightLanes = 24U;
    // Only enable 56-way weighted owner partitioning and aggressive AIV0 24..31
    // donation when per-replica FP32 gradient volume is large (>= 1024 128x256
    // half-tiles = 128 MiB: DS Flash 1080, M6144 1152, P1 1680, DS Pro 2016).
    // Smaller models (e.g. P2small 588 tiles) perform better with rotated
    // 32-way queues and standard WorthOwnerAssist thresholding.
    static constexpr uint64_t kWeightedOwnerMinTiles = 1024U;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    static constexpr uint32_t partialBytes = kGradTileM * kGradTileN * sizeof(float);
    static constexpr uint32_t kMaxStagedSources = 4U;
    static constexpr uint32_t kScratchTilesPerLane = 2U * kMaxStagedSources;
    GM_ADDR udmaScratch = nullptr;
    uint32_t udmaQp = 0;

    uint32_t ownerNodeRanks = 0, ownerWorker = 0, ownerWorkers = 0, ownerTotalQps = 0, ownerSparseLanes = 0;
    bool assistUdmaReady = false;

    // Leave bandwidth for X replay and dX, favoring cross-node traffic
    // when the same rank has both local and remote contributors.
    static constexpr uint32_t earlyGetLanes = 20U;
    static constexpr uint32_t localGetLanes = 8U;
    __aicore__ inline bool CanPullOwner(uint32_t peer) const
    {
        if (peer == rank) return false;
        if (ownerSparseLanes > 0U) {
            // The peer mask already limits local GETs. Applying the dense
            // worker cap as well would exclude entire weight quartets.
            return MegaMoeUdmaPlan::WeightQpSelected(rank, peer, udmaQp, world, ownerNodeRanks,
                                                     ownerWorkers, ownerTotalQps, ownerSparseLanes);
        }
        return ownerWorker < localGetLanes || !ownerNodeRanks ||
               world <= ownerNodeRanks || peer / ownerNodeRanks != rank / ownerNodeRanks;
    }

    // Only bind after this AIV0 has retired its W1.T requests.
    __aicore__ inline void BindUdma(GM_ADDR scratch, uint32_t worker, uint32_t workers, uint32_t laneLimit,
                                    uint32_t sparseLanes = 0U)
    {
        if (!scratch || !sharedHomes.Any() || !fp32 || !packedPartials || !prefetchRemote) return;
        const uint32_t totalQps = aclshmemi_udma_qp_info_fetch()->qp_num;
        ownerWorker = worker;
        ownerWorkers = workers;
        ownerTotalQps = totalQps;
        ownerSparseLanes = sparseLanes;
        // Record whether AIV1 will have an idle token QP in dense mode so
        // non-UDMA AIV0 workers (24..31) can donate remaining tiles at handoff.
        assistUdmaReady = (sparseLanes == 0U && worker < totalQps);
        if (worker >= laneLimit) return;
        const uint32_t qp = workers + worker;
        if (qp >= totalQps) return;
        udmaQp = qp;
        udmaScratch = scratch + uint64_t(worker) * kScratchTilesPerLane * partialBytes;
    }

    // Called only on assisting AIV1 strictly after FenceReturnedDxDp() / RankFence(1)
    // has quieted all token QPs across all 32 AIV1 cores in dense mode.
    // Reuse this AIV1 core's own token QP (`qp = BackwardUdmaQueue()`) so the
    // L1-cached UDMA queue state stays strictly core-local with zero cross-core
    // handoff (and strictly disjoint from AIV0's weight QPs [workers, workers + laneLimit)).
    __aicore__ inline void BindAssistUdma(GM_ADDR scratch, uint32_t worker, uint32_t workers,
                                          uint32_t laneLimit, uint32_t qp, uint32_t sparseLanes = 0U)
    {
        if (!scratch || !sharedHomes.Any() || sparseLanes != 0U || !fp32 || !packedPartials ||
            !prefetchRemote || worker >= workers || qp >= workers) return;
        const uint32_t totalQps = aclshmemi_udma_qp_info_fetch()->qp_num;
        if (qp >= totalQps) return;
        ownerWorker = worker;
        ownerWorkers = workers;
        ownerTotalQps = totalQps;
        ownerSparseLanes = 0U;
        udmaQp = qp;
        udmaScratch = scratch + uint64_t(laneLimit + worker) * kScratchTilesPerLane * partialBytes;
    }
#endif

    // True defers sharedHomes to the caller's existing mixed-core fence.
    __aicore__ inline bool Init(GM_ADDR physicalMap, uint64_t baseOffset, uint32_t homeCount,
                                GM_ADDR const* windows, uint32_t rankId, uint32_t ranks,
                                uint32_t physical, uint32_t h, uint32_t f, bool prefetch, bool fp32Gradient, bool transposed,
                                bool packBf16 = false, bool allowSnapshot = false, bool localRegionOnly = false)
    {
        if (physicalMap == nullptr) return false;
        map = reinterpret_cast<__gm__ int32_t*>(physicalMap);
        rank = rankId;
        world = ranks;
        home = homeCount;
        slots = physical;
        hidden = h;
        ffn = f;
        prefetchRemote = prefetch;
        fp32 = fp32Gradient;
        // Every producer and every reader must select the same layout, even
        // on ranks with no local shared homes or no active guest slots.
        // Only full 256x256 tiles can be transposed. The two 128x256
        // publication lines per tile and the total window size are invariant.
        transposedOutput = transposed;
        packedPartials = (fp32 || packBf16) && h % 256 == 0 && f % 256 == 0;
        const WindowLayout layout = WindowLayout::W8A8(world, h, f, home, slots - home);
        if (localRegionOnly) {
            // AIC only publishes local partials and flags. The physical map
            // still spans all ranks, including the no-snapshot fallback.
            regions[rank] = windows[rank] + baseOffset;
        } else {
            for (uint32_t p = 0; p < world; ++p) regions[p] = windows[p] + baseOffset;
        }
        epochOffset = layout.epochOffset;
        activeOffset = layout.activeOffset;
        flagOffset = layout.tileReadyOffset;
        partialOffset[0] = layout.grad1Offset;
        partialOffset[1] = layout.grad2Offset;
        tileCount[0] = GradientTilesPerPlane(2 * f, h);
        tileCount[1] = GradientTilesPerPlane(h, f);
        // One word for the home mask. Each cached contributor uses the
        // remaining bits of a 16-bit entry for its absolute physical slot.
        const bool fits = home && home <= kSnapshotHomes && slots > home &&
                          world && world * slots <= kSnapshotSlots && slots - home <= kSnapshotIds;
        if (allowSnapshot && fits &&
            (reinterpret_cast<uint64_t>(map) & 31U) == 0 &&
            (reinterpret_cast<uint64_t>(regions[rank] + epochOffset) & 63U) == 0) return true;
        const int32_t first = rank * home;
        for (uint32_t p = 0; p < world; ++p) {
            for (uint32_t s = home; s < slots; ++s) {
                const int32_t local = ReadGmByPassDCache(map + p * slots + s) - first;
                if (local >= 0 && static_cast<uint32_t>(local) < home) sharedHomes.Set(local);
            }
        }
        return false;
    }

    // With replicas WindowLayout reserves 64 bytes before activeOffset.
    // +0 stays the peer-visible generation. +8 is local to this rank.
    __aicore__ inline __gm__ uint64_t* HomeMaskWord() const
    {
        return reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset + sizeof(uint64_t));
    }

    // Local part of the existing 64-byte epoch line. The header holds a
    // mask and a count. Six words hold four 16-bit (home, guest index)
    // entries each, in ascending peer/slot order. Overflow uses Collect's
    // original scan. Only the mapping is cached, never peer activation.
    static constexpr uint32_t kIndexedGuests = 24U;
    uint32_t indexedGuests = UINT32_MAX;

    static constexpr uint32_t kSnapshotIdBits = 11U;
    static constexpr uint32_t kSnapshotSlots = 1U << kSnapshotIdBits;
    static constexpr uint32_t kSnapshotHomes = 1U << (16U - kSnapshotIdBits);
    static constexpr uint32_t kSnapshotIds = 1024U / sizeof(int32_t);

    // Cumulative ends from the current kernel's offset cache, excluding offset 0.
    // Preserve Begin's previous=0, capacity clipping, write order and DSB.
    __aicore__ inline void BeginCached(const uint32_t* ends, uint64_t capacity, uint64_t epoch) const
    {
        WriteGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset), epoch);
        uint64_t previous = 0;
        for (uint32_t e = 0; e < slots; ++e) {
            const uint64_t end = ends[e];
            WriteGmByPassDCache(Active(rank) + e, static_cast<uint32_t>(end > previous && previous < capacity));
            previous = end;
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }

    // Only AIV0 worker 0. Reuse UB [16,17) KiB in peer order.
    // DataCopyPad rounds each guest row to a 32-byte UB block. Never inspect
    // padding, even when the final copy contains fewer rows than the batch.
    __aicore__ inline void PublishHomeMask(const uint32_t* ends = nullptr, uint64_t capacity = 0,
                                          uint64_t epoch = 0) const
    {
        const uint32_t width = slots - home;
        const uint32_t stride = (width + 7U) & ~7U;
        const uint32_t batch = kSnapshotIds / stride;
        LocalTensor<int32_t> ids{TPosition::VECIN, 16U * 1024U, kSnapshotIds};
        uint32_t mask = 0, count = 0;
        uint64_t word = 0;
        auto* header = HomeMaskWord();
        for (uint32_t base = 0; base < world; base += batch) {
            const uint32_t rows = world - base < batch ? world - base : batch;
            GlobalTensor<int32_t> guests;
            guests.SetGlobalBuffer(map + base * slots + home);
            if (base) SyncFunc<HardEvent::S_MTE2>();
            DataCopyPad(ids, guests, DataCopyExtParams{static_cast<uint16_t>(rows), width * 4U, home * 4U, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            // Only the independent map read may overlap Begin. Epoch and
            // mask share one line and remain ordered on the same writer.
            if (!base && ends) BeginCached(ends, capacity, epoch);
            SyncFunc<HardEvent::MTE2_S>();
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t j = 0; j < width; ++j) {
                    const uint32_t local = static_cast<uint32_t>(ids.GetValue(r * stride + j)) - rank * home;
                    if (local >= home) continue;
                    mask |= 1U << local;
                    if (count < kIndexedGuests) {
                        const uint32_t physical = (base + r) * slots + home + j;
                        word |= uint64_t((local << kSnapshotIdBits) | physical) << (16U * (count % 4U));
                        if (count % 4U == 3U) {
                            WriteGmByPassDCache(header + 1U + count / 4U, word);
                            word = 0;
                        }
                    }
                    ++count;
                }
            }
        }
        if (count <= kIndexedGuests && count % 4U)
            WriteGmByPassDCache(header + 1U + count / 4U, word);
        WriteGmByPassDCache(header, (uint64_t(count) << 32U) | mask);
        DataSyncBarrier<MemDsbT::ALL>();
    }

    __aicore__ inline void LoadHomeMask()
    {
        const uint64_t header = ReadGmByPassDCache(HomeMaskWord());
        sharedHomes.bits[0] = static_cast<uint32_t>(header);
        indexedGuests = static_cast<uint32_t>(header >> 32U);
        // Expanding the mapping cache must not switch the BF16 instruction path.
        // Preserve the old one- and two-guest register SUM eligibility, even on
        // list overflow where Collect must fall back to a full scan.
        bf16RegisterSum = !fp32 && indexedGuests != UINT32_MAX &&
                          hidden % 256U == 0U && ffn % 256U == 0U;
    }

    __aicore__ inline uint64_t Epoch() const
    {
        return ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset));
    }
    __aicore__ inline __gm__ uint32_t* Active(uint32_t peer) const
    {
        return reinterpret_cast<__gm__ uint32_t*>(regions[peer] + activeOffset);
    }
    __aicore__ inline __gm__ uint64_t* Flags(uint32_t peer, uint32_t slot, uint32_t matrix) const
    {
        const uint64_t first = slot * (tileCount[0] + tileCount[1]) + (matrix ? tileCount[0] : 0);
        return reinterpret_cast<__gm__ uint64_t*>(regions[peer] + flagOffset) + first * kEpochLineWords;
    }
    __aicore__ inline bool SharedHome(uint32_t expert) const
    {
        return sharedHomes.Has(expert);
    }
    __aicore__ inline GM_ADDR Partial(uint32_t peer, uint32_t slot, uint32_t matrix) const
    {
        const uint64_t elements = uint64_t(hidden) * ffn * (matrix ? 1 : 2);
        return regions[peer] + partialOffset[matrix] + (slot - home) * elements * ElementBytes();
    }

    __aicore__ inline uint32_t ElementBytes() const { return fp32 ? sizeof(float) : sizeof(bfloat16_t); }

    // P0-A's existing rank barrier publishes both the epoch and row-presence
    // bits. Only active slots have producers. The final P5/P6 barriers retire
    // all consumers before the next kernel may overwrite these regions.
    __aicore__ inline void Begin(GlobalTensor<int32_t> groups, bool cumulative, uint64_t capacity, uint64_t epoch)
    {
        auto* generation = reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset);
        WriteGmByPassDCache(generation, epoch);
        uint64_t previous = 0;
        for (uint32_t e = 0; e < slots; ++e) {
            const uint64_t count = static_cast<uint32_t>(groups.GetValue(e));
            const uint64_t end = cumulative ? count : previous + count;
            WriteGmByPassDCache(Active(rank) + e, static_cast<uint32_t>(end > previous && previous < capacity));
            previous = end;
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }

    __aicore__ inline void Wait(uint32_t peer, uint32_t slot, uint32_t matrix, uint64_t tile, uint64_t epoch) const
    {
        auto* flag = Flags(peer, slot, matrix) + tile * kEpochLineWords;
        while (ReadGmByPassDCache(flag) != epoch) {}
    }

    static constexpr uint32_t vectorRows = 32;
    static constexpr uint32_t vectorElements = vectorRows * kGradTileN;
    // This phase binds raw UB after P1 has drained. No TPipe owns the event pool.
    template <HardEvent event>
    __aicore__ static inline void Fence()
    {
        SetFlag<event>(EVENT_ID0);
        WaitFlag<event>(EVENT_ID0);
    }

    template <uint32_t Rows, typename Element, bool CacheLocal = false>
    __aicore__ inline void CopyToUb(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        constexpr uint32_t bytes = sizeof(Element);
        GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(plane) + start);
        // Match AIC TrainingGmWrite (CACHE_MODE_DISABLE) so reused weight_grad_out
        // never mixes bypass writes with NORMAL L2 reads across steps.
        (void)CacheLocal;
        gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{Rows, kGradTileN * bytes, (stride - kGradTileN) * bytes, 0, 0};
        DataCopyPadExtParams<Element> pad{false, 0, 0, 0};
        DataCopyPad(ub, gm, cp, pad);
    }
    template <uint32_t Rows, typename Element, bool CacheLocal = false>
    __aicore__ inline void Load(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        Fence<HardEvent::V_MTE2>();
        CopyToUb<Rows, Element, CacheLocal>(ub, plane, start, stride);
        Fence<HardEvent::MTE2_V>();
    }
    template <uint32_t Rows, typename Element, bool CacheLocal = false>
    __aicore__ inline void Store(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        constexpr uint32_t bytes = sizeof(Element);
        GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(plane) + start);
        // Match AIC TrainingGmWrite (CACHE_MODE_DISABLE) so reused weight_grad_out
        // never mixes bypass writes with NORMAL L2 reads across steps.
        (void)CacheLocal;
        gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{Rows, kGradTileN * bytes, 0, (stride - kGradTileN) * bytes, 0};
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(gm, ub, cp);
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
    }

    struct Contributors {
        PeerSlots ids;
        uint32_t offsets[kTrainingHomeCapacity + 1]{};
        HomeMask localRows;
    };

    __aicore__ inline void Collect(Contributors& table) const
    {
        uint32_t next = 0;
        for (uint32_t e = 0; e < home; ++e) {
            if (SharedHome(e)) {
                if (ReadGmByPassDCache(Active(rank) + e)) table.localRows.Set(e);
                if (indexedGuests <= kIndexedGuests) {
                    uint64_t word = 0;
                    for (uint32_t j = 0; j < indexedGuests; ++j, word >>= 16U) {
                        if (j % 4U == 0U) word = ReadGmByPassDCache(HomeMaskWord() + 1U + j / 4U);
                        if (((word >> kSnapshotIdBits) & (kSnapshotHomes - 1U)) != e) continue;
                        const uint32_t id = word & (kSnapshotSlots - 1U);
                        const uint32_t p = id / slots, s = id - p * slots;
                        if (ReadGmByPassDCache(Active(p) + s)) table.ids.Set(next++, id);
                    }
                    table.offsets[e + 1] = next;
                    continue;
                }
                for (uint32_t p = 0; p < world; ++p) {
                    for (uint32_t s = home; s < slots; ++s) {
                        if (ReadGmByPassDCache(map + p * slots + s) == static_cast<int32_t>(rank * home + e) &&
                            ReadGmByPassDCache(Active(p) + s)) {
                            table.ids.Set(next++, p * slots + s);
                        }
                    }
                }
            }
            table.offsets[e + 1] = next;
        }
    }

    __aicore__ inline bool TileReady(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                     uint64_t tile, uint64_t epoch) const
    {
        const uint64_t index = tile * kEpochLineWords;
        if (local && ReadGmByPassDCache(Flags(rank, e, matrix) + index) != epoch) return false;
        for (uint32_t i = table.offsets[e]; i < table.offsets[e + 1]; ++i) {
            const uint32_t id = table.ids.Get(i);
            if (ReadGmByPassDCache(Flags(id / slots, id % slots, matrix) + index) != epoch) return false;
        }
        return true;
    }

    // Only guest partials use the FIX block layout. Both 128-row ready
    // flags keep their original logical coordinates. Rows is one complete
    // strip within the acquired half, so a copy never touches its sibling.
    template <uint32_t Rows>
    __aicore__ inline void CopyBf16Partial(LocalTensor<bfloat16_t> dst, GM_ADDR partial, uint32_t row,
                                         uint32_t col, uint32_t cols) const
    {
        static_assert(kGradTileM == 128U && kGradTileN == 256U && kGradTileM % Rows == 0U);
        if (packedPartials) {
            const uint64_t block = uint64_t(row / 256U) * (cols / 256U) + col / 256U;
            const uint64_t start = block * 256U * 256U + (row % 256U) * 256U;
            GlobalTensor<bfloat16_t> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(partial) + start);
            source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopy(dst, source, Rows * kGradTileN);
        } else {
            CopyToUb<Rows>(dst, partial, uint64_t(row) * cols + col, cols);
        }
    }

    // TileReady and its acquire barrier cover the entire 128x256 tile. For
    // exactly one remote contributor, load both halves in one DMA
    // and keep the 32-row FP32 conversion and addition order unchanged.
    __aicore__ inline void SumSingleRemoteBf16(GM_ADDR remote, bool local, GM_ADDR output,
                                             uint32_t row, uint32_t col, uint32_t cols) const
    {
        constexpr uint32_t tile = kGradTileM * kGradTileN;
        constexpr uint32_t plane = tile * sizeof(bfloat16_t);
        constexpr uint32_t work = vectorElements * sizeof(float);
        static_assert(tile % vectorElements == 0 && 2 * plane + 2 * work == 192U * 1024U);
        // KiB [0,64) local/result, [64,128) remote, [128,160) tmp,
        // [160,192) accumulator. Same UB extent as the two-strip path.
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, tile);
        LocalTensor<bfloat16_t> partial(TPosition::VECCALC, plane, tile);
        LocalTensor<float> tmp(TPosition::VECCALC, 2 * plane, vectorElements);
        LocalTensor<float> sum(TPosition::VECCALC, 2 * plane + work, vectorElements);
        const uint64_t start = uint64_t(row) * cols + col;
        Fence<HardEvent::V_MTE2>();
        CopyBf16Partial<kGradTileM>(partial, remote, row, col, cols);
        if (local) CopyToUb<kGradTileM, bfloat16_t, true>(value, output, start, cols);
        Fence<HardEvent::MTE2_V>();
#if defined(__DAV_C310_VEC__)
        if (bf16RegisterSum) {
            static_assert(tile == 128U * 256U);
            auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(value.GetPhyAddr());
            auto* src = reinterpret_cast<__ubuf__ bfloat16_t*>(partial.GetPhyAddr());
            if (local) {
                __VEC_SCOPE__ { AddReplicaInRegisters<true>(dst, src); }
            } else {
                __VEC_SCOPE__ { AddReplicaInRegisters<false>(dst, src); }
            }
            Store<kGradTileM, bfloat16_t, true>(value, output, start, cols);
            Fence<HardEvent::MTE3_S>();
            return;
        }
#endif
        for (uint32_t i = 0; i < tile; i += vectorElements) {
            if (local) Cast(sum, value[i], RoundMode::CAST_NONE, vectorElements);
            else Duplicate(sum, 0.0f, vectorElements);
            Cast(tmp, partial[i], RoundMode::CAST_NONE, vectorElements);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, tmp, vectorElements);
            PipeBarrier<PIPE_V>();
            Cast(value[i], sum, RoundMode::CAST_RINT, vectorElements);
            // Retire this read before reusing the two FP32 workspaces.
            PipeBarrier<PIPE_V>();
        }
        // Store includes V->MTE3 and both MTE3->V/MTE2 reuse edges.
        Store<kGradTileM, bfloat16_t, true>(value, output, start, cols);
        Fence<HardEvent::MTE3_S>();
    }

#if defined(__DAV_C310_VEC__)
    // The 128x256 home and two replica planes exactly occupy the existing
    // 192 KiB workspace. TileReady acquired all three writers before entry.
    __aicore__ inline void SumTwoRemoteBf16(const Contributors& table, uint32_t first, bool local, uint32_t matrix,
                                           GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols) const
    {
        constexpr uint32_t tile = kGradTileM * kGradTileN;
        constexpr uint32_t plane = tile * sizeof(bfloat16_t);
        static_assert(tile == 128U * 256U && 3 * plane == 192U * 1024U);
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, tile);
        LocalTensor<bfloat16_t> partials(TPosition::VECCALC, plane, 2 * tile);
        const uint64_t start = uint64_t(row) * cols + col;
        const uint32_t lhs = table.ids.Get(first), rhs = table.ids.Get(first + 1U);
        Fence<HardEvent::V_MTE2>();
        CopyBf16Partial<kGradTileM>(partials, Partial(lhs / slots, lhs % slots, matrix), row, col, cols);
        CopyBf16Partial<kGradTileM>(partials[tile], Partial(rhs / slots, rhs % slots, matrix), row, col, cols);
        if (local) CopyToUb<kGradTileM, bfloat16_t, true>(value, output, start, cols);
        Fence<HardEvent::MTE2_V>();
        auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(value.GetPhyAddr());
        auto* src = reinterpret_cast<__ubuf__ bfloat16_t*>(partials.GetPhyAddr());
        if (local) {
            __VEC_SCOPE__ { AddReplicaInRegisters<true, true>(dst, src); }
        } else {
            __VEC_SCOPE__ { AddReplicaInRegisters<false, true>(dst, src); }
        }
        Store<kGradTileM, bfloat16_t, true>(value, output, start, cols);
        Fence<HardEvent::MTE3_S>();
    }
#endif

    template <uint32_t Rows, bool Prefetch>
    __aicore__ inline void SumTileStrips(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                         GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols) const
    {
        constexpr uint32_t n = Rows * kGradTileN;
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, n);
        LocalTensor<float> tmp(TPosition::VECCALC, n * sizeof(bfloat16_t), n);
        LocalTensor<float> sum(TPosition::VECCALC, n * (sizeof(bfloat16_t) + sizeof(float)), n);
        LocalTensor<bfloat16_t> nextValue(TPosition::VECCALC, n * (sizeof(bfloat16_t) + 2 * sizeof(float)), n);
        const uint32_t first = table.offsets[e], end = table.offsets[e + 1];
        const auto remote = [&](uint32_t i) __aicore__ {
            const uint32_t id = table.ids.Get(i);
            return Partial(id / slots, id % slots, matrix);
        };
        const auto accumulate = [&](LocalTensor<bfloat16_t> input) __aicore__ {
            for (uint32_t i = 0; i < n; i += vectorElements)
                Cast(tmp[i], input[i], RoundMode::CAST_NONE, vectorElements);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < n; i += vectorElements)
                Add(sum[i], sum[i], tmp[i], vectorElements);
            PipeBarrier<PIPE_V>();
        };
        for (uint32_t j = 0; j < kGradTileM; j += Rows) {
            const uint64_t start = uint64_t(row + j) * cols + col;
            if (local) {
                Load<Rows, bfloat16_t, true>(value, output, start, cols);
                for (uint32_t i = 0; i < n; i += vectorElements)
                    Cast(sum[i], value[i], RoundMode::CAST_NONE, vectorElements);
            } else {
                for (uint32_t i = 0; i < n; i += vectorElements)
                    Duplicate(sum[i], 0.0f, vectorElements);
            }
            PipeBarrier<PIPE_V>();
            if (Prefetch && end - first > 1) {
                Fence<HardEvent::V_MTE2>();
                CopyBf16Partial<Rows>(value, remote(first), row + j, col, cols);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                for (uint32_t i = first; i < end; ++i) {
                    const bool alternate = (i - first) & 1U;
                    WaitFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID1 : EVENT_ID0);
                    if (i + 1 < end) {
                        if (i != first) Fence<HardEvent::V_MTE2>();
                        CopyBf16Partial<Rows>(alternate ? value : nextValue, remote(i + 1), row + j, col, cols);
                        SetFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID0 : EVENT_ID1);
                    }
                    // The next copy can overlap this cast/add. Addition still
                    // follows the original rank/slot order.
                    accumulate(alternate ? nextValue : value);
                }
            } else {
                for (uint32_t i = first; i < end; ++i) {
                    Fence<HardEvent::V_MTE2>();
                    CopyBf16Partial<Rows>(value, remote(i), row + j, col, cols);
                    Fence<HardEvent::MTE2_V>();
                    accumulate(value);
                }
            }
            for (uint32_t i = 0; i < n; i += vectorElements)
                Cast(value[i], sum[i], RoundMode::CAST_RINT, vectorElements);
            Store<Rows, bfloat16_t, true>(value, output, start, cols);
        }
        // The output belongs to this worker until the final write retires.
        Fence<HardEvent::MTE3_S>();
    }

    template <uint32_t Rows, bool Prefetch>
    __aicore__ inline void SumFp32TileStrips(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                             GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols,
                                             GM_ADDR staged = nullptr, uint32_t stagedMask = 1U) const
    {
        constexpr uint32_t n = Rows * kGradTileN;
        // 64-row prefetch uses 3 * 64 KiB = 192 KiB UB (matching BF16 SumTileStrips<64, true>).
        LocalTensor<float> sum(TPosition::VECCALC, 0, n);
        LocalTensor<float> value(TPosition::VECCALC, n * sizeof(float), n);
        LocalTensor<float> nextValue(TPosition::VECCALC, 2 * n * sizeof(float), n);
        const uint32_t first = table.offsets[e], end = table.offsets[e + 1];
        const auto copyRemote = [&](LocalTensor<float> dst, uint32_t idx, uint32_t j, uint64_t start) __aicore__ {
            const uint32_t rel = idx - first;
            if (staged != nullptr && rel < 4U && (stagedMask & (1U << rel))) {
                GlobalTensor<float> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(staged) +
                                       (rel * kGradTileM + j) * kGradTileN);
                source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                DataCopy(dst, source, n);
                return;
            }
            const uint32_t id = table.ids.Get(idx);
            GM_ADDR partial = Partial(id / slots, id % slots, matrix);
            if (packedPartials) {
                const uint64_t block = uint64_t(row / 256) * (cols / 256) + col / 256;
                const uint64_t packedStart = block * 256 * 256 + (row % 256 + j) * 256;
                GlobalTensor<float> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial) + packedStart);
                source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                DataCopy(dst, source, n);
            } else {
                CopyToUb<Rows>(dst, partial, start, cols);
            }
        };
        const auto accumulate = [&](LocalTensor<float> input) __aicore__ {
            for (uint32_t k = 0; k < n; k += vectorElements)
                Add(sum[k], sum[k], input[k], vectorElements);
            PipeBarrier<PIPE_V>();
        };
        // CP-SAT V2-B1 2D-UB optimal 192 KiB cross-strip pipelining for 1-contributor FP32 tiles:
        // L2-cached local output + back-to-back Load(sum0)+Load(rem0) + overlapped Store(sum0) || Load(sum1)+Load(rem1).
        if constexpr (Prefetch && Rows == 64U && kGradTileM == 128U) {
            if (end - first == 1U) {
                const uint64_t start0 = uint64_t(row) * cols + col;
                const uint64_t start1 = uint64_t(row + 64U) * cols + col;
                auto& sum0 = sum;
                auto& rem = value;
                auto& sum1 = nextValue;
                GlobalTensor<float> out0, out1;
                out0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + start0);
                out1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) + start1);
                out0.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                out1.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                constexpr uint32_t bytes = sizeof(float);
                DataCopyExtParams stCp{Rows, kGradTileN * bytes, 0, (cols - kGradTileN) * bytes, 0};

                Fence<HardEvent::V_MTE2>();
                if (local) {
                    CopyToUb<Rows, float, true>(sum0, output, start0, cols);
                }
                copyRemote(rem, first, 0U, start0);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                if (!local) {
                    for (uint32_t k = 0; k < n; k += vectorElements) Duplicate(sum0[k], 0.0f, vectorElements);
                    PipeBarrier<PIPE_V>();
                }
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                accumulate(rem);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopyPad(out0, sum0, stCp);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                if (local) {
                    CopyToUb<Rows, float, true>(sum1, output, start1, cols);
                }
                copyRemote(rem, first, 64U, start1);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if (!local) {
                    for (uint32_t k = 0; k < n; k += vectorElements) Duplicate(sum1[k], 0.0f, vectorElements);
                    PipeBarrier<PIPE_V>();
                }
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                for (uint32_t k = 0; k < n; k += vectorElements)
                    Add(sum1[k], sum1[k], rem[k], vectorElements);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopyPad(out1, sum1, stCp);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                Fence<HardEvent::MTE3_V>();
                Fence<HardEvent::MTE3_S>();
                return;
            }
        }
        for (uint32_t j = 0; j < kGradTileM; j += Rows) {
            const uint64_t start = uint64_t(row + j) * cols + col;
            if (local) {
                Load<Rows, float, true>(sum, output, start, cols);
            } else {
                for (uint32_t k = 0; k < n; k += vectorElements)
                    Duplicate(sum[k], 0.0f, vectorElements);
            }
            PipeBarrier<PIPE_V>();
            if constexpr (Prefetch) {
                if (end - first > 1) {
                    Fence<HardEvent::V_MTE2>();
                    copyRemote(value, first, j, start);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    for (uint32_t i = first; i < end; ++i) {
                        const bool alternate = ((i - first) & 1U) != 0U;
                        WaitFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID1 : EVENT_ID0);
                        if (i + 1 < end) {
                            if (i != first) Fence<HardEvent::V_MTE2>();
                            copyRemote(alternate ? value : nextValue, i + 1, j, start);
                            SetFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID0 : EVENT_ID1);
                        }
                        // Overlap remote HCCS MTE2 read with vector Add while preserving exact summation order.
                        accumulate(alternate ? nextValue : value);
                    }
                } else if (end - first == 1) {
                    Fence<HardEvent::V_MTE2>();
                    copyRemote(value, first, j, start);
                    Fence<HardEvent::MTE2_V>();
                    accumulate(value);
                }
            } else {
                for (uint32_t i = first; i < end; ++i) {
                    Fence<HardEvent::V_MTE2>();
                    copyRemote(value, i, j, start);
                    Fence<HardEvent::MTE2_V>();
                    accumulate(value);
                }
            }
            Store<Rows, float, true>(sum, output, start, cols);
        }
        Fence<HardEvent::MTE3_S>();
    }

    template <bool KnownPrefetch = false>
    __aicore__ inline void SumTile(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                   GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols,
                                   GM_ADDR staged = nullptr, uint32_t stagedMask = 0U) const
    {
        // The Ascend 950 prefetch path uses 192 KiB of UB with 64-row transfers.
        if (fp32) {
            if ((KnownPrefetch || prefetchRemote)) {
                SumFp32TileStrips<2 * vectorRows, true>(table, e, local, matrix, output, row, col, cols, staged, stagedMask);
            } else {
                SumFp32TileStrips<vectorRows, false>(table, e, local, matrix, output, row, col, cols);
            }
        } else if ((KnownPrefetch || prefetchRemote) && singleRemoteBf16 && table.offsets[e + 1] - table.offsets[e] == 1U) {
            const uint32_t id = table.ids.Get(table.offsets[e]);
            SumSingleRemoteBf16(Partial(id / slots, id % slots, matrix), local, output, row, col, cols);
#if defined(__DAV_C310_VEC__)
        } else if ((KnownPrefetch || prefetchRemote) && singleRemoteBf16 && bf16RegisterSum &&
                   table.offsets[e + 1] - table.offsets[e] == 2U) {
            SumTwoRemoteBf16(table, table.offsets[e], local, matrix, output, row, col, cols);
#endif
        } else if ((KnownPrefetch || prefetchRemote)) {
            SumTileStrips<2 * vectorRows, true>(table, e, local, matrix, output, row, col, cols);
        } else {
            SumTileStrips<vectorRows, false>(table, e, local, matrix, output, row, col, cols);
        }
    }

    struct OwnerQueue {
        uint32_t expert, matrix, cols;
        uint64_t head, limit;
        uint32_t completed;
        bool local;
        GM_ADDR output;
        uint32_t worker = 0;
        bool weighted = false;
    };

    __aicore__ inline uint32_t QueueStep(const OwnerQueue& q, uint32_t workers) const
    {
        return q.weighted ? 1U : workers;
    }

    __aicore__ inline uint64_t QueueTile(const OwnerQueue& q, uint64_t pos) const
    {
        return q.weighted ? WeightedOwnerTile(q.worker, pos, 32U, kOwnerWeightLanes) : pos;
    }

    // A final owner drain can acquire several ready tiles of the same
    // worker-strided queue together. This never crosses an unready flag,
    // an out-of-order completion, the eight-bit scan or an assist cut.
    __aicore__ inline uint32_t ReadyRun(const Contributors& table, const OwnerQueue& q,
                                       uint32_t i, uint32_t workers, uint64_t epoch) const
    {
        const uint32_t step = QueueStep(q, workers);
        const uint32_t maxEnd = (i == 0U && fp32) ? 16U : 8U;
        uint32_t count = 1;  // The caller already validated q.head + i * step.
        for (uint32_t j = i + 1U; j < maxEnd; ++j) {
            const uint64_t pos = q.head + uint64_t(j) * step;
            if (pos >= q.limit || (q.completed & (1U << j)) ||
                !TileReady(table, q.expert, q.local, q.matrix, QueueTile(q, pos), epoch)) break;
            ++count;
        }
        return count;
    }

#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    // Stage up to kMaxStagedSources (4) UDMA-eligible contributors into bankPair (0 or 1).
    __aicore__ inline void PostOwnerSources(const Contributors& table, const OwnerQueue& q,
                                           uint64_t tile, uint32_t mask, uint32_t bankPair = 0U) const
    {
        const uint32_t nc = q.cols / kGradTileN;
        const uint64_t halfIndex = tile / nc;
        const uint64_t offset = (2U * ((halfIndex / 2U) * nc + tile % nc) + (halfIndex & 1U)) * partialBytes;
        GM_ADDR bankBase = udmaScratch + uint64_t(bankPair * kMaxStagedSources) * partialBytes;
        for (uint32_t j = 0; j < kMaxStagedSources; ++j) {
            if (!(mask & (1U << j))) continue;
            const uint32_t id = table.ids.Get(table.offsets[q.expert] + j);
            GM_ADDR src = Partial(rank, id % slots, q.matrix) + offset;
            aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
                bankBase + uint64_t(j) * partialBytes, src, nullptr, partialBytes, id / slots, udmaQp);
        }
    }

    __aicore__ inline void WaitOwnerSources(const Contributors& table, uint32_t e, uint32_t mask) const
    {
        uint32_t previous = UINT32_MAX;
        for (uint32_t j = 0; j < kMaxStagedSources; ++j) {
            if (!(mask & (1U << j))) continue;
            const uint32_t peer = table.ids.Get(table.offsets[e] + j) / slots;
            if (peer != previous) aclshmemx_udma_qp_quiet(peer, udmaQp);
            previous = peer;
        }
        DataSyncBarrier<MemDsbT::ALL>();
    }

    // Cross-tile double-buffered UDMA GET pipeline for multi-replica (sources >= 2)
    // FP32 owner reduction. Pulls up to 4 UDMA-eligible contributors for tile j+1
    // into the alternate bank set while SumFp32TileStrips reduces tile j in exact
    // contributor order.
    __aicore__ inline void SumUdmaMultiRun(const Contributors& table, const OwnerQueue& q, uint64_t firstPos,
                                           uint32_t step, uint32_t count, uint32_t mask,
                                           MegaMoeTrainTimerDevice* timer) const
    {
        static_assert(kGradTileM == 128U && kGradTileN == 256U);
        const uint32_t nc = q.cols / kGradTileN;
        const uint32_t firstBit = (mask & 1U) ? 0U : (mask & 2U) ? 1U : (mask & 4U) ? 2U : 3U;
        const uint32_t peer0 = table.ids.Get(table.offsets[q.expert] + firstBit) / slots;
        const auto stage = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_SUM
                                    : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_SUM;
        for (uint32_t j = 0; j < count; ++j) {
            const uint64_t pos = firstPos + uint64_t(j) * step;
            const uint64_t tile = QueueTile(q, pos);
            const uint32_t row = tile / nc * kGradTileM, col = tile % nc * kGradTileN;
            MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN,
                                               0, kGradTileM, kGradTileN, j ? 0x47d4U : 0x47d3U, peer0);
            if (!j) PostOwnerSources(table, q, tile, mask, 0U);
            WaitOwnerSources(table, q.expert, mask);
            if (j + 1U < count) PostOwnerSources(table, q, QueueTile(q, pos + step), mask, (j + 1U) & 1U);
            // SumFp32TileStrips retires all local MTE2 reads via MTE3_S before returning.
            SumFp32TileStrips<64U, true>(table, q.expert, q.local, q.matrix, q.output, row, col, q.cols,
                                         udmaScratch + uint64_t((j & 1U) * kMaxStagedSources) * partialBytes, mask);
        }
    }

    // TileReady acquired both producers before this bounded run. Use a local
    // symmetric address for GET, not the translated MTE peer pointer.
    __aicore__ inline void SumUdmaRun(const Contributors& table, const OwnerQueue& q, uint64_t firstPos,
                                    uint32_t step, uint32_t count, MegaMoeTrainTimerDevice* timer) const
    {
        static_assert(kGradTileM == 128U && kGradTileN == 256U);
        const uint32_t id = table.ids.Get(table.offsets[q.expert]);
        const uint32_t peer = id / slots;
        const uint32_t nc = q.cols / kGradTileN;
        GM_ADDR base = Partial(rank, id % slots, q.matrix);
        const auto pull = [&](uint64_t tile, uint32_t bank) __aicore__ {
            const uint64_t halfRow = tile / nc;
            const uint64_t block = (halfRow / 2U) * nc + tile % nc;
            GM_ADDR src = base + (2U * block + (halfRow & 1U)) * partialBytes;
            aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
                udmaScratch + bank * partialBytes, src, nullptr, partialBytes, peer, udmaQp);
        };
        const auto stage = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_SUM
                                    : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_SUM;
        for (uint32_t j = 0; j < count; ++j) {
            const uint64_t pos = firstPos + uint64_t(j) * step;
            const uint64_t tile = QueueTile(q, pos);
            const uint32_t row = tile / nc * kGradTileM, col = tile % nc * kGradTileN;
            MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN,
                                               0, kGradTileM, kGradTileN, j ? 0x47d2U : 0x47d1U, peer);
            if (!j) pull(tile, 0);
            aclshmemx_udma_qp_quiet(peer, udmaQp);
            DataSyncBarrier<MemDsbT::ALL>();
            if (j + 1U < count) pull(QueueTile(q, pos + step), (j + 1U) & 1U);
            // This routine retires both local MTE2 reads before the buffer is reused.
            SumFp32TileStrips<64U, true>(table, q.expert, q.local, q.matrix, q.output, row, col, q.cols,
                                         udmaScratch + (j & 1U) * partialBytes);
        }
    }
#endif

    // Only one contributor, hence every element still performs the same
    // (local or +0) + remote in FP32, followed by the same BF16 RINT.
    __aicore__ inline void SumPackedRun(const Contributors& table, const OwnerQueue& q, uint64_t first,
                                       uint32_t workers, uint32_t count, MegaMoeTrainTimerDevice* timer) const
    {
        constexpr uint32_t tile = kGradTileM * kGradTileN;
        constexpr uint32_t plane = tile * sizeof(bfloat16_t);
        constexpr uint32_t chunk = 16U * kGradTileN, scratch = chunk * sizeof(float);
        static_assert(tile % chunk == 0 && 3U * plane + 2U * scratch == 224U * 1024U);
        // KiB [0,64) local/result, [64,128) and [128,192) remote ping-pong,
        // [192,208) and [208,224) FP32 scratch. No live dP or quantizer UB.
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, tile);
        LocalTensor<bfloat16_t> even(TPosition::VECCALC, plane, tile);
        LocalTensor<bfloat16_t> odd(TPosition::VECCALC, 2U * plane, tile);
        LocalTensor<float> tmp(TPosition::VECCALC, 3U * plane, chunk);
        LocalTensor<float> sum(TPosition::VECCALC, 3U * plane + scratch, chunk);
        const uint32_t id = table.ids.Get(table.offsets[q.expert]);
        GM_ADDR remote = Partial(id / slots, id % slots, q.matrix);
        const uint32_t nc = q.cols / kGradTileN;
        const auto stage = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_SUM
                                    : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_SUM;
        for (uint32_t j = 0; j < count; ++j) {
            const uint64_t current = first + uint64_t(j) * workers;
            const uint32_t row = current / nc * kGradTileM, col = current % nc * kGradTileN;
            MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN,
                                               0, kGradTileM, kGradTileN, 0U);
            const uint64_t start = uint64_t(row) * q.cols + col;
            if (j == 0) {
                Fence<HardEvent::V_MTE2>();
                CopyBf16Partial<kGradTileM>(even, remote, row, col, q.cols);
            }
            if (q.local) CopyToUb<kGradTileM, bfloat16_t, true>(value, q.output, start, q.cols);
            // Acquire this remote load and any local read. Issue the next
            // load AFTER the event, so V need not wait on an unrelated tile.
            Fence<HardEvent::MTE2_V>();
            if (j + 1U < count) {
                const uint64_t next = current + workers;
                CopyBf16Partial<kGradTileM>(j & 1U ? even : odd, remote,
                    next / nc * kGradTileM, next % nc * kGradTileN, q.cols);
            }
            auto partial = j & 1U ? odd : even;
            for (uint32_t k = 0; k < tile; k += chunk) {
                if (q.local) Cast(sum, value[k], RoundMode::CAST_NONE, chunk);
                else Duplicate(sum, 0.0f, chunk);
                Cast(tmp, partial[k], RoundMode::CAST_NONE, chunk);
                PipeBarrier<PIPE_V>();
                Add(sum, sum, tmp, chunk);
                PipeBarrier<PIPE_V>();
                Cast(value[k], sum, RoundMode::CAST_RINT, chunk);
                PipeBarrier<PIPE_V>();
            }
            // V -> MTE3 -> MTE2 protects both local reuse and the previous
            // remote bank. MTE3 -> V also protects a missing local input.
            Store<kGradTileM, bfloat16_t, true>(value, q.output, start, q.cols);
            if (j + 1U == count) Fence<HardEvent::MTE3_S>();
        }
    }

    struct OwnerDrain {
        Contributors table;
        OwnerQueue queues[2 * kMaxHomeExperts];
        uint64_t epoch;
        uint32_t count = 0, pending = 0, next = 0;
        bool started = false, assisting = false, takeFold = false;
        // next and q.head stay pinned until the next entry consumes this bit.
        // An issued tile has not completed and must not escape into an assist suffix.
        uint32_t issuedMask = 0, issuedBit = 0;
    };

    enum class DrainPart : uint32_t { All, Leading, Trailing };

    __aicore__ inline void StartDrain(OwnerDrain& drain, uint32_t worker, uint32_t workers, GM_ADDR dw1, GM_ADDR dw2,
                                  bool dw2First, DrainPart part = DrainPart::All) const
    {
        if (!sharedHomes.Any()) return;
        drain.started = true;
        auto& table = drain.table;
        table.ids.Init(regions[rank], WindowLayout::W8A8(world, hidden, ffn, home, slots - home), worker + (part == DrainPart::Trailing ? workers : 0));
        Collect(table);
        drain.epoch = Epoch();
        QueueHomes(drain, worker, workers, dw1, dw2, dw2First, part, 0);
    }

    // Reuse one bounded pair of queues per home. The contributor snapshot
    // and its epoch stay immutable until the final rank fence.
    __aicore__ inline void QueueHomes(OwnerDrain& drain, uint32_t worker, uint32_t workers, GM_ADDR dw1, GM_ADDR dw2,
                                      bool dw2First, DrainPart part, uint32_t firstHome) const
    {
        const auto& table = drain.table;
        drain.count = drain.next = 0;
        const uint32_t stop = firstHome + kMaxHomeExperts < home ? firstHome + kMaxHomeExperts : home;
        const bool weighted = weightedOwnerDrain && part == DrainPart::All && workers == 32U;
        const bool rotate = !weighted && balanceOwner && part == DrainPart::All && workers == 32U &&
                            tileCount[0] >= workers && tileCount[1] >= workers;
        uint64_t preceding = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const uint32_t m = dw2First ? 1 - pass : pass;
            const uint32_t cols = OutputCols(m);
            const uint64_t elements = uint64_t(hidden) * ffn * (m ? 1U : 2U);
            // Reserve a disjoint tail for the sister lane after it has delivered
            // dX/dP and finished unpermute. The split is a whole worker round.
            const uint64_t cut = ((tileCount[m] / workers) * 3 / 4) * workers;
            const uint64_t begin = weighted ? 0ULL : uint64_t(worker) + (part == DrainPart::Trailing ? cut : 0);
            const uint64_t end = weighted ? WeightedOwnerCount(worker, tileCount[m], workers, kOwnerWeightLanes)
                                          : (part == DrainPart::Leading ? cut : tileCount[m]);
            if (begin >= end) continue;
            for (uint32_t e = firstHome; e < stop; ++e) {
                const bool local = table.localRows.Has(e);
                if (!SharedHome(e) || (local && table.offsets[e] == table.offsets[e + 1])) continue;
                GM_ADDR output = (m ? dw2 : dw1) + uint64_t(e) * elements * ElementBytes();
                const uint64_t first = rotate ? OwnerQueueStart(worker, preceding) : begin;
                drain.queues[drain.count++] = {e, m, cols, first, end, 0, local, output, worker, weighted};
                preceding += end;
            }
        }
        // Retain static tile ownership and the exact contributor summation order.
        // A stalled tile never blocks progress of another expert or projection.
        drain.pending = drain.count;
    }

    struct AdaptiveHandoff {
        __gm__ int32_t* aiv1Arrived = nullptr;
        __gm__ int32_t* aiv0Done = nullptr;
        __gm__ int32_t* midBase = nullptr;
        uint64_t midStrideInts = 0;
        bool active = false, flex = false, fold = false;
    };

    __aicore__ inline void StartAdaptiveAssistDrain(OwnerDrain& drain, uint32_t worker, uint32_t workers,
                                                    GM_ADDR dw1, GM_ADDR dw2, bool dw2First,
                                                    __gm__ int32_t* midBase, uint64_t midStrideInts) const
    {
        if (home > kMaxHomeExperts || !sharedHomes.Any()) return;
        auto& table = drain.table;
        const WindowLayout layout = WindowLayout::W8A8(world, hidden, ffn, home, slots - home);
        // The caller acquired AssistSum and set assisting from the same flex flag.
        // Only a GM-backed owner list can be shared with the paired helper.
        if (reuseAssistContributors && drain.assisting && layout.listStride) {
            table.ids.Init(regions[rank], layout, worker);
            auto* snapshot = reinterpret_cast<__gm__ uint32_t*>(midBase);
            table.localRows.bits[0] = ReadGmByPassDCache(snapshot + 1);
            table.offsets[0] = 0;
            for (uint32_t e = 0; e < home; ++e)
                table.offsets[e + 1] = ReadGmByPassDCache(snapshot + uint64_t(e) * midStrideInts + 2);
        } else {
            table.ids.Init(regions[rank], layout, worker + workers);
            Collect(table);
        }
        drain.epoch = Epoch();
        drain.count = 0;
        drain.next = 0;
        const bool weighted = weightedOwnerDrain && workers == 32U;
        uint32_t qi = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const uint32_t m = dw2First ? 1 - pass : pass;
            const uint32_t cols = OutputCols(m);
            const uint64_t elements = uint64_t(hidden) * ffn * (m ? 1U : 2U);
            const uint64_t end = weighted ? WeightedOwnerCount(worker, tileCount[m], workers, kOwnerWeightLanes)
                                          : tileCount[m];
            const uint64_t checkBegin = weighted ? 0ULL : uint64_t(worker);
            if (checkBegin >= end) continue;
            for (uint32_t e = 0; e < home; ++e) {
                const bool local = table.localRows.Has(e);
                if (!SharedHome(e) || (local && table.offsets[e] == table.offsets[e + 1])) continue;
                const uint64_t begin =
                    static_cast<uint64_t>(ReadGmByPassDCache(midBase + uint64_t(qi) * midStrideInts));
                ++qi;
                if (begin >= end) continue;
                GM_ADDR output = (m ? dw2 : dw1) + uint64_t(e) * elements * ElementBytes();
                drain.queues[drain.count++] = {e, m, cols, begin, end, 0, local, output, worker, weighted};
            }
        }
        drain.pending = drain.count;
    }

    // A posted or retired SUM takes this nonblocking slice away from dP.
    // Early drains are created only under the full replica schedule, whose
    // Init already sets prefetchRemote. Final drains also support the fallback.
    template <bool KnownPrefetch = false>
    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline bool DrainReady(OwnerDrain& drain, uint32_t workers, bool wait,
                                      MegaMoeTrainTimerDevice* timer,
                                      const AdaptiveHandoff* handoff = nullptr,
                                      uint32_t maxReady = 0, bool allowPost = true) const
    {
        const auto& table = drain.table;
        const auto epoch = drain.epoch;
        const uint32_t count = drain.count;
        auto& pending = drain.pending;
        auto& next = drain.next;
        bool handedOff = false;
        const bool early = maxReady != 0;
        const uint32_t budget = maxReady;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        const bool allowEarly = early && allowPost && udmaScratch && !drain.assisting &&
                                ownerWorker < earlyGetLanes;
#else
        constexpr bool allowEarly = false;
#endif
        const bool prefetch = ownerPrefetch && wait && !early && !drain.assisting && workers == 32U &&
                              !fp32 && packedPartials && prefetchRemote && singleRemoteBf16;
        GradientPoll poll;
        while (pending != 0) {
#ifdef DEEPEP_MEGAMOE_TIMER
            {
                const auto& q = drain.queues[next];
                const auto type = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_WAIT
                                           : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_WAIT;
                poll.Start(timer, type, q.expert, 0, pending, 0x4501);
            }
#endif
            if (!drain.issuedMask && handoff != nullptr && handoff->active && !handedOff &&
                ReadGmByPassDCache(handoff->aiv1Arrived) >= 1) {
                // For 196/392 tiles, eight reserved rounds can exceed the
                // entire queue. Estimate shareable SUM work from active
                // contributors and *remaining* tiles, after early service.
                uint64_t work = 0;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                const bool aiv0SlowDonate = weightedOwnerDrain && !udmaScratch && assistUdmaReady &&
                                            fp32 && packedPartials;
#else
                constexpr bool aiv0SlowDonate = false;
#endif
                if (handoff->flex) {
                    for (uint32_t qi = 0; qi < count; ++qi) {
                        const auto& q = drain.queues[qi];
                        const uint32_t step = QueueStep(q, workers);
                        const auto cut = OwnerAssistCut(q.head, q.limit, q.completed, step, aiv0SlowDonate);
                        const auto copies = table.offsets[q.expert + 1] - table.offsets[q.expert];
                        work += ((q.limit - cut + step - 1U) / step) * (copies + 1U);
                    }
                }
                const bool share = !handoff->flex || (aiv0SlowDonate ? work > 0U : WorthOwnerAssist(work, handoff->fold));
                for (uint32_t qi = 0; share && qi < count; ++qi) {
                    auto& q = drain.queues[qi];
                    const uint32_t step = QueueStep(q, workers);
                    const uint64_t safeHead = q.head + 8ULL * step;
                    uint64_t mid = q.limit;
                    if (handoff->flex) {
                        mid = OwnerAssistCut(q.head, q.limit, q.completed, step, aiv0SlowDonate);
                        q.limit = mid;
                    } else if (safeHead < q.limit) {
                        const uint64_t remRounds = (q.limit - safeHead + step - 1ULL) / step;
                        const uint64_t aiv0Extra = (remRounds / 2ULL) * step;
                        const uint64_t splitTile = safeHead + aiv0Extra;
                        if (splitTile < q.limit) {
                            q.limit = splitTile;
                            mid = splitTile;
                        }
                    }
                    WriteGmByPassDCache(handoff->midBase + uint64_t(qi) * handoff->midStrideInts,
                                        static_cast<int32_t>(mid));
                }
                // Each paired worker owns one 64-byte G2_SEQUENCE line per slot.
                // Word 0 keeps the queue cut. Publish the local bitmap and the
                // expert offsets with those cuts, before the existing reply fence.
                // StartDrain(All) leaves the worker's ordered GM ids read-only
                // until both lanes reach the final rank fence.
                if (share && reuseAssistContributors && handoff->flex &&
                    WindowLayout::W8A8(world, hidden, ffn, home, slots - home).listStride) {
                    auto* snapshot = reinterpret_cast<__gm__ uint32_t*>(handoff->midBase);
                    WriteGmByPassDCache(snapshot + 1, table.localRows.bits[0]);
                    for (uint32_t e = 0; e < home; ++e)
                        WriteGmByPassDCache(snapshot + uint64_t(e) * handoff->midStrideInts + 2, table.offsets[e + 1]);
                }
                DataSyncBarrier<MemDsbT::ALL>();
                // The request arrived before completion. In dual-fold mode
                // AIV1 takes the remaining fold even for an unsplittable SUM.
                WriteGmByPassDCache(handoff->aiv0Done, OwnerReplyFor(share, handoff->fold));
                DataSyncBarrier<MemDsbT::ALL>();
                handedOff = true;
            }
            bool progressed = false;
            for (uint32_t scan = 0; scan < count; ++scan) {
                const uint32_t index = (next + scan) % count;
                auto& q = drain.queues[index];
                const uint32_t inbound = drain.issuedMask;
                // A miss here holds up the next dZ/dY tile. Check only the
                // nearest two positions per queue during a nonblocking FP32
                // slice. A posted GET pins the cursor until it is retired.
                // Both the blocking drain and the assist path keep all eight.
                const uint32_t depth = fp32 && early && !wait && !inbound ? 2U : 8U;
                const uint32_t step = QueueStep(q, workers);
                for (uint32_t i = inbound ? drain.issuedBit : 0U; i < depth; ++i) {
                    const uint64_t pos = q.head + uint64_t(i) * step;
                    if (pos >= q.limit) break;
                    const uint64_t tile = QueueTile(q, pos);
                    if (!inbound && ((q.completed & (1U << i)) ||
                        !TileReady(table, q.expert, q.local, q.matrix, tile, epoch))) continue;
                    const uint32_t first = table.offsets[q.expert];
                    const uint32_t sources = table.offsets[q.expert + 1] - first;
                    const bool single = sources == 1U;
                    uint32_t stagedMask = inbound, stagedPeer = UINT32_MAX;
                    GM_ADDR staged = nullptr;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                    const bool finalGet = !inbound && udmaScratch && wait && !early;
                    const bool multi = sources > 1U;
                    const uint32_t maxStaged = sources < kMaxStagedSources ? sources : kMaxStagedSources;
                    if (!inbound && ((allowEarly && sources) || (finalGet && multi))) {
                        for (uint32_t j = 0; j < maxStaged; ++j) {
                            if (CanPullOwner(table.ids.Get(first + j) / slots)) stagedMask |= (1U << j);
                        }
                    }
                    if (stagedMask) {
                        const uint32_t firstBit = (stagedMask & 1U) ? 0U : (stagedMask & 2U) ? 1U :
                                                  (stagedMask & 4U) ? 2U : 3U;
                        stagedPeer = table.ids.Get(first + firstBit) / slots;
                        staged = udmaScratch;
                    }
                    const bool useGet = finalGet && single &&
                                        CanPullOwner(table.ids.Get(first) / slots);
                    const bool useMultiGet = finalGet && multi && stagedMask != 0U;
#else
                    constexpr bool useGet = false;
                    constexpr bool useMultiGet = false;
#endif
                    // When the retired quota is exhausted only a new asynchronous
                    // issue is allowed. Never consume another MTE tile here.
                    if (early && !maxReady && !stagedMask) {
                        poll.Stop();
                        return true;
                    }
                    const uint32_t run = (prefetch && single) || useGet || useMultiGet
                                           ? ReadyRun(table, q, i, workers, epoch) : 1U;
                    const uint32_t nc = q.cols / kGradTileN;
                    const uint32_t row = (tile / nc) * kGradTileM, col = (tile % nc) * kGradTileN;
                    DataSyncBarrier<MemDsbT::ALL>();
                    const auto stage = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_SUM
                                                : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_SUM;
                    poll.Stop();
#ifdef DEEPEP_MEGAMOE_TIMER
                    // P0-1 diagnostic: all contributors ready for this owner tile.
                    if (timer != nullptr && timer->Enabled()) {
                        const auto before = timer->SaveMetadataContext();
                        {
                            MegaMoeTrainTimerPassiveScope ready(
                                timer, q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_WAIT
                                                : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_WAIT,
                                q.expert, row, kGradTileM, col, kGradTileM, kGradTileN, 0, q.cols,
                                q.matrix ? 0x4507 : 0x4506);
                        }
                        timer->RestoreMetadataContext(before);
                    }
#endif
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                    if (early && !inbound && stagedMask) {
                        const auto issue = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_WAIT
                                                    : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_WAIT;
                        MegaMoeTrainTimerTileScope submit(timer, issue, q.expert, row, col, kGradTileM, kGradTileN,
                                                         0, kGradTileM, kGradTileN, 0x47f0U | stagedMask, stagedPeer);
                        PostOwnerSources(table, q, tile, stagedMask);
                        next = index;
                        drain.issuedBit = i;
                        drain.issuedMask = stagedMask;
                        return true;
                    }
                    if (useGet) {
                        SumUdmaRun(table, q, pos, step, run, timer);
                    } else if (useMultiGet) {
                        SumUdmaMultiRun(table, q, pos, step, run, stagedMask, timer);
                    } else
#endif
                    if (run > 1U) {
                        SumPackedRun(table, q, tile, workers, run, timer);
                    } else {
                        const uint32_t tag = stagedMask ? ((inbound ? 0x47e0U : 0x47c0U) | stagedMask) :
                                             early ? 0x4502U : drain.assisting ? 0x4504U : 0U;
                        MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN,
                                                          0, kGradTileM, kGradTileN, tag, stagedPeer);
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                        if (stagedMask) {
                            if (!inbound) PostOwnerSources(table, q, tile, stagedMask);
                            WaitOwnerSources(table, q.expert, stagedMask);
                        }
#endif
                        SumTile<KnownPrefetch>(table, q.expert, q.local, q.matrix, q.output, row, col, q.cols,
                                               staged, stagedMask);
                        drain.issuedMask = 0;
                    }
                    // The whole run retired before its bitmap or a new
                    // handoff can become visible. No prefetched suffix escapes.
                    q.completed |= ((1U << run) - 1U) << i;
                    while (q.completed & 1U) {
                        q.completed >>= 1U;
                        q.head += step;
                    }
                    if (q.head >= q.limit) --pending;
                    next = (index + 1) % count;
                    // Only the pre-tail, non-blocking caller supplies a slice limit.
                    // Leave pending/head/completed/next intact for the regular final drain.
                    if (!wait && !handoff && maxReady && --maxReady == 0 &&
                        (!allowEarly || !pending)) return true;
                    progressed = true;
                    break;
                }
                if (progressed) break;
            }
            if (!progressed) {
                if (!wait) {
                    poll.Stop();
                    return early && maxReady != budget;
                }
                const auto start = GetSystemCycle();
                while (GetSystemCycle() - start < 100) {}
            }
        }
        poll.Stop();
        if (handoff != nullptr && handoff->active && !handedOff) {
            drain.takeFold = handoff->fold;
            DataSyncBarrier<MemDsbT::ALL>();
            WriteGmByPassDCache(handoff->aiv0Done, int32_t(OwnerComplete));
            DataSyncBarrier<MemDsbT::ALL>();
        }
        return early && maxReady != budget;
    }
};
}  // namespace MegaMoeBalance
#endif
