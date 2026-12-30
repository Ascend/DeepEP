// Copyright (c) 2026, FlexBal contributors
// Tile publication and FP32/BF16 Owner SUM, adapted from FlexBal's mega_moe_gradient_pipe.h.
#pragma once
#include "runtime/megamoe_udma_plan.hpp"
#include "mega_moe_peer_slots.hpp"

#ifndef MEGAMOE_BALANCE_OWNER_HELPERS_DEFINED
#define MEGAMOE_BALANCE_OWNER_HELPERS_DEFINED
namespace MegaMoeBalance {
enum OwnerReply : int32_t { AssistSum = 1, OwnerComplete = 2, OwnerBusy = 3 };

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr bool WorthOwnerAssist(uint64_t planes, bool secondFold)
{
    return planes >= (secondFold ? 10U : 4U);
}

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
#endif

#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "timer/ascend_timer_device.hpp"

namespace MegaMoeBalance {
using namespace AscendC;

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

// Publish two vertically adjacent 128x256 owner reduction tiles from one 256x256 FIX tile
// under a single FIX_S + DSB pair.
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

struct GradientTiles {
    GM_ADDR regions[kMaxWorld]{};
    __gm__ int32_t* map = nullptr;
    uint32_t rank = 0, world = 0, home = 0, slots = 0, hidden = 0, ffn = 0;
    uint64_t epochOffset = 0, activeOffset = 0, flagOffset = 0, partialOffset[2]{};
    uint64_t tileCount[2]{};
    static constexpr uint32_t kMaskWorkers = 32U;
    static constexpr uint32_t kOwnerWeightLanes = 24U;
    static constexpr uint64_t kWeightedOwnerMinTiles = 1024U;
    uint32_t sharedHomes = 0;
    bool megatron = false;
    bool zeroCopy = false;
    bool fp32 = false;
    bool packedPartials = false;
    bool weightedOwnerDrain = false;

#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
    static constexpr uint32_t partialBytes = kGradTileM * kGradTileN * sizeof(float);
    static constexpr uint32_t kMaxStagedSources = 4U;
    static constexpr uint32_t kScratchTilesPerLane = 2U * kMaxStagedSources;
    static constexpr uint32_t localGetLanes = 8U;
    GM_ADDR udmaScratch = nullptr;
    uint32_t udmaQp = 0;
    uint32_t ownerNodeRanks = 0, ownerWorker = 0, ownerWorkers = 0, ownerTotalQps = 0, ownerSparseLanes = 0;
    bool assistUdmaReady = false;

    __aicore__ inline bool CanPullOwner(uint32_t peer) const
    {
        if (peer == rank) return false;
        if (ownerSparseLanes > 0U) {
            return MegaMoeUdmaPlan::WeightQpSelected(rank, peer, udmaQp, world, ownerNodeRanks,
                                                     ownerWorkers, ownerTotalQps, ownerSparseLanes);
        }
        return ownerWorker < localGetLanes || !ownerNodeRanks ||
               world <= ownerNodeRanks || peer / ownerNodeRanks != rank / ownerNodeRanks;
    }

    // Called on AIV1 before Reduce: binds weight QPs [workers, workers + laneLimit)
    // on workers [0, laneLimit). Never touches token QPs [0, workers).
    __aicore__ inline void BindUdma(GM_ADDR scratch, uint32_t worker, uint32_t workers, uint32_t laneLimit,
                                    uint32_t sparseLanes = 0U, uint32_t nodeRanks = 0U)
    {
        udmaScratch = nullptr;
        udmaQp = 0U;
        assistUdmaReady = false;
        weightedOwnerDrain = false;
        if (!scratch || !sharedHomes || !fp32 || !packedPartials) return;
        const uint32_t totalQps = aclshmemi_udma_qp_info_fetch()->qp_num;
        ownerWorker = worker;
        ownerWorkers = workers;
        ownerTotalQps = totalQps;
        ownerSparseLanes = sparseLanes;
        ownerNodeRanks = (sparseLanes > 0U) ? nodeRanks : 0U;
        assistUdmaReady = (sparseLanes == 0U && worker < totalQps);
        weightedOwnerDrain = (sparseLanes == 0U && workers == 32U && laneLimit == kOwnerWeightLanes &&
                              totalQps >= workers + kOwnerWeightLanes &&
                              tileCount[0] + tileCount[1] >= kWeightedOwnerMinTiles);
        if (worker >= laneLimit) return;
        const uint32_t qp = workers + worker;
        if (qp >= totalQps) return;
        udmaQp = qp;
        udmaScratch = scratch + uint64_t(worker) * kScratchTilesPerLane * partialBytes;
    }

    // Called on AIV0 strictly after Aiv0CrossRankSync(5U) has quieted all token QPs.
    // Reuses this AIV0 core's own token QP [0, workers) so L1-cached QP state stays
    // strictly core-local with zero cross-core handoff.
    __aicore__ inline void BindAssistUdma(GM_ADDR scratch, uint32_t worker, uint32_t workers,
                                          uint32_t laneLimit, uint32_t qp, uint32_t sparseLanes = 0U)
    {
        udmaScratch = nullptr;
        udmaQp = 0U;
        weightedOwnerDrain = false;
        if (!scratch || !sharedHomes || sparseLanes != 0U || !fp32 || !packedPartials ||
            worker >= workers || qp >= workers) return;
        const uint32_t totalQps = aclshmemi_udma_qp_info_fetch()->qp_num;
        if (qp >= totalQps) return;
        ownerWorker = worker;
        ownerWorkers = workers;
        ownerTotalQps = totalQps;
        ownerSparseLanes = 0U;
        ownerNodeRanks = 0U;
        weightedOwnerDrain = (workers == 32U && laneLimit == kOwnerWeightLanes &&
                              totalQps >= workers + kOwnerWeightLanes &&
                              tileCount[0] + tileCount[1] >= kWeightedOwnerMinTiles);
        udmaQp = qp;
        udmaScratch = scratch + uint64_t(laneLimit + worker) * kScratchTilesPerLane * partialBytes;
    }
#endif

    __aicore__ inline void Init(GM_ADDR physicalMap, uint64_t baseOffset, uint32_t homeCount,
                                GM_ADDR const* windows, uint32_t rankId, uint32_t ranks,
                                uint32_t physical, uint32_t h, uint32_t f, bool zeroCopyWeights = false,
                                GM_ADDR maskScratch = nullptr, uint32_t lane = 0U, bool rowMajor = false,
                                bool fp32Gradient = false)
    {
        if (physicalMap == nullptr) return;
        map = reinterpret_cast<__gm__ int32_t*>(physicalMap);
        rank = rankId;
        world = ranks;
        home = homeCount;
        slots = physical;
        // Both widths are 256-aligned, so transposition preserves flag counts.
        // The owner must still use the producer's actual leading dimension.
        megatron = rowMajor;
        zeroCopy = zeroCopyWeights;
        fp32 = fp32Gradient;
        packedPartials = fp32 && (h % 256U == 0U) && (f % 256U == 0U);
        hidden = h;
        ffn = f;
        const WindowLayout layout(world, h, f, home, slots - home, zeroCopyWeights, sizeof(float));
        if constexpr (g_coreType == AscendC::AIC) {
            // Cube publishes only local partials and flags. AIV restore and
            // owner SUM retain the full table and the original map scan.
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
        const int32_t first = rank * home;
        if (maskScratch) {
            // Each Cube reads a disjoint set of peers. All workers need the
            // same union before scheduling. The contributor list stays in map order.
            auto* partial = reinterpret_cast<__gm__ uint32_t*>(maskScratch);
            if constexpr (g_coreType == AscendC::AIC) {
                uint32_t bits = 0;
                for (uint32_t peer = lane; peer < world; peer += kMaskWorkers) {
                    for (uint32_t slot = home; slot < slots; ++slot) {
                        const uint32_t e = uint32_t(ReadGmByPassDCache(map + peer * slots + slot)) - first;
                        if (e < home) bits |= 1U << e;
                    }
                }
                WriteGmByPassDCache(partial + lane, bits);
            }
            DataSyncBarrier<MemDsbT::ALL>();
            SyncAll<false>();
            for (uint32_t i = 0; i < kMaskWorkers; ++i) sharedHomes |= ReadGmByPassDCache(partial + i);
            return;
        }
        for (uint32_t p = 0; p < world; ++p) {
            for (uint32_t s = home; s < slots; ++s) {
                const int32_t local = ReadGmByPassDCache(map + p * slots + s) - first;
                if (local >= 0 && static_cast<uint32_t>(local) < home) sharedHomes |= uint32_t(1) << local;
            }
        }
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
        return (sharedHomes & (uint32_t(1) << expert)) != 0;
    }
    __aicore__ inline uint32_t ElementBytes() const { return fp32 ? sizeof(float) : sizeof(bfloat16_t); }
    __aicore__ inline uint32_t OutputCols(uint32_t matrix) const
    {
        return megatron ? (matrix ? hidden : 2U * ffn) : (matrix ? ffn : hidden);
    }
    __aicore__ inline GM_ADDR Partial(uint32_t peer, uint32_t slot, uint32_t matrix) const
    {
        const uint64_t elements = uint64_t(hidden) * ffn * (matrix ? 1 : 2);
        return regions[peer] + partialOffset[matrix] + (slot - home) * elements * ElementBytes();
    }

    // P0-A's existing rank barrier publishes both the epoch and row-presence
    // bits. Only active slots have producers. The final P5/P6 barriers retire
    // all consumers before the next kernel may overwrite these regions.
    __aicore__ inline void Begin(GlobalTensor<int32_t> groups, bool cumulative, uint64_t capacity)
    {
        auto* generation = reinterpret_cast<__gm__ uint64_t*>(regions[rank] + epochOffset);
        WriteGmByPassDCache(generation, Epoch() + uint64_t(1));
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
        DataSyncBarrier<MemDsbT::ALL>();
    }

    static constexpr uint32_t vectorRows = 32;
    static constexpr uint32_t vectorElements = vectorRows * kGradTileN;
    // This phase binds raw UB after P1/P6 has drained. No TPipe owns the event pool.
    template <HardEvent event>
    __aicore__ static inline void Fence()
    {
        SetFlag<event>(EVENT_ID0);
        WaitFlag<event>(EVENT_ID0);
    }

    template <uint32_t Rows, typename Element>
    __aicore__ inline void CopyToUb(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        constexpr uint32_t bytes = sizeof(Element);
        GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(plane) + start);
        gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{Rows, kGradTileN * bytes, (stride - kGradTileN) * bytes, 0, 0};
        DataCopyPadExtParams<Element> pad{false, 0, 0, 0};
        DataCopyPad(ub, gm, cp, pad);
    }
    template <uint32_t Rows, typename Element>
    __aicore__ inline void Load(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        Fence<HardEvent::V_MTE2>();
        CopyToUb<Rows, Element>(ub, plane, start, stride);
        Fence<HardEvent::MTE2_V>();
    }
    template <uint32_t Rows, typename Element>
    __aicore__ inline void Store(LocalTensor<Element> ub, GM_ADDR plane, uint64_t start, uint32_t stride) const
    {
        constexpr uint32_t bytes = sizeof(Element);
        GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(plane) + start);
        gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyExtParams cp{Rows, kGradTileN * bytes, 0, (stride - kGradTileN) * bytes, 0};
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(gm, ub, cp);
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
    }

    struct Contributors {
        PeerSlots ids;
        uint32_t offsets[kMaxHomeExperts + 1]{};
        uint32_t localRows = 0;
    };

    __aicore__ inline void Collect(Contributors& table) const
    {
        uint32_t next = 0;
        for (uint32_t e = 0; e < home; ++e) {
            if (SharedHome(e)) {
                if (ReadGmByPassDCache(Active(rank) + e)) table.localRows |= uint32_t(1) << e;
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
        DataSyncBarrier<MemDsbT::ALL>();
        return true;
    }

    template <uint32_t Rows, bool Prefetch>
    __aicore__ inline void SumBf16TileStrips(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                             GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols) const
    {
        constexpr uint32_t n = Rows * kGradTileN;
        LocalTensor<bfloat16_t> value(TPosition::VECCALC, 0, n);
        LocalTensor<float> tmp(TPosition::VECCALC, n * sizeof(bfloat16_t), n);
        LocalTensor<float> sum(TPosition::VECCALC, n * (sizeof(bfloat16_t) + sizeof(float)), n);
        LocalTensor<bfloat16_t> nextValue(TPosition::VECCALC, n * (sizeof(bfloat16_t) + 2U * sizeof(float)), n);
        const uint32_t first = table.offsets[e], end = table.offsets[e + 1];
        const auto remote = [&](uint32_t i) __aicore__ {
            const uint32_t id = table.ids.Get(i);
            return Partial(id / slots, id % slots, matrix);
        };
        const auto accumulate = [&](LocalTensor<bfloat16_t> input) __aicore__ {
            for (uint32_t k = 0; k < n; k += vectorElements)
                Cast(tmp[k], input[k], RoundMode::CAST_NONE, vectorElements);
            PipeBarrier<PIPE_V>();
            for (uint32_t k = 0; k < n; k += vectorElements)
                Add(sum[k], sum[k], tmp[k], vectorElements);
            PipeBarrier<PIPE_V>();
        };
        for (uint32_t j = 0; j < kGradTileM; j += Rows) {
            const uint64_t start = uint64_t(row + j) * cols + col;
            if (local) {
                Load<Rows, bfloat16_t>(value, output, start, cols);
                for (uint32_t k = 0; k < n; k += vectorElements)
                    Cast(sum[k], value[k], RoundMode::CAST_NONE, vectorElements);
            } else {
                for (uint32_t k = 0; k < n; k += vectorElements)
                    Duplicate(sum[k], 0.0f, vectorElements);
            }
            PipeBarrier<PIPE_V>();
            if constexpr (Prefetch) {
                if (end - first > 1U) {
                    Fence<HardEvent::V_MTE2>();
                    CopyToUb<Rows, bfloat16_t>(value, remote(first), start, cols);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    for (uint32_t i = first; i < end; ++i) {
                        const bool alternate = ((i - first) & 1U) != 0U;
                        WaitFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID1 : EVENT_ID0);
                        if (i + 1U < end) {
                            if (i != first) Fence<HardEvent::V_MTE2>();
                            CopyToUb<Rows, bfloat16_t>(alternate ? value : nextValue, remote(i + 1U), start, cols);
                            SetFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID0 : EVENT_ID1);
                        }
                        accumulate(alternate ? nextValue : value);
                    }
                } else if (end - first == 1U) {
                    Load<Rows, bfloat16_t>(value, remote(first), start, cols);
                    accumulate(value);
                }
            } else {
                for (uint32_t i = first; i < end; ++i) {
                    Load<Rows, bfloat16_t>(value, remote(i), start, cols);
                    accumulate(value);
                }
            }
            for (uint32_t k = 0; k < n; k += vectorElements)
                Cast(value[k], sum[k], RoundMode::CAST_RINT, vectorElements);
            Store<Rows, bfloat16_t>(value, output, start, cols);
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
        // 64-row prefetch uses 3 * 64 KiB = 192 KiB UB.
        LocalTensor<float> sum(TPosition::VECCALC, 0, n);
        LocalTensor<float> value(TPosition::VECCALC, n * sizeof(float), n);
        LocalTensor<float> nextValue(TPosition::VECCALC, 2U * n * sizeof(float), n);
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
                const uint64_t block = uint64_t(row / 256U) * (cols / 256U) + col / 256U;
                const uint64_t packedStart = block * 256U * 256U + (row % 256U + j) * 256U;
                GlobalTensor<float> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial) + packedStart);
                source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                DataCopy(dst, source, n);
            } else {
                CopyToUb<Rows, float>(dst, partial, start, cols);
            }
        };
        const auto accumulate = [&](LocalTensor<float> input) __aicore__ {
            for (uint32_t k = 0; k < n; k += vectorElements)
                Add(sum[k], sum[k], input[k], vectorElements);
            PipeBarrier<PIPE_V>();
        };
        // 192 KiB cross-strip pipelining for 1-contributor FP32 tiles:
        // back-to-back Load(sum0)+Load(rem0) + overlapped Store(sum0) || Load(sum1)+Load(rem1).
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
                if (local) CopyToUb<Rows, float>(sum0, output, start0, cols);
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
                if (local) CopyToUb<Rows, float>(sum1, output, start1, cols);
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
                Load<Rows, float>(sum, output, start, cols);
            } else {
                for (uint32_t k = 0; k < n; k += vectorElements)
                    Duplicate(sum[k], 0.0f, vectorElements);
            }
            PipeBarrier<PIPE_V>();
            if constexpr (Prefetch) {
                if (end - first > 1U) {
                    Fence<HardEvent::V_MTE2>();
                    copyRemote(value, first, j, start);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    for (uint32_t i = first; i < end; ++i) {
                        const bool alternate = ((i - first) & 1U) != 0U;
                        WaitFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID1 : EVENT_ID0);
                        if (i + 1U < end) {
                            if (i != first) Fence<HardEvent::V_MTE2>();
                            copyRemote(alternate ? value : nextValue, i + 1U, j, start);
                            SetFlag<HardEvent::MTE2_V>(alternate ? EVENT_ID0 : EVENT_ID1);
                        }
                        accumulate(alternate ? nextValue : value);
                    }
                } else if (end - first == 1U) {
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
            Store<Rows, float>(sum, output, start, cols);
        }
        Fence<HardEvent::MTE3_S>();
    }

    __aicore__ inline void SumTile(const Contributors& table, uint32_t e, bool local, uint32_t matrix,
                                   GM_ADDR output, uint32_t row, uint32_t col, uint32_t cols,
                                   GM_ADDR staged = nullptr, uint32_t stagedMask = 0U) const
    {
        if (fp32) {
            SumFp32TileStrips<2U * vectorRows, true>(table, e, local, matrix, output, row, col, cols, staged,
                                                     stagedMask);
        } else {
            SumBf16TileStrips<vectorRows, true>(table, e, local, matrix, output, row, col, cols);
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

    __aicore__ inline uint32_t ReadyRun(const Contributors& table, const OwnerQueue& q,
                                        uint32_t i, uint32_t workers, uint64_t epoch) const
    {
        const uint32_t step = QueueStep(q, workers);
        const uint32_t maxEnd = (i == 0U && fp32) ? 16U : 8U;
        uint32_t count = 1U;
        for (uint32_t j = i + 1U; j < maxEnd; ++j) {
            const uint64_t pos = q.head + uint64_t(j) * step;
            if (pos >= q.limit || (q.completed & (1U << j)) ||
                !TileReady(table, q.expert, q.local, q.matrix, QueueTile(q, pos), epoch)) break;
            ++count;
        }
        return count;
    }

#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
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
            const uint32_t row = (tile / nc) * kGradTileM, col = (tile % nc) * kGradTileN;
            MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN,
                                               0, kGradTileM, kGradTileN, j ? 0x47d4U : 0x47d3U, peer0);
            if (!j) PostOwnerSources(table, q, tile, mask, 0U);
            WaitOwnerSources(table, q.expert, mask);
            if (j + 1U < count) PostOwnerSources(table, q, QueueTile(q, pos + step), mask, (j + 1U) & 1U);
            SumFp32TileStrips<64U, true>(table, q.expert, q.local, q.matrix, q.output, row, col, q.cols,
                                         udmaScratch + uint64_t((j & 1U) * kMaxStagedSources) * partialBytes, mask);
        }
    }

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
            const uint32_t row = (tile / nc) * kGradTileM, col = (tile % nc) * kGradTileN;
            MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN,
                                               0, kGradTileM, kGradTileN, j ? 0x47d2U : 0x47d1U, peer);
            if (!j) pull(tile, 0U);
            aclshmemx_udma_qp_quiet(peer, udmaQp);
            DataSyncBarrier<MemDsbT::ALL>();
            if (j + 1U < count) pull(QueueTile(q, pos + step), (j + 1U) & 1U);
            SumFp32TileStrips<64U, true>(table, q.expert, q.local, q.matrix, q.output, row, col, q.cols,
                                         udmaScratch + (j & 1U) * partialBytes, 1U);
        }
    }
#endif

    struct AdaptiveHandoff {
        __gm__ int32_t* aiv0Arrived = nullptr;
        __gm__ int32_t* aiv1Reply = nullptr;
        __gm__ int32_t* midBase = nullptr;
        uint64_t midStrideInts = 16ULL;
        bool active = false;
    };

    __aicore__ static inline AdaptiveHandoff MakeHandoff(GM_ADDR ptrOwnerAssist, uint32_t worker)
    {
        AdaptiveHandoff h;
        if (!ptrOwnerAssist) return h;
        constexpr uint64_t kLineInts = 16ULL;
        constexpr uint64_t kPairLines = 2ULL + 2ULL * kMaxHomeExperts;
        auto* base = reinterpret_cast<__gm__ int32_t*>(ptrOwnerAssist) + uint64_t(worker) * kPairLines * kLineInts;
        h.aiv0Arrived = base;
        h.aiv1Reply = base + kLineInts;
        h.midBase = base + 2ULL * kLineInts;
        h.midStrideInts = kLineInts;
        h.active = true;
        return h;
    }

    __aicore__ inline void DrainQueues(const Contributors& table, OwnerQueue* queues, uint32_t count,
                                       uint32_t workers, uint64_t epoch, MegaMoeTrainTimerDevice* timer,
                                       const AdaptiveHandoff* handoff = nullptr) const
    {
        uint32_t pending = count, next = 0;
        bool handedOff = false;
        while (pending != 0) {
            if (handoff != nullptr && handoff->active && !handedOff &&
                ReadGmByPassDCache(handoff->aiv0Arrived) >= 1) {
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                const bool aiv1SlowDonate = weightedOwnerDrain && !udmaScratch && assistUdmaReady &&
                                            fp32 && packedPartials;
#else
                constexpr bool aiv1SlowDonate = false;
#endif
                uint64_t work = 0;
                for (uint32_t qi = 0; qi < count; ++qi) {
                    const auto& q = queues[qi];
                    const uint32_t step = QueueStep(q, workers);
                    const auto cut = OwnerAssistCut(q.head, q.limit, q.completed, step, aiv1SlowDonate);
                    const auto copies = table.offsets[q.expert + 1] - table.offsets[q.expert];
                    work += ((q.limit - cut + step - 1U) / step) * (copies + 1U);
                }
                const bool share = aiv1SlowDonate ? (work > 0U) : WorthOwnerAssist(work, false);
                for (uint32_t qi = 0; share && qi < count; ++qi) {
                    auto& q = queues[qi];
                    const uint32_t step = QueueStep(q, workers);
                    const uint64_t mid = OwnerAssistCut(q.head, q.limit, q.completed, step, aiv1SlowDonate);
                    q.limit = mid;
                    WriteGmByPassDCache(handoff->midBase + uint64_t(qi) * handoff->midStrideInts,
                                        static_cast<int32_t>(mid));
                }
                if (share &&
                    WindowLayout(world, hidden, ffn, home, slots - home, zeroCopy, sizeof(float)).listStride) {
                    auto* snapshot = reinterpret_cast<__gm__ uint32_t*>(handoff->midBase);
                    WriteGmByPassDCache(snapshot + 1, table.localRows);
                    for (uint32_t e = 0; e < home; ++e)
                        WriteGmByPassDCache(snapshot + uint64_t(e) * handoff->midStrideInts + 2, table.offsets[e + 1]);
                }
                DataSyncBarrier<MemDsbT::ALL>();
                WriteGmByPassDCache(handoff->aiv1Reply, int32_t(share ? AssistSum : OwnerComplete));
                DataSyncBarrier<MemDsbT::ALL>();
                handedOff = true;
            }
            bool progressed = false;
            for (uint32_t scan = 0; scan < count; ++scan) {
                const uint32_t index = (next + scan) % count;
                auto& q = queues[index];
                const uint32_t step = QueueStep(q, workers);
                for (uint32_t i = 0; i < 8U; ++i) {
                    const uint64_t pos = q.head + uint64_t(i) * step;
                    if (pos >= q.limit) break;
                    const uint64_t tile = QueueTile(q, pos);
                    if ((q.completed & (1U << i)) || !TileReady(table, q.expert, q.local, q.matrix, tile, epoch))
                        continue;
                    const uint32_t first = table.offsets[q.expert];
                    const uint32_t sources = table.offsets[q.expert + 1] - first;
                    const bool single = sources == 1U;
                    uint32_t stagedMask = 0U;
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                    const bool multi = sources > 1U;
                    if (udmaScratch && multi) {
                        const uint32_t maxStaged = sources < kMaxStagedSources ? sources : kMaxStagedSources;
                        for (uint32_t j = 0; j < maxStaged; ++j) {
                            if (CanPullOwner(table.ids.Get(first + j) / slots)) stagedMask |= (1U << j);
                        }
                    }
                    const bool useGet = udmaScratch && single &&
                                        CanPullOwner(table.ids.Get(first) / slots);
                    const bool useMultiGet = udmaScratch && multi && stagedMask != 0U;
#else
                    constexpr bool useGet = false;
                    constexpr bool useMultiGet = false;
#endif
                    const uint32_t run = (useGet || useMultiGet) ? ReadyRun(table, q, i, workers, epoch) : 1U;
                    const uint32_t nc = q.cols / kGradTileN;
                    const uint32_t row = (tile / nc) * kGradTileM, col = (tile % nc) * kGradTileN;
                    DataSyncBarrier<MemDsbT::ALL>();
#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
                    if (useGet) {
                        SumUdmaRun(table, q, pos, step, run, timer);
                    } else if (useMultiGet) {
                        SumUdmaMultiRun(table, q, pos, step, run, stagedMask, timer);
                    } else
#endif
                    {
                        const auto stage = q.matrix ? MegaMoeTrainTimer::AIV_BW_OWNER_DW2_SUM
                                                    : MegaMoeTrainTimer::AIV_BW_OWNER_DW1_SUM;
                        MegaMoeTrainTimerTileScope service(timer, stage, q.expert, row, col, kGradTileM, kGradTileN, 0);
                        SumTile(table, q.expert, q.local, q.matrix, q.output, row, col, q.cols);
                    }
                    q.completed |= ((1U << run) - 1U) << i;
                    while (q.completed & 1U) {
                        q.completed >>= 1U;
                        q.head += step;
                    }
                    if (q.head >= q.limit) --pending;
                    next = (index + 1) % count;
                    progressed = true;
                    break;
                }
                if (progressed) break;
            }
            if (!progressed) {
                const auto start = GetSystemCycle();
                while (GetSystemCycle() - start < 100) {}
            }
        }
        if (handoff != nullptr && handoff->active && !handedOff) {
            DataSyncBarrier<MemDsbT::ALL>();
            WriteGmByPassDCache(handoff->aiv1Reply, int32_t(OwnerComplete));
            DataSyncBarrier<MemDsbT::ALL>();
        }
    }

    __aicore__ inline void Reduce(uint32_t worker, uint32_t workers, GM_ADDR dw1, GM_ADDR dw2,
                                  bool dw2First, MegaMoeTrainTimerDevice* timer,
                                  GM_ADDR ptrOwnerAssist = nullptr) const
    {
        if (!sharedHomes) return;
        Contributors table;
        const WindowLayout layout(world, hidden, ffn, home, slots - home, zeroCopy, sizeof(float));
        table.ids.Init(regions[rank], layout, worker);
        Collect(table);
        const uint64_t epoch = Epoch();
        OwnerQueue queues[2 * kMaxHomeExperts];
        uint32_t count = 0;
        const bool weighted = weightedOwnerDrain && workers == 32U;
        uint32_t lane = worker;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const uint32_t m = dw2First ? 1U - pass : pass;
            const uint32_t cols = OutputCols(m);
            const uint64_t elements = uint64_t(hidden) * ffn * (m ? 1U : 2U);
            const uint64_t end = weighted ? WeightedOwnerCount(worker, tileCount[m], workers, kOwnerWeightLanes)
                                          : tileCount[m];
            for (uint32_t e = 0; e < home; ++e) {
                const bool local = (table.localRows & (uint32_t(1) << e)) != 0U;
                if (!SharedHome(e) || (local && table.offsets[e] == table.offsets[e + 1])) continue;
                const uint64_t begin = weighted ? 0ULL : uint64_t(lane);
                if (begin < end) {
                    GM_ADDR output = (m ? dw2 : dw1) + uint64_t(e) * elements * ElementBytes();
                    queues[count++] = {e, m, cols, begin, end, 0, local, output, worker, weighted};
                }
                if (!weighted) lane = NextOwnerLane(lane, workers, tileCount[m]);
            }
        }
        const AdaptiveHandoff handoff = MakeHandoff(ptrOwnerAssist, worker);
        DrainQueues(table, queues, count, workers, epoch, timer, handoff.active ? &handoff : nullptr);
    }

    // Called on AIV0 after P5/P6 and Aiv0CrossRankSync(5U) have retired all
    // token QPs. Coordinates with sister AIV1 via AdaptiveHandoff and assists
    // remaining Owner dW tiles using this AIV0 core's own token QP.
    __aicore__ inline void AssistReduce(uint32_t worker, uint32_t workers, GM_ADDR dw1, GM_ADDR dw2,
                                        bool dw2First, GM_ADDR ptrOwnerAssist, GM_ADDR ownerScratch,
                                        uint32_t tokenQp, uint32_t sparseLanes, MegaMoeTrainTimerDevice* timer)
    {
        if (!sharedHomes || !ptrOwnerAssist) return;
        const AdaptiveHandoff handoff = MakeHandoff(ptrOwnerAssist, worker);
        DataSyncBarrier<MemDsbT::ALL>();
        WriteGmByPassDCache(handoff.aiv0Arrived, int32_t(1));
        DataSyncBarrier<MemDsbT::ALL>();
        int32_t reply = 0;
        while ((reply = ReadGmByPassDCache(handoff.aiv1Reply)) == 0) {}
        DataSyncBarrier<MemDsbT::ALL>();
        if (reply != int32_t(AssistSum)) return;

#if defined(DEEPEP_MEGAMOE_UDMA) && defined(__DAV_C310_VEC__)
        BindAssistUdma(ownerScratch, worker, workers, kOwnerWeightLanes, tokenQp, sparseLanes);
#else
        (void)ownerScratch;
        (void)tokenQp;
        (void)sparseLanes;
#endif
        Contributors table;
        const WindowLayout layout(world, hidden, ffn, home, slots - home, zeroCopy, sizeof(float));
        if (layout.listStride) {
            table.ids.Init(regions[rank], layout, worker);
            auto* snapshot = reinterpret_cast<__gm__ uint32_t*>(handoff.midBase);
            table.localRows = ReadGmByPassDCache(snapshot + 1);
            table.offsets[0] = 0;
            for (uint32_t e = 0; e < home; ++e)
                table.offsets[e + 1] = ReadGmByPassDCache(snapshot + uint64_t(e) * handoff.midStrideInts + 2);
        } else {
            table.ids.Init(regions[rank], layout, worker + workers);
            Collect(table);
        }
        const uint64_t epoch = Epoch();
        OwnerQueue queues[2 * kMaxHomeExperts];
        uint32_t count = 0;
        const bool weighted = weightedOwnerDrain && workers == 32U;
        uint32_t lane = worker;
        uint32_t qi = 0;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const uint32_t m = dw2First ? 1U - pass : pass;
            const uint32_t cols = OutputCols(m);
            const uint64_t elements = uint64_t(hidden) * ffn * (m ? 1U : 2U);
            const uint64_t end = weighted ? WeightedOwnerCount(worker, tileCount[m], workers, kOwnerWeightLanes)
                                          : tileCount[m];
            for (uint32_t e = 0; e < home; ++e) {
                const bool local = (table.localRows & (uint32_t(1) << e)) != 0U;
                if (!SharedHome(e) || (local && table.offsets[e] == table.offsets[e + 1])) continue;
                const uint64_t checkBegin = weighted ? 0ULL : uint64_t(lane);
                if (checkBegin < end) {
                    const uint64_t begin =
                        static_cast<uint64_t>(ReadGmByPassDCache(handoff.midBase + uint64_t(qi) * handoff.midStrideInts));
                    ++qi;
                    if (begin < end) {
                        GM_ADDR output = (m ? dw2 : dw1) + uint64_t(e) * elements * ElementBytes();
                        queues[count++] = {e, m, cols, begin, end, 0, local, output, worker, weighted};
                    }
                }
                if (!weighted) lane = NextOwnerLane(lane, workers, tileCount[m]);
            }
        }
        DrainQueues(table, queues, count, workers, epoch, timer, nullptr);
    }
};
}  // namespace MegaMoeBalance
#endif
