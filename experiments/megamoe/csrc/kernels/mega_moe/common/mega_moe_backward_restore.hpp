// Copyright (c) 2026, DeepEP contributors.
// In-kernel AIV1 backward replica weight prefetch and AIC panel readiness.
#pragma once

#include <cstdint>
#include <type_traits>
#include "mega_moe_balance_layout.hpp"
#include "csrc/runtime/megamoe_udma_plan.hpp"

#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "shmem.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/tensor.hpp"
#include "timer/ascend_timer_device.hpp"
#endif

namespace MegaMoeBackwardRestore {

constexpr uint32_t kPanelRows = 256U;
constexpr uint32_t kCopyElements = MegaMoeBalance::kCopyElements;  // 4096 BF16 = 8 KiB (AIV1 safe fallback)
constexpr uint32_t kLargeCopyElements = 32768U;                    // 32768 BF16 = 64 KiB ([0, 128 KiB) outside P2)
constexpr uint32_t kHighLargeCopyElements = 28672U;                // 28672 BF16 = 56 KiB ([128 KiB, 240 KiB), above UseDxRing)
constexpr uint32_t kHighLargeUbOffset = 128U * 1024U;              // Above l0cOutUbFirst/Second [0, 128 KiB)
constexpr uint32_t kCopyUbOffset = 224U * 1024U;                   // [224 KiB, 240 KiB)
constexpr uint32_t kLineInts = MegaMoeBalance::kReadyLineInts;     // 16 int32 = 64 B

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_BWD_RESTORE_HD __host_aicore__
#else
#define MEGAMOE_BWD_RESTORE_HD
#endif

MEGAMOE_BWD_RESTORE_HD constexpr uint32_t PanelCount(uint32_t rows)
{
    return (rows + kPanelRows - 1U) / kPanelRows;
}

MEGAMOE_BWD_RESTORE_HD constexpr uint64_t ReadyBufferBytes(uint32_t replicas, uint32_t hidden, uint32_t n,
                                                           uint32_t aicWorkers)
{
    if (replicas == 0U || aicWorkers == 0U) return 0ULL;
    const uint64_t panels = static_cast<uint64_t>(PanelCount(n)) + static_cast<uint64_t>(PanelCount(hidden));
    return static_cast<uint64_t>(replicas) * panels * static_cast<uint64_t>(aicWorkers) * kLineInts * sizeof(int32_t);
}

#if defined(__NPU_DEVICE__)

enum class CopyUbRegion : uint32_t {
    kSmallHigh = 0U,  // [224 KiB, 240 KiB): 2x8 KiB (legacy AIV1 during P0-B)
    kLowLarge = 1U,   // [0, 128 KiB): 2x64 KiB (P0 W2PanelStepper / shared all-AIV, disjoint from StageUb [192 KiB, 248 KiB))
    kHighLarge = 2U,  // [128 KiB, 240 KiB): 2x56 KiB (P2 W1 restore on AIV0, disjoint from UseDxRing l0cOutUb [0, 128 KiB))
};

// Two-slot UB ping-pong using EVENT_ID4/5.
struct CopyPingPong {
    AscendC::LocalTensor<bfloat16_t> b0;
    AscendC::LocalTensor<bfloat16_t> b1;
    uint32_t chunkElements = kCopyElements;
    bool pending[2] = {false, false};
    uint32_t next = 0U;

    __aicore__ inline static constexpr uint32_t RegionOffset(CopyUbRegion region)
    {
        return (region == CopyUbRegion::kLowLarge)
                   ? 0U
                   : ((region == CopyUbRegion::kHighLarge) ? kHighLargeUbOffset : kCopyUbOffset);
    }

    __aicore__ inline static constexpr uint32_t RegionChunkElements(CopyUbRegion region)
    {
        return (region == CopyUbRegion::kLowLarge)
                   ? kLargeCopyElements
                   : ((region == CopyUbRegion::kHighLarge) ? kHighLargeCopyElements : kCopyElements);
    }

    __aicore__ inline explicit CopyPingPong(CopyUbRegion region = CopyUbRegion::kSmallHigh)
        : b0(AscendC::TPosition::VECCALC, RegionOffset(region), RegionChunkElements(region)),
          b1(AscendC::TPosition::VECCALC,
             RegionOffset(region) + RegionChunkElements(region) * sizeof(bfloat16_t),
             RegionChunkElements(region)),
          chunkElements(RegionChunkElements(region))
    {
        static_assert(kCopyUbOffset + 2U * kCopyElements * sizeof(bfloat16_t) <= 248U * 1024U,
                      "backward restore copy UB exceeds 248 KiB budget");
        static_assert(2U * kLargeCopyElements * sizeof(bfloat16_t) <= 192U * 1024U,
                      "low large backward restore UB overlaps StageUb [192 KiB, 248 KiB)");
        static_assert(kHighLargeUbOffset + 2U * kHighLargeCopyElements * sizeof(bfloat16_t) <= 248U * 1024U,
                      "high large backward restore UB exceeds 248 KiB budget");
    }

    __aicore__ inline static AscendC::TEventID Event(uint32_t slot) { return slot ? EVENT_ID5 : EVENT_ID4; }

    __aicore__ inline void Push(GM_ADDR src, GM_ADDR dst, uint32_t count)
    {
        const uint32_t s = next;
        next ^= 1U;
        const auto ev = Event(s);
        if (pending[s]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
        auto& buf = s ? b1 : b0;
        AscendC::GlobalTensor<bfloat16_t> from, to;
        from.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src));
        to.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst));
        from.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        to.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::DataCopyExtParams cp{1U, count * static_cast<uint32_t>(sizeof(bfloat16_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<bfloat16_t> pad{false, 0U, 0U, 0U};
        AscendC::DataCopyPad(buf, from, cp, pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
        AscendC::DataCopyPad(to, buf, cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
        pending[s] = true;
    }

    __aicore__ inline void Drain()
    {
        for (uint32_t s = 0U; s < 2U; ++s) {
            if (pending[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(Event(s));
                pending[s] = false;
            }
        }
    }
};

__aicore__ inline __gm__ int32_t* PanelFlag(GM_ADDR ready, uint32_t replicaSlot, uint32_t projection, uint32_t panel,
                                            uint32_t w1Panels, uint32_t w2Panels, uint32_t worker, uint32_t workers)
{
    const uint64_t panelIdx =
        static_cast<uint64_t>(replicaSlot) * (w1Panels + w2Panels) + (projection ? w1Panels : 0U) + panel;
    return reinterpret_cast<__gm__ int32_t*>(ready) + (panelIdx * workers + worker) * kLineInts;
}

__aicore__ inline void WaitPanel(GM_ADDR ready, uint32_t replicaSlot, uint32_t projection, uint32_t panel,
                                 uint32_t w1Panels, uint32_t w2Panels, MegaMoeTrainTimerDevice* timer = nullptr)
{
    if constexpr (g_coreType == AscendC::AIC) {
        const uint32_t panels = projection ? w2Panels : w1Panels;
        if (ready == nullptr || panel >= panels) return;
        MegaMoeTrainTimerWaitScope timerWait(timer, MegaMoeTrainTimer::AIC_BW_REPLICA_WAIT);
        const uint32_t workers = AscendC::GetBlockNum();
        for (uint32_t worker = 0U; worker < workers; ++worker) {
            auto* flag = PanelFlag(ready, replicaSlot, projection, panel, w1Panels, w2Panels, worker, workers);
            while (AscendC::ReadGmByPassDCache(flag) != 1) {
            }
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
}

enum class RestoreStage : uint32_t {
    kBoth = 0U,
    kW2Only = 1U,
    kW1Only = 2U,
};

// Restores replica W2 and/or W1 panels from peer SHMEM home mirrors (or VMM
// zero-copy peer_home_weights) into the shared compact weight_buffer.
// targetSubBlock >= 0: runs on that subBlock (0 = AIV0, 1 = AIV1) with 32
//   workers and publishes per-panel readiness flags for AIC WaitPanel.
// targetSubBlock < 0: runs on ALL 64 AIVs (e.g. during MegaMoeSharedBF16::Backward
//   before its mixed-core Fence()) and skips per-panel flags.
__aicore__ inline void RestoreReplicas(GM_ADDR const* peerWindows, uint64_t balanceOffset, GM_ADDR physicalMap,
                                       uint32_t rankId, uint32_t worldSize, uint32_t home, uint32_t replicas,
                                       uint32_t hidden, uint32_t ffn, GM_ADDR dstW1, GM_ADDR dstW2,
                                       uint32_t replicaWeightOffset, GM_ADDR readyBase, bool w1First,
                                       GM_ADDR peerHomeWeights = nullptr, MegaMoeTrainTimerDevice* timer = nullptr,
                                       RestoreStage stageMode = RestoreStage::kBoth, int32_t targetSubBlock = 1)
{
    if constexpr (g_coreType == AscendC::AIV) {
        if (physicalMap == nullptr || replicas == 0U) return;
        const bool allAiv = targetSubBlock < 0;
        if (!allAiv && (static_cast<int32_t>(AscendC::GetSubBlockIdx()) != targetSubBlock || readyBase == nullptr)) {
            return;
        }
        const uint32_t worker = allAiv ? AscendC::GetBlockIdx() : (AscendC::GetBlockIdx() / AscendC::GetTaskRation());
        const uint32_t workers = allAiv ? (AscendC::GetBlockNum() * AscendC::GetTaskRation()) : AscendC::GetBlockNum();
        const MegaMoeBalance::WindowLayout layout(worldSize, hidden, ffn, home, replicas, peerHomeWeights != nullptr);
        const uint32_t w1Panels = PanelCount(2U * ffn);
        const uint32_t w2Panels = PanelCount(hidden);
        const uint32_t slots = home + replicas;
        auto* map = reinterpret_cast<__gm__ int32_t*>(physicalMap);
        auto* peerWeights = reinterpret_cast<__gm__ uint64_t*>(peerHomeWeights);

        const uint32_t stageCount = (stageMode == RestoreStage::kBoth) ? 2U : 1U;
        // On AIV0 during P2 (kW1Only), AIC may already Fixpipe dX tiles into AIV0's
        // l0cOutUbFirst/Second [0, 128 KiB) when UseDxRing() is active; keep AIV0 W1 restore
        // strictly in [128 KiB, 240 KiB) (kHighLarge). All-AIV before P1 owns [0, 128 KiB).
        const CopyUbRegion ubRegion = allAiv
                                          ? CopyUbRegion::kLowLarge
                                          : ((targetSubBlock == 0) ? CopyUbRegion::kHighLarge : CopyUbRegion::kSmallHigh);
        CopyPingPong copy(ubRegion);
        const uint64_t chunkSize = copy.chunkElements;
        for (uint32_t stage = 0U; stage < stageCount; ++stage) {
            const uint32_t projection = (stageMode == RestoreStage::kW2Only)
                                            ? 1U
                                            : ((stageMode == RestoreStage::kW1Only) ? 0U : (w1First ? stage : (1U - stage)));
            const uint32_t panels = projection ? w2Panels : w1Panels;
            const uint64_t width = projection ? hidden : (2ULL * ffn);
            const uint64_t rowWidth = projection ? ffn : hidden;
            const uint64_t plane = width * rowWidth;
            const uint64_t srcWeightOffset = projection ? layout.weight2Offset : layout.weight1Offset;
            GM_ADDR dstBase = projection ? dstW2 : dstW1;

            for (uint32_t slot = 0U; slot < replicas; ++slot) {
                const uint32_t physSlot = home + slot;
                const int32_t logical = AscendC::ReadGmByPassDCache(map + static_cast<uint64_t>(rankId) * slots + physSlot);
                const bool active = logical >= 0;
                const uint32_t owner = active ? static_cast<uint32_t>(logical) / home : 0U;
                const uint32_t expert = active ? static_cast<uint32_t>(logical) % home : 0U;
                GM_ADDR peerMirror = nullptr;
                if (active) {
                    peerMirror = (peerWeights != nullptr)
                                     ? reinterpret_cast<GM_ADDR>(aclshmem_ptr(
                                           reinterpret_cast<GM_ADDR>(AscendC::ReadGmByPassDCache(
                                               peerWeights + static_cast<uint64_t>(projection) * MegaMoeBalance::kMaxWorld)),
                                           static_cast<int>(owner)))
                                     : (peerWindows[owner] + balanceOffset + srcWeightOffset);
                }
                const uint64_t dstSlot = static_cast<uint64_t>(physSlot - replicaWeightOffset);

                for (uint32_t panel = 0U; panel < panels; ++panel) {
                    const uint64_t firstRow = static_cast<uint64_t>(panel) * kPanelRows;
                    const uint64_t rows = (width - firstRow < kPanelRows) ? (width - firstRow) : kPanelRows;
                    {
                        MegaMoeTrainTimerPassiveScope timerScope(
                            active ? timer : nullptr,
                            projection ? MegaMoeTrainTimer::AIV_BW_REPLICA_W2_PREFETCH
                                       : MegaMoeTrainTimer::AIV_BW_REPLICA_W1_PREFETCH,
                            physSlot, static_cast<uint32_t>(firstRow), static_cast<uint32_t>(rows), panel, kPanelRows,
                            static_cast<uint32_t>(rowWidth));
                        if (active) {
                            const uint64_t elements = rows * rowWidth;
                            const uint64_t chunks = (elements + chunkSize - 1U) / chunkSize;
                            for (uint64_t chunk = worker; chunk < chunks; chunk += workers) {
                                const uint64_t begin = chunk * chunkSize;
                                const uint32_t count = static_cast<uint32_t>(
                                    (elements - begin < chunkSize) ? (elements - begin) : chunkSize);
                                const uint64_t offset = firstRow * rowWidth + begin;
                                const uint64_t srcBytes = (static_cast<uint64_t>(expert) * plane + offset) * sizeof(bfloat16_t);
                                const uint64_t dstBytes = (dstSlot * plane + offset) * sizeof(bfloat16_t);
                                copy.Push(peerMirror + srcBytes, dstBase + dstBytes, count);
                            }
                        }
                        copy.Drain();
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                        if (!allAiv) {
                            AscendC::WriteGmByPassDCache(
                                PanelFlag(readyBase, slot, projection, panel, w1Panels, w2Panels, worker, workers), 1);
                            AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                        }
                    }
                }
            }
        }
    }
}

// Fine-grained W2 panel stepper for AIV0: pulls a bounded number of 256-row W2
// panels per call so AIV0 can alternate dO Dispatch with replica W2 prefetch
// without starving AIC_BW_DHP.
struct W2PanelStepper {
    GM_ADDR const* peerWindows = nullptr;
    uint64_t balanceOffset = 0ULL;
    __gm__ int32_t* map = nullptr;
    __gm__ uint64_t* peerWeights = nullptr;
    GM_ADDR dstW2 = nullptr;
    GM_ADDR readyBase = nullptr;
    MegaMoeTrainTimerDevice* timer = nullptr;
    uint32_t rankId = 0U;
    uint32_t worldSize = 0U;
    uint32_t home = 0U;
    uint32_t replicas = 0U;
    uint32_t slots = 0U;
    uint32_t hidden = 0U;
    uint32_t ffn = 0U;
    uint32_t replicaWeightOffset = 0U;
    uint32_t w1Panels = 0U;
    uint32_t w2Panels = 0U;
    uint32_t worker = 0U;
    uint32_t workers = 1U;
    uint64_t w2SrcOffset = 0ULL;
    uint64_t plane = 0ULL;
    uint32_t slot = 0U;
    uint32_t panel = 0U;
    bool enabled = false;

    __aicore__ inline void Init(GM_ADDR const* windows, uint64_t balOffset, GM_ADDR physicalMap, uint32_t rank,
                                uint32_t world, uint32_t homeCount, uint32_t replicaCount, uint32_t h, uint32_t f,
                                GM_ADDR weight2, uint32_t repWeightOffset, GM_ADDR ready, GM_ADDR peerHomeWeights,
                                MegaMoeTrainTimerDevice* capture)
    {
        enabled = false;
        if constexpr (g_coreType == AscendC::AIV) {
            if (AscendC::GetSubBlockIdx() != 0U || replicaCount == 0U || physicalMap == nullptr || ready == nullptr) {
                return;
            }
            peerWindows = windows;
            balanceOffset = balOffset;
            map = reinterpret_cast<__gm__ int32_t*>(physicalMap);
            peerWeights = reinterpret_cast<__gm__ uint64_t*>(peerHomeWeights);
            dstW2 = weight2;
            readyBase = ready;
            timer = capture;
            rankId = rank;
            worldSize = world;
            home = homeCount;
            replicas = replicaCount;
            slots = homeCount + replicaCount;
            hidden = h;
            ffn = f;
            replicaWeightOffset = repWeightOffset;
            w1Panels = PanelCount(2U * f);
            w2Panels = PanelCount(h);
            worker = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
            workers = AscendC::GetBlockNum();
            const MegaMoeBalance::WindowLayout layout(worldSize, hidden, ffn, home, replicas, peerHomeWeights != nullptr);
            w2SrcOffset = layout.weight2Offset;
            plane = static_cast<uint64_t>(hidden) * ffn;
            slot = 0U;
            panel = 0U;
            enabled = true;
        }
    }

    __aicore__ inline bool Pending() const { return enabled && slot < replicas; }

    __aicore__ inline void StepPanels(uint32_t maxPanels)
    {
        if constexpr (g_coreType == AscendC::AIV) {
            if (!Pending() || maxPanels == 0U) return;
            CopyPingPong copy(CopyUbRegion::kLowLarge);
            const uint64_t chunkSize = copy.chunkElements;
            uint32_t done = 0U;
            while (slot < replicas && done < maxPanels) {
                const uint32_t physSlot = home + slot;
                const int32_t logical = AscendC::ReadGmByPassDCache(map + static_cast<uint64_t>(rankId) * slots + physSlot);
                const bool active = logical >= 0;
                const uint32_t owner = active ? static_cast<uint32_t>(logical) / home : 0U;
                const uint32_t expert = active ? static_cast<uint32_t>(logical) % home : 0U;
                GM_ADDR peerMirror = nullptr;
                if (active) {
                    peerMirror = (peerWeights != nullptr)
                                     ? reinterpret_cast<GM_ADDR>(aclshmem_ptr(
                                           reinterpret_cast<GM_ADDR>(AscendC::ReadGmByPassDCache(
                                               peerWeights + MegaMoeBalance::kMaxWorld)),
                                           static_cast<int>(owner)))
                                     : (peerWindows[owner] + balanceOffset + w2SrcOffset);
                }
                const uint64_t dstSlot = static_cast<uint64_t>(physSlot - replicaWeightOffset);
                while (panel < w2Panels && done < maxPanels) {
                    const uint64_t firstRow = static_cast<uint64_t>(panel) * kPanelRows;
                    const uint64_t rows = (hidden - firstRow < kPanelRows) ? (hidden - firstRow) : kPanelRows;
                    {
                        MegaMoeTrainTimerPassiveScope timerScope(
                            active ? timer : nullptr, MegaMoeTrainTimer::AIV_BW_REPLICA_W2_PREFETCH, physSlot,
                            static_cast<uint32_t>(firstRow), static_cast<uint32_t>(rows), panel, kPanelRows, ffn);
                        if (active) {
                            const uint64_t elements = rows * ffn;
                            const uint64_t chunks = (elements + chunkSize - 1U) / chunkSize;
                            for (uint64_t chunk = worker; chunk < chunks; chunk += workers) {
                                const uint64_t begin = chunk * chunkSize;
                                const uint32_t count = static_cast<uint32_t>(
                                    (elements - begin < chunkSize) ? (elements - begin) : chunkSize);
                                const uint64_t offset = firstRow * ffn + begin;
                                const uint64_t srcBytes = (static_cast<uint64_t>(expert) * plane + offset) * sizeof(bfloat16_t);
                                const uint64_t dstBytes = (dstSlot * plane + offset) * sizeof(bfloat16_t);
                                copy.Push(peerMirror + srcBytes, dstW2 + dstBytes, count);
                            }
                        }
                        copy.Drain();
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                        AscendC::WriteGmByPassDCache(
                            PanelFlag(readyBase, slot, 1U, panel, w1Panels, w2Panels, worker, workers), 1);
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                    }
                    ++panel;
                    if (active) ++done;
                }
                if (panel >= w2Panels) {
                    panel = 0U;
                    ++slot;
                }
            }
        }
    }

    __aicore__ inline bool IsSlotPrefixReadyAllWorkers(uint32_t physSlot) const
    {
        if (!enabled || physSlot < home) return true;
        const uint32_t s = physSlot - home;
        if (s >= replicas) return true;
        // 75% panel prefix across all 32 AIV0 workers: once even the slowest worker
        // reaches panel ~21/28, the remaining ~6 panels finish while AIV0 dispatches
        // this replica's dO and AIC computes its early K-loop panels.
        const uint32_t targetPanel = (w2Panels > 1U) ? ((w2Panels * 3U) / 4U - 1U) : 0U;
        for (uint32_t w = 0U; w < workers; ++w) {
            if (AscendC::ReadGmByPassDCache(
                    PanelFlag(readyBase, s, 1U, targetPanel, w1Panels, w2Panels, w, workers)) == 0) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline bool IsSlotReadyAllWorkers(uint32_t physSlot) const
    {
        if (!enabled || physSlot < home) return true;
        const uint32_t s = physSlot - home;
        if (s >= replicas) return true;
        const uint32_t lastPanel = w2Panels - 1U;
        for (uint32_t w = 0U; w < workers; ++w) {
            if (AscendC::ReadGmByPassDCache(
                    PanelFlag(readyBase, s, 1U, lastPanel, w1Panels, w2Panels, w, workers)) == 0) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline uint32_t RemainingPanels() const
    {
        return Pending() ? ((replicas - slot) * w2Panels - panel) : 0U;
    }

    __aicore__ inline void Drain()
    {
        if (Pending()) StepPanels(replicas * w2Panels);
    }
};

#ifdef DEEPEP_MEGAMOE_UDMA
// W8A8-aligned asynchronous spare-QP UDMA GET for backward replica W2 and W1
// weights. Uses spare QPs [blockNum, blockNum + weightWorkers) with PIPE_S
// scalar WQEs (zero UB, zero MTE traffic, zero AIV0 stalls during P0/P1).
struct UdmaGetState {
    uint64_t peersLo = 0ULL;
    uint64_t peersHi = 0ULL;
    uint64_t activeSlotsMask = 0ULL;
    bool submitted = false;
    bool retired = false;
};

__aicore__ inline void SubmitUdmaReplicaGet(GM_ADDR const* peerWindows, uint64_t balanceOffset, GM_ADDR physicalMap,
                                            uint32_t rankId, uint32_t worldSize, uint32_t home, uint32_t replicas,
                                            uint32_t hidden, uint32_t ffn, GM_ADDR dstBase,
                                            uint32_t replicaWeightOffset, uint32_t projection, uint32_t weightWorkers,
                                            GM_ADDR peerHomeWeights, UdmaGetState& state,
                                            MegaMoeTrainTimerDevice* timer = nullptr, uint32_t ranksPerNode = 0U,
                                            uint32_t sparseLanes = 0U)
{
    if constexpr (g_coreType == AscendC::AIV) {
        if (state.submitted || physicalMap == nullptr || replicas == 0U || weightWorkers == 0U) return;
        if (AscendC::GetSubBlockIdx() != 0U) return;
        state.submitted = true;
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t worker = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
        if (worker >= weightWorkers) return;
        const uint32_t slots = home + replicas;
        auto* map = reinterpret_cast<__gm__ int32_t*>(physicalMap);
        uint32_t activeCount = 0U;
        for (uint32_t slot = 0U; slot < replicas; ++slot) {
            if (AscendC::ReadGmByPassDCache(map + static_cast<uint64_t>(rankId) * slots + home + slot) >= 0) {
                ++activeCount;
                if (slot < 64U) state.activeSlotsMask |= (1ULL << slot);
            }
        }
        if (activeCount == 0U) return;
        const uint32_t qp = blockNum + worker;
        const uint32_t panels = PanelCount(projection ? hidden : (2U * ffn));
        const uint64_t width = projection ? hidden : (2ULL * ffn);
        const uint64_t rowWidth = projection ? ffn : hidden;
        const uint64_t plane = width * rowWidth;
        const MegaMoeBalance::WindowLayout layout(worldSize, hidden, ffn, home, replicas, peerHomeWeights != nullptr);
        const uint64_t srcWeightOffset = projection ? layout.weight2Offset : layout.weight1Offset;
        auto* peerWeights = reinterpret_cast<__gm__ uint64_t*>(peerHomeWeights);
        GM_ADDR symBase = (peerWeights != nullptr)
                              ? reinterpret_cast<GM_ADDR>(AscendC::ReadGmByPassDCache(
                                    peerWeights + static_cast<uint64_t>(projection) * MegaMoeBalance::kMaxWorld))
                              : (peerWindows[rankId] + balanceOffset + srcWeightOffset);
        // Bound total outstanding WQEs per QP to <= 64 using ACTUAL active replicas.
        const uint64_t totalPanels = static_cast<uint64_t>(activeCount) * panels;
        const uint32_t panelsPerWqe = (totalPanels > 64ULL) ? static_cast<uint32_t>((totalPanels + 63ULL) / 64ULL) : 1U;
        const uint64_t rowsPerWqe = static_cast<uint64_t>(panelsPerWqe) * kPanelRows;

        for (uint32_t slot = 0U; slot < replicas; ++slot) {
            const uint32_t physSlot = home + slot;
            const int32_t logical = AscendC::ReadGmByPassDCache(map + static_cast<uint64_t>(rankId) * slots + physSlot);
            if (logical < 0) continue;
            const uint32_t owner = static_cast<uint32_t>(logical) / home;
            const uint32_t expert = static_cast<uint32_t>(logical) % home;
            const uint64_t dstSlot = static_cast<uint64_t>(physSlot - replicaWeightOffset);
            GM_ADDR srcExpert = symBase + static_cast<uint64_t>(expert) * plane * sizeof(bfloat16_t);
            GM_ADDR dstExpert = dstBase + dstSlot * plane * sizeof(bfloat16_t);
            const bool useUdma =
                MegaMoeUdmaPlan::UseUdmaForPeer(rankId, owner, worldSize, ranksPerNode, sparseLanes);
            if (!useUdma) {
                GM_ADDR peerSrc =
                    (peerWeights != nullptr)
                        ? reinterpret_cast<GM_ADDR>(aclshmem_ptr(srcExpert, static_cast<int>(owner)))
                        : (peerWindows[owner] + balanceOffset + srcWeightOffset +
                           static_cast<uint64_t>(expert) * plane * sizeof(bfloat16_t));
                CopyPingPong copy(CopyUbRegion::kLowLarge);
                const uint64_t blocks = (plane * sizeof(bfloat16_t)) / 32ULL;
                const uint64_t base = blocks / weightWorkers, extra = blocks % weightWorkers;
                const uint64_t offBytes = (uint64_t(worker) * base + (worker < extra ? worker : extra)) * 32ULL;
                const uint64_t cntBytes = (base + uint64_t(worker < extra)) * 32ULL;
                const uint64_t cntElems = cntBytes / sizeof(bfloat16_t);
                const uint64_t chunkElems = copy.chunkElements;
                for (uint64_t pos = 0ULL; pos < cntElems; pos += chunkElems) {
                    const uint32_t n = static_cast<uint32_t>(
                        (cntElems - pos < chunkElems) ? (cntElems - pos) : chunkElems);
                    copy.Push(peerSrc + offBytes + pos * sizeof(bfloat16_t),
                              dstExpert + offBytes + pos * sizeof(bfloat16_t), n);
                }
                copy.Drain();
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
                continue;
            }
            uint32_t activeLane = worker;
            uint32_t activeWorkers = weightWorkers;
            if (sparseLanes > 0U) {
                uint32_t lane = 0U;
                if (!MegaMoeUdmaPlan::WeightPeerLane(rankId, owner, qp, worldSize, ranksPerNode, blockNum,
                                                     blockNum + weightWorkers, sparseLanes, lane)) {
                    continue;
                }
                activeLane = lane;
                activeWorkers = MegaMoeUdmaPlan::SparseWeightLanes(sparseLanes);
            }
            for (uint64_t firstRow = 0ULL; firstRow < width; firstRow += rowsPerWqe) {
                const uint64_t rows = (width - firstRow < rowsPerWqe) ? (width - firstRow) : rowsPerWqe;
                const uint64_t chunkBytes = rows * rowWidth * sizeof(bfloat16_t);
                const uint64_t blocks = chunkBytes / 32ULL;
                const uint64_t base = blocks / activeWorkers, extra = blocks % activeWorkers;
                const uint64_t off = (uint64_t(activeLane) * base + (activeLane < extra ? activeLane : extra)) * 32ULL;
                const uint32_t cnt = static_cast<uint32_t>((base + uint64_t(activeLane < extra)) * 32ULL);
                if (cnt == 0U) continue;
                const uint64_t rowOffBytes = firstRow * rowWidth * sizeof(bfloat16_t);
                MegaMoeTrainTimerPassiveScope timerScope(
                    timer,
                    projection ? MegaMoeTrainTimer::AIV_BW_REPLICA_W2_PREFETCH
                               : MegaMoeTrainTimer::AIV_BW_REPLICA_W1_PREFETCH,
                    physSlot, static_cast<uint32_t>(firstRow), static_cast<uint32_t>(rows), qp,
                    static_cast<uint32_t>(rowsPerWqe), static_cast<uint32_t>(rowWidth));
                aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
                    dstExpert + rowOffBytes + off, srcExpert + rowOffBytes + off, nullptr, cnt,
                    static_cast<int>(owner), qp);
            }
            if (owner < 64U) state.peersLo |= (1ULL << owner);
            else state.peersHi |= (1ULL << (owner - 64U));
        }
    }
}

__aicore__ inline void RetireUdmaReplicaGet(GM_ADDR readyBase, uint32_t replicas, uint32_t hidden, uint32_t ffn,
                                            uint32_t projection, uint32_t weightWorkers, UdmaGetState& state,
                                            MegaMoeTrainTimerDevice* timer = nullptr)
{
    if constexpr (g_coreType == AscendC::AIV) {
        if (state.retired || !state.submitted || readyBase == nullptr || replicas == 0U || weightWorkers == 0U) return;
        if (AscendC::GetSubBlockIdx() != 0U) return;
        state.retired = true;
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t worker = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
        if (worker >= weightWorkers) return;
        if (replicas <= 64U && state.activeSlotsMask == 0ULL) return;
        const uint32_t qp = blockNum + worker;
        if (state.peersLo != 0ULL || state.peersHi != 0ULL) {
            MegaMoeTrainTimerPassiveScope timerScope(
                timer,
                projection ? MegaMoeTrainTimer::AIV_BW_REPLICA_W2_PREFETCH
                           : MegaMoeTrainTimer::AIV_BW_REPLICA_W1_PREFETCH,
                0U, 0U, 1U, qp, 0U, 0U);
            auto drainWord = [&](uint64_t& mask, uint32_t basePeer) __aicore__ {
                while (mask != 0ULL) {
                    const uint32_t peer = basePeer + static_cast<uint32_t>(__builtin_ctzll(mask));
                    aclshmemx_udma_qp_quiet(static_cast<int>(peer), qp);
                    mask &= mask - 1ULL;
                }
            };
            drainWord(state.peersLo, 0U);
            drainWord(state.peersHi, 64U);
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
        const uint32_t w1Panels = PanelCount(2U * ffn);
        const uint32_t w2Panels = PanelCount(hidden);
        const uint32_t panels = projection ? w2Panels : w1Panels;
        for (uint32_t slot = 0U; slot < replicas; ++slot) {
            if (slot < 64U && (state.activeSlotsMask & (1ULL << slot)) == 0ULL) continue;
            for (uint32_t panel = 0U; panel < panels; ++panel) {
                for (uint32_t line = worker; line < blockNum; line += weightWorkers) {
                    AscendC::WriteGmByPassDCache(
                        PanelFlag(readyBase, slot, projection, panel, w1Panels, w2Panels, line, blockNum), 1);
                }
            }
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
    }
}
#endif

// Per-AIC 64-bit panel acquire cache so repeated K/M tiles do not re-poll GM flags.
struct PanelAcquireCache {
    GM_ADDR ready = nullptr;
    uint64_t acquired = 0ULL;
    int32_t slot = -1;
    uint32_t projection = 0U;
    uint32_t w1Panels = 0U;
    uint32_t w2Panels = 0U;

    __aicore__ inline bool AlreadyAcquired(GM_ADDR flags, int32_t s, uint32_t p, uint32_t w1, uint32_t w2,
                                           uint32_t panel)
    {
        if (ready != flags || slot != s || projection != p || w1Panels != w1 || w2Panels != w2) {
            ready = flags;
            slot = s;
            projection = p;
            w1Panels = w1;
            w2Panels = w2;
            acquired = 0ULL;
        }
        return panel < 64U && ((acquired & (1ULL << panel)) != 0ULL);
    }

    __aicore__ inline void RecordAcquire(uint32_t panel)
    {
        if (panel < 64U) acquired |= (1ULL << panel);
    }
};

struct OperandReady {
    GM_ADDR flags = nullptr;
    int32_t replicaSlot = -1;
    uint32_t projection = 0U;
    uint32_t w1Panels = 0U;
    uint32_t w2Panels = 0U;
    uint32_t rowAxis = 0U;
    PanelAcquireCache* cache = nullptr;
    MegaMoeTrainTimerDevice* timer = nullptr;
};

template <class Tensor>
struct ReadyOperand : Tensor {
    OperandReady ready;
    __aicore__ inline ReadyOperand(const Tensor& tensor, const OperandReady& context) : Tensor(tensor), ready(context) {}
};

template <class Tensor, class Coord, class Shape>
__aicore__ inline auto GetTile(const ReadyOperand<Tensor>& tensor, const Coord& coord, const Shape& shape)
{
    auto tile = tla::GetTile(static_cast<const Tensor&>(tensor), coord, shape);
    return ReadyOperand<decltype(tile)>(tile, tensor.ready);
}

template <class Tensor>
struct OperandBase {
    using Type = Tensor;
};

template <class Tensor>
struct OperandBase<ReadyOperand<Tensor>> {
    using Type = Tensor;
};

// Wraps CATLASS CopyGmToL1B so every GM->L1 B fetch (including MmadPingpong
// next-K prefetches) waits for the exact 256-row weight panels it touches.
template <class TensorB, class BaseTileCopy>
struct ReadyOperandCopy {
    int32_t previousFirst = -1;
    int32_t previousLast = -1;

    template <class Dst, class Src>
    __aicore__ inline void operator()(const Dst& dst, const Src& src)
    {
        using Copy = typename BaseTileCopy::template CopyGmToL1B<Src>;
        Copy copy;
        copy(dst, src);
    }

    template <class Dst, class Src>
    __aicore__ inline void operator()(const Dst& dst, const ReadyOperand<Src>& src)
    {
        const auto& r = src.ready;
        if (r.flags != nullptr && r.replicaSlot >= 0) {
            const uint32_t begin = r.rowAxis ? static_cast<uint32_t>(tla::get<1>(src.coord()))
                                             : static_cast<uint32_t>(tla::get<0>(src.coord()));
            const uint32_t rows = r.rowAxis ? static_cast<uint32_t>(tla::get<1>(src.originShape()))
                                            : static_cast<uint32_t>(tla::get<0>(src.originShape()));
            if (rows > 0U) {
                const uint32_t first = begin / kPanelRows;
                const uint32_t last = (begin + rows - 1U) / kPanelRows;
                if (static_cast<int32_t>(first) != previousFirst || static_cast<int32_t>(last) != previousLast) {
                    for (uint32_t panel = first; panel <= last; ++panel) {
                        if (r.cache != nullptr &&
                            r.cache->AlreadyAcquired(r.flags, r.replicaSlot, r.projection, r.w1Panels, r.w2Panels, panel)) {
                            continue;
                        }
                        WaitPanel(r.flags, static_cast<uint32_t>(r.replicaSlot), r.projection, panel, r.w1Panels,
                                  r.w2Panels, r.timer);
                        if (r.cache != nullptr) r.cache->RecordAcquire(panel);
                    }
                    previousFirst = static_cast<int32_t>(first);
                    previousLast = static_cast<int32_t>(last);
                }
            }
        }
        using Copy = typename BaseTileCopy::template CopyGmToL1B<Src>;
        Copy copy;
        copy(dst, static_cast<const Src&>(src));
    }
};

template <class Layout, class Tensor, class AddrInfo>
__aicore__ inline auto WithOperandReady(const Tensor& tensor, const AddrInfo& addr, uint32_t projection,
                                        PanelAcquireCache* cache = nullptr)
{
    OperandReady r;
    if (addr.restoreReady != nullptr && addr.restoreReplicaSlot >= 0) {
        // Restore partitions the raw bytes as [2F,H] and [H,F]. In Megatron
        // storage a B tile can cross every panel. Acquire once per operand,
        // before CATLASS can issue either the initial or prefetched GM read.
        if (addr.restoreWholePlane) {
            const uint32_t panels = projection ? addr.restoreW2Panels : addr.restoreW1Panels;
            for (uint32_t i = 0; i < panels; ++i) {
                WaitPanel(addr.restoreReady, static_cast<uint32_t>(addr.restoreReplicaSlot), projection, i,
                          addr.restoreW1Panels, addr.restoreW2Panels, addr.timer);
            }
            return ReadyOperand<Tensor>(tensor, r);
        }
        r.flags = addr.restoreReady;
        r.replicaSlot = addr.restoreReplicaSlot;
        r.projection = projection;
        r.w1Panels = addr.restoreW1Panels;
        r.w2Panels = addr.restoreW2Panels;
        r.rowAxis = std::is_same_v<Layout, Catlass::layout::ColumnMajor> ? 1U : 0U;
        r.cache = cache;
        r.timer = addr.timer;
    }
    return ReadyOperand<Tensor>(tensor, r);
}

#endif  // __NPU_DEVICE__

}  // namespace MegaMoeBackwardRestore

#undef MEGAMOE_BWD_RESTORE_HD
