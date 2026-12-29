// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdint>

namespace MegaMoeLiquid {
// Match the MTE timer's [AIC, AIV0, AIV1] slot order for each logical block.
// Host and device must be rebuilt together when enabling this diagnostic ABI.
#ifndef DEEPEP_LIQUID_FINE_TRACE
#define DEEPEP_LIQUID_FINE_TRACE 0
#endif
constexpr uint32_t fineTraceCapacity = DEEPEP_LIQUID_FINE_TRACE ? 8192 : 0;
constexpr uint32_t fineTraceTag = 0x46494e01;
constexpr uint32_t routeTraceOffset = fineTraceCapacity ? 36 + 4 * fineTraceCapacity : 32;
constexpr uint32_t routeTraceCapacity = 32, routeTraceTag = 0x52544501;
constexpr uint32_t cycleTraceStride = routeTraceOffset + 3 + 3 * routeTraceCapacity;
// One completed span: start, end, (stage:16, peer/chunk:16, bytes/items:32).
// Keep indices in sync with route_stage_trace.py; the first 32 coarse words and
// the optional fine records are unchanged, including in wave schedules.
enum class RouteStage : uint32_t {
    PushIds, InputPackets, InputAndIds, PublishIds, PullIds,
    Retire, LocalArrive, NotifyPeer, WaitPeer, LocalRelease, TableSync,
    LoadIds, Histogram, StoreChunk, Finish128, Ballots128, CountVF,
    CountSync, PrefixVF, PrefixSync, MapCompactVF, MapScanVF, Reset,
    MapJointSync, MapVectorSync, CopyRead, CopyWrite, NarrowIds,
};
enum class FinePoint : uint32_t {
    DispatchBegin, DispatchEnd,
    Gmm1ReadyBegin, Gmm1ReadyEnd,
    Gmm1TileBegin, Gmm1TileEnd,
    W2InputBankBegin, W2InputBankEnd,
    W2LoadBegin, W2LoadEnd,
    W2ReadyBegin, W2ReadyEnd,
    W2ExpandBegin, W2ExpandEnd,
    W2L1Begin, W2L1End,
    A2L1Begin, A2L1End,
    L0MmadBegin, L0MmadEnd,
    Gmm2FixBegin, Gmm2FixEnd,
    Gmm2TileBegin, Gmm2TileEnd,
    Gmm2DrainBegin, Gmm2DrainEnd,
    WaveReadyBegin, WaveReadyEnd,
    ActivationBegin, ActivationEnd,
    ReturnBegin, ReturnEnd,
    PublishBegin, PublishEnd,
    ReturnInputBankBegin, ReturnInputBankEnd,
    ReturnLoadBegin, ReturnLoadEnd,
    ReturnInputReadyBegin, ReturnInputReadyEnd,
    ReturnOutputBankBegin, ReturnOutputBankEnd,
    ReturnVectorBegin, ReturnVectorEnd,
    ReturnVectorReadyBegin, ReturnVectorReadyEnd,
    ReturnSendBegin, ReturnSendEnd,
    ReturnDrainBegin, ReturnDrainEnd,
    ExpertGmm1SyncBegin, ExpertGmm1SyncEnd,
    ExpertActivationSyncBegin, ExpertActivationSyncEnd,
    ExpertGmm2SyncBegin, ExpertGmm2SyncEnd,
    ExpertReturnSyncBegin, ExpertReturnSyncEnd,
    NativeGatherBegin, NativeGatherEnd,
    NativeDispatchSyncBegin, NativeDispatchSyncEnd,
    NativeGmm1SyncBegin, NativeGmm1SyncEnd,
    NativeActivationSyncBegin, NativeActivationSyncEnd,
    NativeGmm2SyncBegin, NativeGmm2SyncEnd,
    InverseRowsBegin, InverseRowsEnd,
    InverseRowsSyncBegin, InverseRowsSyncEnd,
    PeerCombineBegin, PeerCombineEnd,
    ReturnRetireBegin, ReturnRetireEnd,
    ReturnLocalArriveBegin, ReturnLocalArriveEnd,
    ReturnNotifyBegin, ReturnNotifyEnd,
    ReturnWaitBegin, ReturnWaitEnd,
    ReturnLocalReleaseBegin, ReturnLocalReleaseEnd,
    PeerFoldBegin, PeerFoldEnd,
    FinalJointBegin, FinalJointEnd,
    Wave = 100,
};
enum class CyclePoint : uint32_t {
    Begin, InputQuant, InputRankSync, RouteCopy, RouteSync, Count, CountSync, Prefix, PrefixSync,
    Map, MapSync, Gather, DispatchSync, Gmm1, Gmm1Sync, SwiGluQuant, SwiGluSync, Gmm2,
    Gmm2Sync, ReturnQuant, ReturnQuantSync, ReturnCopy, ReturnRankSync, Reduce, FinalRankSync, End, FirstGatherPublish, FirstGmm1Start,
    Gmm1HeadPublish, SwiGluHeadStart, SwiGluHeadEnd,
};
static_assert(static_cast<uint32_t>(CyclePoint::SwiGluHeadEnd) < cycleTraceStride);

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
template <bool Enabled>
class CycleTrace {
public:
    __aicore__ explicit CycleTrace(GM_ADDR gm) {
        if constexpr (Enabled) {
            uint32_t core = AscendC::GetBlockIdx() / AscendC::GetTaskRation() * 3;
#ifdef __DAV_C310_VEC__
            core += AscendC::GetSubBlockIdx() + 1;
#endif
            row_ = reinterpret_cast<__gm__ int64_t*>(gm) + core * cycleTraceStride;
            if constexpr (fineTraceCapacity != 0) {
                AscendC::WriteGmBypassDCache(row_ + 32, int64_t(fineTraceTag));
                AscendC::WriteGmBypassDCache(row_ + 33, int64_t(0));
                AscendC::WriteGmBypassDCache(row_ + 34, int64_t(0));
                AscendC::WriteGmBypassDCache(row_ + 35, int64_t(fineTraceCapacity));
            }
        }
    }

    __aicore__ inline void Mark(CyclePoint point) const {
        if constexpr (Enabled) {
            const int64_t cycle = AscendC::GetSystemCycle();
            AscendC::WriteGmBypassDCache(row_ + static_cast<uint32_t>(point), cycle);
            if (point == CyclePoint::End) {
                auto* route = row_ + routeTraceOffset;
                AscendC::WriteGmBypassDCache(route, int64_t(routeTraceTag));
                AscendC::WriteGmBypassDCache(route+1, int64_t(routeUsed_));
                AscendC::WriteGmBypassDCache(route+2, int64_t(routeDropped_));
            }
            if constexpr (fineTraceCapacity != 0) {
                if (point == CyclePoint::End) {
                    AscendC::WriteGmBypassDCache(row_ + 33, int64_t(used_));
                    AscendC::WriteGmBypassDCache(row_ + 34, int64_t(dropped_));
                }
            }
        }
    }

    __aicore__ inline int64_t RouteClock() const {
        if constexpr (Enabled) return AscendC::GetSystemCycle();
        return 0;
    }
    __aicore__ inline void RouteSpan(int64_t begin, RouteStage stage, uint32_t subject = 0,
                                     uint32_t amount = 0) const {
        if constexpr (Enabled) {
            const int64_t end = AscendC::GetSystemCycle();
            if (routeUsed_ == routeTraceCapacity) { ++routeDropped_; return; }
            auto* rec = row_ + routeTraceOffset + 3 + 3 * routeUsed_++;
            AscendC::WriteGmBypassDCache(rec, begin);
            AscendC::WriteGmBypassDCache(rec+1, end);
            AscendC::WriteGmBypassDCache(rec+2, int64_t((uint64_t(stage)<<48) | (uint64_t(subject)<<32) | amount));
        }
    }

    __aicore__ inline void WaveMark(uint32_t point) const {
        if constexpr (Enabled)
            AscendC::WriteGmBypassDCache(row_ + point, int64_t(AscendC::GetSystemCycle()));
    }

    // Distinguish peer-reduced INT8 packets from the historical slot-return ABI.
    __aicore__ inline void PeerBegin() const {
        if constexpr (Enabled)
            AscendC::WriteGmBypassDCache(row_ + 31, int64_t(0x5045455200000001ULL));
    }

    __aicore__ inline void SplitBegin() const {
        if constexpr (Enabled) {
            AscendC::WriteGmBypassDCache(row_ + 31, int64_t(0x5350415400001204ULL));
            WaveMark(24);
        }
    }

    __aicore__ inline void WaveBegin(uint32_t waves) const {
        if constexpr (Enabled) {
            AscendC::WriteGmBypassDCache(row_ + 31, int64_t(0x5741564500000000ULL | waves));
            WaveMark(24);
        }
    }

    // Scalar issue timestamps add no device fences. They are not hardware
    // engine start/end timestamps. Each logical lane owns its complete row.
    __aicore__ inline void Detail(FinePoint point, uint32_t expert = 0, uint32_t row = 0,
                                  uint32_t col = 0, uint32_t step = 0) const {
        if constexpr (Enabled && fineTraceCapacity != 0) {
            if (used_ == fineTraceCapacity) { ++dropped_; return; }
            const int64_t cycle = AscendC::GetSystemCycle();
            auto* record = row_ + 36 + 4 * used_++;
            AscendC::WriteGmBypassDCache(record, cycle);
            AscendC::WriteGmBypassDCache(record + 1, int64_t((uint64_t(expert) << 32) | uint32_t(point)));
            AscendC::WriteGmBypassDCache(record + 2, int64_t((uint64_t(row) << 32) | col));
            AscendC::WriteGmBypassDCache(record + 3, int64_t(step));
        }
    }

    // Wave scheduling reuses coarse slots; suppress only coarse marks while
    // sharing the parent's fine-event cursor (never copy that cursor).
    class Details {
    public:
        __aicore__ explicit Details(const CycleTrace& owner) : owner_(owner) {}
        __aicore__ inline void Mark(CyclePoint) const {}
        __aicore__ inline void Detail(FinePoint p, uint32_t e = 0, uint32_t r = 0,
                                      uint32_t c = 0, uint32_t s = 0) const { owner_.Detail(p,e,r,c,s); }
    private:
        const CycleTrace& owner_;
    };
    __aicore__ inline Details DetailOnly() const { return Details(*this); }

private:
    mutable uint32_t used_ = 0, dropped_ = 0;
    mutable uint32_t routeUsed_ = 0, routeDropped_ = 0;
    __gm__ int64_t* row_ = nullptr;
};
#endif
}  // namespace MegaMoeLiquid
