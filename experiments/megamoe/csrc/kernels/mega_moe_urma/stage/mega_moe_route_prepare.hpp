// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"
#include "kernel_operator.h"
#include <simt_api/asc_simt.h>
#include <simt_api/device_atomic_functions.h>
#include <simt_api/device_sync_functions.h>
#include <simt_api/device_warp_functions.h>
#include "kernels/mega_moe_urma/common/mega_moe_route_plan.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_route_views.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_transport.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_timer.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_pack.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_input_quant.hpp"

// Invocation flag reset, local routes, peer route exchange and receive summary.

namespace MegaMoeUrma {
using namespace AscendC;

template <HardEvent E>
__aicore__ inline void RouteFence()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
__aicore__ inline void RouteSave(uint64_t gm, uint32_t ub, uint32_t bytes)
{
    if (!bytes) return;
    GlobalTensor<uint8_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gm));
    dst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint8_t> src(TPosition::VECCALC, ub, bytes);
    RouteFence<HardEvent::S_MTE3>();
    DataCopyPad(dst, src, {1U, bytes, 0U, 0U, 0U});
    RouteFence<HardEvent::MTE3_S>();
}
__aicore__ inline void RouteEnqueueSaveUncached(uint64_t gm, uint32_t ub, uint32_t bytes)
{
    if (!bytes) return;
    GlobalTensor<uint8_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gm));
    dst.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    LocalTensor<uint8_t> src(TPosition::VECCALC, ub, bytes);
    DataCopyPad(dst, src, {1U, bytes, 0U, 0U, 0U});
}
// Reset disjoint 128B slots from one zero buffer before the SIMT route kernels reuse UB.
template <class S>
__aicore__ inline void ResetFlagRegion(uint64_t address, uint64_t bytes, uint32_t worker)
{
    const uint64_t slots = bytes / kFlagBytes;
    uint64_t offset = (slots * worker / S::kVectorCores) * kFlagBytes;
    const uint64_t end = (slots * (worker + 1U) / S::kVectorCores) * kFlagBytes;
    while (offset < end) {
        const uint32_t size = static_cast<uint32_t>(end - offset < 4096U ? end - offset : 4096U);
        RouteEnqueueSaveUncached(address + offset, 0U, size);
        offset += size;
    }
}

// Descriptor writes are contiguous metadata, never scalar token payload I/O.
// Each array has one writer; flush complete cache lines before the local join.
template <class T>
__aicore__ inline void RouteStore(uint64_t address, uint32_t index, const T& value)
{
    auto* dst = reinterpret_cast<__gm__ uint32_t*>(address + uint64_t(index) * sizeof(T));
    const auto* src = reinterpret_cast<const uint32_t*>(&value);
    for (uint32_t i = 0; i < sizeof(T) / 4U; ++i) dst[i] = src[i];
}
__aicore__ inline void RouteFlush(uint64_t address, uint64_t bytes)
{
    if (bytes == 0U) return;
    if (bytes >= 512U) {
        GlobalTensor<uint32_t> dummy;
        dummy.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(address));
        DataCacheCleanAndInvalid<uint32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(dummy);
        return;
    }
    constexpr uint64_t lineBytes = 64U;
    for (uint64_t p = address & ~(lineBytes - 1U); p < address + bytes; p += lineBytes) {
        GlobalTensor<uint32_t> line;
        line.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(p));
        DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(line);
    }
}
// Prefix data becomes immutable after the final local join. Invalidating at
// entry avoids retaining last launch's summary in consumers' scalar caches.
__aicore__ inline void InvalidateRouteSummary(const Arguments& a)
{
    RouteFlush(a.routeInfo, sizeof(DeviceRouteInfo));
}

__aicore__ inline void RouteReloadConfig(Arguments& a)
{
    auto& c = a.config;
    // All 96 cores invalidated ENTIRE_DATA_CACHE at entry (before SimtRouteSummaryVF wrote
    // a.routeConfig via coherent L2 asc_stcg), so normal L2-cached loads hit shared L2 broadcast
    // instead of 96 cores issuing 576 serialized uncached ReadGmByPassDCache DDR reads (~7us stall).
    const auto* src = reinterpret_cast<const __gm__ uint64_t*>(a.routeConfig);
    const uint64_t w0 = src[0U];
    const uint64_t w1 = src[1U];
    const uint64_t w2 = src[2U];
    const uint64_t w3 = src[3U];
    const uint64_t w4 = src[4U];
    const uint64_t w5 = src[5U];
    c.fragmentCount = static_cast<uint32_t>(w0);
    c.computeTaskCount = static_cast<uint32_t>(w0 >> 32U);
    c.packRoundCount = static_cast<uint32_t>(w1);
    c.sendChunkCount = static_cast<uint32_t>(w1 >> 32U);
    c.recvChunkCount = static_cast<uint32_t>(w2);
    c.receiveRows = static_cast<uint32_t>(w2 >> 32U);
    c.gmm1Tiles = static_cast<uint32_t>(w3);
    c.gmm2Tiles = static_cast<uint32_t>(w3 >> 32U);
    c.selfSendRow = static_cast<uint32_t>(w4);
    c.selfRows = static_cast<uint32_t>(w4 >> 32U);
    c.selfRecvRow = w5;
    c.routeSegmentCount = 0U;
    c.routeLinkCount = 0U;
}

template <class S>
__aicore__ inline void WaitAivResetDone(const Arguments& a)
{
    auto* f = reinterpret_cast<__gm__ int32_t*>(a.symmetric + a.config.epochOffset + 1U * kFlagBytes);
    while (AscendC::ReadGmByPassDCache(f) < static_cast<int32_t>(S::kVectorCores)) {
        const uint64_t tick = AscendC::GetSystemCycle();
        while (AscendC::GetSystemCycle() - tick < 64U) {
        }
    }
}

// ============================================================================
// SIMT RoutePrepare & RouteSummary (DeepGEMM-Ascend style __simt_vf__ routing)
// Single caller-provided UB base pointer -> zero static SIMT UB & zero stack spill.
// Zero spin-wait loops inside __simt_vf__ (all barriers/waits stay in scalar AIV).
// ============================================================================
constexpr uint32_t kRouteSimtThreads = 256U;
struct RouteSimtUb {
    // RoutePrepare scratch (< 32 KiB)
    static constexpr uint32_t counts = 0U;        // 128 x uint32 (512 B)
    static constexpr uint32_t outgoing = 4096U;   // (kExperts+1) x uint32 (<= 8200 B)
    static constexpr uint32_t warpSums = 16384U;  // 32 x uint32 (128 B)
    static constexpr uint32_t prepArgs = 20480U;  // RoutePrepareSimtArgs (<= 512 B)
    static constexpr uint32_t mailbox = 24576U;   // 8 + (kMaxLocalExperts+1)*4 (<= 524 B)
    static constexpr uint32_t signal = 28672U;    // 32 B PublishDone signal buffer
    // RouteSummary scratch (< 64 KiB)
    static constexpr uint32_t sumIncoming = 0U;       // kWorld * (kMaxLocalExperts+1) x uint32 (8256 B)
    static constexpr uint32_t sumRows = 16384U;       // kMaxLocalExperts x uint32 (512 B)
    static constexpr uint32_t sumGroups = 17408U;     // kMaxLocalExperts x uint32 (512 B)
    static constexpr uint32_t sumGroupBase = 18432U;  // (kMaxLocalExperts+1) x uint32 (516 B)
    static constexpr uint32_t sumWarpSums = 20480U;   // 32 x uint32 (128 B)
    static constexpr uint32_t sumArgs = 21504U;       // RouteSummarySimtArgs (<= 512 B)
    static constexpr uint32_t sumBatchCnt = 24576U;   // <= 8320 x uint32 (<= 33280 B)
};
static_assert(RouteSimtUb::sumBatchCnt + 8320U * sizeof(uint32_t) <= kRequiredUbBytes);

struct RoutePrepareSimtArgs {
    uint64_t topkIds;
    uint64_t expertRoutes;
    uint64_t order;
    uint64_t reduceIndex;
    uint64_t routeHistogram;
    uint64_t routeInfo;
    uint64_t inputScaleDone;
    uint64_t activationDone;
    uint64_t gmm2Done;
    uint64_t gmm2SlotFree;
    uint64_t gmmIssued;
    uint64_t localFlags;
    uint64_t packReady;
    uint64_t sharedGmm1Done;
    uint64_t sharedActivationDone;
    uint64_t sharedRoutedOutput;
    uint32_t worker;
    uint32_t bs;
    uint32_t topkIdBytes;
    uint32_t maxPeerChunks;
    uint32_t gmm2RingCvs;
    uint32_t sharedExperts;
    uint32_t sharedIntermediate;
    uint32_t rank;
    uint32_t cvRows;
    uint32_t directDispatch;
};

struct RouteSummarySimtArgs {
    uint64_t symmetric;
    uint64_t routeInboxOffset;
    uint64_t routeInfo;
    uint64_t routeConfig;
    uint64_t expertCountsOutput;
    uint64_t computeBatches;
    uint64_t computeTasks;
    uint64_t localFlags;
    uint32_t rank;
    uint32_t cvRows;
    uint32_t gmm1AheadMGroups;
    uint32_t wave12;
    uint32_t waveGroups;
    uint32_t fatWavePack;  // low16=activationRingGroups, high16=fatWaveMode (0=uniform,1=4-wave,2=3-wave)
};

__simt_callee__ __aicore__ inline uint32_t SimtWarpPrefixSum(uint32_t value, uint32_t lane)
{
    // Avoid unrolling inside outer loops: hoisting 5 lane>=delta predicates exhausts
    // the 7-predicate SIMT register file and triggers P2R -> STK.NMFV warp stack spills.
#pragma clang loop unroll(disable)
    for (uint32_t delta = 1U; delta < 32U; delta <<= 1U) {
        const uint32_t prev = asc_shfl_up(value, delta);
        if (lane >= delta) value += prev;
    }
    return value;
}

__simt_callee__ __aicore__ inline uint32_t SimtWarpPrefixMax(uint32_t value, uint32_t lane)
{
#pragma clang loop unroll(disable)
    for (uint32_t delta = 1U; delta < 32U; delta <<= 1U) {
        const uint32_t prev = asc_shfl_up(value, delta);
        if (lane >= delta && prev > value) value = prev;
    }
    return value;
}

__simt_callee__ __aicore__ inline void SimtZeroFlagSlots(uint64_t base, uint64_t slots, uint32_t globalTid,
                                                         uint32_t globalStride)
{
    for (uint64_t s = globalTid; s < slots; s += globalStride) {
        asc_stcg(reinterpret_cast<__gm__ uint64_t*>(base + s * kFlagBytes), 0ULL);
    }
}

template <class S>
__simt_vf__ __aicore__
__launch_bounds__(kRouteSimtThreads) inline void SimtRoutePreparePart1VF(__ubuf__ uint8_t* ubBase)
{
    const uint32_t tid = threadIdx.x;
    const auto* p = reinterpret_cast<const __ubuf__ RoutePrepareSimtArgs*>(ubBase + RouteSimtUb::prepArgs);
    auto* ubCounts = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::counts);
    const uint32_t worker = p->worker;
    const uint32_t globalTid = worker * kRouteSimtThreads + tid;
    const uint32_t globalStride = S::kVectorCores * kRouteSimtThreads;

    // 1. Reset all local GM flag slots (offset 0 of each 128B slot) in parallel across 16384 SIMT threads.
    {
        const uint64_t chunks = static_cast<uint64_t>(S::kEp) * p->maxPeerChunks;
        const uint64_t groups =
            (static_cast<uint64_t>(S::kEp) * S::kSourceRowCapacity + 255ULL) / 256ULL + S::kLocalExperts;
        const uint64_t groupSlots = groups < 4U ? 4U : groups;
        SimtZeroFlagSlots(p->inputScaleDone, groupSlots, globalTid, globalStride);
        SimtZeroFlagSlots(p->activationDone, groupSlots, globalTid, globalStride);
        SimtZeroFlagSlots(p->gmm2Done, groupSlots, globalTid, globalStride);
        if (p->gmm2SlotFree != 0ULL && p->gmm2RingCvs != 0U) {
            SimtZeroFlagSlots(p->gmm2SlotFree, static_cast<uint64_t>(kWorld) * p->gmm2RingCvs, globalTid, globalStride);
        }
        SimtZeroFlagSlots(p->gmmIssued, S::kCubeCores, globalTid, globalStride);
        SimtZeroFlagSlots(p->localFlags, 32U, globalTid, globalStride);
        if (p->sharedExperts != 0U) {
            SimtZeroFlagSlots(p->localFlags + kLocalFlagSharedL1Released * kFlagBytes, 2ULL * S::kCubeCores, globalTid,
                              globalStride);
        }
        if (p->directDispatch != 0U) {
            // Zero-Pack only writes/reads packReady for the local rank's self CVs (<= bs*topK/cvRows).
            const uint64_t selfMaxCvs = (static_cast<uint64_t>(p->bs) * S::kTopK + p->cvRows - 1ULL) / p->cvRows;
            const uint64_t selfSlots = selfMaxCvs < p->maxPeerChunks ? selfMaxCvs : p->maxPeerChunks;
            const uint64_t minSlots = 4U < p->maxPeerChunks ? 4U : p->maxPeerChunks;
            SimtZeroFlagSlots(p->packReady + static_cast<uint64_t>(p->rank) * p->maxPeerChunks * kFlagBytes,
                              selfSlots < minSlots ? minSlots : selfSlots, globalTid, globalStride);
        } else {
            SimtZeroFlagSlots(p->packReady, chunks, globalTid, globalStride);
        }
        if (p->sharedExperts != 0U) {
            // Shared expert flags are strictly indexed by local batch size p->bs.
            const uint64_t maxTokens = static_cast<uint64_t>(p->bs);
            const uint64_t sharedGroups = (maxTokens + 255U) / 256U;
            const uint64_t sharedM128Groups = (maxTokens + 127U) / 128U;
            const uint64_t tileSlots = sharedM128Groups * (p->sharedIntermediate / 256U);
            const uint64_t actSlots = sharedGroups < 4U ? 4U : sharedGroups;
            SimtZeroFlagSlots(p->sharedGmm1Done, tileSlots < 4U ? 4U : tileSlots, globalTid, globalStride);
            SimtZeroFlagSlots(p->sharedActivationDone, actSlots, globalTid, globalStride);
            SimtZeroFlagSlots(p->sharedRoutedOutput, actSlots, globalTid, globalStride);
        }
    }

    // 2. Each worker counts and scatters its assigned experts in one pass over topkIds.
    const uint32_t experts = S::kExperts;
    const uint32_t each = experts / S::kVectorCores;
    const uint32_t extra = experts % S::kVectorCores;
    const uint32_t first = worker * each + (worker < extra ? worker : extra);
    const uint32_t owned = each + (worker < extra ? 1U : 0U);
    if (tid < owned) ubCounts[tid] = 0U;
    asc_syncthreads();

    if (owned > 0U) {
        const uint32_t total = p->bs * S::kTopK;
        auto* routesDst = reinterpret_cast<__gm__ int32_t*>(p->expertRoutes);
        if (p->topkIdBytes == 4U) {
            auto* ids = reinterpret_cast<__gm__ int32_t*>(p->topkIds);
            for (uint32_t flat = tid; flat < total; flat += kRouteSimtThreads) {
                const uint32_t e = static_cast<uint32_t>(asc_ldcg(ids + flat));
                if (e >= first && e < first + owned) {
                    const uint32_t slot = asc_atomic_add(ubCounts + (e - first), 1U);
                    asc_stcg(routesDst + static_cast<uint64_t>(e) * S::kSourceRowCapacity + slot,
                             static_cast<int32_t>(flat));
                }
            }
        } else {
            auto* ids = reinterpret_cast<__gm__ int64_t*>(p->topkIds);
            const int64_t firstI64 = static_cast<int64_t>(first);
            const int64_t endI64 = static_cast<int64_t>(first + owned);
            for (uint32_t flat = tid; flat < total; flat += kRouteSimtThreads) {
                const int64_t raw = asc_ldcg(ids + flat);
                if (raw >= firstI64 && raw < endI64) {
                    const uint32_t e = static_cast<uint32_t>(raw);
                    const uint32_t slot = asc_atomic_add(ubCounts + (e - first), 1U);
                    asc_stcg(routesDst + static_cast<uint64_t>(e) * S::kSourceRowCapacity + slot,
                             static_cast<int32_t>(flat));
                }
            }
        }
        asc_syncthreads();
        if (tid < owned) {
            asc_stcg(reinterpret_cast<__gm__ uint32_t*>(p->routeHistogram) + first + tid, ubCounts[tid]);
        }
    }
    asc_threadfence();
    asc_syncthreads();
}

template <class S>
__simt_vf__ __aicore__
__launch_bounds__(kRouteSimtThreads) inline void SimtRoutePreparePart2VF(__ubuf__ uint8_t* ubBase)
{
    const uint32_t tid = threadIdx.x;
    const auto* p = reinterpret_cast<const __ubuf__ RoutePrepareSimtArgs*>(ubBase + RouteSimtUb::prepArgs);
    auto* ubOutgoing = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::outgoing);
    auto* ubWarpSums = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::warpSums);

    // 1. Parallel 256-thread exclusive prefix sum of routeHistogram[0..S::kExperts) into ubOutgoing[0..S::kExperts].
    {
        const uint32_t warp = tid >> 5U;
        const uint32_t lane = tid & 31U;
        auto* hist = reinterpret_cast<__gm__ uint32_t*>(p->routeHistogram);
        uint32_t carry = 0U;
        for (uint32_t base = 0U; base < S::kExperts; base += kRouteSimtThreads) {
            const uint32_t idx = base + tid;
            const uint32_t val = (idx < S::kExperts) ? asc_ldcg(hist + idx) : 0U;
            const uint32_t warpInc = SimtWarpPrefixSum(val, lane);
            if (lane == 31U) ubWarpSums[warp] = warpInc;
            asc_syncthreads();
            if (warp == 0U) {
                const uint32_t wv = (lane < 8U) ? ubWarpSums[lane] : 0U;
                const uint32_t wi = SimtWarpPrefixSum(wv, lane);
                if (lane < 8U) ubWarpSums[lane] = wi - wv;
                if (lane == 7U) ubWarpSums[8] = wi;
            }
            asc_syncthreads();
            if (idx < S::kExperts) {
                ubOutgoing[idx] = carry + ubWarpSums[warp] + (warpInc - val);
            }
            carry += ubWarpSums[8];
            asc_syncthreads();
        }
        if (tid == 0U) ubOutgoing[S::kExperts] = carry;
        asc_syncthreads();
    }

    const uint32_t worker = p->worker;

    // 2. Worker 0 publishes routeInfo->outgoing[0..S::kExperts] into shared L2.
    if (worker == 0U) {
        auto* info = reinterpret_cast<__gm__ DeviceRouteInfo*>(p->routeInfo);
        for (uint32_t i = tid; i <= S::kExperts; i += kRouteSimtThreads) {
            asc_stcg(&info->outgoing[i], ubOutgoing[i]);
        }
    }

    // 3. All 64 AIVs compact owned experts into contiguous 1D args.order[0..BS*K) AND write args.reduceIndex[flat].
    {
        constexpr uint32_t experts = S::kExperts;
        constexpr uint32_t each = experts / S::kVectorCores;
        constexpr uint32_t extra = experts % S::kVectorCores;
        const uint32_t first = worker * each + (worker < extra ? worker : extra);
        const uint32_t owned = each + (worker < extra ? 1U : 0U);
        auto* routesSrc = reinterpret_cast<__gm__ int32_t*>(p->expertRoutes);
        auto* orderDst = reinterpret_cast<__gm__ int32_t*>(p->order);
        auto* reduceIdxDst = reinterpret_cast<__gm__ int64_t*>(p->reduceIndex);
        for (uint32_t localE = 0U; localE < owned; ++localE) {
            const uint32_t e = first + localE;
            const uint32_t outBase = ubOutgoing[e];
            const uint32_t cnt = ubOutgoing[e + 1U] - outBase;
            if (cnt == 0U) continue;
            auto* src = routesSrc + static_cast<uint64_t>(e) * S::kSourceRowCapacity;
            for (uint32_t slot = tid; slot < cnt; slot += kRouteSimtThreads) {
                const int32_t flat = asc_ldcg(src + slot);
                asc_stcg(orderDst + outBase + slot, flat);
                asc_stcg(reduceIdxDst + flat, static_cast<int64_t>(outBase + slot));
            }
        }
    }
    asc_threadfence();
    asc_syncthreads();
}

template <class S>
__simt_vf__ __aicore__ __launch_bounds__(kRouteSimtThreads) inline void SimtRouteSummaryVF(__ubuf__ uint8_t* ubBase)
{
    static_assert(S::kLocalExperts <= 128U);
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5U;
    const uint32_t lane = tid & 31U;
    constexpr uint32_t le = S::kLocalExperts;
    constexpr uint32_t ep = S::kEp;
    constexpr uint32_t kGmm1TilesPerGroup = Gmm1ComputeTileCount<S>(kComputeTileM);

    const auto* p = reinterpret_cast<const __ubuf__ RouteSummarySimtArgs*>(ubBase + RouteSimtUb::sumArgs);
    auto* ubIncoming = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::sumIncoming);
    auto* ubRows = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::sumRows);
    auto* ubGroups = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::sumGroups);
    auto* ubGroupBase = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::sumGroupBase);
    auto* ubWarpSums = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::sumWarpSums);

    // 1. Snapshot all EP mailboxes (scalar caller already waited on all EP routeReady slots) into UB + L2.
    auto* info = reinterpret_cast<__gm__ DeviceRouteInfo*>(p->routeInfo);
    constexpr uint32_t strideIn = le + 1U;
    {
        auto* inboxWords = reinterpret_cast<__gm__ uint32_t*>(p->symmetric + p->routeInboxOffset);
        constexpr uint32_t mailboxWords = kRouteMailboxBytes / 4U;
        if (tid < ep) {
            const uint32_t at = tid * mailboxWords;
            const uint64_t rb = static_cast<uint64_t>(asc_ldcg(inboxWords + at)) |
                                (static_cast<uint64_t>(asc_ldcg(inboxWords + at + 1U)) << 32U);
            asc_stcg(&info->returnBase[tid], rb);
        }
        constexpr uint32_t totalInboundRows = ep * strideIn;
        for (uint32_t idx = tid; idx < totalInboundRows; idx += kRouteSimtThreads) {
            const uint32_t s = idx / strideIn;
            const uint32_t e = idx % strideIn;
            const uint32_t v = asc_ldcg(inboxWords + s * mailboxWords + 2U + e);
            ubIncoming[idx] = v;
            asc_stcg(&info->incoming[s][e], v);
        }
    }
    asc_syncthreads();

    // 2. Per-expert source prefix sum + expertCountsOutput + per-expert group counts (1 thread per local expert).
    if (tid < le) {
        uint32_t acc = 0U;
        asc_stcg(&info->sources[tid][0], 0U);
        for (uint32_t s = 0U; s < ep; ++s) {
            const uint32_t inVal = ubIncoming[s * strideIn + tid];
            asc_stcg(&info->incomingByExpert[tid][s], inVal);
            acc += ubIncoming[s * strideIn + tid + 1U] - inVal;
            asc_stcg(&info->sources[tid][s + 1U], acc);
        }
        asc_stcg(reinterpret_cast<__gm__ int32_t*>(p->expertCountsOutput) + tid, static_cast<int32_t>(acc));
        ubRows[tid] = acc;
        ubGroups[tid] = (acc + 255U) / 256U;
    }
    asc_syncthreads();

    // 3. Parallel prefix sums:
    //    - Warps 0..3 (tid < 128): groupBase[0..le], compactBase[0..le], gmm1Base[0..le], maxExpRows.
    //    - Warp 4 (tid in [128..160)): sendCvBase[0..ep], recvCvBase[0..ep], packRoundCount, maxPeerInRows.
    if (warp < 4U) {
        const uint32_t valG = (tid < le) ? ubGroups[tid] : 0U;
        const uint32_t valR = (tid < le) ? ubRows[tid] : 0U;
        const uint32_t incG = SimtWarpPrefixSum(valG, lane);
        const uint32_t incR = SimtWarpPrefixSum(valR, lane);
        const uint32_t maxR = SimtWarpPrefixMax(valR, lane);
        if (lane == 31U) {
            ubWarpSums[warp] = incG;
            ubWarpSums[4U + warp] = incR;
            ubWarpSums[16U + warp] = maxR;
        }
    } else if (warp == 4U) {
        const uint32_t peer = lane;
        uint32_t sends = 0U;
        uint32_t recvs = 0U;
        uint32_t peerInRows = 0U;
        if (peer < ep) {
            const uint32_t outRows = asc_ldcg(&info->outgoing[(peer + 1U) * le]) - asc_ldcg(&info->outgoing[peer * le]);
            const uint32_t inRows = ubIncoming[peer * strideIn + le];
            sends = (outRows + p->cvRows - 1U) / p->cvRows;
            recvs = (inRows + p->cvRows - 1U) / p->cvRows;
            if (peer != p->rank) peerInRows = inRows;
        }
        const uint32_t incS = SimtWarpPrefixSum(sends, lane);
        const uint32_t incR = SimtWarpPrefixSum(recvs, lane);
        const uint32_t maxS = SimtWarpPrefixMax(sends, lane);
        const uint32_t maxIn = SimtWarpPrefixMax(peerInRows, lane);
        if (peer < ep) {
            asc_stcg(&info->sendCvBase[peer], incS - sends);
            asc_stcg(&info->recvCvBase[peer], incR - recvs);
        }
        if (peer == ep - 1U) {
            asc_stcg(&info->sendCvBase[ep], incS);
            asc_stcg(&info->recvCvBase[ep], incR);
            ubWarpSums[10] = incS;   // sendChunkCount
            ubWarpSums[11] = incR;   // recvChunkCount
            ubWarpSums[12] = maxS;   // packRoundCount
            ubWarpSums[13] = maxIn;  // maxPeerInRows (remote peers only)
        }
    }
    asc_syncthreads();

    if (warp == 0U) {
        const uint32_t wg = (lane < 4U) ? ubWarpSums[lane] : 0U;
        const uint32_t wr = (lane < 4U) ? ubWarpSums[4U + lane] : 0U;
        const uint32_t wm = (lane < 4U) ? ubWarpSums[16U + lane] : 0U;
        const uint32_t wgInc = SimtWarpPrefixSum(wg, lane);
        const uint32_t wrInc = SimtWarpPrefixSum(wr, lane);
        const uint32_t wmMax = SimtWarpPrefixMax(wm, lane);
        if (lane < 4U) {
            ubWarpSums[lane] = wgInc - wg;
            ubWarpSums[4U + lane] = wrInc - wr;
        }
        if (lane == 3U) {
            ubWarpSums[8] = wgInc;   // fragmentCount
            ubWarpSums[9] = wrInc;   // receiveRows
            ubWarpSums[14] = wmMax;  // maxExpRows
        }
    }
    asc_syncthreads();

    if (warp < 4U) {
        const uint32_t valG = (tid < le) ? ubGroups[tid] : 0U;
        const uint32_t valR = (tid < le) ? ubRows[tid] : 0U;
        const uint32_t incG = SimtWarpPrefixSum(valG, lane);
        const uint32_t incR = SimtWarpPrefixSum(valR, lane);
        if (tid < le) {
            const uint32_t gb = ubWarpSums[warp] + (incG - valG);
            const uint32_t cb = ubWarpSums[4U + warp] + (incR - valR);
            ubGroupBase[tid] = gb;
            asc_stcg(&info->groupBase[tid], gb);
            asc_stcg(&info->compactBase[tid], cb);
            asc_stcg(&info->gmm1Base[tid], static_cast<uint64_t>(gb) * kGmm1TilesPerGroup);
        }
    }
    if (tid == 0U) {
        const uint32_t totalG = ubWarpSums[8];
        const uint32_t totalR = ubWarpSums[9];
        ubGroupBase[le] = totalG;
        asc_stcg(&info->groupBase[le], totalG);
        asc_stcg(&info->compactBase[le], totalR);
        asc_stcg(&info->gmm1Base[le], static_cast<uint64_t>(totalG) * kGmm1TilesPerGroup);
    }
    asc_syncthreads();

    // 4. Emit computeBatches & computeTasks directly to shared L2.
    const uint32_t fragmentCount = ubWarpSums[8];
    const uint32_t receiveRows = ubWarpSums[9];
    const uint32_t maxPeerInRows = ubWarpSums[13];
    const uint32_t maxExpRows = ubWarpSums[14];
    uint32_t computeTaskCount = 0U;
    {
        auto* batchDst = reinterpret_cast<__gm__ uint64_t*>(p->computeBatches);
        auto* taskDst = reinterpret_cast<__gm__ uint64_t*>(p->computeTasks);
        if (p->wave12 != 0U) {
            const uint32_t wg = p->waveGroups != 0U ? p->waveGroups : 12U;
            const uint32_t fatMode = p->fatWavePack >> 16U;
            const uint32_t actRing = p->fatWavePack & 0xFFFFU;
            // Closed-form physical gate for Fat-Wave merging:
            // - maxExpRows <= 64: all local experts sit in the weight-bound floor (automatically
            //   disables on skewed Zipf/Hotspot ranks so hot-expert Combine stays overlapped).
            // - maxPeerInRows <= 256: Combine payload <= 2.5 MB/peer fits completely inside the
            //   post-detach final GMM2 wave (disables on EP4 BS>=256 and EP8 BS>=512).
            const bool fatSafe = (maxExpRows <= 64U) && (maxPeerInRows <= 256U);
            const uint32_t tailWaves = (fatMode == 2U) ? 1U : 2U;
            const bool useFat = (fatMode == 1U || fatMode == 2U) && fatSafe &&
                                (fragmentCount > (tailWaves + 2U) * wg) && (actRing == 0U || actRing >= 2U * wg);
            uint32_t waves = 0U;
            if (useFat) {
                const uint32_t midTotal = fragmentCount - (1U + tailWaves) * wg;
                uint32_t midWaves = 1U;
                if (actRing != 0U && (wg + midTotal) > actRing) {
                    const uint32_t halfRing = actRing >> 1U;
                    midWaves = (midTotal + halfRing - 1U) / halfRing;
                }
                waves = 1U + midWaves + tailWaves;
                computeTaskCount = 2U * waves;
                const uint32_t midBase = midTotal / midWaves;
                const uint32_t midExtra = midTotal % midWaves;
                for (uint32_t w = tid; w < waves; w += kRouteSimtThreads) {
                    uint32_t first = 0U;
                    uint32_t cnt = wg;
                    if (w == 0U) {
                        first = 0U;
                        cnt = wg;
                    } else if (w <= midWaves) {
                        const uint32_t m = w - 1U;
                        first = wg + m * midBase + (m < midExtra ? m : midExtra);
                        cnt = midBase + (m < midExtra ? 1U : 0U);
                    } else {
                        const uint32_t t = w - 1U - midWaves;
                        first = wg + midTotal + t * wg;
                        cnt = wg;
                    }
                    asc_stcg(batchDst + w, static_cast<uint64_t>(first) | (static_cast<uint64_t>(cnt) << 32U));
                    if (w == 0U) {
                        asc_stcg(taskDst + 0U,
                                 static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm1)) | (0ULL << 32U));
                    } else {
                        asc_stcg(taskDst + (2U * w - 1U),
                                 static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm1)) |
                                     (static_cast<uint64_t>(w) << 32U));
                        asc_stcg(taskDst + (2U * w),
                                 static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm2)) |
                                     (static_cast<uint64_t>(w - 1U) << 32U));
                    }
                    if (w + 1U == waves) {
                        asc_stcg(taskDst + (2U * waves - 1U),
                                 static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm2)) |
                                     (static_cast<uint64_t>(w) << 32U));
                    }
                }
            } else {
                waves = (fragmentCount + wg - 1U) / wg;
                computeTaskCount = 2U * waves;
                for (uint32_t w = tid; w < waves; w += kRouteSimtThreads) {
                    const uint32_t first = w * wg;
                    const uint32_t cnt = (fragmentCount - first < wg) ? (fragmentCount - first) : wg;
                    asc_stcg(batchDst + w, static_cast<uint64_t>(first) | (static_cast<uint64_t>(cnt) << 32U));
                    if (w == 0U) {
                        asc_stcg(taskDst + 0U,
                                 static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm1)) | (0ULL << 32U));
                    } else {
                        asc_stcg(taskDst + (2U * w - 1U),
                                 static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm1)) |
                                     (static_cast<uint64_t>(w) << 32U));
                        asc_stcg(taskDst + (2U * w),
                                 static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm2)) |
                                     (static_cast<uint64_t>(w - 1U) << 32U));
                    }
                    if (w + 1U == waves) {
                        asc_stcg(taskDst + (2U * waves - 1U),
                                 static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm2)) |
                                     (static_cast<uint64_t>(w) << 32U));
                    }
                }
            }
        } else if (tid == 0U) {
            auto* ubBatchCnt = reinterpret_cast<__ubuf__ uint32_t*>(ubBase + RouteSimtUb::sumBatchCnt);
            uint32_t numBatches = 0U;
            for (uint32_t e = 0U; e < le; ++e) {
                const uint32_t first = ubGroupBase[e];
                const uint32_t count = ubGroupBase[e + 1U] - first;
                if (count == 0U) {
                    asc_stcg(batchDst + numBatches, static_cast<uint64_t>(first));
                    ubBatchCnt[numBatches++] = 0U;
                } else {
                    for (uint32_t off = 0U; off < count; off += kMaxExpertBatchGroups) {
                        const uint32_t rem = count - off;
                        const uint32_t len = rem < kMaxExpertBatchGroups ? rem : kMaxExpertBatchGroups;
                        asc_stcg(batchDst + numBatches,
                                 static_cast<uint64_t>(first + off) | (static_cast<uint64_t>(len) << 32U));
                        ubBatchCnt[numBatches++] = len;
                    }
                }
            }
            uint32_t task = 0U, g1 = 0U, pending = 0U;
            for (uint32_t g2 = 0U; g2 < numBatches; ++g2) {
                const uint32_t lookahead = (g2 + 2U < numBatches) ? (g2 + 2U) : numBatches;
                while (g1 < numBatches && (g1 < lookahead || pending < p->gmm1AheadMGroups)) {
                    asc_stcg(taskDst + task, static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm1)) |
                                                 (static_cast<uint64_t>(g1) << 32U));
                    ++task;
                    pending += ubBatchCnt[g1];
                    ++g1;
                }
                asc_stcg(taskDst + task, static_cast<uint64_t>(static_cast<uint32_t>(ComputeBatchStage::Gmm2)) |
                                             (static_cast<uint64_t>(g2) << 32U));
                ++task;
                pending -= ubBatchCnt[g2];
            }
            computeTaskCount = task;
        }
    }

    // 5. Publish dynamic routeConfig + commit everything before setting RouteSummaryDone = 1.
    if (tid == 0U) {
        const uint32_t packRounds = ubWarpSums[12];
        const uint32_t sendChunks = ubWarpSums[10];
        const uint32_t recvChunks = ubWarpSums[11];
        const uint32_t gmm1Tiles = fragmentCount * kGmm1TilesPerGroup;
        const uint32_t gmm2Tiles = fragmentCount * (S::kHidden / 256U);
        const uint32_t selfSendRow = asc_ldcg(&info->outgoing[p->rank * le]);
        const uint32_t selfRows = ubIncoming[p->rank * strideIn + le];
        const uint64_t selfRecvRow = static_cast<uint64_t>(p->rank) * S::kSourceRowCapacity;
        auto* cfgDst = reinterpret_cast<__gm__ uint64_t*>(p->routeConfig);
        asc_stcg(cfgDst + 0U, static_cast<uint64_t>(fragmentCount) | (static_cast<uint64_t>(computeTaskCount) << 32U));
        asc_stcg(cfgDst + 1U, static_cast<uint64_t>(packRounds) | (static_cast<uint64_t>(sendChunks) << 32U));
        asc_stcg(cfgDst + 2U, static_cast<uint64_t>(recvChunks) | (static_cast<uint64_t>(receiveRows) << 32U));
        asc_stcg(cfgDst + 3U, static_cast<uint64_t>(gmm1Tiles) | (static_cast<uint64_t>(gmm2Tiles) << 32U));
        asc_stcg(cfgDst + 4U, static_cast<uint64_t>(selfSendRow) | (static_cast<uint64_t>(selfRows) << 32U));
        asc_stcg(cfgDst + 5U, selfRecvRow);
    }
    asc_threadfence();
    asc_syncthreads();
    if (tid == 0U) {
        asc_stcg(reinterpret_cast<__gm__ int32_t*>(p->localFlags + kLocalFlagRouteSummaryDone * kFlagBytes), 1);
    }
}

template <class S>
__aicore__ inline void ResetRdmaFlagsIfNeeded(const Arguments& a, uint32_t worker)
{
    if (a.config.epoch > 1ULL && a.directUrmaChannels != 0U) return;
    LocalTensor<int32_t> zeros(TPosition::VECCALC, 0U, 1024U);
    Duplicate<int32_t>(zeros, 0, 1024U);
    RouteFence<HardEvent::V_MTE3>();
    const auto& c = a.config;
    const uint64_t chunks = uint64_t(S::kEp) * c.maxPeerChunks;
    ResetFlagRegion<S>(a.symmetric + c.dispatchReadyOffset, chunks * kFlagBytes, worker);
    ResetFlagRegion<S>(a.symmetric + c.combineReadyOffset, chunks * kFlagBytes, worker);
    ResetFlagRegion<S>(a.symmetric + c.barrierOffset + uint64_t(S::kEp) * kFlagBytes, uint64_t(S::kEp) * kFlagBytes,
                       worker);
    if (a.directUrmaChannels != 0U && a.directUrmaEpoch != 0U) {
        ResetFlagRegion<S>(a.directUrmaEpoch, uint64_t(S::kCubeCores) * 8ULL * kFlagBytes, worker);
    }
    RouteFence<HardEvent::MTE3_S>();
    RouteFence<HardEvent::MTE3_MTE2>();
    RouteFence<HardEvent::V_S>();
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

template <class S>
__aicore__ inline void StageRoutePrepareSimtArgs(const Arguments& a, uint32_t worker)
{
    auto* dst = reinterpret_cast<__ubuf__ RoutePrepareSimtArgs*>(static_cast<uint64_t>(RouteSimtUb::prepArgs));
    dst->topkIds = a.topkIds;
    dst->expertRoutes = a.expertRoutes;
    dst->order = a.order;
    dst->reduceIndex = a.reduceIndex;
    dst->routeHistogram = a.routeHistogram;
    dst->routeInfo = a.routeInfo;
    dst->inputScaleDone = a.inputScaleDone;
    dst->activationDone = a.activationDone;
    dst->gmm2Done = a.gmm2Done;
    dst->gmm2SlotFree = a.gmm2SlotFree;
    dst->gmmIssued = a.gmmIssued;
    dst->localFlags = a.localFlags;
    dst->packReady = a.packReady;
    dst->sharedGmm1Done = a.sharedGmm1Done;
    dst->sharedActivationDone = a.sharedActivationDone;
    dst->sharedRoutedOutput = a.sharedRoutedOutput;
    dst->worker = worker;
    dst->bs = a.config.bs;
    dst->topkIdBytes = a.topkIdBytes;
    dst->maxPeerChunks = a.config.maxPeerChunks;
    dst->gmm2RingCvs = a.gmm2RingCvs;
    dst->sharedExperts = a.sharedExperts;
    dst->sharedIntermediate = a.sharedIntermediate;
    dst->rank = a.config.rank;
    dst->cvRows = a.config.cvRows;
    dst->directDispatch = ZeroPackActive(a) ? 1U : 0U;
}

// Scalar peer-start publish right after Sync1/SyncAll #1 using proven MTE3 PublishDone.
template <class S>
__aicore__ inline void RoutePublishPeerStartScalar(const Arguments& a, uint32_t block, uint32_t subblock)
{
    if (subblock != 1U || block >= CommunicationWorkers<S>()) return;
    const uint32_t peer = PeerForOwner(a.config.rank, block);
    LocalTensor<uint64_t> sigUb(TPosition::VECCALC, RouteSimtUb::signal, 4U);
    PublishDone(reinterpret_cast<__gm__ uint8_t*>(a.symmetric), PeerPhaseSlot<S>(a, 0U, a.config.rank), peer,
                a.config.epoch, sigUb, EVENT_ID0);
}

// Early RouteExchange executed on Helper AIV0s (block in [kCubeCores-kEp, kCubeCores), subblock==0)
// immediately after SimtRoutePreparePart2VF, keeping Core 0 AIV0 and Comm AIV1s free.
template <class S>
__aicore__ inline void RouteExchangeEarlyScalar(const Arguments& a, uint32_t block, uint32_t subblock)
{
    if constexpr (S::kCubeCores <= S::kEp) return;
    constexpr uint32_t kStartBlock = S::kCubeCores - S::kEp;
    if (subblock != 0U || block < kStartBlock || block >= S::kCubeCores) return;
    const uint32_t destPeer = block - kStartBlock;
    constexpr uint32_t le = S::kLocalExperts;
    auto* ubOutgoing = reinterpret_cast<const __ubuf__ uint32_t*>(static_cast<uint64_t>(RouteSimtUb::outgoing));
    const uint32_t peerBase = ubOutgoing[destPeer * le];
    LocalTensor<uint64_t> ret(TPosition::VECCALC, RouteSimtUb::mailbox, 4U);
    ret.SetValue(0, static_cast<uint64_t>(peerBase));
    LocalTensor<uint32_t> counts(TPosition::VECCALC, RouteSimtUb::mailbox + 8U, le + 1U);
    for (uint32_t e = 0U; e <= le; ++e) {
        counts.SetValue(e, ubOutgoing[destPeer * le + e] - peerBase);
    }
    auto* sym = reinterpret_cast<__gm__ uint8_t*>(a.symmetric);
    const uint64_t target = reinterpret_cast<uint64_t>(
        aclshmem_ptr(sym + a.config.routeInboxOffset + uint64_t(a.config.rank) * kRouteMailboxBytes, destPeer));
    RouteSave(target, RouteSimtUb::mailbox, 8U + (le + 1U) * 4U);
    LocalTensor<uint64_t> flag(TPosition::VECCALC, RouteSimtUb::signal, 4U);
    PublishDone(sym, a.config.routeReadyOffset + uint64_t(a.config.rank) * kFlagBytes, destPeer, a.config.epoch, flag,
                EVENT_ID0);
}

// Scalar post-Part2 finalization: exchange per-peer mailbox via MTE3, compute local
// send config directly from UB outgoing[], and join all 64 AIVs on sync2.
template <class S>
__aicore__ inline void FinishRoutePreparePart2Scalar(Arguments& a, uint32_t block, uint32_t subblock, uint32_t worker,
                                                     bool offloadExchangeToHelperAiv0 = false)
{
    constexpr uint32_t le = S::kLocalExperts;
    auto* ubOutgoing = reinterpret_cast<const __ubuf__ uint32_t*>(static_cast<uint64_t>(RouteSimtUb::outgoing));
    auto* sync2 = reinterpret_cast<__gm__ int32_t*>(a.localFlags + kLocalFlagAivRouteSync2 * kFlagBytes);
    AscendC::AtomicAdd(sync2, 1);

    if (offloadExchangeToHelperAiv0) {
        // Offload RouteExchange onto Helper AIV0s (strictly off Core 0 AIV0 & Comm AIV1s) with zero extra SIMT VF.
        RouteExchangeEarlyScalar<S>(a, block, subblock);
    } else if (worker < S::kEp) {
        const uint32_t peerBase = ubOutgoing[worker * le];
        LocalTensor<uint64_t> ret(TPosition::VECCALC, RouteSimtUb::mailbox, 4U);
        ret.SetValue(0, static_cast<uint64_t>(peerBase));
        LocalTensor<uint32_t> counts(TPosition::VECCALC, RouteSimtUb::mailbox + 8U, le + 1U);
        for (uint32_t e = 0U; e <= le; ++e) {
            counts.SetValue(e, ubOutgoing[worker * le + e] - peerBase);
        }
        auto* sym = reinterpret_cast<__gm__ uint8_t*>(a.symmetric);
        const uint64_t target = reinterpret_cast<uint64_t>(
            aclshmem_ptr(sym + a.config.routeInboxOffset + uint64_t(a.config.rank) * kRouteMailboxBytes, worker));
        RouteSave(target, RouteSimtUb::mailbox, 8U + (le + 1U) * 4U);
        LocalTensor<uint64_t> flag(TPosition::VECCALC, RouteSimtUb::signal, 4U);
        PublishDone(sym, a.config.routeReadyOffset + uint64_t(a.config.rank) * kFlagBytes, worker, a.config.epoch, flag,
                    EVENT_ID0);
    }

    uint32_t packRounds = 0U;
    uint32_t sendChunks = 0U;
    const uint32_t cvRows = a.config.cvRows;
    for (uint32_t peer = 0U; peer < S::kEp; ++peer) {
        const uint32_t rows = ubOutgoing[(peer + 1U) * le] - ubOutgoing[peer * le];
        const uint32_t cvs = (rows + cvRows - 1U) / cvRows;
        if (cvs > packRounds) packRounds = cvs;
        sendChunks += cvs;
    }
    const uint32_t own = a.config.rank * le;
    a.config.packRoundCount = packRounds;
    a.config.sendChunkCount = sendChunks;
    a.config.selfSendRow = ubOutgoing[own];
    a.config.selfRows = ubOutgoing[own + le] - ubOutgoing[own];
    a.config.selfRecvRow = uint64_t(a.config.rank) * S::kSourceRowCapacity;
    a.config.fragmentCount = a.config.recvChunkCount = a.config.computeTaskCount = 0U;
    a.config.receiveRows = a.config.gmm1Tiles = a.config.gmm2Tiles = 0U;

    // AIV0 never reads args.order (only info->outgoing written by worker 0 + remote mailboxes),
    // and Reduce's WaitPackInverseReady waits on all AIV1s which strictly pass sync2 == kVectorCores.
    // Skipping sync2 wait on AIV0 under offloadExchangeToHelperAiv0 lets Core 0 AIV0 enter
    // RouteSummary immediately without stalling on slower workers' order/reduceIndex scatter.
    if (!offloadExchangeToHelperAiv0 || subblock != 0U) {
        while (AscendC::ReadGmByPassDCache(sync2) < static_cast<int32_t>(S::kVectorCores)) {
            const uint64_t tick = AscendC::GetSystemCycle();
            while (AscendC::GetSystemCycle() - tick < 64U) {
            }
        }
    }
}

// AIV-only route preparation used when SharedGmm1 runs concurrently on AIC
// from t=0 without a cross-core SyncAll stall.
template <class S>
__aicore__ inline void PrepareDeviceRoutesAivOnly(Arguments& a, Timer& timer)
{
    timer.CoarseBegin(CoarsePhase::Route);
    const uint64_t start = timer.TraceBegin();
    const uint32_t block = GetBlockIdx() / GetTaskRation();
    const uint32_t subblock = GetSubBlockIdx();
    const uint32_t worker = LocalWorkerIndex(block, subblock);
    // Invalidate stale route and task metadata once at entry.
    RouteFlush(a.routeInfo, sizeof(DeviceRouteInfo));
    ResetRdmaFlagsIfNeeded<S>(a, worker);
    const bool earlyStartup = AsymEarlyStartup(a);
    const bool earlyPeerStart =
        earlyStartup && (a.config.epoch > 1ULL) && (a.directUrmaChannels != 0U) && (a.config.bs * S::kTopK <= 4096U);
    if (earlyPeerStart) {
        // Steady-state epoch > 1: symmetric ready slots are monotonic (no reset) and previous
        // launch's SyncAll epilogue already retired all receive buffers -> publish PeerStart at t=0.
        RoutePublishPeerStartScalar<S>(a, block, subblock);
    }
    if (a.config.inputIsBf16 != 0U) {
        QuantizeInputBf16ToMxfp8<S>(a, worker);
    } else if constexpr (S::kSharedBf16) {
        DequantizeInputMxfp8ToBf16<S>(a, worker);
    }
    StageRoutePrepareSimtArgs<S>(a, worker);
    LocalTensor<uint8_t> simtUb(TPosition::VECCALC, 0U, kRequiredUbBytes);
    auto* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(simtUb.GetPhyAddr());
    RouteFence<HardEvent::S_V>();
    asc_vf_call<SimtRoutePreparePart1VF<S>>(dim3(kRouteSimtThreads), ubBase);
    RouteFence<HardEvent::V_S>();
    auto* sync1 = reinterpret_cast<__gm__ int32_t*>(a.symmetric + a.config.epochOffset + 1U * kFlagBytes);
    AscendC::AtomicAdd(sync1, 1);
    WaitAivResetDone<S>(a);
    if (!earlyPeerStart) {
        RoutePublishPeerStartScalar<S>(a, block, subblock);
    }
    RouteFence<HardEvent::S_V>();
    asc_vf_call<SimtRoutePreparePart2VF<S>>(dim3(kRouteSimtThreads), ubBase);
    RouteFence<HardEvent::V_S>();
    if (a.config.inputIsBf16 != 0U) {
        a.x = a.quantX;
        a.xScale = a.quantXScale;
    }
    const bool offloadExchange = earlyStartup && (S::kCubeCores > S::kEp) && (a.config.bs * S::kTopK <= 4096U);
    FinishRoutePreparePart2Scalar<S>(a, block, subblock, worker, offloadExchange);
    timer.TraceEnd(TraceEvent::RoutePrepare, start);
    timer.CoarseEnd(CoarsePhase::Route);
}

struct NoPreSyncHook {
    __aicore__ inline void operator()() const {}
};

template <class S, class PreSyncHook = NoPreSyncHook>
__aicore__ inline void PrepareDeviceRoutes(Arguments& a, Timer& timer, PreSyncHook&& preSync = NoPreSyncHook{})
{
    timer.CoarseBegin(CoarsePhase::Route);
    uint64_t start = 0U;
    if constexpr (g_coreType == AIV) start = timer.TraceBegin();
    const uint32_t block = GetBlockIdx() / GetTaskRation();
    if constexpr (g_coreType != AIV) {
        InvalidateRouteSummary(a);
    }
    if constexpr (g_coreType == AIV) {
        const uint32_t subblock = GetSubBlockIdx();
        const uint32_t worker = LocalWorkerIndex(block, subblock);
        RouteFlush(a.routeInfo, sizeof(DeviceRouteInfo));
        ResetRdmaFlagsIfNeeded<S>(a, worker);
        if (a.config.inputIsBf16 != 0U) {
            QuantizeInputBf16ToMxfp8<S>(a, worker);
        } else if constexpr (S::kSharedBf16) {
            DequantizeInputMxfp8ToBf16<S>(a, worker);
        }
        StageRoutePrepareSimtArgs<S>(a, worker);
        LocalTensor<uint8_t> simtUb(TPosition::VECCALC, 0U, kRequiredUbBytes);
        auto* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(simtUb.GetPhyAddr());
        RouteFence<HardEvent::S_V>();
        asc_vf_call<SimtRoutePreparePart1VF<S>>(dim3(kRouteSimtThreads), ubBase);
        RouteFence<HardEvent::V_S>();
    } else {
        preSync();
        start = timer.TraceBegin();
    }
    // #1: all flag resets, input quant/dequant, count stores and cache invalidations complete.
    SyncAll<false>();
    if (a.config.inputIsBf16 != 0U) {
        a.x = a.quantX;
        a.xScale = a.quantXScale;
    }
    if constexpr (g_coreType == AIV) {
        const uint32_t subblock = GetSubBlockIdx();
        const uint32_t worker = LocalWorkerIndex(block, subblock);
        RoutePublishPeerStartScalar<S>(a, block, subblock);
        LocalTensor<uint8_t> simtUb(TPosition::VECCALC, 0U, kRequiredUbBytes);
        auto* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(simtUb.GetPhyAddr());
        RouteFence<HardEvent::S_V>();
        asc_vf_call<SimtRoutePreparePart2VF<S>>(dim3(kRouteSimtThreads), ubBase);
        RouteFence<HardEvent::V_S>();
        FinishRoutePreparePart2Scalar<S>(
            a, block, subblock, worker,
            AsymEarlyStartup(a) && (S::kCubeCores > S::kEp) && (a.config.bs * S::kTopK <= 4096U));
    }
    timer.TraceEnd(TraceEvent::RoutePrepare, start);
    timer.CoarseEnd(CoarsePhase::Route);
}
}  // namespace MegaMoeUrma

namespace MegaMoeUrma {
// No SyncAll: AIV1 continues Pack/Dispatch throughout this AIV0-only phase.
// Only core 0 waits for EP peer routeReady flags (scalar) then runs the single 256-thread SIMT summary VF.
template <class S>
__aicore__ inline void RunAiv0RouteSummary(Arguments& a, uint32_t core, Timer& timer)
{
    if (core != 0U) return;
    timer.CoarseBegin(CoarsePhase::RouteSummary);
    const uint64_t start = timer.TraceBegin();
    for (uint32_t s = 0U; s < S::kEp; ++s) {
        WaitLocalDone(
            reinterpret_cast<__gm__ uint8_t*>(a.symmetric + a.config.routeReadyOffset + uint64_t(s) * kFlagBytes),
            a.config.epoch);
    }
    const bool wave12 =
        (S::kEp == 4U && (!MEGAMOE_URMA_ROUTE_REORDER || a.sharedExperts != 0U)) || WaveScheduleActive<S>(a);
    const uint32_t waveGroups = WaveScheduleActive<S>(a) ? ResolveWaveGroups<S>(a) : 12U;
    auto* dst = reinterpret_cast<__ubuf__ RouteSummarySimtArgs*>(static_cast<uint64_t>(RouteSimtUb::sumArgs));
    dst->symmetric = a.symmetric;
    dst->routeInboxOffset = a.config.routeInboxOffset;
    dst->routeInfo = a.routeInfo;
    dst->routeConfig = a.routeConfig;
    dst->expertCountsOutput = a.expertCountsOutput;
    dst->computeBatches = a.computeBatches;
    dst->computeTasks = a.computeTasks;
    dst->localFlags = a.localFlags;
    dst->rank = a.config.rank;
    dst->cvRows = a.config.cvRows;
    dst->gmm1AheadMGroups = a.config.gmm1AheadMGroups;
    dst->wave12 = wave12 ? 1U : 0U;
    dst->waveGroups = waveGroups;
    const uint32_t fatMode = WaveScheduleActive<S>(a) ? ResolveFatWaveMode(a) : 0U;
    dst->fatWavePack = (fatMode << 16U) | (a.activationRingGroups & 0xFFFFU);
    LocalTensor<uint8_t> simtUb(TPosition::VECCALC, 0U, kRequiredUbBytes);
    auto* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(simtUb.GetPhyAddr());
    RouteFence<HardEvent::S_V>();
    asc_vf_call<SimtRouteSummaryVF<S>>(dim3(kRouteSimtThreads), ubBase);
    RouteFence<HardEvent::V_S>();
    timer.TraceEnd(TraceEvent::RouteSummary, start);
    timer.CoarseEnd(CoarsePhase::RouteSummary);
}
}  // namespace MegaMoeUrma

namespace MegaMoeUrma {
__aicore__ inline __gm__ int32_t* RouteSummaryFlag(const Arguments& a)
{
    return reinterpret_cast<__gm__ int32_t*>(a.localFlags + kLocalFlagRouteSummaryDone * kFlagBytes);
}
__aicore__ inline bool RouteSummaryReady(const Arguments& a)
{
    return AscendC::ReadGmByPassDCache(RouteSummaryFlag(a)) == 1;
}
__aicore__ inline void AcquireRouteSummary(Arguments& a, bool skipRouteInfoFlush = false)
{
    if (!skipRouteInfoFlush) {
        RouteFlush(a.routeInfo, sizeof(DeviceRouteInfo));
    }
    RouteReloadConfig(a);
    if (!skipRouteInfoFlush) {
        RouteFence<AscendC::HardEvent::S_MTE2>();
    }
}
__aicore__ inline void WaitRouteSummary(Arguments& a, Timer& timer, bool skipRouteInfoFlush = false)
{
    const uint64_t start = timer.TraceWaitBegin();
    while (!RouteSummaryReady(a)) {
        const uint64_t tick = AscendC::GetSystemCycle();
        while (AscendC::GetSystemCycle() - tick < 64U) {
        }
    }
    AcquireRouteSummary(a, skipRouteInfoFlush);
}

// Called after the existing startup quotas. Pack assignments never change:
// this loop advances the SAME nextPackRound cursor used by normal activation.
// AIV0 builds the summary; helpers never wait for a remote source while they
// still have local Pack work. No low-UB ownership is transferred to this loop.
template <class S>
__aicore__ inline void PrepareActivationRoutes(Arguments& a, uint32_t helper, uint32_t& nextPackRound,
                                               PackBatch<S>& pack, Timer& timer)
{
    const uint32_t packOwner = helper + CommunicationWorkers<S>();
    while (!RouteSummaryReady(a)) {
        if (nextPackRound < a.config.packRoundCount) {
            PackOneRound<S>(a, nextPackRound++, packOwner, S::kCubeCores, pack);
        } else {
            pack.Close();
            const uint64_t tick = AscendC::GetSystemCycle();
            while (AscendC::GetSystemCycle() - tick < 64U) {
            }
        }
    }
    // No UB payload is touched here; non-owner helpers may retain their Pack
    // ring until the first actual activation/scale-gather task closes it.
    WaitRouteSummary(a, timer);
}
}  // namespace MegaMoeUrma
