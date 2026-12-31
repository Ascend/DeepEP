// Copyright (c) 2026, Lu Lu
#ifndef DEEPEP_LIQUID_PRIVATE_ROWS
#define DEEPEP_SMALL_W1_DISPATCH 1
#endif
#include "vector.hpp"
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
#include <c_api/atomic/scalar_atomic.h>
#endif
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
#include "input_h256.hpp"
#endif
#include "peer_combine.hpp"
#include "peer_simd.hpp"
#include "active_rows.hpp"
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
#include "inbox_holes.hpp"
#endif
#include "return_plan.hpp"
#include "route_count_simd.hpp"
#include "return_simd.hpp"
#include "activation_simd.hpp"
#include "reduce_simd.hpp"
#include "cycle_trace.hpp"
#include "gather_packet.hpp"
#include "gmm1.hpp"
#include "gmm2.hpp"
#include "expert_wave.hpp"
#include "split_cube.hpp"
#include "bs1_return_lead.hpp"

namespace MegaMoeLiquid {

#ifdef __DAV_C310_VEC__
template <AscendC::HardEvent E>
__aicore__ inline void Fence() { AscendC::SetFlag<E>(3); AscendC::WaitFlag<E>(3); }

template<bool TraceCopy = false>
__aicore__ inline void CopyBytes(GM_ADDR dst, GM_ADDR src, uint64_t bytes,
    const CycleTrace<TraceCopy>& timer = CycleTrace<false>(nullptr), uint32_t peer = 0) {
    AscendC::LocalTensor<uint8_t> ub(AscendC::TPosition::VECCALC, 0, 16384);
    AscendC::GlobalTensor<uint8_t> from, to;
    from.SetGlobalBuffer(src); to.SetGlobalBuffer(dst);
    for (uint64_t offset = 0; offset < bytes; offset += 16384) {
        uint32_t size = bytes - offset < 16384 ? bytes - offset : 16384;
        const AscendC::DataCopyExtParams span{1U,size,0U,0U,0U};
        auto t=timer.RouteClock();
        AscendC::DataCopyPad(ub,from[offset],span,AscendC::DataCopyPadExtParams<uint8_t>{false,0,0,0});
        Fence<AscendC::HardEvent::MTE2_MTE3>();
        timer.RouteSpan(t,RouteStage::CopyRead,peer,size);
        t=timer.RouteClock();
        AscendC::DataCopyPad(to[offset],ub,span);
        Fence<AscendC::HardEvent::MTE3_MTE2>();
        timer.RouteSpan(t,RouteStage::CopyWrite,peer,size);
    }
}

// Publish the same int32 route representation for both public index types.
template<typename Index, class Timer>
__aicore__ inline void SendSmallRoutes(GM_ADDR ids, GM_ADDR dst, uint32_t count, const Timer& timer, uint32_t peer) {
    using namespace AscendC;
    if constexpr (sizeof(Index) == 4) {
        CopyBytes(dst, ids, count * sizeof(int32_t),timer,peer);
    } else {
        LocalTensor<Index> input(TPosition::VECCALC, 0, 80);
        LocalTensor<int32_t> packed(TPosition::VECCALC, 1024, 80);
        GlobalTensor<Index> from; from.SetGlobalBuffer(reinterpret_cast<__gm__ Index*>(ids));
        GlobalTensor<int32_t> to; to.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(dst));
        auto t=timer.RouteClock();
        DataCopy(input, from, count);
        Fence<HardEvent::MTE2_S>();
        timer.RouteSpan(t,RouteStage::CopyRead,peer,count*sizeof(Index));
        t=timer.RouteClock();
        for (uint32_t i = 0; i < count; ++i) packed.SetValue(i, static_cast<int32_t>(input.GetValue(i)));
        Fence<HardEvent::S_MTE3>();
        timer.RouteSpan(t,RouteStage::NarrowIds,peer,count);
        t=timer.RouteClock();
        DataCopy(to, packed, count);
        Fence<HardEvent::MTE3_S>();
        timer.RouteSpan(t,RouteStage::CopyWrite,peer,count*sizeof(int32_t));
    }
}

template<class Timer>
__aicore__ inline void SmallRoute128(GM_ADDR tableAddr, GM_ADDR scratch,GM_ADDR stats,const Config& c,const Layout& l,const Timer& timer){
    AscendC::LocalTensor<uint32_t> ids(AscendC::TPosition::VECCALC,16384,128);
    AscendC::LocalTensor<uint16_t> bins(AscendC::TPosition::VECCALC,17408,144);
    AscendC::LocalTensor<uint32_t> keys(AscendC::TPosition::VECCALC,17920,128);
    AscendC::GlobalTensor<uint32_t> table; table.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(tableAddr));
    auto rt=timer.RouteClock();
    AscendC::DataCopy(ids,table,128); Fence<AscendC::HardEvent::MTE2_V>();
    timer.RouteSpan(rt,RouteStage::LoadIds,0,128);
    auto* b=reinterpret_cast<__ubuf__ uint16_t*>(bins.GetPhyAddr());auto* k=reinterpret_cast<__ubuf__ uint32_t*>(keys.GetPhyAddr());
    rt=timer.RouteClock();
    SimdRouteCount::Histogram(reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),b,128,c.rank*c.experts,c.experts,k);
    Fence<AscendC::HardEvent::V_S>();
    timer.RouteSpan(rt,RouteStage::Histogram,0,128);
    rt=timer.RouteClock();
    Simt::VF_CALL<Finish128>(Simt::Dim3{threads},b,k,reinterpret_cast<__gm__ int32_t*>(scratch+l.counts),
        reinterpret_cast<__gm__ int32_t*>(scratch+l.starts),reinterpret_cast<__gm__ int32_t*>(scratch+l.identities),
        reinterpret_cast<__gm__ int32_t*>(scratch+l.expertIds),reinterpret_cast<__gm__ int32_t*>(stats),c.experts,c.capacity,
        c.rotate==256?reinterpret_cast<__gm__ int32_t*>(scratch+l.rowMap):nullptr);
    timer.RouteSpan(rt,RouteStage::Finish128,0,128);
}

// Same per-AIV epoch handshake as native BF16. All payload stores/readers
// retire before publishing a generation; the final handshake protects replay.
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
template<bool Enabled = false, bool TraceReturn = false, bool SoleReturnOwner = false>
#else
template<bool Enabled = false, bool TraceReturn = false>
#endif
__aicore__ inline void RankBarrier(__gm__ uint64_t* peers, const Config& c,
    const CycleTrace<Enabled>& timer = CycleTrace<false>(nullptr)) {
    auto rt=TraceReturn ? 0 : timer.RouteClock();
    if constexpr (TraceReturn) timer.Detail(FinePoint::ReturnRetireBegin);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    if constexpr (TraceReturn) timer.Detail(FinePoint::ReturnRetireEnd);
    else timer.RouteSpan(rt,RouteStage::Retire);
    rt=TraceReturn ? 0 : timer.RouteClock();
    if constexpr (TraceReturn) timer.Detail(FinePoint::ReturnLocalArriveBegin);
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
    // Only on BS1, writer p retires all reads and the complete packet for source p.
    // The common release below still waits for all incoming epochs before Fold.
    if constexpr(!SoleReturnOwner)AscendC::SyncAll<true>();
#else
    AscendC::SyncAll<true>();
#endif
    if constexpr (TraceReturn) timer.Detail(FinePoint::ReturnLocalArriveEnd);
    else timer.RouteSpan(rt,RouteStage::LocalArrive);
    const uint32_t worker = AscendC::GetBlockIdx();
    auto* local = reinterpret_cast<__gm__ uint32_t*>(peers[c.rank]);
    auto* epoch = local + (c.world + worker) * 16;
    uint32_t next = AscendC::ReadGmByPassDCache(epoch) + 1U;
    for (uint32_t p = worker; p < c.world; p += c.cores * 2) {
        auto* remote = reinterpret_cast<__gm__ uint32_t*>(peers[p]) + c.rank * 16;
        rt=TraceReturn ? 0 : timer.RouteClock();
        if constexpr (TraceReturn) timer.Detail(FinePoint::ReturnNotifyBegin,0,0,p);
        AscendC::WriteGmByPassDCache(remote,next);
        if constexpr (TraceReturn) timer.Detail(FinePoint::ReturnNotifyEnd,0,0,p);
        else timer.RouteSpan(rt,RouteStage::NotifyPeer,p);
        // Modular comparison also accepts an arrival from the next barrier.
        rt=TraceReturn ? 0 : timer.RouteClock();
        if constexpr (TraceReturn) timer.Detail(FinePoint::ReturnWaitBegin,0,0,p);
        while (int32_t(AscendC::ReadGmByPassDCache(local + p * 16) - next) < 0) {}
        if constexpr (TraceReturn) timer.Detail(FinePoint::ReturnWaitEnd,0,0,p);
        else timer.RouteSpan(rt,RouteStage::WaitPeer,p);
    }
    rt=TraceReturn ? 0 : timer.RouteClock();
    if constexpr (TraceReturn) timer.Detail(FinePoint::ReturnLocalReleaseBegin);
    AscendC::WriteGmByPassDCache(epoch,next);
    AscendC::SyncAll<true>();
    if constexpr (TraceReturn) timer.Detail(FinePoint::ReturnLocalReleaseEnd);
    else timer.RouteSpan(rt,RouteStage::LocalRelease);
}
#endif

template <typename Index, bool Trace>
__mix__(1,2) __global__ __aicore__ void mega_moe_mxfp4_liquid(
    GM_ADDR peerTable, GM_ADDR scratch, GM_ADDR x, GM_ADDR xScale, GM_ADDR ids, GM_ADDR probs, GM_ADDR w1, GM_ADDR sf1,
    GM_ADDR w2, GM_ADDR meta2, GM_ADDR s1, GM_ADDR smooth, GM_ADDR y, GM_ADDR stats, GM_ADDR cycles, Config c) {
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    CycleTrace<Trace> timer(cycles);
    timer.Mark(CyclePoint::Begin);
    timer.PeerBegin();
    Layout l(c);
    auto* peers = reinterpret_cast<__gm__ uint64_t*>(peerTable);
    auto* wire = reinterpret_cast<__gm__ uint8_t*>(peers[c.rank]);
    auto* counts = reinterpret_cast<__gm__ int32_t*>(scratch + l.counts);
    auto* partialCounts = reinterpret_cast<__gm__ int32_t*>(scratch + l.partialCounts);
    auto* partialStarts = reinterpret_cast<__gm__ int32_t*>(scratch + l.partialStarts);
    uint32_t chunks = (c.world * c.bs * c.topk + 255) / 256;
    chunks = chunks < 16 ? chunks : 16;
    auto* starts = reinterpret_cast<__gm__ int32_t*>(scratch + l.starts);
    auto* identities = reinterpret_cast<__gm__ int32_t*>(scratch + l.identities);
    auto* expertIds = reinterpret_cast<__gm__ int32_t*>(scratch + l.expertIds);
    const uint32_t routeBytes = c.bs * c.topk * sizeof(int32_t);
    const uint64_t inbox = l.returned + uint64_t(c.capacity) * c.topk * l.returnStride;
    int64_t rt;  // Scalar timestamps around existing work and sync operations.
    const bool pushIds = false;  // Probabilities and routes are published before peer gathers.
#ifdef DEEPEP_LIQUID_LOCAL_A2
    // Current BS10 packets occupy 10*2040 bytes. On sufficiently large buffers
    // the unused input suffix holds sixteen 320-byte headers until the return epoch.
    constexpr uint32_t tenInbox=(10*2040+31)/32*32;
    const bool pushTen=sizeof(Index)==4 && c.bs==10 && c.rotate==256 && c.world==16 && c.topk==8 &&
        c.hidden==3840 && c.intermediate==1280 && c.experts==24 && c.cores==28 && l.input+tenInbox+16*320<=l.routes;
#endif
#ifdef __DAV_C310_VEC__
    const uint32_t worker = AscendC::GetBlockIdx(), workers = c.cores * 2;
    GM_ADDR routeTable = pushIds ? wire + inbox : scratch + l.routeTable;
    const bool returnLead=sizeof(Index)==4 && c.cores==28 && c.bs==1 && c.rotate==256 && c.world==16 && c.topk==8 && c.hidden==3840 && c.intermediate==1280 && c.experts==24;
    static_assert(2*(Gmm::inputBytes+Gmm::halfBytes)<=ReturnLead::stash);
    static_assert(SimdActivation::scratchOffset+2*SimdActivation::bankBytes<=ReturnLead::stash && ReturnLead::stash+3840*4<=168*1024);
    ReturnLead::Plan nextReturn{};
    const bool activeRows=sizeof(Index)==4 && c.rotate==256 && c.world==16 && c.topk==8 && (c.bs==448 || c.bs==512) &&
        ((c.hidden==3840 && c.intermediate==1280 && c.experts==24) || (c.hidden==4096 && c.intermediate==1536 && c.experts==40));
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    const bool lateClear=activeRows && c.hidden==3840 && c.intermediate==1280 && c.experts==24 && c.cores==28;
    if(activeRows && !lateClear)ActiveRows::Clear(wire,c,l,worker,workers);
#else
    if(activeRows)ActiveRows::Clear(wire,c,l,worker,workers);
#endif
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
    // One source owns one arrival line on every peer. Word zero is the epoch;
    // the upper aligned 32 bytes hold the eight IDs of this BS1 invocation.
    if(returnLead && worker>=16 && worker<32)
        CopyBytes((GM_ADDR)peers[worker-16]+64*c.rank+32,ids,32);
#endif
#ifdef DEEPEP_LIQUID_LOCAL_A2
    if(pushTen && worker>=24 && worker<40)
        CopyBytes((GM_ADDR)peers[worker-24]+l.input+tenInbox+uint64_t(c.rank)*320,ids,320);
#endif
    if (pushIds && worker < c.world) {
        rt=timer.RouteClock();
        SendSmallRoutes<Index>(ids, reinterpret_cast<GM_ADDR>(peers[worker]) + inbox + uint64_t(c.rank) * routeBytes,
                               c.bs * c.topk,timer,worker);
        timer.RouteSpan(rt,RouteStage::PushIds,worker,routeBytes);
    }
    rt=timer.RouteClock();
#define LIQUID_INPUT(Rotate) Simt::VF_CALL<Input<Index,Rotate>>(Simt::Dim3{threads}, \
        reinterpret_cast<__gm__ int8_t*>(x),reinterpret_cast<__gm__ float*>(xScale), \
        reinterpret_cast<__gm__ Index*>(ids),wire,l.input,l.routes,c.bs,c.hidden,c.topk,worker,workers)
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    if(activeRows && c.hidden==3840 && c.intermediate==1280 && c.experts==24 && c.cores==28) {InputH256::Run(x,xScale,wire,c,l,worker,workers);InputH256::Ids(ids,wire,c,l,worker); }
    else
#endif
    if(c.rotate==256) { LIQUID_INPUT(256); }
    else if(c.rotate==128) { LIQUID_INPUT(128); }
    else if(c.rotate==64) { LIQUID_INPUT(64); }
    else { LIQUID_INPUT(32); }
#undef LIQUID_INPUT
    if(worker==0) CopyBytes(wire+l.probabilities,probs,c.bs*c.topk*4);
    timer.RouteSpan(rt,RouteStage::InputAndIds);
    timer.Mark(CyclePoint::InputQuant);
    RankBarrier(peers,c,timer);
    timer.Mark(CyclePoint::InputRankSync);
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
    if(returnLead){
        // The original input barrier has retired every sender's DMA. Coalesce
        // all incoming headers locally; keep the normal table and prefix joins.
        if(worker==0){
            rt=timer.RouteClock();
            AscendC::LocalTensor<uint8_t> headers(AscendC::TPosition::VECCALC,0,512);
            AscendC::GlobalTensor<uint8_t> src,dst;src.SetGlobalBuffer(wire+32);dst.SetGlobalBuffer(routeTable);
            AscendC::DataCopyPad(headers,src,AscendC::DataCopyExtParams{16U,32U,32U,0U,0U},AscendC::DataCopyPadExtParams<uint8_t>{false,0,0,0});
            Fence<AscendC::HardEvent::MTE2_MTE3>();AscendC::DataCopy(dst,headers,512);Fence<AscendC::HardEvent::MTE3_S>();
            timer.RouteSpan(rt,RouteStage::PullIds,0,512);
        }
    }else
#endif
#ifdef DEEPEP_LIQUID_LOCAL_A2
    if(pushTen){
        // The input epoch released all sixteen sources into their final local order.
        routeTable=wire+l.input+tenInbox;
    }else
#endif
    if (!pushIds) for (uint32_t p = worker; p < c.world; p += workers) {
        rt=timer.RouteClock();
        CopyBytes(scratch + l.routeTable + uint64_t(p) * c.bs * c.topk * 4,
                  reinterpret_cast<GM_ADDR>(peers[p]) + l.routes,routeBytes,timer,p);
        if(activeRows)CopyBytes(scratch+l.peerValues+uint64_t(c.world)*c.capacity*4+uint64_t(p)*routeBytes,reinterpret_cast<GM_ADDR>(peers[p])+l.probabilities,routeBytes,timer,p);
        timer.RouteSpan(rt,RouteStage::PullIds,p,routeBytes);
    }
    timer.Mark(CyclePoint::RouteCopy);
#endif
    // RankBarrier already made incoming tables visible to every AIV. Cubes
    // first consume the directory after the joint prefix-completion barrier.
#ifdef DEEPEP_LIQUID_LOCAL_A2
    if(!pushTen)
#endif
    if (!pushIds) {
        rt=timer.RouteClock();
        AscendC::SyncAll<false>();
        timer.RouteSpan(rt,RouteStage::TableSync);
    }
    timer.Mark(CyclePoint::RouteSync);
    const bool histogram = c.world==16 && c.topk==8 &&
       (c.bs==1 || c.bs==10 || (c.bs>=448 && c.bs<=512)) &&
       ((c.hidden==3840 && c.intermediate==1280 && c.experts==24) ||
        (c.hidden==4096 && c.intermediate==1536 && c.experts==40));
    const bool local128=histogram && c.bs==1 && (c.hidden==3840 || pushIds);
#ifdef DEEPEP_LIQUID_LOCAL_A2
    const bool fiveBins=histogram && sizeof(Index)==4 && c.bs==10 && c.cores==28 && c.rotate==256 && c.experts==24 && c.hidden==3840;
#endif
#ifdef __DAV_C310_VEC__
    if(local128) {
        if (c.hidden==3840) { if(worker==0) SmallRoute128(routeTable,scratch,stats,c,l,timer); }
        else if(worker<5) {
            rt=timer.RouteClock();
            Simt::VF_CALL<Route128Ballots>(Simt::Dim3{threads},
                reinterpret_cast<__gm__ int32_t*>(routeTable),counts,starts,identities,expertIds,
                reinterpret_cast<__gm__ int32_t*>(stats),c.rank,c.capacity,worker);
            timer.RouteSpan(rt,RouteStage::Ballots128,0,128);
        }
    }
    else if(histogram)
        SimdRouteCount::Run(routeTable,scratch,c,l,chunks,worker,workers,timer
#ifdef DEEPEP_LIQUID_LOCAL_A2
            ,fiveBins
#endif
            );
    else {
        rt=timer.RouteClock();
        Simt::VF_CALL<Routes<false>>(Simt::Dim3{threads},reinterpret_cast<__gm__ int32_t*>(scratch + l.routeTable),
            partialCounts,partialStarts,identities,expertIds,
            c.bs,c.capacity,c.topk,c.experts,c.rank,c.world,chunks,worker,workers);
        timer.RouteSpan(rt,RouteStage::CountVF);
    }
    timer.Mark(CyclePoint::Count);
#endif
    if(!local128) {
        rt=timer.RouteClock();
        AscendC::SyncAll<false>();
        timer.RouteSpan(rt,RouteStage::CountSync);
    }
    timer.Mark(CyclePoint::CountSync);
#ifdef __DAV_C310_VEC__
    if(!local128) {
        rt=timer.RouteClock();
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        if(histogram && sizeof(Index)==4 && c.world==16 && c.topk==8 && c.experts==24 && c.hidden==3840 && c.intermediate==1280 && c.cores==28 && c.rotate==256 && (c.bs==448 || c.bs==512)){
            if(worker==0)SimdRouteCount::BuildPrefix(partialCounts,partialStarts,counts,starts,reinterpret_cast<__gm__ int32_t*>(stats));
        }else
#endif
#ifdef DEEPEP_LIQUID_LOCAL_A2
        if(fiveBins){if(worker==0)SimdRouteCount::BuildFive(partialCounts,partialStarts,counts,starts,(__gm__ int32_t*)stats);}
        else
#endif
        if(histogram) Simt::VF_CALL<RoutePrefixes<true>>(Simt::Dim3{threads},partialCounts,partialStarts,
            counts,starts,reinterpret_cast<__gm__ int32_t*>(stats),c.experts,chunks,worker,workers);
        else Simt::VF_CALL<RoutePrefixes<false>>(Simt::Dim3{threads},partialCounts,partialStarts,
            counts,starts,reinterpret_cast<__gm__ int32_t*>(stats),c.experts,chunks,worker,workers);
        timer.RouteSpan(rt,RouteStage::PrefixVF);
    }
    timer.Mark(CyclePoint::Prefix);
#endif
    rt=timer.RouteClock();
    AscendC::SyncAll<false>();
    timer.RouteSpan(rt,RouteStage::PrefixSync);
    timer.Mark(CyclePoint::PrefixSync);
    uint32_t rows = AscendC::ReadGmByPassDCache(starts + c.experts);
    // The old wave return pipelines quantize individual slots. Until those
    // pipelines implement peer-local reduction, use the complete GMM schedule.
    const bool wave = false;
    // Only the Dispatch/GMM1 handoff is streamed; peer quantization remains per token.
    const bool dispatchWave = c.rotate==256 && c.world==16 && c.topk==8 && c.hidden==3840 &&
        c.intermediate==1280 && c.experts==24 && (c.bs==448 || c.bs==512);
#ifdef __DAV_C310_VEC__
    if(!local128) {
        rt=timer.RouteClock();
#ifdef DEEPEP_LIQUID_LOCAL_A2
        if(fiveBins){if(worker<5)SimdRouteCount::UseFive(scratch,c,l,worker);}else
#endif
        if(histogram) Simt::VF_CALL<MapLocal>(Simt::Dim3{threads},
            reinterpret_cast<__gm__ uint32_t*>(scratch+l.a1),
            partialStarts,identities,expertIds,c.bs,c.capacity,c.topk,c.experts,c.world,chunks,worker,workers
#ifdef DEEPEP_LIQUID_LOCAL_A2
            ,sizeof(Index)==4 && c.bs==10 && c.rotate==256 && c.hidden==3840 && c.cores==28?(__gm__ int32_t*)(scratch+l.rowMap):nullptr
#endif
            );
        else Simt::VF_CALL<Routes<true>>(Simt::Dim3{threads},reinterpret_cast<__gm__ int32_t*>(scratch + l.routeTable),
            partialCounts,partialStarts,identities,expertIds,
            c.bs,c.capacity,c.topk,c.experts,c.rank,c.world,chunks,worker,workers);
        timer.RouteSpan(rt,histogram ? RouteStage::MapCompactVF : RouteStage::MapScanVF);
    }
    timer.Mark(CyclePoint::Map);
    if(activeRows){Fence<AscendC::HardEvent::V_MTE2>();ReturnPlan::Run(routeTable,scratch,c,l,worker,workers);}
    if (wave || dispatchWave) {
        rt=timer.RouteClock();
        // sc is not live until return. Use one cache line per Cube.
        if (wave && worker < c.cores) {
            auto* ready = reinterpret_cast<__gm__ uint32_t*>(scratch+l.sc);
            AscendC::WriteGmBypassDCache(ready+worker*16, 0U);
        }
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        if(dispatchWave && sizeof(Index)==4 && c.cores==28 && rows<=8192 && worker<14)
            AscendC::WriteGmBypassDCache((__gm__ uint32_t*)(scratch+l.sc)+worker*16,0U);
#endif
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        if(dispatchWave && sizeof(Index)==4 && c.cores==28 && rows<=8192 && worker<28 && AscendC::ReadGmBypassDCache(starts+25))
            AscendC::WriteGmBypassDCache((__gm__ uint32_t*)(scratch+l.sc)+(14+worker)*16,0U);
#endif
        GatherPacket::Reset(scratch,c,l,rows,worker,workers);
        timer.RouteSpan(rt,RouteStage::Reset);
    }
#endif
    // Reset and mapping retire before any Cube observes chunk readiness.
    // Small BS keeps the baseline AIV-only map barrier and joint dispatch barrier.
    if(wave || dispatchWave){
        rt=timer.RouteClock();
        AscendC::SyncAll<false>();
        timer.RouteSpan(rt,RouteStage::MapJointSync);
        timer.Mark(CyclePoint::MapSync);
    }else{
#ifdef __DAV_C310_VEC__
        if(!local128) {
            rt=timer.RouteClock();
            AscendC::SyncAll<true>();
            timer.RouteSpan(rt,RouteStage::MapVectorSync);
        }
        timer.Mark(CyclePoint::MapSync);
#endif
    }
    if (wave && c.cores == SplitCube::firstCores + SplitCube::secondCores &&
        rows && rows <= c.bs*c.topk && SplitCube::BalancedGroups(starts,c.experts,rows)) {
        if (c.hidden==4096) SplitCube::Run<true>(w1,sf1,w2,meta2,s1,smooth,peers,scratch,c,l,timer);
        else SplitCube::Run<false>(w1,sf1,w2,meta2,s1,smooth,peers,scratch,c,l,timer);
#ifdef __DAV_C310_VEC__
        RankBarrier(peers,c);
        timer.WaveMark(27);
        SimdReduce::RunBulk(wire+l.returned,reinterpret_cast<__gm__ Index*>(ids),
            reinterpret_cast<__gm__ float*>(probs),reinterpret_cast<__gm__ bfloat16_t*>(y),
            c.bs,c.hidden,c.topk,l.returnStride,c.experts*c.world,worker,workers);
        if constexpr (Trace) Fence<AscendC::HardEvent::V_S>();
        timer.WaveMark(28);
#endif
        AscendC::SyncAll<false>();
        timer.Mark(CyclePoint::End);
        return;
    }
    if (wave && c.hidden == 4096 && c.intermediate == 1536 && c.experts == 40) {
        // Overlap the first group's returns with the second group's GMM1.
        if (rows <= c.bs * c.topk)
            ExpertWave<4>(w1,sf1,w2,meta2,s1,smooth,peers,scratch,c,l,timer);
        else
            ExpertWave<2>(w1,sf1,w2,meta2,s1,smooth,peers,scratch,c,l,timer);
#ifdef __DAV_C310_VEC__
        RankBarrier(peers,c);
        timer.WaveMark(27);
        SimdReduce::RunBulk(wire+l.returned,reinterpret_cast<__gm__ Index*>(ids),
            reinterpret_cast<__gm__ float*>(probs),reinterpret_cast<__gm__ bfloat16_t*>(y),
            c.bs,c.hidden,c.topk,l.returnStride,c.experts*c.world,worker,workers);
        if constexpr (Trace) Fence<AscendC::HardEvent::V_S>();
        timer.WaveMark(28);
#endif
        AscendC::SyncAll<false>();
        timer.Mark(CyclePoint::End);
        return;
    }
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    const bool privateReturn=dispatchWave && sizeof(Index)==4 && c.cores==28 && rows<=8192;
#else
    constexpr bool privateReturn=false;
#endif
#ifdef __DAV_C310_VEC__
    static_assert(2*(Gmm::inputBytes+Gmm::halfBytes)<=PrivateReturn::at && SimdActivation::scratchOffset+2*SimdActivation::bankBytes<=PrivateReturn::at);
#endif
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    const bool fixBands=dispatchWave && sizeof(Index)==4 && c.cores==28;
#else
    constexpr bool fixBands=false;
#endif
#if defined(DEEPEP_LIQUID_PRIVATE_ROWS) && defined(__DAV_C310_VEC__)
    uint32_t headAdvance=0,sliced=0;
    const bool visitTiles=privateReturn && AscendC::ReadGmBypassDCache(starts+25)!=0;
    uint32_t twelveAdvance=0,readyPrefix=0;

#endif
    const uint32_t headRows = wave ? AscendC::ReadGmBypassDCache(starts + c.experts/2) : 0;
    const bool overlapActivation = headRows > 0 && headRows < rows;
    if(wave || dispatchWave){
#ifdef __DAV_C310_VEC__
        GatherPacket::Wave(peers,scratch,c,l,worker,workers,timer);
        timer.Mark(CyclePoint::Gather);
        if(privateReturn)PrivateReturn::Prepare(scratch,c,l,rows,worker,workers);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        if(visitTiles)WaveFix::Prepare(scratch,s1,l,worker,workers);
        // Header counts and row order are final here; only the row scales arrive later.
    if(privateReturn){
        const uint32_t end=AscendC::ReadGmBypassDCache(starts+4);auto page=PrivateReturn::Page();
        for(uint32_t row=worker;row+workers<end;row+=2*workers){
            const uint32_t at=row/workers*PrivateReturn::pitch;
            if((page.GetValue(at)>>24)!=1 || (page.GetValue(at+PrivateReturn::pitch)>>24)!=1)break;
            headAdvance+=2*workers;
        }
        if(visitTiles){
            const uint32_t stop=AscendC::ReadGmBypassDCache(starts+12);twelveAdvance=headAdvance;
            for(uint32_t row=worker+headAdvance;row+workers<stop;row+=2*workers){
                const uint32_t at=(row/workers)*PrivateReturn::pitch;
                if((page.GetValue(at)>>24)!=1 || (page.GetValue(at+PrivateReturn::pitch)>>24)!=1)break;
                twelveAdvance+=2*workers;
            }
        }
    }
#endif
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        if(privateReturn && c.capacity<=65535U)SimdPeer::PrepareFold(reinterpret_cast<__gm__ const int32_t*>(wire+l.routes),c.bs,worker,workers);
#endif
        timer.Mark(CyclePoint::DispatchSync);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        // A present sender owns the whole slot; only the receiver writes misses.
        if(lateClear)InboxHoles::Clear(wire,reinterpret_cast<__gm__ const int32_t*>(wire+l.routes),c,l,worker,workers);
        if(fixBands){uint32_t first=0;
            for(uint32_t band=0;band<4;++band){
                const uint32_t end=RowCut(starts,band,rows);
                asc_sync_intra_wait(PIPE_MTE2,8+band);
                if constexpr(Trace)Fence<AscendC::HardEvent::MTE2_S>();
                const auto start=timer.RouteClock();
                SimdActivation::FourRows((__gm__ bfloat16_t*)(scratch+l.y1)+uint64_t(first)*2560,(__gm__ float*)smooth,
                    (__gm__ int8_t*)(scratch+l.a2)+uint64_t(first)*1280,(__gm__ float*)(scratch+l.sa2)+first,end-first,worker,workers);
                if(privateReturn && band>=2){
                    Fence<AscendC::HardEvent::MTE3_S>();
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                    asc_atomic_add((__gm__ uint32_t*)(scratch+l.sc)+((band-2)*7+worker/8)*16,uint32_t{1});
                }
                timer.RouteSpan(start,static_cast<RouteStage>(30),band,end-first);first=end;
            }
        }

#endif
#else
        timer.Mark(CyclePoint::DispatchSync);
        if(sizeof(Index)==4 && dispatchWave && c.cores==28)Gmm1<true,true,false,true>(w1,sf1,scratch,c,l,timer);
        else Gmm1<true,true>(w1,sf1,scratch,c,l,timer,overlapActivation ? c.experts/2 : 0);
        timer.Mark(CyclePoint::Gmm1);
#endif
    }else{
#ifdef __DAV_C310_VEC__
        timer.Detail(FinePoint::NativeGatherBegin);
        if (histogram) {
            if (worker < rows)
                GatherPacket::CopyRows(peers,scratch,identities,worker,workers,
                    (rows-worker+workers-1)/workers,c,l);
        } else for(uint32_t row=worker;row<rows;row+=workers){
            uint32_t id=AscendC::ReadGmBypassDCache(identities+row);
            uint32_t source=id/(c.capacity*c.topk),token=id%(c.capacity*c.topk)/c.topk;
            auto* input=reinterpret_cast<GM_ADDR>(peers[source])+l.input+uint64_t(token)*(c.hidden/2+c.hidden/32);
            CopyBytes(scratch+l.a1+uint64_t(row)*c.hidden/2,input,c.hidden/2);
            CopyBytes(scratch+l.sa1+uint64_t(row)*c.hidden/32,input+c.hidden/2,c.hidden/32);
        }
        timer.Detail(FinePoint::NativeGatherEnd);
        timer.Mark(CyclePoint::Gather);
#endif
#ifdef DEEPEP_SMALL_W1_DISPATCH
#ifdef __DAV_C310_CUBE__
        if(sizeof(Index)==4 && histogram && c.rotate==256 && c.hidden==3840 && c.cores==28 && (c.bs==1 || c.bs==10)){
            if(c.bs==1)Gmm1<false,true,true,false,true>(w1,sf1,scratch,c,l,timer,0,rows);
            else Gmm1<false,true,false,false,true>(w1,sf1,scratch,c,l,timer);
        }else
#endif
        {
        timer.Detail(FinePoint::NativeDispatchSyncBegin);
        AscendC::SyncAll<false>();
        timer.Detail(FinePoint::NativeDispatchSyncEnd);
        timer.Mark(CyclePoint::DispatchSync);
#ifdef __DAV_C310_CUBE__
        if (histogram && c.bs == 1) Gmm1<false,true,true>(w1,sf1,scratch,c,l,timer,0,rows);
        else if (histogram) Gmm1<false,true>(w1,sf1,scratch,c,l,timer);
        else Gmm1<false>(w1,sf1,scratch,c,l,timer);
#endif
        }
#ifdef __DAV_C310_CUBE__
        timer.Mark(CyclePoint::Gmm1);
#endif
#else
        timer.Detail(FinePoint::NativeDispatchSyncBegin);
        AscendC::SyncAll<false>();
        timer.Detail(FinePoint::NativeDispatchSyncEnd);
        timer.Mark(CyclePoint::DispatchSync);
#ifdef __DAV_C310_CUBE__
        if (histogram && c.bs == 1) Gmm1<false,true,true>(w1,sf1,scratch,c,l,timer,0,rows);
        else if (histogram) Gmm1<false,true>(w1,sf1,scratch,c,l,timer);
        else Gmm1<false>(w1,sf1,scratch,c,l,timer);
        timer.Mark(CyclePoint::Gmm1);
#endif
#endif
    }
#ifdef DEEPEP_LIQUID_LOCAL_A2
    const bool localCols=sizeof(Index)==4 && histogram && c.rotate==256 && c.bs==10 && c.hidden==3840 && c.cores==28;
#else
    constexpr bool localCols=false;
#endif
#ifdef __DAV_C310_VEC__
#ifdef DEEPEP_LIQUID_LOCAL_A2
    // The stable forward and inverse maps were produced together; prepare the return while FC1 runs.
    if(localCols){
        static_assert(LocalA2::firstBank+2*LocalA2::bankBytes<=SimdPeer::termsAt);
        AscendC::LocalTensor<uint32_t> terms(AscendC::TPosition::VECCALC,SimdPeer::termsAt,SimdPeer::termRows*SimdPeer::termPitch);
        Simt::VF_CALL<SimdPeer::PrepareTen>(Simt::Dim3{32},peers,(__gm__ const int32_t*)routeTable,
            (__ubuf__ uint32_t*)terms.GetPhyAddr(),l.probabilities,c.rank,worker);
        // MapLocal already published the inverse of every valid physical slot before Gather.
        Fence<AscendC::HardEvent::V_S>();AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
#endif
    if(localCols && worker==0)LocalA2::Plan(starts,reinterpret_cast<__gm__ uint32_t*>(scratch+l.sc));
    if(returnLead){
        auto clock=timer.RouteClock();nextReturn=ReturnLead::Prepare(peers,scratch,s1,c,l,worker);
        if constexpr(Trace)if(worker<c.world)timer.RouteSpan(clock,static_cast<RouteStage>(28),worker,(nextReturn.tag & ReturnLead::pairFlag)?2:nextReturn.tag!=0);
    }
    if (overlapActivation) {
        // Gather has completed on every AIV that reaches the local rendezvous.
        // One AIV polls the Cube flags to avoid polling the same words 2*C times.
        if (worker == 0) {
            auto* ready = reinterpret_cast<__gm__ uint32_t*>(scratch+l.sc);
            for (uint32_t core = 0; core < c.cores; ++core) {
                while (AscendC::ReadGmBypassDCache(ready+core*16) != 1U) {}
            }
        }
        AscendC::SyncAll<true>();
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        timer.Mark(CyclePoint::SwiGluHeadStart);
        if (wave && c.intermediate==1280) SimdActivation::Run<true>(reinterpret_cast<__gm__ bfloat16_t*>(scratch+l.y1),
            reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),reinterpret_cast<__gm__ float*>(smooth),
            reinterpret_cast<__gm__ float*>(s1),reinterpret_cast<__gm__ float*>(scratch+l.sa2),
            expertIds,reinterpret_cast<__gm__ int8_t*>(scratch+l.a2),reinterpret_cast<__gm__ float*>(scratch+l.sa2),
            headRows,c.intermediate,uint32_t(l.paddedI),uint32_t(l.paddedH),worker,workers);
    else if (wave && c.intermediate==1536) SimdActivation::Run<true>(reinterpret_cast<__gm__ bfloat16_t*>(scratch+l.y1),
            reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),reinterpret_cast<__gm__ float*>(smooth),
            reinterpret_cast<__gm__ float*>(s1),reinterpret_cast<__gm__ float*>(scratch+l.sa2),
            expertIds,reinterpret_cast<__gm__ int8_t*>(scratch+l.a2),reinterpret_cast<__gm__ float*>(scratch+l.sa2),
            headRows,c.intermediate,uint32_t(l.paddedI),uint32_t(l.paddedH),worker,workers);
    else Simt::VF_CALL<Quant<true>>(Simt::Dim3{threads},reinterpret_cast<__gm__ bfloat16_t*>(scratch+l.y1),
            reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),reinterpret_cast<__gm__ float*>(smooth),
            reinterpret_cast<__gm__ float*>(s1),reinterpret_cast<__gm__ float*>(scratch+l.sa2),
            expertIds,reinterpret_cast<__gm__ int8_t*>(scratch+l.a2),reinterpret_cast<__gm__ float*>(scratch+l.sa2),
            headRows,c.intermediate,uint32_t(l.paddedI),uint32_t(l.paddedH),worker,workers);
        // VF_CALL enqueues work asynchronously. Time the drain only in
        // the instrumented launch; the normal path keeps the existing sync.
        if constexpr (Trace) Fence<AscendC::HardEvent::V_S>();
        timer.Mark(CyclePoint::SwiGluHeadEnd);
    }
#endif
    timer.Detail(FinePoint::NativeGmm1SyncBegin);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    if(!privateReturn)
#endif
    AscendC::SyncAll<false>();
    timer.Detail(FinePoint::NativeGmm1SyncEnd);
    timer.Mark(CyclePoint::Gmm1Sync);
    if(!localCols && !fixBands){
#ifdef __DAV_C310_VEC__
    const uint64_t first = overlapActivation ? headRows : 0;
    timer.Detail(FinePoint::ActivationBegin);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    if(dispatchWave && c.cores==28 && sizeof(Index)==4){
        SimdActivation::FourRows(reinterpret_cast<__gm__ bfloat16_t*>(scratch+l.y1)+first*2560,
            reinterpret_cast<__gm__ float*>(smooth),reinterpret_cast<__gm__ int8_t*>(scratch+l.a2)+first*1280,
            reinterpret_cast<__gm__ float*>(scratch+l.sa2)+first,rows-first,worker,workers);
    }else
#endif
    if(dispatchWave || (c.rotate==256 && c.world==16 && c.topk==8 && c.hidden==4096 && c.intermediate==1536 && c.experts==40 && (c.bs==448 || c.bs==512))) {
    SimdActivation::Run<false,true>(
        reinterpret_cast<__gm__ bfloat16_t*>(scratch+l.y1) + first*c.intermediate*2,
        reinterpret_cast<__gm__ int32_t*>(scratch+l.dot) + first*l.paddedH,
        reinterpret_cast<__gm__ float*>(smooth),reinterpret_cast<__gm__ float*>(s1),
        reinterpret_cast<__gm__ float*>(scratch+l.sa2) + first, expertIds + first,
        reinterpret_cast<__gm__ int8_t*>(scratch+l.a2) + first*l.paddedI,
        reinterpret_cast<__gm__ float*>(scratch+l.sa2) + first,
        rows-first,c.intermediate,uint32_t(l.paddedI),uint32_t(l.paddedH),worker,workers);
    } else if(c.bs<=10 && c.world==16 && c.topk==8 && c.hidden==3840 && c.intermediate==1280 && c.experts==24) {
    SimdActivation::Run(
        reinterpret_cast<__gm__ bfloat16_t*>(scratch+l.y1) + first*c.intermediate*2,
        reinterpret_cast<__gm__ int32_t*>(scratch+l.dot) + first*l.paddedH,
        reinterpret_cast<__gm__ float*>(smooth),reinterpret_cast<__gm__ float*>(s1),
        reinterpret_cast<__gm__ float*>(scratch+l.sa2) + first, expertIds + first,
        reinterpret_cast<__gm__ int8_t*>(scratch+l.a2) + first*l.paddedI,
        reinterpret_cast<__gm__ float*>(scratch+l.sa2) + first,
        rows-first,c.intermediate,uint32_t(l.paddedI),uint32_t(l.paddedH),worker,workers);
    } else if(c.bs<=10 && c.world==16 && c.topk==8 && c.hidden==4096 && c.intermediate==1536 && c.experts==40) {
    SimdActivation::Run(
        reinterpret_cast<__gm__ bfloat16_t*>(scratch+l.y1) + first*c.intermediate*2,
        reinterpret_cast<__gm__ int32_t*>(scratch+l.dot) + first*l.paddedH,
        reinterpret_cast<__gm__ float*>(smooth),reinterpret_cast<__gm__ float*>(s1),
        reinterpret_cast<__gm__ float*>(scratch+l.sa2) + first, expertIds + first,
        reinterpret_cast<__gm__ int8_t*>(scratch+l.a2) + first*l.paddedI,
        reinterpret_cast<__gm__ float*>(scratch+l.sa2) + first,
        rows-first,c.intermediate,uint32_t(l.paddedI),uint32_t(l.paddedH),worker,workers);
    } else {
    if (wave && c.intermediate==1280) SimdActivation::Run<true>(
        reinterpret_cast<__gm__ bfloat16_t*>(scratch+l.y1) + first*c.intermediate*2,
        reinterpret_cast<__gm__ int32_t*>(scratch+l.dot) + first*l.paddedH,
        reinterpret_cast<__gm__ float*>(smooth),reinterpret_cast<__gm__ float*>(s1),
        reinterpret_cast<__gm__ float*>(scratch+l.sa2) + first, expertIds + first,
        reinterpret_cast<__gm__ int8_t*>(scratch+l.a2) + first*l.paddedI,
        reinterpret_cast<__gm__ float*>(scratch+l.sa2) + first,
        rows-first,c.intermediate,uint32_t(l.paddedI),uint32_t(l.paddedH),worker,workers);
    else if (wave && c.intermediate==1536) SimdActivation::Run<true>(
        reinterpret_cast<__gm__ bfloat16_t*>(scratch+l.y1) + first*c.intermediate*2,
        reinterpret_cast<__gm__ int32_t*>(scratch+l.dot) + first*l.paddedH,
        reinterpret_cast<__gm__ float*>(smooth),reinterpret_cast<__gm__ float*>(s1),
        reinterpret_cast<__gm__ float*>(scratch+l.sa2) + first, expertIds + first,
        reinterpret_cast<__gm__ int8_t*>(scratch+l.a2) + first*l.paddedI,
        reinterpret_cast<__gm__ float*>(scratch+l.sa2) + first,
        rows-first,c.intermediate,uint32_t(l.paddedI),uint32_t(l.paddedH),worker,workers);
    else Simt::VF_CALL<Quant<true>>(Simt::Dim3{threads},
        reinterpret_cast<__gm__ bfloat16_t*>(scratch+l.y1) + first*c.intermediate*2,
        reinterpret_cast<__gm__ int32_t*>(scratch+l.dot) + first*l.paddedH,
        reinterpret_cast<__gm__ float*>(smooth),reinterpret_cast<__gm__ float*>(s1),
        reinterpret_cast<__gm__ float*>(scratch+l.sa2) + first, expertIds + first,
        reinterpret_cast<__gm__ int8_t*>(scratch+l.a2) + first*l.paddedI,
        reinterpret_cast<__gm__ float*>(scratch+l.sa2) + first,
        rows-first,c.intermediate,uint32_t(l.paddedI),uint32_t(l.paddedH),worker,workers);
    }
    timer.Detail(FinePoint::ActivationEnd);
    timer.Mark(CyclePoint::SwiGluQuant);
#endif
    timer.Detail(FinePoint::NativeActivationSyncBegin);
    AscendC::SyncAll<false>();
    timer.Detail(FinePoint::NativeActivationSyncEnd);
    timer.Mark(CyclePoint::SwiGluSync);
    }
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    if(fixBands){
#ifdef __DAV_C310_VEC__
        timer.Mark(CyclePoint::SwiGluQuant);
#endif
        timer.Mark(CyclePoint::SwiGluSync);
    }
#endif
    if(localCols)Gmm::Run<false,false,true>(reinterpret_cast<__gm__ int8_t*>(scratch+l.a2),w2,meta2,starts,reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),c,l,timer,nullptr,0,0,0,0,scratch+l.y1,smooth,scratch+l.sa2,scratch+l.sc);
    else if (histogram && c.bs == 1)
        Gmm::Run<true>(reinterpret_cast<__gm__ int8_t*>(scratch+l.a2),w2,meta2,starts,
                       reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),c,l,timer,expertIds,rows);
    else if (wave) Gmm::Run<false,true>(reinterpret_cast<__gm__ int8_t*>(scratch+l.a2),w2,meta2,starts,
             reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),c,l,timer);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    else if(privateReturn){
#ifdef __DAV_C310_VEC__
        // Four visits amortize the independent outgoing banks only when this AIV has a complete pair for each.
        if(visitTiles?twelveAdvance==0:headAdvance/workers<8){
            Gmm::Run<false,false,false,false,true>((__gm__ int8_t*)(scratch+l.a2),w2,meta2,starts,(__gm__ int32_t*)(scratch+l.dot),c,l,timer);
        }else{
        static_assert(2*(Gmm::inputBytes+Gmm::halfBytes)==98*1024);
        for(uint32_t z=0;z<2;++z)AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(6+z);
        auto slice=[&](uint32_t k) __aicore__ {
            uint32_t channelCache=~0U;
            if(visitTiles){
                if(sliced+2>twelveAdvance/workers)return;
                const uint32_t needed=sliced+2<=headAdvance/workers?1U:2U;
                if(readyPrefix<needed){
                    auto* marks=(__gm__ uint32_t*)(scratch+l.sc)+14*16;
                    for(uint32_t i=0;i<28;++i)if(AscendC::ReadGmBypassDCache(marks+i*16)<needed)return;
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();readyPrefix=needed;
                }
                const auto t=timer.RouteClock();ActiveRows::SendTwoReleased<true>(peers,scratch,WaveFix::Residual(scratch,l),c,l,sliced,channelCache);
                if constexpr(Trace)Fence<AscendC::HardEvent::MTE3_S>();
                timer.RouteSpan(t,static_cast<RouteStage>(37),k-4,2);sliced+=2;return;
            }
            const uint32_t available=headAdvance/workers;
            if(sliced+2<=available){
                if(!sliced){asc_sync_intra_wait(PIPE_MTE2,12);Fence<AscendC::HardEvent::MTE2_S>();}
                const auto t=timer.RouteClock();ActiveRows::SendTwoReleased<false>(peers,scratch,s1,c,l,sliced,channelCache);
                if constexpr(Trace)Fence<AscendC::HardEvent::MTE3_S>();timer.RouteSpan(t,static_cast<RouteStage>(32+k),worker,2);sliced+=2;
            }else{const auto t=timer.RouteClock();timer.RouteSpan(t,static_cast<RouteStage>(32+k),worker,0);}
        };
        Gmm::Run<false,false,false,false,true>((__gm__ int8_t*)(scratch+l.a2),w2,meta2,starts,(__gm__ int32_t*)(scratch+l.dot),c,l,timer,
            nullptr,0,0,0,0,nullptr,nullptr,nullptr,nullptr,slice);
        for(uint32_t z=0;z<2;++z)AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(6+z);
        }
#else
        Gmm::Run<false,false,false,false,true>((__gm__ int8_t*)(scratch+l.a2),w2,meta2,starts,(__gm__ int32_t*)(scratch+l.dot),c,l,timer);
#endif
    }
#endif
    else Gmm::Run(reinterpret_cast<__gm__ int8_t*>(scratch+l.a2),w2,meta2,starts,
             reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),c,l,timer);
#if defined(DEEPEP_LIQUID_PRIVATE_ROWS) && defined(__DAV_C310_CUBE__)
    // Only Cubes produce dot. Retire all their final stores, independently of
    // other AIVs' private bookkeeping or outstanding, already-eligible sends.
    if(privateReturn){asc_sync_inter_arrive(PIPE_FIX,13);asc_sync_inter_wait(PIPE_FIX,13);
        asc_sync_intra_arrive(PIPE_FIX,Gmm::PeerFlag(0,13));asc_sync_intra_arrive(PIPE_FIX,Gmm::PeerFlag(1,13));}
#endif
    timer.Mark(CyclePoint::Gmm2);
#ifdef __DAV_C310_VEC__
    if(privateReturn){
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        // Multi-hit descriptors can refer to other experts. Their final scales are needed only here.
        if(worker<rows){
            auto* released=(__gm__ uint32_t*)(scratch+l.sc);
            for(uint32_t group=0;group<7;++group)
                while(AscendC::ReadGmBypassDCache(released+(7+group)*16)<8U){}
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
#endif
        PrivateReturn::Bind(scratch,c,l,rows,worker,workers);
    }
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    if(visitTiles)headAdvance=readyPrefix==2?twelveAdvance:(readyPrefix==1?headAdvance:0U);
    if(privateReturn && !sliced && !visitTiles){
        asc_sync_intra_wait(PIPE_MTE2,12);Fence<AscendC::HardEvent::MTE2_S>();

    }
#endif
#endif
    timer.Detail(FinePoint::NativeGmm2SyncBegin);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    if(!privateReturn)
#endif
    AscendC::SyncAll<false>();
    timer.Detail(FinePoint::NativeGmm2SyncEnd);
    timer.Mark(CyclePoint::Gmm2Sync);
#ifdef __DAV_C310_VEC__
    // Finish128 already emitted this inverse directory before PrefixSync.
#ifdef DEEPEP_LIQUID_LOCAL_A2
    if(!localCols)
#endif
    if(!privateReturn && !(local128 && c.hidden==3840 && c.rotate==256)) {
        timer.Detail(FinePoint::InverseRowsBegin);
        Simt::VF_CALL<InverseRows>(Simt::Dim3{threads},identities,
            reinterpret_cast<__gm__ int32_t*>(scratch+l.rowMap),rows,worker,workers);
        timer.Detail(FinePoint::InverseRowsEnd);
        timer.Detail(FinePoint::InverseRowsSyncBegin);
        AscendC::SyncAll<true>();
        timer.Detail(FinePoint::InverseRowsSyncEnd);
    }
    timer.Detail(FinePoint::PeerCombineBegin);
    const bool simdPeer=c.world==16 && c.topk==8 && c.hidden==3840 && c.intermediate==1280 && c.experts==24;
    const bool scene2Peer=c.rotate==256 && c.world==16 && c.topk==8 && c.hidden==4096 && c.intermediate==1536 && c.experts==40 && (c.bs==448 || c.bs==512);
    if(returnLead){
        auto clock=timer.RouteClock();ReturnLead::Finish(nextReturn,peers,scratch,s1,c,l,worker,workers);
        if constexpr(Trace)if(worker<c.world)timer.RouteSpan(clock,static_cast<RouteStage>(29),worker,(nextReturn.tag & ReturnLead::pairFlag)?2:nextReturn.tag!=0);
    }
    else if(activeRows && scene2Peer)ActiveRows::Combine<true>(peers,scratch,s1,c,l,rows,worker,workers);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    else if(privateReturn){

        bool allReady=false;const auto t=timer.RouteClock();
        auto waitTail=[&](uint32_t row) __aicore__ {
            if(!allReady && row>=worker+headAdvance){
                if constexpr(Trace){Fence<AscendC::HardEvent::MTE3_S>();timer.RouteSpan(t,static_cast<RouteStage>(31),worker,headAdvance/workers-sliced);}
                asc_sync_intra_wait(PIPE_MTE2,13);Fence<AscendC::HardEvent::MTE2_S>();allReady=true;
            }
        };
        if(visitTiles)ActiveRows::Combine<false,true,true>(peers,scratch,WaveFix::Residual(scratch,l),c,l,rows,worker+sliced*workers,workers,waitTail);
        else ActiveRows::Combine<false,true,false>(peers,scratch,s1,c,l,rows,worker+sliced*workers,workers,waitTail);
        waitTail(~0U); // Even all-early and zero-row writers must retire the final credit.
    }
#endif
    else if(activeRows)ActiveRows::Combine(peers,scratch,s1,c,l,rows,worker,workers);
#ifdef DEEPEP_LIQUID_LOCAL_A2
    else if(localCols)SimdPeer::Combine<true,true,false,true>(peers,(__gm__ int32_t*)routeTable,
        (__gm__ int32_t*)(scratch+l.rowMap),(__gm__ int32_t*)(scratch+l.dot),(__gm__ float*)s1,(__gm__ float*)(scratch+l.sa2),c,l,worker,workers);
#endif
    else if(c.rotate==256 && simdPeer && (c.bs==10 || c.bs==448 || c.bs==512)) SimdPeer::Combine<true,true>(peers,
        reinterpret_cast<__gm__ int32_t*>(scratch+l.routeTable),
        reinterpret_cast<__gm__ int32_t*>(scratch+l.rowMap),
        reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),
        reinterpret_cast<__gm__ float*>(s1),reinterpret_cast<__gm__ float*>(scratch+l.sa2),
        c,l,worker,workers);
    else if(simdPeer && (c.bs==448 || c.bs==512)) SimdPeer::Combine<true>(peers,
        reinterpret_cast<__gm__ int32_t*>(scratch+l.routeTable),
        reinterpret_cast<__gm__ int32_t*>(scratch+l.rowMap),
        reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),
        reinterpret_cast<__gm__ float*>(s1),reinterpret_cast<__gm__ float*>(scratch+l.sa2),
        c,l,worker,workers);
    else if(scene2Peer) SimdPeer::Combine<false,false,true>(peers,
        reinterpret_cast<__gm__ int32_t*>(scratch+l.routeTable),
        reinterpret_cast<__gm__ int32_t*>(scratch+l.rowMap),
        reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),
        reinterpret_cast<__gm__ float*>(s1),reinterpret_cast<__gm__ float*>(scratch+l.sa2),
        c,l,worker,workers);
    else if(simdPeer) SimdPeer::Combine(peers,
        reinterpret_cast<__gm__ int32_t*>(scratch+l.routeTable),
        reinterpret_cast<__gm__ int32_t*>(scratch+l.rowMap),
        reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),
        reinterpret_cast<__gm__ float*>(s1),reinterpret_cast<__gm__ float*>(scratch+l.sa2),
        c,l,worker,workers);
    else Simt::VF_CALL<PeerCombine>(Simt::Dim3{threads},peers,
        reinterpret_cast<__gm__ int32_t*>(scratch+l.routeTable),
        reinterpret_cast<__gm__ int32_t*>(scratch+l.rowMap),
        reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),
        reinterpret_cast<__gm__ float*>(s1),reinterpret_cast<__gm__ float*>(scratch+l.sa2),
        reinterpret_cast<__gm__ float*>(scratch+l.peerValues),c,l,worker,workers);
    timer.Detail(FinePoint::PeerCombineEnd);
    timer.Mark(CyclePoint::ReturnQuant);
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
    if(returnLead)RankBarrier<Trace,true,true>(peers,c,timer);
    else RankBarrier<Trace,true>(peers,c,timer);
#else
    RankBarrier<Trace,true>(peers,c,timer);
#endif
    timer.Mark(CyclePoint::ReturnRankSync);
    timer.Detail(FinePoint::PeerFoldBegin);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    if(privateReturn && c.capacity<=65535U)SimdPeer::FoldNextToken<true>(wire,reinterpret_cast<__gm__ bfloat16_t*>(y),c,l,worker,workers);
    else
#endif
#ifdef DEEPEP_LIQUID_LOCAL_A2
    if(localCols)SimdPeer::Fold<false,true>(wire,(__gm__ bfloat16_t*)y,c,l,worker,workers);
    else
#endif
    if(scene2Peer) SimdPeer::Fold<true>(wire,reinterpret_cast<__gm__ bfloat16_t*>(y),c,l,worker,workers);
    else if(simdPeer) SimdPeer::Fold(wire,reinterpret_cast<__gm__ bfloat16_t*>(y),c,l,worker,workers);
    else Simt::VF_CALL<PeerFold>(Simt::Dim3{threads},wire,reinterpret_cast<__gm__ bfloat16_t*>(y),c,l,worker,workers);
    timer.Detail(FinePoint::PeerFoldEnd);
    timer.Mark(CyclePoint::Reduce);
    // ReturnRankSync retires all remote gathers and return writes. A following
    // launch cannot overwrite returned packets before its InputRankSync, which
    // also acknowledges completion of this rank's previous local Reduce.
    // The joint SyncAll below still retires the local output before kernel exit.
    if constexpr (Trace) Fence<AscendC::HardEvent::V_S>();
    timer.Mark(CyclePoint::FinalRankSync);
#endif
    timer.Detail(FinePoint::FinalJointBegin);
    AscendC::SyncAll<false>();
    timer.Detail(FinePoint::FinalJointEnd);
    timer.Mark(CyclePoint::End);
#endif
}
}  // namespace MegaMoeLiquid

extern "C" void mega_moe_liquid_kernel_do(
    uint32_t blocks, void* stream, uint8_t* peers, uint8_t* scratch, uint8_t* x, uint8_t* xScale, uint8_t* ids,
    uint8_t* probabilities, uint8_t* w1, uint8_t* sf1, uint8_t* w2, uint8_t* meta2,
    uint8_t* s1, uint8_t* smooth, uint8_t* y, uint8_t* stats, uint8_t* cycles,
    bool ids64, MegaMoeLiquid::Config config) {
    // SIMT VF shared loads/stores use the launch-time dynamic UB bound.
    // The largest touched interval (four return banks) ends at byte 163,968.
    const bool target=config.world==16 && config.topk==8 &&
        ((config.hidden==3840 && config.intermediate==1280 && config.experts==24) ||
         (config.hidden==4096 && config.intermediate==1536 && config.experts==40));
#ifdef DEEPEP_LIQUID_LOCAL_A2
    const uint32_t dynamicUB=target && (((config.bs==1 || (config.bs==10 && !ids64 && config.cores==28 && config.rotate==256)) && config.hidden==3840) || (config.bs>=448 && config.bs<=512 && !ids64)) ? 168U*1024 : 0U;
#else
    const uint32_t dynamicUB=target && ((config.bs==1 && config.hidden==3840) || (config.bs>=448 && config.bs<=512 && !ids64)) ? 168U*1024 : 0U;
#endif
#define LIQUID_LAUNCH(Index, Trace) \
    MegaMoeLiquid::mega_moe_mxfp4_liquid<Index, Trace><<<blocks,dynamicUB,stream>>>( \
        peers,scratch,x,xScale,ids,probabilities,w1,sf1,w2,meta2,s1,smooth,y,stats,cycles,config)
    if (ids64) {
        if (cycles) LIQUID_LAUNCH(int64_t, true);
        else LIQUID_LAUNCH(int64_t, false);
    } else {
        if (cycles) LIQUID_LAUNCH(int32_t, true);
        else LIQUID_LAUNCH(int32_t, false);
    }
#undef LIQUID_LAUNCH
}
