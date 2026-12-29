#pragma once
#include <kernel_operator.h>
#include "layout.hpp"
#include "cycle_trace.hpp"

namespace MegaMoeLiquid::SimdRouteCount {
#ifdef __DAV_C310_VEC__
using namespace AscendC;
using namespace AscendC::Reg;
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
// Lane e owns expert e, so the 24 active lanes read each source's
// histogram contiguously. One warp sums all sources before scanning experts.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void Prefix24(__ubuf__ const uint16_t* bins,
    __gm__ int32_t* partialStarts,__gm__ int32_t* counts,__gm__ int32_t* starts,__gm__ int32_t* stats){
    const uint32_t e=Simt::GetThreadIdx<0>();uint32_t n=0;
#pragma unroll
    for(uint32_t source=0;source<16;++source)n+=uint32_t(bins[source*32+e]);
    const uint32_t ragged=Simt::WarpBallotSync(e<24 && (!n || n>256));
    if(!e)starts[25]=!ragged; // Exactly one FC2 M tile per local expert.
    uint32_t sum=e<24?n:0;
#pragma unroll
    for(uint32_t d=1;d<32;d*=2){uint32_t p=Simt::WarpShflSync(sum,e>=d?e-d:0);if(e>=d)sum+=p;}
    if(e<24){uint32_t base=sum-n;starts[e]=base;counts[e]=n;if(stats)stats[e]+=n;
        if(e==23)starts[24]=sum;
#pragma unroll
        for(uint32_t source=0;source<16;++source){partialStarts[e*16+source]=base;base+=uint32_t(bins[source*32+e]);}
    }
    Simt::ThreadFence();
}
__aicore__ inline void BuildPrefix(__gm__ int32_t* parts,__gm__ int32_t* offsets,
    __gm__ int32_t* counts,__gm__ int32_t* starts,__gm__ int32_t* stats){
    LocalTensor<uint16_t> bins(TPosition::VECCALC,16*1024,16*32);
    GlobalTensor<uint16_t> src;src.SetGlobalBuffer((__gm__ uint16_t*)parts);DataCopy(bins,src,16*32);
    SetFlag<HardEvent::MTE2_V>(3);WaitFlag<HardEvent::MTE2_V>(3);
    Simt::VF_CALL<Prefix24>(Simt::Dim3{32},(__ubuf__ uint16_t*)bins.GetPhyAddr(),offsets,counts,starts,stats);
}
#endif
#ifdef DEEPEP_LIQUID_LOCAL_A2
// Lane e owns expert e, so the 24 active lanes read each chunk's
// histogram contiguously. One warp sums the five bins before scanning experts.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void FivePrefix(__ubuf__ const uint16_t* bins,
    __gm__ int32_t* partialStarts,__gm__ int32_t* counts,__gm__ int32_t* starts,__gm__ int32_t* stats){
    const uint32_t e=Simt::GetThreadIdx<0>();uint32_t n=0;
#pragma unroll
    for(uint32_t source=0;source<5;++source)n+=uint32_t(bins[source*32+e]);
    uint32_t sum=e<24?n:0;
#pragma unroll
    for(uint32_t d=1;d<32;d*=2){uint32_t p=Simt::WarpShflSync(sum,e>=d?e-d:0);if(e>=d)sum+=p;}
    if(e<24){uint32_t base=sum-n;starts[e]=base;counts[e]=n;if(stats)stats[e]+=n;
        if(e==23)starts[24]=sum;
#pragma unroll
        for(uint32_t source=0;source<5;++source){partialStarts[e*5+source]=base;base+=uint32_t(bins[source*32+e]);}
    }
    Simt::ThreadFence();
}
__aicore__ inline void BuildFive(__gm__ int32_t* parts,__gm__ int32_t* offsets,
    __gm__ int32_t* counts,__gm__ int32_t* starts,__gm__ int32_t* stats){
    LocalTensor<uint16_t> bins(TPosition::VECCALC,16*1024,5*32);
    GlobalTensor<uint16_t> src;src.SetGlobalBuffer((__gm__ uint16_t*)parts);DataCopy(bins,src,5*32);
    SetFlag<HardEvent::MTE2_V>(3);WaitFlag<HardEvent::MTE2_V>(3);
    Simt::VF_CALL<FivePrefix>(Simt::Dim3{32},(__ubuf__ uint16_t*)bins.GetPhyAddr(),offsets,counts,starts,stats);
}
#endif
// B32 comparisons enable the low byte of each valid U32 lane. BIN0 contains
// all 24/40 local experts; a remote or masked ID never participates.
__simd_vf__ inline void Histogram(__ubuf__ uint32_t* ids,__ubuf__ uint16_t* counts,
    uint32_t items,uint32_t first,uint32_t experts,__ubuf__ uint32_t* packed){
    RegTensor<uint32_t> id,local; RegTensor<uint16_t> freq;
    Duplicate(freq,uint16_t(0));
    UnalignRegForStore tail; ClearSpr<AscendC::SpecialPurposeReg::AR>();
    RegTensor<int32_t> positions; RegTensor<uint32_t> key,kept;
    auto* dst=packed;
    for(uint32_t off=0;off<items;off+=64){
        uint32_t remaining=items-off;
        auto active=UpdateMask<uint32_t>(remaining);
        LoadAlign(id,ids+off);
        Adds(local,id,0U-first,active);
        MaskReg owned; Compares<uint32_t,CMPMODE::LT>(owned,local,experts,active);
        Histograms<uint8_t,uint16_t,HistogramsBinType::BIN0,HistogramsType::FREQUENCY>(
            freq,reinterpret_cast<RegTensor<uint8_t>&>(local),owned);
        Arange(positions,int32_t(off));
        Muls(key,reinterpret_cast<RegTensor<uint32_t>&>(positions),64U,active); Add(key,key,local,active);
        AscendC::Reg::GatherMask<uint32_t,AscendC::Reg::GatherMaskMode::STORE_REG>(kept,key,owned);
        StoreUnAlign(dst,kept,tail);
    }
    auto full=CreateMask<uint16_t,MaskPattern::ALL>();
    StoreUnAlignPost(dst,tail);
    StoreAlign(counts,freq,full);
    RegTensor<uint32_t> sum; Reduce<ReduceType::SUM>(sum,freq,full);
    auto one=CreateMask<uint32_t,MaskPattern::VL1>(); StoreAlign(reinterpret_cast<__ubuf__ uint32_t*>(counts+128),sum,one);
}
#ifdef DEEPEP_LIQUID_LOCAL_A2
// Each of five AIVs keeps the keys it already selected. The joint prefix barrier
// publishes the 24x5 row bases; it does not reuse these private UB addresses.
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void MapFive(__ubuf__ const uint32_t* keys,uint32_t valid,
    __gm__ const int32_t* offsets,__gm__ int32_t* ids,__gm__ int32_t* expertIds,__gm__ int32_t* inverse,uint32_t cap,uint32_t chunk){
    const uint32_t t=Simt::GetThreadIdx<0>(),lane=t%32;
    for(uint32_t e=t/32;e<24;e+=8){
        const uint32_t base=offsets[e*5+chunk];uint32_t seen=0;
        for(uint32_t i=0;i<valid;i+=32){const uint32_t k=i+lane<valid?keys[i+lane]:63U;const bool hit=(k&63U)==e;
            const uint32_t mask=Simt::WarpBallotSync(hit);
            if(hit){const uint32_t job=chunk*256+(k>>6),id=job/80*cap*8+job%80,row=base+seen+Simt::Popc(mask&((1U<<lane)-1));
                ids[row]=id;expertIds[row]=e;inverse[id]=row;}
            seen+=Simt::Popc(mask);
        }
    }
    Simt::ThreadFence();
}
__aicore__ inline void UseFive(GM_ADDR scratch,const Config& c,const Layout& l,uint32_t chunk){
    LocalTensor<uint32_t> keys(TPosition::VECCALC,33792,256),bins(TPosition::VECCALC,32768,72);
    Simt::VF_CALL<MapFive>(Simt::Dim3{256},(__ubuf__ const uint32_t*)keys.GetPhyAddr(),bins.GetValue(64),
        (__gm__ int32_t*)(scratch+l.partialStarts),(__gm__ int32_t*)(scratch+l.identities),(__gm__ int32_t*)(scratch+l.expertIds),
        (__gm__ int32_t*)(scratch+l.rowMap),c.capacity,chunk);
}
#endif
template<class Timer>
__aicore__ inline void Chunk(GM_ADDR source,GM_ADDR scratch,const Config& c,const Layout& l,
    uint32_t chunk,uint32_t items,const Timer& timer
#ifdef DEEPEP_LIQUID_LOCAL_A2
    ,bool privateKeys=false
#endif
    ){
    LocalTensor<uint32_t> ids(TPosition::VECCALC,16384,4096);
    LocalTensor<uint16_t> bins(TPosition::VECCALC,32768,144);
    LocalTensor<uint32_t> kept(TPosition::VECCALC,33792,4096);
    GlobalTensor<uint32_t> from;from.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(source));
    GlobalTensor<uint16_t> to;to.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(scratch+l.partialCounts));
    auto t=timer.RouteClock();
    DataCopyPad(ids,from,DataCopyExtParams{1U,items*4,0U,0U,0U},DataCopyPadExtParams<uint32_t>{false,0,0,0});
    SetFlag<HardEvent::MTE2_V>(0);WaitFlag<HardEvent::MTE2_V>(0);
    timer.RouteSpan(t,RouteStage::LoadIds,chunk,items);
    t=timer.RouteClock();
    Histogram(reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint16_t*>(bins.GetPhyAddr()),items,c.rank*c.experts,c.experts,reinterpret_cast<__ubuf__ uint32_t*>(kept.GetPhyAddr()));
    SetFlag<HardEvent::V_MTE3>(0);WaitFlag<HardEvent::V_MTE3>(0);
    timer.RouteSpan(t,RouteStage::Histogram,chunk,items);
    t=timer.RouteClock();
    const uint32_t pitch=(c.experts+15)/16*16;
    DataCopy(to[chunk*pitch],bins,pitch);
    SetFlag<HardEvent::V_S>(0);WaitFlag<HardEvent::V_S>(0);
    const uint32_t valid=bins.ReinterpretCast<uint32_t>().GetValue(64);
    // SIMT activation can read y1 at every BS. Keep route keys out of its cache lines.
    // Gather overwrites a1 after the map fence; Cube DMA consumes the new bytes.
#ifdef DEEPEP_LIQUID_LOCAL_A2
    if(privateKeys){
        SetFlag<HardEvent::MTE3_S>(0);WaitFlag<HardEvent::MTE3_S>(0);return;
    }
#endif
    const uint64_t packed = l.a1;
    auto* head=reinterpret_cast<__gm__ uint32_t*>(scratch+packed)+chunk*4112;
    WriteGmBypassDCache(head,valid);
    if(valid){
        GlobalTensor<uint32_t> keys;keys.SetGlobalBuffer(head+16);
        DataCopyPad(keys,kept,DataCopyExtParams{1U,valid*4,0U,0U,0U});
    }
    SetFlag<HardEvent::MTE3_S>(0);WaitFlag<HardEvent::MTE3_S>(0);
    timer.RouteSpan(t,RouteStage::StoreChunk,chunk,valid);
}
template<class Timer>
__aicore__ inline void Run(GM_ADDR routeTable,GM_ADDR scratch,const Config& c,const Layout& l,
                          uint32_t chunks,uint32_t worker,uint32_t workers,const Timer& timer
#ifdef DEEPEP_LIQUID_LOCAL_A2
    ,bool privateKeys=false
#endif
    ){
    const uint32_t total=c.world*c.bs*c.topk,span=((total+31)/32+chunks-1)/chunks*32;
    for(uint32_t j=worker;j<chunks;j+=workers){
        const uint32_t start=j*span;
        Chunk(routeTable+uint64_t(start)*4,scratch,c,l,j,total-start<span?total-start:span,timer
#ifdef DEEPEP_LIQUID_LOCAL_A2
            ,privateKeys
#endif
            );
    }
}
#endif
}
