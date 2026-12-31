#pragma once
#include "peer_simd.hpp"
namespace MegaMoeLiquid::ReturnLead {
#ifdef __DAV_C310_VEC__
using namespace AscendC;
constexpr uint32_t stash=112U*1024;
constexpr uint32_t late=~0U;
constexpr uint32_t pairFlag=1U<<31, secondChannel=128U*1024;
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
constexpr uint32_t thirdFlag=1U<<30, thirdChannel=144U*1024;
static_assert(stash+3840*4<=secondChannel && secondChannel+3840*4<=thirdChannel && thirdChannel+3840*4<=168U*1024);
struct Plan { uint32_t tag; float probability; float probability2; float probability3; }; // 0: empty already sent; row+1: single; late: regular path.
#else
static_assert(stash+3840*4<=secondChannel && secondChannel+3840*4<=168U*1024);
struct Plan { uint32_t tag; float probability; float probability2; }; // 0: empty already sent; row+1: single; late: regular path.
#endif
__aicore__ inline Plan Prepare(__gm__ uint64_t* peers,GM_ADDR scratch,GM_ADDR channel,const Config& c,const Layout& l,uint32_t worker){
    if(worker>=c.world)return {0,0.0f};
    auto* routes=reinterpret_cast<__gm__ int32_t*>(scratch+l.routeTable)+worker*8;
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
    uint32_t slot=8,expert=0,second=8,expert2=0,third=8,expert3=0;
#else
    uint32_t slot=8,expert=0,second=8,expert2=0;
#endif
    for(uint32_t s=0;s<8;++s){const uint32_t e=uint32_t(ReadGmBypassDCache(routes+s))-c.rank*24;
        if(e>=24)continue;
        if(slot==8){slot=s;expert=e;}
        else if(second==8){second=s;expert2=e;}
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
        else if(third==8){third=s;expert3=e;}
#endif
        else return {late,0.0f,0.0f};
    }
    if(slot==8){
        // InputRankSync already protects the previous Fold; this (rank,source,token) has exactly one writer.
        LocalTensor<int8_t> zero(TPosition::VECCALC,stash,4096);
        SimdPeer::ZeroPacket(reinterpret_cast<__ubuf__ int32_t*>(zero.GetPhyAddr()),(l.returnStride+255)/256);
        SimdPeer::Fence<HardEvent::V_MTE3>();GlobalTensor<int8_t> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(peers[worker]+l.returned+uint64_t(c.rank)*c.capacity*l.returnStride));
        DataCopy(dst,zero,uint32_t(l.returnStride));SimdPeer::Fence<HardEvent::MTE3_S>();return {0,0.0f};
    }
    // Strict comparison preserves slot order for repeated expert IDs.
    if(second!=8 && expert2<expert){const uint32_t tmp=expert;expert=expert2;expert2=tmp;const uint32_t t=slot;slot=second;second=t;}
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
    if(third!=8 && expert3<expert2){
        const uint32_t e=expert2,s=second;expert2=expert3;second=third;expert3=e;third=s;
        if(expert2<expert){const uint32_t e0=expert,s0=slot;expert=expert2;slot=second;expert2=e0;second=s0;}
    }
#endif
    const uint32_t r=ReadGmBypassDCache(reinterpret_cast<__gm__ int32_t*>(scratch+l.rowMap)+worker*c.capacity*8+slot);
    LocalTensor<float> chan(TPosition::VECCALC,stash,3840);GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(channel));
    DataCopy(chan,gm[uint64_t(expert)*l.paddedH],3840);
    if(second!=8){
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
        LocalTensor<float> ch2(TPosition::VECCALC,secondChannel,3840);DataCopy(ch2,gm[uint64_t(expert2)*l.paddedH],3840);
        if(third!=8){LocalTensor<float> ch3(TPosition::VECCALC,thirdChannel,3840);DataCopy(ch3,gm[uint64_t(expert3)*l.paddedH],3840);}
        SimdPeer::Fence<HardEvent::MTE2_S>();
#else
        LocalTensor<float> ch2(TPosition::VECCALC,secondChannel,3840);DataCopy(ch2,gm[uint64_t(expert2)*l.paddedH],3840);SimdPeer::Fence<HardEvent::MTE2_S>();
#endif
        const uint32_t r2=ReadGmBypassDCache(reinterpret_cast<__gm__ int32_t*>(scratch+l.rowMap)+worker*c.capacity*8+second);
        auto* prob=reinterpret_cast<__gm__ float*>(peers[worker]+l.probabilities);
        // BS1/EP16/TopK8 has at most 128 local rows even if all slots land here.
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
        if(third!=8){const uint32_t r3=ReadGmBypassDCache(reinterpret_cast<__gm__ int32_t*>(scratch+l.rowMap)+worker*c.capacity*8+third);
            return {pairFlag|thirdFlag|r|(r2<<8)|(r3<<16),SimdPeer::ReadFloat(prob+slot),SimdPeer::ReadFloat(prob+second),SimdPeer::ReadFloat(prob+third)};}
#endif
        return {pairFlag | r | (r2<<8),SimdPeer::ReadFloat(prob+slot),SimdPeer::ReadFloat(prob+second)};
    }
    SimdPeer::Fence<HardEvent::MTE2_S>();
    return {r+1,SimdPeer::ReadFloat(reinterpret_cast<__gm__ float*>(peers[worker]+l.probabilities)+slot)};
}
__aicore__ inline void Finish(Plan plan,__gm__ uint64_t* peers,GM_ADDR scratch,GM_ADDR channel,const Config& c,const Layout& l,uint32_t worker,uint32_t workers){
    if(plan.tag==0)return;
    auto* dot=reinterpret_cast<__gm__ int32_t*>(scratch+l.dot);auto* sa=reinterpret_cast<__gm__ float*>(scratch+l.sa2);
    if(plan.tag==late){SimdPeer::Combine(peers,reinterpret_cast<__gm__ int32_t*>(scratch+l.routeTable),reinterpret_cast<__gm__ int32_t*>(scratch+l.rowMap),dot,reinterpret_cast<__gm__ float*>(channel),sa,c,l,worker,workers);return;}
    const bool two=(plan.tag & pairFlag)!=0;const uint32_t row=two?(plan.tag&255U):plan.tag-1;LocalTensor<int32_t> dots(TPosition::VECCALC,16384,3840);
    LocalTensor<float> chan(TPosition::VECCALC,stash,3840),sum(TPosition::VECCALC,49152,3840);
    LocalTensor<int8_t> packet(TPosition::VECCALC,65536,4096);GlobalTensor<int32_t> gd;gd.SetGlobalBuffer(dot);
    const float scale=SimdPeer::ReadFloat(sa+row);DataCopy(dots,gd[uint64_t(row)*l.paddedH],3840);SimdPeer::Fence<HardEvent::MTE2_V>();
    auto* values=reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
    if(!two){
        SimdPeer::Single(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),reinterpret_cast<__ubuf__ float*>(chan.GetPhyAddr()),values,
            reinterpret_cast<__ubuf__ int8_t*>(packet.GetPhyAddr()),reinterpret_cast<__ubuf__ float*>(packet.GetPhyAddr()+3840),scale,plan.probability,60);
    }else{
#endif
    SimdPeer::Accumulate(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),reinterpret_cast<__ubuf__ float*>(chan.GetPhyAddr()),values,scale,plan.probability,60,true);
    if(two){
        SimdPeer::Fence<HardEvent::V_MTE2>();const uint32_t r2=(plan.tag>>8)&255U;const float scale2=SimdPeer::ReadFloat(sa+r2);
        LocalTensor<float> ch2(TPosition::VECCALC,secondChannel,3840);DataCopy(dots,gd[uint64_t(r2)*l.paddedH],3840);SimdPeer::Fence<HardEvent::MTE2_V>();
        SimdPeer::Accumulate(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),reinterpret_cast<__ubuf__ float*>(ch2.GetPhyAddr()),values,scale2,plan.probability2,60,false);
    }
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
    if(plan.tag&thirdFlag){
        SimdPeer::Fence<HardEvent::V_MTE2>();const uint32_t r3=(plan.tag>>16)&255U;const float scale3=SimdPeer::ReadFloat(sa+r3);
        LocalTensor<float> ch3(TPosition::VECCALC,thirdChannel,3840);DataCopy(dots,gd[uint64_t(r3)*l.paddedH],3840);SimdPeer::Fence<HardEvent::MTE2_V>();
        SimdPeer::Accumulate(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),reinterpret_cast<__ubuf__ float*>(ch3.GetPhyAddr()),values,scale3,plan.probability3,60,false);
    }
#endif
    SimdPeer::Fence<HardEvent::V_MTE2>();SimdPeer::Quantize(values,reinterpret_cast<__ubuf__ int8_t*>(packet.GetPhyAddr()),reinterpret_cast<__ubuf__ float*>(packet.GetPhyAddr()+3840),60,false);
#if !defined(DEEPEP_LIQUID_LOCAL_A2) && !defined(DEEPEP_LIQUID_PRIVATE_ROWS)
    }
#endif
    SimdPeer::Fence<HardEvent::V_MTE3>();GlobalTensor<int8_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(peers[worker]+l.returned+uint64_t(c.rank)*c.capacity*l.returnStride));
    DataCopy(dst,packet,uint32_t(l.returnStride));SimdPeer::Fence<HardEvent::MTE3_S>();
}
#endif
}
