#pragma once
#include "peer_simd.hpp"
#include "private_return.hpp"
namespace MegaMoeLiquid::ActiveRows {
#ifdef __DAV_C310_VEC__
using namespace AscendC;
// This rank owns its return inbox. The input rank barrier publishes the cleared
// packets before any sender can post this epoch's nonempty packets.
__aicore__ inline void Clear(GM_ADDR wire,const Config& c,const Layout& l,uint32_t worker,uint32_t workers) {
    const uint32_t slab=c.hidden==4096?8U:16U;const uint32_t bytes=slab*l.returnStride;
    LocalTensor<int8_t> zero(TPosition::VECCALC,96*1024,64*1024);
    SimdPeer::ZeroPacket(reinterpret_cast<__ubuf__ int32_t*>(zero.GetPhyAddr()),(bytes+255)/256);
    SimdPeer::Fence<HardEvent::V_MTE3>();GlobalTensor<int8_t> inbox;
    inbox.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(wire)+l.returned);
    const uint32_t chunks=(c.bs+slab-1)/slab;
    for(uint32_t j=worker;j<c.world*chunks;j+=workers){
        const uint32_t src=j/chunks,first=j%chunks*slab,n=c.bs-first<slab?c.bs-first:slab;
        DataCopy(inbox[(uint64_t(src)*c.capacity+first)*l.returnStride],zero,n*l.returnStride);
    }
    SimdPeer::Fence<HardEvent::MTE3_S>();
}
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
template<bool Half> __aicore__ inline void ReadDots(LocalTensor<int32_t> dst,GlobalTensor<int32_t> src,uint32_t row,uint32_t rows,uint32_t step){
    constexpr uint32_t width=3840;
    GlobalTensor<half> gm;gm.SetGlobalBuffer((__gm__ half*)src.GetPhyAddr());
    if constexpr(!Half){
        if(rows==1)DataCopy(dst,src[uint64_t(row)*width],width);
        else DataCopyPad(dst,src[uint64_t(row)*width],DataCopyExtParams{uint16_t(rows),width*4,(step-1)*width*4,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
        return;
    }
    auto ub=dst.ReinterpretCast<half>();
    DataCopyPad(ub[width],gm[uint64_t(row)*width],DataCopyExtParams{uint16_t(rows),width*2,
        (step-1)*width*2,width*2/32,0},DataCopyPadExtParams<half>{false,0,0,0});
}
// Does not alias the two live W2 input/output banks, private rows, or source Fold descriptors.
template<bool Half> __aicore__ inline void SendTwoReleased(__gm__ uint64_t* peers,GM_ADDR scratch,GM_ADDR channel,const Config& c,const Layout& l,
                                      uint32_t index,uint32_t& cache){
    constexpr uint32_t width=3840,bytes=3904,dotAt=128*1024,chanAt=98*1024,outAt=160*1024+128;
    static_assert(PrivateReturn::at+147*PrivateReturn::pitch*4<=dotAt && dotAt+2*width*4<=SimdPeer::foldPlanAt &&
                  chanAt+width*4==PrivateReturn::at && SimdPeer::foldPlanAt+SimdPeer::foldSlots*4<=outAt && outAt+4096+bytes<=168*1024);
    LocalTensor<int32_t> d(TPosition::VECCALC,dotAt,width);LocalTensor<float> ca(TPosition::VECCALC,chanAt,width);
    GlobalTensor<int32_t> dots;dots.SetGlobalBuffer((__gm__ int32_t*)(scratch+l.dot));GlobalTensor<float> ch;ch.SetGlobalBuffer((__gm__ float*)channel);
    auto page=PrivateReturn::Page();auto fp=page.ReinterpretCast<float>();
    // Both row scales and both routing probabilities remain independent. The channel
    // vector is identical only when the two records belong to the same local expert.
    const uint32_t p0=index*PrivateReturn::pitch,p1=p0+PrivateReturn::pitch;
    const uint32_t a=page.GetValue(p0+1),b=page.GetValue(p1+1),e=a>>16;
    if((b>>16)==e && (b&65535U)>(a&65535U)){
        const uint32_t r0=a&65535U,r1=b&65535U,from=page.GetValue(p0),to=page.GetValue(p1);
        LocalTensor<int32_t> both(TPosition::VECCALC,dotAt,2*width);LocalTensor<int8_t> pkt(TPosition::VECCALC,outAt,2*bytes);
        ReadDots<Half>(both,dots,r0,2,r1-r0);
        if(cache!=e){cache=e;DataCopy(ca,ch[uint64_t(e)*l.paddedH],width);}
        SimdPeer::Fence<HardEvent::MTE2_V>();WaitFlag<HardEvent::MTE3_V>(6);WaitFlag<HardEvent::MTE3_V>(7);
        SimdPeer::TwoSingleRows<Half>((__ubuf__ int32_t*)both.GetPhyAddr(),(__ubuf__ float*)ca.GetPhyAddr(),(__ubuf__ float*)ca.GetPhyAddr(),(__ubuf__ int8_t*)pkt.GetPhyAddr(),
            SimdPeer::ReadFloat((__gm__ float*)(scratch+l.sa2)+r0),fp.GetValue(p0+2),SimdPeer::ReadFloat((__gm__ float*)(scratch+l.sa2)+r1),fp.GetValue(p1+2));
        SimdPeer::Fence<HardEvent::V_MTE2>();SimdPeer::Fence<HardEvent::V_MTE3>();
        GlobalTensor<int8_t> dst;dst.SetGlobalBuffer((__gm__ int8_t*)(peers[(from>>16)&255U]+l.returned+(uint64_t(c.rank)*c.capacity+(from&65535U))*bytes));DataCopy(dst,pkt,bytes);SetFlag<HardEvent::MTE3_V>(6);
        dst.SetGlobalBuffer((__gm__ int8_t*)(peers[(to>>16)&255U]+l.returned+(uint64_t(c.rank)*c.capacity+(to&65535U))*bytes));DataCopy(dst,pkt[bytes],bytes);SetFlag<HardEvent::MTE3_V>(7);return;
    }
    for(uint32_t z=0;z<2;++z){
        const uint32_t p=(index+z)*PrivateReturn::pitch,info=page.GetValue(p),entry=page.GetValue(p+1),e=entry>>16,r=entry&65535U;
        const float rowScale=SimdPeer::ReadFloat((__gm__ float*)(scratch+l.sa2)+r);
        LocalTensor<int8_t> out(TPosition::VECCALC,outAt+bytes*z,bytes);
        WaitFlag<HardEvent::MTE3_V>(6+z);
        ReadDots<Half>(d,dots,r,1,1);if(cache!=e){cache=e;DataCopy(ca,ch[uint64_t(e)*l.paddedH],width);}
        SimdPeer::Fence<HardEvent::MTE2_V>();
        SimdPeer::Single<Half>((__ubuf__ int32_t*)d.GetPhyAddr(),(__ubuf__ float*)ca.GetPhyAddr(),(__ubuf__ float*)d.GetPhyAddr(),
            (__ubuf__ int8_t*)out.GetPhyAddr(),(__ubuf__ float*)(out.GetPhyAddr()+width),rowScale,fp.GetValue(p+2),width/64);
        SimdPeer::Fence<HardEvent::V_MTE2>();SimdPeer::Fence<HardEvent::V_MTE3>();
        GlobalTensor<int8_t> dest;dest.SetGlobalBuffer((__gm__ int8_t*)(peers[(info>>16)&255U]+l.returned+(uint64_t(c.rank)*c.capacity+(info&65535U))*bytes));
        DataCopy(dest,out,bytes);SetFlag<HardEvent::MTE3_V>(6+z);
    }
}
struct NoCheckpoint{__aicore__ inline void operator()(uint32_t) const {}};
template<bool Fused=false,bool Private=false,bool Half=false,class Checkpoint=NoCheckpoint> __aicore__ inline void Combine(__gm__ uint64_t* peers,GM_ADDR scratch,GM_ADDR channel,const Config& c,const Layout& l,
#else
template<bool Fused=false> __aicore__ inline void Combine(__gm__ uint64_t* peers,GM_ADDR scratch,GM_ADDR channel,const Config& c,const Layout& l,
#endif
    uint32_t rows,uint32_t worker,uint32_t workers
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    ,Checkpoint checkpoint={}
#endif
    ) {
    auto* ids=reinterpret_cast<__gm__ uint32_t*>(scratch+l.identities);
    auto* routes=reinterpret_cast<__gm__ int32_t*>(scratch+l.routeTable);
    auto* map=reinterpret_cast<__gm__ uint32_t*>(scratch+l.rowMap);
    auto* scale=reinterpret_cast<__gm__ float*>(scratch+l.sa2);
    auto* plan=reinterpret_cast<__gm__ uint32_t*>(scratch+l.peerValues);
    auto* probabilities=reinterpret_cast<__gm__ float*>(plan+c.world*c.capacity);
    GlobalTensor<int32_t> gd;gd.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scratch+l.dot));
    GlobalTensor<float> gc;gc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(channel));
    LocalTensor<int32_t> dots(TPosition::VECCALC,16384,4096);
    LocalTensor<float> chan(TPosition::VECCALC,32768,4096),sum(TPosition::VECCALC,49152,4096);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    uint32_t cached=~0U,secondCached=~0U,bank=0;
#else
    uint32_t cached=~0U,bank=0;
#endif
    for(uint32_t b=0;b<2;++b)SetFlag<HardEvent::MTE3_V>(b);
    for(uint32_t row=worker;row<rows;row+=workers){
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        if constexpr(Private)checkpoint(row);
        uint32_t id,src,token,slot,job,slots[8],experts[8],hits=0;
        const uint32_t at=(row/workers)*PrivateReturn::pitch;auto page=PrivateReturn::Page();
        if constexpr(Private){const uint32_t info=page.GetValue(at);hits=info>>24;if(!hits)continue;src=(info>>16)&255U;token=info&65535U;}
        else{
        id=ReadGmBypassDCache(ids+row);src=id/(c.capacity*8);token=id%(c.capacity*8)/8;slot=id%8;job=src*c.bs+token;
#else
        const uint32_t id=ReadGmBypassDCache(ids+row),src=id/(c.capacity*8),token=id%(c.capacity*8)/8,slot=id%8,job=src*c.bs+token;
#endif
        const uint32_t tag=ReadGmBypassDCache(plan+job);
#ifndef DEEPEP_LIQUID_PRIVATE_ROWS
        uint32_t slots[8],experts[8],hits=0;
#endif
        if(tag!=~0U){slots[0]=slot;experts[0]=tag>>4;hits=1;}
        else {
            for(uint32_t s=0;s<8;++s){
                const uint32_t ex=uint32_t(ReadGmBypassDCache(routes+job*8+s))-c.rank*c.experts;
                if(ex>=c.experts)continue;
                uint32_t j=hits;while(j && experts[j-1]>ex){experts[j]=experts[j-1];slots[j]=slots[j-1];--j;}
                experts[j]=ex;slots[j]=s;++hits;
            }
            if(slot!=slots[0])continue;
        }
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        }
#endif
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        if constexpr(Private && !Fused){
            const uint32_t next=at+PrivateReturn::pitch;
            if(hits==1 && row+workers<rows && (page.GetValue(next)>>24)==1){
                const uint32_t first=page.GetValue(at+1),other=page.GetValue(next+1),er=first>>16,es=other>>16;
                const uint32_t r0=first&65535U,r1=other&65535U;
                if(r1==r0+workers){
                    constexpr uint32_t width=3840,wireBytes=3904;static_assert(2*width*4<=32768 && 81920+2*wireBytes<=96*1024 && 96*1024+width*4<=PrivateReturn::at);
                    LocalTensor<int32_t> pairDots(TPosition::VECCALC,0,width*2);
                    LocalTensor<float> ch1(TPosition::VECCALC,96*1024,width);LocalTensor<int8_t> out(TPosition::VECCALC,65536+bank*16384,2*wireBytes);
                    ReadDots<Half>(pairDots,gd,r0,2,r1-r0);
                    if(cached!=er){cached=er;DataCopy(chan,gc[uint64_t(er)*l.paddedH],width);}
                    if(es!=er && secondCached!=es){secondCached=es;DataCopy(ch1,gc[uint64_t(es)*l.paddedH],width);}
                    SimdPeer::Fence<HardEvent::MTE2_V>();WaitFlag<HardEvent::MTE3_V>(bank);
                    auto meta=page.ReinterpretCast<float>();SimdPeer::TwoSingleRows<Half>((__ubuf__ int32_t*)pairDots.GetPhyAddr(),(__ubuf__ float*)chan.GetPhyAddr(),
                        (__ubuf__ float*)(er==es?chan.GetPhyAddr():ch1.GetPhyAddr()),(__ubuf__ int8_t*)out.GetPhyAddr(),meta.GetValue(at+3),meta.GetValue(at+2),meta.GetValue(next+3),meta.GetValue(next+2));
                    SimdPeer::Fence<HardEvent::V_MTE2>();SimdPeer::Fence<HardEvent::V_MTE3>();
                    GlobalTensor<int8_t> dest;dest.SetGlobalBuffer((__gm__ int8_t*)(peers[src]+l.returned+(uint64_t(c.rank)*c.capacity+token)*l.returnStride));DataCopy(dest,out,wireBytes);
                    const uint32_t info=page.GetValue(next);dest.SetGlobalBuffer((__gm__ int8_t*)(peers[(info>>16)&255U]+l.returned+(uint64_t(c.rank)*c.capacity+(info&65535U))*l.returnStride));DataCopy(dest,out[wireBytes],wireBytes);
                    SetFlag<HardEvent::MTE3_V>(bank);bank^=1U;row+=workers;continue;
                }
            }
        }
#endif

        WaitFlag<HardEvent::MTE3_V>(bank);LocalTensor<int8_t> packet(TPosition::VECCALC,65536+bank*16384,4160);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        if(Private && !Fused && hits==2){
            // The FC2 joint has retired all W2 banks before this phase. Neither
            // private records nor either in-flight packet aliases these slabs.
            constexpr uint32_t secondDot=0,secondChan=96*1024;
            static_assert(secondDot+3840*4<=16384 && 81920+3904<=secondChan && secondChan+3840*4<=PrivateReturn::at);
            LocalTensor<int32_t> dots2(TPosition::VECCALC,secondDot,3840);LocalTensor<float> chan2(TPosition::VECCALC,secondChan,3840);
            const uint32_t x=page.GetValue(at+1),y=page.GetValue(at+4),e0=x>>16,e1=y>>16;auto fp=page.ReinterpretCast<float>();
            const float p0=fp.GetValue(at+2),s0=fp.GetValue(at+3),p1=fp.GetValue(at+5),s1=fp.GetValue(at+6);
            ReadDots<Half>(dots,gd,x&65535U,1,1);ReadDots<Half>(dots2,gd,y&65535U,1,1);
            if(cached!=e0){cached=e0;DataCopy(chan,gc[uint64_t(e0)*l.paddedH],c.hidden);}
            if(e1!=e0 && secondCached!=e1){secondCached=e1;DataCopy(chan2,gc[uint64_t(e1)*l.paddedH],c.hidden);}
            SimdPeer::Fence<HardEvent::MTE2_V>();
            SimdPeer::Pair<Half>(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),reinterpret_cast<__ubuf__ float*>(chan.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int32_t*>(dots2.GetPhyAddr()),reinterpret_cast<__ubuf__ float*>(e0==e1?chan.GetPhyAddr():chan2.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()),reinterpret_cast<__ubuf__ int8_t*>(packet.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(packet.GetPhyAddr()+c.hidden),s0,p0,s1,p1,c.hidden/64);
            SimdPeer::Fence<HardEvent::V_MTE2>();
        }else{
#endif
        for(uint32_t h=0;h<hits;++h){
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
            uint32_t r,expert;float factor,prob;
            if constexpr(Private){const uint32_t off=at+3*h,entry=page.GetValue(off+1);r=entry&65535U;expert=entry>>16;auto fp=page.ReinterpretCast<float>();prob=fp.GetValue(off+2);factor=fp.GetValue(off+3);}
            else{
            r=h?ReadGmBypassDCache(map+(src*c.capacity+token)*8+slots[h]):row;
            expert=experts[h];factor=SimdPeer::ReadFloat(scale+r);prob=SimdPeer::ReadFloat(probabilities+job*8+slots[h]);
            }
#else
            const uint32_t r=h?ReadGmBypassDCache(map+(src*c.capacity+token)*8+slots[h]):row;
            const float factor=SimdPeer::ReadFloat(scale+r),prob=SimdPeer::ReadFloat(probabilities+job*8+slots[h]);
#endif
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
            if constexpr(Private)ReadDots<Half>(dots,gd,r,1,1);else
#endif
            DataCopy(dots,gd[uint64_t(r)*l.paddedH],c.hidden);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
            if(cached!=expert){cached=expert;DataCopy(chan,gc[uint64_t(cached)*l.paddedH],c.hidden);}
#else
            if(cached!=experts[h]){cached=experts[h];DataCopy(chan,gc[uint64_t(cached)*l.paddedH],c.hidden);}
#endif
            SimdPeer::Fence<HardEvent::MTE2_V>();
            if(hits==1 && !Fused)
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
                SimdPeer::Single<Half>(
#else
                SimdPeer::Single(
#endif
                reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),reinterpret_cast<__ubuf__ float*>(chan.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()),reinterpret_cast<__ubuf__ int8_t*>(packet.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(packet.GetPhyAddr()+c.hidden),factor,prob,c.hidden/64);
            else
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
                SimdPeer::Accumulate<Fused,Half>(
#else
                SimdPeer::Accumulate<Fused>(
#endif
                reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),reinterpret_cast<__ubuf__ float*>(chan.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()),factor,prob,c.hidden/64,h==0);
            SimdPeer::Fence<HardEvent::V_MTE2>();
        }
        if(hits>1 || Fused)SimdPeer::Quantize(reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()),reinterpret_cast<__ubuf__ int8_t*>(packet.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(packet.GetPhyAddr()+c.hidden),c.hidden/64,false);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        }
#endif
        SimdPeer::Fence<HardEvent::V_MTE3>();GlobalTensor<int8_t> remote;
        remote.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(peers[src])+l.returned+(uint64_t(c.rank)*c.capacity+token)*l.returnStride);
        DataCopy(remote,packet,uint32_t(l.returnStride));SetFlag<HardEvent::MTE3_V>(bank);bank^=1;
    }
    for(uint32_t b=0;b<2;++b)WaitFlag<HardEvent::MTE3_V>(b);
    SimdPeer::Fence<HardEvent::MTE3_S>();
}
#endif
}
