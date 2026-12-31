#pragma once
#include "activation_simd.hpp"
#include <c_api/asc_simd.h>
namespace MegaMoeLiquid::LocalA2 {
constexpr uint32_t width=1280, resident=192*1024, ready=3, free=8;
constexpr uint32_t smoothAt=104*1024, firstBank=112*1024, inputBytes=width*4,valuesBytes=width*4,bankBytes=inputBytes+valuesBytes+width+32;
static_assert(firstBank+2*bankBytes<=168*1024 && resident+256*width==512*1024);
#ifdef __DAV_C310_VEC__
using namespace AscendC;
// A column has a fixed W2 expansion cost. Each M256 extent touched by this group
// also pays for all of its rows of local SwiGLU. Keep the original cuts for M<=16.
__simt_callee__ inline uint32_t SegmentCost(__ubuf__ const uint32_t* height,uint32_t a,uint32_t b){
    if(a==b)return 0;uint32_t lo=a/15,hi=(b-1)/15;
    if(hi>lo+1)return ~0U;return 24*(b-a)+height[lo]+(lo==hi?0:height[hi]);
}
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void Segments(__ubuf__ uint32_t* starts,__gm__ uint32_t* out){
    const uint32_t core=Simt::GetThreadIdx<0>(),n=core<24?starts[core+1]-starts[core]:0;
    const uint32_t mine=(n+255)/256;uint32_t prefix=mine;
#pragma unroll
    for(uint32_t d=1;d<32;d*=2){const uint32_t prior=Simt::WarpShflSync(prefix,core>=d?core-d:0);if(core>=d)prefix+=prior;}
    const uint32_t total=15*Simt::WarpShflSync(prefix,31);uint32_t cut=(core<28?core:28)*total/28;
    const uint32_t hot=Simt::WarpBallotSync(n>16);auto* height=starts+32;
    if(hot && total>=28){
        for(uint32_t k=0;k<mine;++k){const uint32_t rem=n-256*k;height[prefix-mine+k]=rem<256?rem:256;}
        asc_syncthreads();
        for(uint32_t phase=0;phase<2;++phase){const uint32_t left=Simt::WarpShflSync(cut,core?core-1:0),right=Simt::WarpShflSync(cut,core<31?core+1:31);
            if(core>0 && core<28 && (core%2)==1-phase){const uint32_t x=cut;uint32_t cl=SegmentCost(height,left,x),cr=SegmentCost(height,x,right),best=cl>cr?cl:cr;
                for(uint32_t k=0;k<8;++k){const uint32_t dist=k/2+1;int32_t t=int32_t(x)+(k%2?-int32_t(dist):int32_t(dist));
                    if(t<=int32_t(left) || t>=int32_t(right))continue;const uint32_t z=uint32_t(t),l=SegmentCost(height,left,z),r=SegmentCost(height,z,right),worst=l>r?l:r;
                    if(worst<best){cut=z;best=worst;}}
            }
        }
    }
    const uint32_t first=cut,last=Simt::WarpShflSync(cut,core<31?core+1:31);
    if(core<28){uint32_t base=0,one=0,two=0;
        for(uint32_t e=0;e<24 && base<last;++e){const uint32_t stop=starts[e+1];
            for(uint32_t row=starts[e];row<stop && base<last;row+=256,base+=15){const uint32_t a=first>base?first:base,b=last<base+15?last:base+15;
                if(a<b){const uint32_t m=stop-row<256?stop-row:256,word=row|((m-1)<<11)|(e<<19)|((a-base)<<24)|((b-base)<<28);if(!one)one=word;else two=word;}
            }
        }
        out[core*2]=one;out[core*2+1]=two;
    }Simt::ThreadFence();
}
__aicore__ inline void Plan(__gm__ int32_t* starts,__gm__ uint32_t* out){
    GlobalTensor<uint32_t> input;input.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(starts));LocalTensor<uint32_t> local(TPosition::VECCALC,16*1024,64);
    DataCopyPad(local,input,DataCopyExtParams{1U,100U,0U,0U,0U},DataCopyPadExtParams<uint32_t>{false,0,0,0});SetFlag<HardEvent::MTE2_V>(3);WaitFlag<HardEvent::MTE2_V>(3);
    Simt::VF_CALL<Segments>(Simt::Dim3{32},reinterpret_cast<__ubuf__ uint32_t*>(local.GetPhyAddr()),out);SetFlag<HardEvent::V_S>(3);WaitFlag<HardEvent::V_S>(3);DataSyncBarrier<MemDsbT::DDR>();
}

__aicore__ inline void Smooth(GM_ADDR sm){LocalTensor<float> local(TPosition::VECCALC,smoothAt,width);GlobalTensor<float> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sm));DataCopy(local,gm,width);SetFlag<HardEvent::MTE2_V>(3);WaitFlag<HardEvent::MTE2_V>(3);}
// Both AIVs always participate in the per-group credit, also for a one-row tile.
template<bool Mirror> __aicore__ inline void Fill(GM_ADDR y1,GM_ADDR codes,GM_ADDR scales,uint32_t row,uint32_t m,bool ownsScale){
    const uint32_t sub=get_subblockid(),half=(m+1)/2,lo=sub*half,n=sub?m-half:half,pitch=(m+15)/16*16;
    LocalTensor<float> smooth(TPosition::VECCALC,smoothAt,width);GlobalTensor<bfloat16_t> src;src.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y1));
    GlobalTensor<float> dstScale;dstScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));
    GlobalTensor<int8_t> mirror;if constexpr(Mirror)mirror.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codes));
    asc_sync_intra_wait(PIPE_MTE3,free);
    const uint32_t banks=n<2?n:2;
    auto fetch=[&](uint32_t r,uint32_t b) __aicore__ {LocalTensor<bfloat16_t> in(TPosition::VECCALC,firstBank+b*bankBytes,2*width);
        WaitFlag<HardEvent::V_MTE2>(4+b);DataCopy(in,src[uint64_t(row+lo+r)*2*width],2*width);SetFlag<HardEvent::MTE2_V>(4+b);};
    for(uint32_t b=0;b<banks;++b){SetFlag<HardEvent::V_MTE2>(4+b);SetFlag<HardEvent::MTE3_V>(4+b);fetch(b,b);}
    for(uint32_t r=0;r<n;++r){const uint32_t b=r%2,at=firstBank+b*bankBytes;
        LocalTensor<bfloat16_t> input(TPosition::VECCALC,at,2*width);LocalTensor<float> vals(TPosition::VECCALC,at+inputBytes,width);
        LocalTensor<int8_t> packet(TPosition::VECCALC,at+inputBytes+valuesBytes,width);LocalTensor<float> sc(TPosition::VECCALC,at+inputBytes+valuesBytes+width,8);
        WaitFlag<HardEvent::MTE2_V>(4+b);WaitFlag<HardEvent::MTE3_V>(4+b);
        SimdActivation::Row<false,false>((__ubuf__ bfloat16_t*)input.GetPhyAddr(),(__ubuf__ float*)smooth.GetPhyAddr(),(__ubuf__ float*)vals.GetPhyAddr(),(__ubuf__ int8_t*)packet.GetPhyAddr(),(__ubuf__ float*)sc.GetPhyAddr(),width/64);
        SetFlag<HardEvent::V_MTE2>(4+b);SetFlag<HardEvent::V_MTE3>(4+b);WaitFlag<HardEvent::V_MTE3>(4+b);
        asc_copy_ub2l1(reinterpret_cast<__cbuf__ int8_t*>(resident+(lo+r)*32),(__ubuf__ int8_t*)packet.GetPhyAddr(),width/32,1,0,pitch-1);
        if(ownsScale){DataCopyPad(dstScale[row+lo+r],sc,DataCopyExtParams{1U,4U,0U,0U,0U});if constexpr(Mirror)DataCopy(mirror[uint64_t(row+lo+r)*width],packet,width);}
        SetFlag<HardEvent::MTE3_V>(4+b);if(r+2<n)fetch(r+2,b);
    }
    for(uint32_t b=0;b<banks;++b){WaitFlag<HardEvent::V_MTE2>(4+b);WaitFlag<HardEvent::MTE3_V>(4+b);}
    asc_sync_intra_arrive(PIPE_MTE3,(sub<<4)|ready);
}
#endif
}
