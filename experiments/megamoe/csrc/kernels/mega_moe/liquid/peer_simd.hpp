#pragma once
#include "peer_combine.hpp"
#include "quant_pack.hpp"

namespace MegaMoeLiquid {
#ifdef __DAV_C310_VEC__
namespace SimdPeer {
using namespace AscendC;
using namespace AscendC::Reg;
constexpr CastTrait toFloat = {RegLayout::ZERO,SatMode::UNKNOWN,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr CastTrait toBf16 = {RegLayout::ZERO,SatMode::NO_SAT,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr CastTrait extend = {RegLayout::ZERO,SatMode::UNKNOWN,MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
constexpr DivSpecificMode preciseDiv = {MaskMergeMode::ZEROING,true};
template<HardEvent E> __aicore__ inline void Fence(){SetFlag<E>(3);WaitFlag<E>(3);}
__aicore__ inline float ReadFloat(__gm__ const float* address) {
    union {uint32_t u; float f;} bits;
    bits.u=ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ float*>(address)));
    return bits.f;
}

#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
// Packed FP16 occupies the upper half of each 4-byte working slab. A forward
// FP32 store does not clobber the remaining compact inputs.
template<bool Half> __simd_callee__ inline void ProjectValue(RegTensor<float>& v,__ubuf__ int32_t* d,
    __ubuf__ float* channel,uint16_t i,float row,MaskReg& m){
    RegTensor<float> ch;
    if constexpr(Half){
        RegTensor<half> h;LoadAlign<half,LoadDist::DIST_UNPACK_B16>(h,(__ubuf__ half*)d+3840+i*64);
        Cast<float,half,extend>(v,h,m);Muls(v,v,1024.0f,m);
    }else{RegTensor<int32_t> dot;LoadAlign(dot,d+i*64);Cast<float,int32_t,toFloat>(v,dot,m);}
    LoadAlign(ch,channel+i*64);Mul(v,v,ch,m);Muls(v,v,row,m);
}
#endif
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
template<bool Fused=false,bool Half=false>
#else
template<bool Fused=false>
#endif
__simd_vf__ inline void Accumulate(__ubuf__ int32_t* dots, __ubuf__ float* channels,
    __ubuf__ float* sums, float inputScale, float probability, uint16_t loops, bool first) {
    auto mask=CreateMask<float,MaskPattern::ALL>();
    RegTensor<int32_t> dot;
    RegTensor<float> value,channel,sum;
    RegTensor<bfloat16_t> rounded;
    for(uint16_t i=0;i<loops;++i) {
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        ProjectValue<Half>(value,dots,channels,i,inputScale,mask);
#else
        LoadAlign(dot,dots+i*64);
        LoadAlign(channel,channels+i*64);
        Cast<float,int32_t,toFloat>(value,dot,mask);
        Mul(value,value,channel,mask);
        Muls(value,value,inputScale,mask);
#endif
        Cast<bfloat16_t,float,toBf16>(rounded,value,mask);
        Cast<float,bfloat16_t,extend>(value,rounded,mask);
        if(first) Duplicate(sum,0.0f);
        else LoadAlign(sum,sums+i*64);
        if constexpr(Fused) {
            RegTensor<float> weight;
            Duplicate(weight,probability);
            MulAddDst(sum,value,weight,mask);
        } else {
            Muls(value,value,probability,mask);
            Add(sum,sum,value,mask);
        }
        StoreAlign(sums+i*64,sum,mask);
    }
}

__simd_vf__ inline void Quantize(__ubuf__ float* sums, __ubuf__ int8_t* codes,
    __ubuf__ float* scaleOut, uint16_t loops, bool empty) {
    auto mask=CreateMask<float,MaskPattern::ALL>();
    auto one=CreateMask<float,MaskPattern::VL1>();
    RegTensor<float> value,absolute,maximum;
    Duplicate(maximum,0.0f);
    if(!empty) for(uint16_t i=0;i<loops;++i) {
        LoadAlign(value,sums+i*64);
        Abs(absolute,value,mask);
        Max(maximum,maximum,absolute,mask);
    }
    ReduceMax(maximum,maximum,mask);
    Duplicate(maximum,maximum,mask);
    RegTensor<float> factor,negativeFactor,inverseFactor,scale,remainder,reciprocal,ones;
    Duplicate(factor,127.0f); Duplicate(negativeFactor,-127.0f);
    Duplicate(inverseFactor,1.0f/127.0f); Duplicate(ones,1.0f);
    Div<float,&preciseDiv>(scale,maximum,factor,mask);
    Adds(remainder,maximum,0.0f,mask);
    MulAddDst(remainder,scale,negativeFactor,mask);
    MulAddDst(scale,remainder,inverseFactor,mask);
    StoreAlign<float,StoreDist::DIST_FIRST_ELEMENT_B32>(scaleOut,scale,one);
    Maxs(scale,scale,1e-30f,mask);
    Div<float,&preciseDiv>(reciprocal,ones,scale,mask);
    RegTensor<float> ratio,negativeRatio;
    for(uint16_t i=0;i<loops;++i) {
        if(empty) Duplicate(value,0.0f);
        else LoadAlign(value,sums+i*64);
        Mul(ratio,value,reciprocal,mask);
        Muls(negativeRatio,ratio,-1.0f,mask);
        Adds(remainder,value,0.0f,mask);
        MulAddDst(remainder,negativeRatio,scale,mask);
        MulAddDst(ratio,remainder,reciprocal,mask);
        Mins(ratio,ratio,127.0f,mask); Maxs(ratio,ratio,-127.0f,mask);
        QuantPack::Store<true>(codes+i*64,ratio,mask);
    }
}

#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
__simd_callee__ inline void EncodePeak(__ubuf__ float* sums,__ubuf__ int8_t* codes,__ubuf__ float* scaleOut, RegTensor<float>& maximum,uint16_t loops){
    auto mask=CreateMask<float,MaskPattern::ALL>();
    auto one=CreateMask<float,MaskPattern::VL1>();
    RegTensor<float> value;
    ReduceMax(maximum,maximum,mask);
    Duplicate(maximum,maximum,mask);
    RegTensor<float> factor,negativeFactor,inverseFactor,scale,remainder,reciprocal,ones;
    Duplicate(factor,127.0f); Duplicate(negativeFactor,-127.0f);
    Duplicate(inverseFactor,1.0f/127.0f); Duplicate(ones,1.0f);
    Div<float,&preciseDiv>(scale,maximum,factor,mask);
    Adds(remainder,maximum,0.0f,mask);
    MulAddDst(remainder,scale,negativeFactor,mask);
    MulAddDst(scale,remainder,inverseFactor,mask);
    StoreAlign<float,StoreDist::DIST_FIRST_ELEMENT_B32>(scaleOut,scale,one);
    Maxs(scale,scale,1e-30f,mask);
    Div<float,&preciseDiv>(reciprocal,ones,scale,mask);
    RegTensor<float> ratio,negativeRatio;
    for(uint16_t i=0;i<loops;++i) {
        LoadAlign(value,sums+i*64);
        Mul(ratio,value,reciprocal,mask);
        Muls(negativeRatio,ratio,-1.0f,mask);
        Adds(remainder,value,0.0f,mask);
        MulAddDst(remainder,negativeRatio,scale,mask);
        MulAddDst(ratio,remainder,reciprocal,mask);
        Mins(ratio,ratio,127.0f,mask); Maxs(ratio,ratio,-127.0f,mask);
        QuantPack::Store<true>(codes+i*64,ratio,mask);
    }
}

#endif
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
// Two independent tokens. Their scales share an instruction, never a value.
template<bool Half=false> __simd_callee__ inline void StageSingle(__ubuf__ int32_t* d,__ubuf__ float* ch,uint16_t i,float row,float prob,
    RegTensor<float>& peak,MaskReg& m){
    RegTensor<int32_t> dot;RegTensor<float> channel,v,zero,ab;RegTensor<bfloat16_t> bf;
    ProjectValue<Half>(v,d,ch,i,row,m);
    Cast<bfloat16_t,float,toBf16>(bf,v,m);Cast<float,bfloat16_t,extend>(v,bf,m);Muls(v,v,prob,m);Duplicate(zero,0.f);Add(v,zero,v,m);
    StoreAlign(reinterpret_cast<__ubuf__ float*>(d)+i*64,v,m);Abs(ab,v,m);Max(peak,peak,ab,m);
}
__simd_callee__ inline void StoreSingleCode(__ubuf__ float* value,__ubuf__ int8_t* dst,RegTensor<float>& scale,RegTensor<float>& inv,MaskReg& m){
    RegTensor<float> v,r,neg,rem;LoadAlign(v,value);Mul(r,v,inv,m);Muls(neg,r,-1.0f,m);Adds(rem,v,0.0f,m);
    MulAddDst(rem,neg,scale,m);MulAddDst(r,rem,inv,m);Mins(r,r,127.0f,m);Maxs(r,r,-127.0f,m);QuantPack::Store<true>(dst,r,m);
}
template<bool Half=false> __simd_vf__ inline void TwoSingleRows(__ubuf__ int32_t* dots,__ubuf__ float* c0,__ubuf__ float* c1,
    __ubuf__ int8_t* packets,float s0,float p0,float s1,float p1){
    auto m=CreateMask<float,MaskPattern::ALL>();auto one=CreateMask<float,MaskPattern::VL1>();RegTensor<float> peak0,peak1;
    Duplicate(peak0,0.f);Duplicate(peak1,0.f);
    for(uint16_t i=0;i<60;++i){StageSingle<Half>(dots,c0,i,s0,p0,peak0,m);StageSingle<Half>(dots+3840,c1,i,s1,p1,peak1,m);}
    ReduceMax(peak0,peak0,m);ReduceMax(peak1,peak1,m);Duplicate(peak0,peak0,m);Duplicate(peak1,peak1,m);
    RegTensor<float> both,unused,scale,inv,lo,hi,ilo,ihi,factor,negative,recip127,ones,rem;
    Interleave(both,unused,peak0,peak1);Duplicate(factor,127.f);Duplicate(negative,-127.f);Duplicate(recip127,1.f/127.f);Duplicate(ones,1.f);
    Div<float,&preciseDiv>(scale,both,factor,m);Adds(rem,both,0.f,m);MulAddDst(rem,scale,negative,m);MulAddDst(scale,rem,recip127,m);
    DeInterleave(lo,hi,scale,scale);StoreAlign<float,StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ float*)(packets+3840),lo,one);
    StoreAlign<float,StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ float*)(packets+3904+3840),hi,one);
    Maxs(scale,scale,1e-30f,m);Div<float,&preciseDiv>(inv,ones,scale,m);DeInterleave(ilo,ihi,inv,inv);DeInterleave(lo,hi,scale,scale);
    for(uint16_t i=0;i<60;++i){StoreSingleCode((__ubuf__ float*)dots+i*64,packets+i*64,lo,ilo,m);
        StoreSingleCode((__ubuf__ float*)dots+3840+i*64,packets+3904+i*64,hi,ihi,m);}
}
#endif

#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
template<bool Half=false>
#endif
__simd_vf__ inline void Single(__ubuf__ int32_t* dots, __ubuf__ float* channels,
    __ubuf__ float* sums, __ubuf__ int8_t* codes, __ubuf__ float* scaleOut,
    float inputScale, float probability, uint16_t loops) {
    RegTensor<float> maximum;
    Duplicate(maximum,0.0f);
    {
    auto mask=CreateMask<float,MaskPattern::ALL>();
    RegTensor<int32_t> dot;
    RegTensor<float> value,channel,sum,absolute;
    RegTensor<bfloat16_t> rounded;
    for(uint16_t i=0;i<loops;++i) {
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        ProjectValue<Half>(value,dots,channels,i,inputScale,mask);
#else
        LoadAlign(dot,dots+i*64);
        LoadAlign(channel,channels+i*64);
        Cast<float,int32_t,toFloat>(value,dot,mask);
        Mul(value,value,channel,mask);
        Muls(value,value,inputScale,mask);
#endif
        Cast<bfloat16_t,float,toBf16>(rounded,value,mask);
        Cast<float,bfloat16_t,extend>(value,rounded,mask);
        Muls(value,value,probability,mask);
        Duplicate(sum,0.0f);
        // Accumulate in FP32; final accuracy is checked against the golden.
        Add(sum,sum,value,mask);
        StoreAlign(sums+i*64,sum,mask);
        Abs(absolute,sum,mask);
        Max(maximum,maximum,absolute,mask);
    }
    }
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    EncodePeak(sums,codes,scaleOut,maximum,loops);
#else
    {
    auto mask=CreateMask<float,MaskPattern::ALL>();
    auto one=CreateMask<float,MaskPattern::VL1>();
    RegTensor<float> value;
    ReduceMax(maximum,maximum,mask);
    Duplicate(maximum,maximum,mask);
    RegTensor<float> factor,negativeFactor,inverseFactor,scale,remainder,reciprocal,ones;
    Duplicate(factor,127.0f); Duplicate(negativeFactor,-127.0f);
    Duplicate(inverseFactor,1.0f/127.0f); Duplicate(ones,1.0f);
    Div<float,&preciseDiv>(scale,maximum,factor,mask);
    Adds(remainder,maximum,0.0f,mask);
    MulAddDst(remainder,scale,negativeFactor,mask);
    MulAddDst(scale,remainder,inverseFactor,mask);
    StoreAlign<float,StoreDist::DIST_FIRST_ELEMENT_B32>(scaleOut,scale,one);
    Maxs(scale,scale,1e-30f,mask);
    Div<float,&preciseDiv>(reciprocal,ones,scale,mask);
    RegTensor<float> ratio,negativeRatio;
    for(uint16_t i=0;i<loops;++i) {
        LoadAlign(value,sums+i*64);
        Mul(ratio,value,reciprocal,mask);
        Muls(negativeRatio,ratio,-1.0f,mask);
        Adds(remainder,value,0.0f,mask);
        MulAddDst(remainder,negativeRatio,scale,mask);
        MulAddDst(ratio,remainder,reciprocal,mask);
        Mins(ratio,ratio,127.0f,mask); Maxs(ratio,ratio,-127.0f,mask);
        QuantPack::Store<true>(codes+i*64,ratio,mask);
    }
    }
#endif
}

#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
// One ordered two-contribution packet. Each dot has its own channel and row
// scale and is rounded to BF16 before its original slot's probability.
template<bool Half=false> __simd_vf__ inline void Pair(__ubuf__ int32_t* d0,__ubuf__ float* c0,__ubuf__ int32_t* d1,__ubuf__ float* c1,
    __ubuf__ float* sums,__ubuf__ int8_t* codes,__ubuf__ float* scaleOut,float s0,float p0,float s1,float p1,uint16_t loops){
    RegTensor<float> maximum;Duplicate(maximum,0.0f);
    {
        auto mask=CreateMask<float,MaskPattern::ALL>();
        RegTensor<int32_t> dot;RegTensor<float> channel,value,first,second,zero,sum,abs;RegTensor<bfloat16_t> rounded;
        Duplicate(zero,0.0f);
        for(uint16_t i=0;i<loops;++i){
            ProjectValue<Half>(value,d0,c0,i,s0,mask);Cast<bfloat16_t,float,toBf16>(rounded,value,mask);
            Cast<float,bfloat16_t,extend>(value,rounded,mask);Muls(value,value,p0,mask);Add(first,zero,value,mask);
            ProjectValue<Half>(value,d1,c1,i,s1,mask);Cast<bfloat16_t,float,toBf16>(rounded,value,mask);
            Cast<float,bfloat16_t,extend>(value,rounded,mask);Muls(second,value,p1,mask);Add(sum,first,second,mask);
            StoreAlign(sums+i*64,sum,mask);Abs(abs,sum,mask);Max(maximum,maximum,abs,mask);
        }
    }
    EncodePeak(sums,codes,scaleOut,maximum,loops);
}

#endif
__simd_vf__ inline void ZeroPacket(__ubuf__ int32_t* packet, uint16_t blocks) {
    auto mask=CreateMask<int32_t,MaskPattern::ALL>();
    RegTensor<int32_t> zero;Duplicate(zero,0);
    for(uint16_t i=0;i<blocks;++i)StoreAlign(packet+i*64,zero,mask);
}

#ifdef DEEPEP_LIQUID_LOCAL_A2
constexpr uint32_t termsAt=144*1024,termPitch=17,termRows=3;
static_assert(termsAt+termRows*termPitch*4<=168*1024);
// Four eight-lane groups share a warp. The fourth group is inactive for BS10.
// Sorting by (expert, original slot) preserves the exact FP32 sum order.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void PrepareTen(__gm__ const uint64_t* peers,
    __gm__ const int32_t* routes,__ubuf__ uint32_t* page,uint64_t probabilities,uint32_t rank,uint32_t w){
    uint32_t tid=Simt::GetThreadIdx<0>(),i=tid/8,s=tid%8,j=w+i*56;
    uint32_t e=j<160?uint32_t(routes[j*8+s])-rank*24:~0U;
    uint32_t key=e<24?8*e+s:~0U,order=0,base=i*8;
#pragma unroll
    for(uint32_t k=0;k<8;++k)order+=Simt::WarpShflSync(key,base+k)<key;
    uint32_t hits=Simt::WarpBallotSync(key!=~0U);
    if(j<160){auto* rec=page+i*termPitch;
        if(!s)rec[0]=Simt::Popc((hits>>base)&255U);
        if(key!=~0U){rec[1+order]=key;rec[9+order]=((__gm__ const uint32_t*)(peers[j/10]+probabilities))[(j%10)*8+s];}
    }
}
template<bool ReuseZero=false,bool Pipeline=false,bool FusedAccumulation=false,bool Prepared=false>
#else
template<bool ReuseZero = false, bool Pipeline = false, bool FusedAccumulation = false>
#endif
__aicore__ inline void Combine(__gm__ const uint64_t* peers, __gm__ const int32_t* routes,
    __gm__ const int32_t* rowMap, __gm__ int32_t* dot, __gm__ float* channels,
    __gm__ const float* scales, Config c, Layout l, uint32_t worker, uint32_t workers) {
    LocalTensor<int32_t> dots(TPosition::VECCALC,16384,4096);
    LocalTensor<float> chan(TPosition::VECCALC,32768,4096);
    LocalTensor<float> sums(TPosition::VECCALC,49152,4096);
    uint32_t nextBank=0;
    if constexpr(Pipeline) {
        SetFlag<HardEvent::MTE3_V>(0); SetFlag<HardEvent::MTE3_V>(1);
    }
    LocalTensor<int8_t> zeroPacket(TPosition::VECCALC,73728,4352);
    if constexpr(ReuseZero) {
        ZeroPacket(reinterpret_cast<__ubuf__ int32_t*>(zeroPacket.GetPhyAddr()),(l.returnStride+255)/256);
        Fence<HardEvent::V_MTE3>();
    }
    GlobalTensor<int32_t> gd;gd.SetGlobalBuffer(dot);
    GlobalTensor<float> gc;gc.SetGlobalBuffer(channels);
    for(uint32_t job=worker;job<c.world*c.bs;job+=workers) {
        const uint32_t source=job/c.bs,token=job%c.bs;
        int32_t order[8],expert[8];uint32_t hits=0;
#ifdef DEEPEP_LIQUID_LOCAL_A2
        LocalTensor<uint32_t> terms(TPosition::VECCALC,termsAt,termRows*termPitch);
        uint32_t off=(job/workers)*termPitch;
        if constexpr(Prepared){
            hits=terms.GetValue(off);for(uint32_t h=0;h<hits;++h){uint32_t key=terms.GetValue(off+1+h);
                order[h]=key%8;expert[h]=int32_t(c.rank*24+key/8);}
        }else
#endif
        for(uint32_t slot=0;slot<c.topk;++slot) {
            int32_t e=ReadGmBypassDCache(const_cast<__gm__ int32_t*>(routes)+job*c.topk+slot);
            if(e<int32_t(c.rank*c.experts) || e>=int32_t((c.rank+1)*c.experts))continue;
            uint32_t pos=hits;
            while(pos && expert[pos-1]>e) {
                expert[pos]=expert[pos-1];order[pos]=order[pos-1];--pos;
            }
            expert[pos]=e;order[pos]=slot;++hits;
        }
        auto* probability=reinterpret_cast<__gm__ const float*>(peers[source]+l.probabilities)+token*c.topk;
#ifdef DEEPEP_LIQUID_LOCAL_A2
        auto weightAt=[&](uint32_t h) __aicore__ {
#ifdef DEEPEP_LIQUID_LOCAL_A2
            if constexpr(Prepared)return terms.ReinterpretCast<float>().GetValue(off+9+h);
#endif
            return ReadFloat(probability+order[h]);
        };
#endif
        LocalTensor<int8_t> packet(TPosition::VECCALC,65536+(Pipeline ? nextBank*16384 : 0),4160);
        if constexpr(Pipeline) {
            if(hits)WaitFlag<HardEvent::MTE3_V>(nextBank);
        }
        const bool single = ReuseZero && c.rotate==256 && hits==1;
        if(single) {
            const uint32_t row=ReadGmBypassDCache(const_cast<__gm__ int32_t*>(rowMap)+(source*c.capacity+token)*c.topk+order[0]);
#ifdef DEEPEP_LIQUID_LOCAL_A2
            const float inputScale=ReadFloat(scales+row),weight=weightAt(0);
#else
            const float inputScale=ReadFloat(scales+row),weight=ReadFloat(probability+order[0]);
#endif
            DataCopy(dots,gd[uint64_t(row)*l.paddedH],c.hidden);
            DataCopy(chan,gc[uint64_t(expert[0]-c.rank*c.experts)*l.paddedH],c.hidden);
            Fence<HardEvent::MTE2_V>();
            Single(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(chan.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int8_t*>(packet.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(packet.GetPhyAddr()+c.hidden),inputScale,weight,c.hidden/64);
            Fence<HardEvent::V_MTE2>();
        }
        for(uint32_t hit=0;hit<hits && !single;++hit) {
            const uint32_t row=ReadGmBypassDCache(const_cast<__gm__ int32_t*>(rowMap)+(source*c.capacity+token)*c.topk+order[hit]);
#ifdef DEEPEP_LIQUID_LOCAL_A2
            const float inputScale=ReadFloat(scales+row),weight=weightAt(hit);
#else
            const float inputScale=ReadFloat(scales+row),weight=ReadFloat(probability+order[hit]);
#endif
            DataCopy(dots,gd[uint64_t(row)*l.paddedH],c.hidden);
            DataCopy(chan,gc[uint64_t(expert[hit]-c.rank*c.experts)*l.paddedH],c.hidden);
            Fence<HardEvent::MTE2_V>();
            Accumulate<FusedAccumulation>(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(chan.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr()),inputScale,weight,c.hidden/64,hit==0);
            Fence<HardEvent::V_MTE2>();
        }
        if((hits || !ReuseZero) && !single)Quantize(reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int8_t*>(packet.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(packet.GetPhyAddr()+c.hidden),c.hidden/64,hits==0);
        if(hits || !ReuseZero)Fence<HardEvent::V_MTE3>();
        GlobalTensor<int8_t> remote;
        remote.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(peers[source])+l.returned+
            (uint64_t(c.rank)*c.capacity+token)*l.returnStride);
        if(hits || !ReuseZero)DataCopy(remote,packet,uint32_t(l.returnStride));
        else DataCopy(remote,zeroPacket,uint32_t(l.returnStride));
        if constexpr(Pipeline) {
            if(hits) { SetFlag<HardEvent::MTE3_V>(nextBank); nextBank^=1; }
        } else Fence<HardEvent::MTE3_V>();
    }
    if constexpr(Pipeline) {
        WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
    }
    Fence<HardEvent::MTE3_S>();
}

template<bool Fused = false>
__simd_vf__ inline void FoldRow(__ubuf__ int8_t* packets, __ubuf__ bfloat16_t* output,
    uint16_t loops,uint32_t pitch,uint16_t peers) {
    auto mask=CreateMask<float,MaskPattern::ALL>();
    RegTensor<int8_t> codes;
    RegTensor<int32_t> integers;
    RegTensor<float> value,scale,sum;
    RegTensor<bfloat16_t> rounded;
    for(uint16_t i=0;i<loops;++i) {
        Duplicate(sum,0.0f);
        for(uint16_t peer=0;peer<peers;++peer) {
            LoadAlign<int8_t,LoadDist::DIST_UNPACK4_B8>(codes,packets+peer*pitch+i*64);
            Cast<int32_t,int8_t,extend>(integers,codes,mask);
            Cast<float,int32_t,toFloat>(value,integers,mask);
            LoadAlign<float,LoadDist::DIST_BRC_B32>(scale,
                reinterpret_cast<__ubuf__ float*>(packets+peer*pitch+loops*64));
            if constexpr(Fused) MulAddDst(sum,value,scale,mask);
            else { Mul(value,value,scale,mask); Add(sum,sum,value,mask); }
        }
        Cast<bfloat16_t,float,toBf16>(rounded,sum,mask);
        StoreAlign<bfloat16_t,StoreDist::DIST_PACK_B32>(output+i*64,rounded,mask);
    }
}

#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
// ReturnRankSync has retired the private metadata and all remote packet writes.
// V retires an input bank; MTE3 retires a separate output bank.
// This AIV's source-side Fold descriptor outlives its private sending directory.
// (first peer, log2 stride, number of packets): missing peers within the span
// contain this generation's zero packets. A completely empty token reads none.
constexpr uint32_t foldPlanAt=160*1024,foldSlots=16;
static_assert(foldPlanAt+foldSlots*4<=168*1024);
__simt_callee__ inline uint32_t FoldDescriptor(uint32_t mask){
    if(!mask)return 0;
    const uint32_t first=__builtin_ctz(mask),last=31U-__builtin_clz(mask),v=mask>>first;
    const uint32_t lg=(v&0xaaaaU)?0U:(v&0x4444U)?1U:(v&0x1010U)?2U:3U;
    return first|(lg<<4)|((((last-first)>>lg)+1)<<8);
}
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void SourceSpans(__gm__ const int32_t* ids,__ubuf__ uint32_t* plan,uint32_t bs,uint32_t w,uint32_t workers){
    const uint32_t j=Simt::GetThreadIdx<0>(),token=w+j*workers;
    if(token<bs){uint32_t mask=0;
#pragma unroll
        for(uint32_t s=0;s<8;s++){const uint32_t id=uint32_t(ids[8*token+s]);if(id<384)mask|=1U<<(id/24);}
        plan[j]=FoldDescriptor(mask);
    }
}
__aicore__ inline void PrepareFold(__gm__ const int32_t* ids,uint32_t bs,uint32_t w,uint32_t workers){
    LocalTensor<uint32_t> plan(TPosition::VECCALC,foldPlanAt,foldSlots);
    Simt::VF_CALL<SourceSpans>(Simt::Dim3{32},ids,(__ubuf__ uint32_t*)plan.GetPhyAddr(),bs,w,workers);
}

template<bool PrivateSpan=false>
__aicore__ inline void FoldNextToken(__gm__ uint8_t* wire,__gm__ bfloat16_t* y,
    const Config& c,const Layout& l,uint32_t worker,uint32_t workers) {
    if(worker>=c.bs)return;
    constexpr uint32_t width=3840,pitch=width+32,packetAt=16*1024,packetBank=64*1024,outputAt=144*1024,outputBank=8*1024;
    static_assert(16*pitch<=packetBank && packetAt+2*packetBank<=outputAt && width*2<=outputBank && outputAt+2*outputBank<=168*1024);
    const uint32_t stride=c.capacity*l.returnStride, rows=1+(c.bs-1-worker)/workers, banks=rows==1?1:2;
    GlobalTensor<int8_t> src;src.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(wire));GlobalTensor<bfloat16_t> dst;dst.SetGlobalBuffer(y);
    static_assert(outputAt+2*outputBank<=foldPlanAt);
    LocalTensor<uint32_t> spans(TPosition::VECCALC,foldPlanAt,foldSlots);
    auto fetch=[&](uint32_t bank,uint32_t token,uint32_t j) __aicore__ {
        LocalTensor<int8_t> input(TPosition::VECCALC,packetAt+bank*packetBank,16*pitch);
        if constexpr(PrivateSpan){
            const uint32_t d=spans.GetValue(j),n=d>>8,from=d&15U,step=1U<<((d>>4)&3U);
            if(n)DataCopyPad(input,src[l.returned+uint64_t(token)*l.returnStride+uint64_t(from)*stride],
                             DataCopyExtParams{uint16_t(n),width+4U,step*stride-width-4,0U,0U},DataCopyPadExtParams<int8_t>{false,0,0,0});
        }else DataCopyPad(input,src[l.returned+uint64_t(token)*l.returnStride],DataCopyExtParams{16U,width+4U,stride-width-4,0U,0U},DataCopyPadExtParams<int8_t>{false,0,0,0});
        SetFlag<HardEvent::MTE2_V>(bank);
    };
    for(uint32_t b=0;b<banks;++b){SetFlag<HardEvent::MTE3_V>(b);fetch(b,worker+b*workers,b);}
    for(uint32_t j=0;j<rows;++j) {
        const uint32_t b=j&1,token=worker+j*workers;
        LocalTensor<int8_t> input(TPosition::VECCALC,packetAt+b*packetBank,16*pitch);
        LocalTensor<bfloat16_t> out(TPosition::VECCALC,outputAt+b*outputBank,width);
        WaitFlag<HardEvent::MTE2_V>(b);WaitFlag<HardEvent::MTE3_V>(b);
        if constexpr(PrivateSpan){
            const uint32_t n=spans.GetValue(j)>>8;
            if(n==8)FoldRow<false>((__ubuf__ int8_t*)input.GetPhyAddr(),(__ubuf__ bfloat16_t*)out.GetPhyAddr(),width/64,pitch,8);
            else FoldRow<false>((__ubuf__ int8_t*)input.GetPhyAddr(),(__ubuf__ bfloat16_t*)out.GetPhyAddr(),width/64,pitch,uint16_t(n));
        }else FoldRow<false>(reinterpret_cast<__ubuf__ int8_t*>(input.GetPhyAddr()),reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr()),width/64,pitch,16);
        if(j+2<rows)SetFlag<HardEvent::V_MTE2>(b);
        SetFlag<HardEvent::V_MTE3>(b);WaitFlag<HardEvent::V_MTE3>(b);
        DataCopy(dst[uint64_t(token)*width],out,width);SetFlag<HardEvent::MTE3_V>(b);
        if(j+2<rows){WaitFlag<HardEvent::V_MTE2>(b);fetch(b,token+2*workers,j+2);}
    }
    for(uint32_t b=0;b<banks;++b)WaitFlag<HardEvent::MTE3_V>(b);
    Fence<HardEvent::MTE3_S>();
}
#endif

#ifdef DEEPEP_LIQUID_LOCAL_A2
template<bool Fused=false,bool WideTen=false>
#else
template<bool Fused=false>
#endif
__aicore__ inline void Fold(__gm__ uint8_t* wire,__gm__ bfloat16_t* y,
    Config c,Layout l,uint32_t worker,uint32_t workers) {
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    if constexpr(!Fused)if((c.bs==448 || c.bs==512) && c.hidden==3840 && c.world==16){FoldNextToken(wire,y,c,l,worker,workers);return;}
#endif
#ifdef DEEPEP_LIQUID_LOCAL_A2
    const uint32_t tile=WideTen?768U:(c.bs<=10?128U:c.hidden),tiles=c.hidden/tile,pitch=tile+32;
#else
    const uint32_t tile=c.bs<=10 ? 128U : c.hidden,tiles=c.hidden/tile,pitch=tile+32;
#endif
    LocalTensor<int8_t> packets(TPosition::VECCALC,16384,16*4128);
    LocalTensor<bfloat16_t> output(TPosition::VECCALC,90112,4096);
    GlobalTensor<int8_t> source;source.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(wire));
    GlobalTensor<bfloat16_t> target;target.SetGlobalBuffer(y);
    const uint32_t stride=c.capacity*l.returnStride;
    for(uint32_t job=worker;job<c.bs*tiles;job+=workers) {
        const uint32_t token=job/tiles,col=job%tiles*tile;
        const uint64_t offset=l.returned+uint64_t(token)*l.returnStride;
        if(tile==c.hidden) {
            DataCopyPad(packets,source[offset],DataCopyExtParams{uint16_t(c.world),tile+4U,stride-tile-4,0U,0U},
                DataCopyPadExtParams<int8_t>{false,0,0,0});
        } else {
            DataCopyPad(packets,source[offset+col],DataCopyExtParams{uint16_t(c.world),tile,stride-tile,1U,0U},
                DataCopyPadExtParams<int8_t>{false,0,0,0});
            DataCopyPad(packets[tile],source[offset+c.hidden],DataCopyExtParams{uint16_t(c.world),4U,stride-4,tile/32,0U},
                DataCopyPadExtParams<int8_t>{false,0,0,0});
        }
        Fence<HardEvent::MTE2_V>();
        FoldRow<Fused>(reinterpret_cast<__ubuf__ int8_t*>(packets.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t*>(output.GetPhyAddr()),tile/64,pitch,c.world);
        Fence<HardEvent::V_MTE3>();
        DataCopy(target[uint64_t(token)*c.hidden+col],output,tile);
        Fence<HardEvent::MTE3_MTE2>();
    }
    Fence<HardEvent::MTE3_S>();
}
}
#endif
}
