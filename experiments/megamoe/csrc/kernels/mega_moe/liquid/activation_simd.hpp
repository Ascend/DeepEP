// Copyright (c) 2026, Lu Lu
#pragma once
#include "quant_pack.hpp"
namespace MegaMoeLiquid {
#ifdef __DAV_C310_VEC__
namespace SimdActivation {
using namespace AscendC;
using namespace AscendC::Reg;
constexpr CastTrait toFloat = {RegLayout::ZERO,SatMode::UNKNOWN,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr CastTrait toBf16 = {RegLayout::ZERO,SatMode::NO_SAT,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr CastTrait fromBf16 = {RegLayout::ZERO,SatMode::UNKNOWN,MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
constexpr DivSpecificMode preciseDiv = {MaskMergeMode::ZEROING,true};
// Match SIMT's intrinsic reciprocal before BF16 rounding. The row scale
// retains compensated division; INT8 codes use the golden's 127 / peak.
constexpr DivSpecificMode simtDiv = {MaskMergeMode::ZEROING,false,DivAlgo::PRECISION_1ULP_FTZ_TRUE};

template<bool Pack32, bool NativeRatio = false>
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
__simd_callee__ inline void RowBody(
#else
__simd_vf__ inline void Row(
#endif
__ubuf__ bfloat16_t* input, __ubuf__ float* smooth,
    __ubuf__ float* values, __ubuf__ int8_t* codes, __ubuf__ float* scaleOut, uint16_t loops) {
    auto mask=CreateMask<float,MaskPattern::ALL>();
    auto one=CreateMask<float,MaskPattern::VL1>();
    RegTensor<bfloat16_t> gateRaw,upRaw,rounded;
    RegTensor<float> gate,up,value,z,inv,unit,smoothing,absolute,maximum;
    Duplicate(unit,1.0f);
    Duplicate(maximum,0.0f);
    for(uint16_t i=0;i<loops;++i) {
        LoadAlign<bfloat16_t,LoadDist::DIST_UNPACK_B16>(gateRaw,input+i*64);
        LoadAlign<bfloat16_t,LoadDist::DIST_UNPACK_B16>(upRaw,input+(loops+i)*64);
        Cast<float,bfloat16_t,fromBf16>(gate,gateRaw,mask);
        Cast<float,bfloat16_t,fromBf16>(up,upRaw,mask);
        Muls(z,gate,-1.0f,mask);
        Exp(z,z,mask);
        Adds(z,z,1.0f,mask);
        Div<float,&simtDiv>(inv,unit,z,mask);
        Mul(value,gate,inv,mask);
        Mul(value,value,up,mask);
        Cast<bfloat16_t,float,toBf16>(rounded,value,mask);
        Cast<float,bfloat16_t,fromBf16>(value,rounded,mask);
        LoadAlign(smoothing,smooth+i*64);
        Mul(value,value,smoothing,mask);
        Abs(absolute,value,mask);
        Max(maximum,maximum,absolute,mask);
        StoreAlign(values+i*64,value,mask);
    }
    ReduceMax(maximum,maximum,mask);
    Duplicate(maximum,maximum,mask);
    RegTensor<float> factor,negativeFactor,inverseFactor,scale,remainder,reciprocal,zero;
    Duplicate(factor,127.0f); Duplicate(negativeFactor,-127.0f);
    Duplicate(inverseFactor,1.0f/127.0f); Duplicate(zero,0.0f);
    Div<float,&preciseDiv>(scale,maximum,factor,mask);
    Adds(remainder,maximum,0.0f,mask);
    MulAddDst(remainder,scale,negativeFactor,mask);
    MulAddDst(scale,remainder,inverseFactor,mask);
    // Golden dispatch uses 127 / peak, with zero codes for tiny scales.
    Maxs(maximum,maximum,1e-32f,mask);
    if constexpr(NativeRatio) Div<float,&simtDiv>(reciprocal,factor,maximum,mask);
    else Div<float,&preciseDiv>(reciprocal,factor,maximum,mask);
    MaskReg active;
    CompareScalar<float,CMPMODE::GT>(active,scale,1e-32f,mask);
    Select(reciprocal,reciprocal,zero,active);
    StoreAlign<float,StoreDist::DIST_FIRST_ELEMENT_B32>(scaleOut,scale,one);
    RegTensor<float> ratio;
    for (uint16_t i=0;i<loops;++i) {
        LoadAlign(value,values+i*64);
        Mul(ratio,value,reciprocal,mask);
        Mins(ratio,ratio,127.0f,mask); Maxs(ratio,ratio,-127.0f,mask);
        QuantPack::Store<Pack32>(codes+i*64,ratio,mask);
    }
}

#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
template<bool Pack32, bool NativeRatio=false>
__simd_vf__ inline void Row(__ubuf__ bfloat16_t* in,__ubuf__ float* sm,__ubuf__ float* val,__ubuf__ int8_t* codes,__ubuf__ float* scale,uint16_t loops){
    RowBody<Pack32,NativeRatio>(in,sm,val,codes,scale,loops);
}
#endif
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
// One issue covers four independent *whole* rows. Each row retains its own
// peak, BF16 rounding, scale, FP32 scratch and output. Scale slots are 32B apart.
__aicore__ inline void FourVF(__ubuf__ bfloat16_t* in,__ubuf__ float* sm,__ubuf__ float* tmp,
    __ubuf__ int8_t* codes,__ubuf__ float* scales,uint16_t n){
    __VEC_SCOPE__ {
        for(uint16_t r=0;r<n;++r)RowBody<false,true>(in+uint32_t(r)*2560,sm,tmp+uint32_t(r)*1280,
            codes+uint32_t(r)*1280,scales+uint32_t(r)*8,20);
    }
}
__aicore__ inline void FourRows(__gm__ bfloat16_t* y1,__gm__ float* smooth,__gm__ int8_t* a2,__gm__ float* rowScales,
    uint32_t rows,uint32_t w,uint32_t workers){
    constexpr uint32_t width=1280,firstBank=8*1024,bankSize=46*1024,inBytes=4*2560*2,tmpBytes=4*width*4,outBytes=4*width;
    static_assert(width*4<=firstBank && inBytes+tmpBytes+outBytes+4*32<=bankSize && firstBank+2*bankSize<=112*1024);
    const uint32_t tiles=(rows+3)/4;if(w>=tiles)return;
    GlobalTensor<bfloat16_t> src;src.SetGlobalBuffer(y1);GlobalTensor<float> gs,ss;gs.SetGlobalBuffer(smooth);ss.SetGlobalBuffer(rowScales);
    GlobalTensor<int8_t> dst;dst.SetGlobalBuffer(a2);LocalTensor<float> sm(TPosition::VECCALC,0,width);DataCopy(sm,gs,width);
    const uint32_t count=1+(tiles-1-w)/workers,banks=count>1?2:1;
    auto load=[&](uint32_t bank,uint32_t t) __aicore__ {
        const uint32_t row=t*4,n=rows-row<4?rows-row:4;LocalTensor<bfloat16_t> in(TPosition::VECCALC,firstBank+bank*bankSize,4*2560);
        WaitFlag<HardEvent::V_MTE2>(bank);DataCopy(in,src[uint64_t(row)*2560],n*2560);SetFlag<HardEvent::MTE2_V>(bank);
    };
    for(uint32_t b=0;b<banks;++b){SetFlag<HardEvent::V_MTE2>(b);SetFlag<HardEvent::MTE3_V>(b);load(b,w+b*workers);}
    for(uint32_t j=0;j<count;++j){const uint32_t b=j&1U,t=w+j*workers,row=t*4,n=rows-row<4?rows-row:4,at=firstBank+b*bankSize;
        LocalTensor<bfloat16_t> in(TPosition::VECCALC,at,4*2560);LocalTensor<float> tmp(TPosition::VECCALC,at+inBytes,4*width);
        LocalTensor<int8_t> out(TPosition::VECCALC,at+inBytes+tmpBytes,4*width);LocalTensor<float> sf(TPosition::VECCALC,at+inBytes+tmpBytes+outBytes,32);
        WaitFlag<HardEvent::MTE2_V>(b);WaitFlag<HardEvent::MTE3_V>(b);FourVF((__ubuf__ bfloat16_t*)in.GetPhyAddr(),(__ubuf__ float*)sm.GetPhyAddr(),
            (__ubuf__ float*)tmp.GetPhyAddr(),(__ubuf__ int8_t*)out.GetPhyAddr(),(__ubuf__ float*)sf.GetPhyAddr(),uint16_t(n));
        SetFlag<HardEvent::V_MTE2>(b);SetFlag<HardEvent::V_MTE3>(b);WaitFlag<HardEvent::V_MTE3>(b);
        DataCopy(dst[uint64_t(row)*width],out,n*width);DataCopyPad(ss[row],sf,DataCopyExtParams{uint16_t(n),4U,0U,0U,0U});SetFlag<HardEvent::MTE3_V>(b);
        if(j+2<count)load(b,t+2*workers);
    }
    for(uint32_t b=0;b<banks;++b){WaitFlag<HardEvent::V_MTE2>(b);WaitFlag<HardEvent::MTE3_V>(b);}
}
#endif

constexpr uint32_t smoothOffset = 16 * 1024;
constexpr uint32_t scratchOffset = smoothOffset + 1536 * 4;
constexpr uint32_t inputBytes = 1536 * 4;
constexpr uint32_t valueBytes = 1536 * 4;
constexpr uint32_t packetBytes = 1536 + 32;
constexpr uint32_t bankBytes = inputBytes + valueBytes + packetBytes;
static_assert(scratchOffset + 2 * bankBytes <= 128 * 1024);

__aicore__ inline void Prefetch(GlobalTensor<bfloat16_t> source, uint32_t row,
    uint32_t bank, uint32_t width) {
    LocalTensor<bfloat16_t> input(TPosition::VECCALC,scratchOffset+bank*bankBytes,3072);
    WaitFlag<HardEvent::V_MTE2>(bank);
    DataCopy(input,source[uint64_t(row)*width*2],width*2);
    SetFlag<HardEvent::MTE2_V>(bank);
}

template<bool Pack32 = false, bool NativeRatio = false>
__aicore__ inline void Run(
    __gm__ const bfloat16_t* y1, __gm__ int32_t* dot, __gm__ const float* smooth,
    __gm__ const float* channels, __gm__ const float* inScales, __gm__ const int32_t* experts,
    __gm__ int8_t* codes, __gm__ float* scales, uint32_t rows, uint32_t width,
    uint32_t stride, uint32_t paddedH, uint32_t worker, uint32_t workers) {
    if(worker>=rows)return;
    GlobalTensor<bfloat16_t> source;source.SetGlobalBuffer(const_cast<__gm__ bfloat16_t*>(y1));
    GlobalTensor<float> gs,goScale;gs.SetGlobalBuffer(const_cast<__gm__ float*>(smooth));
    goScale.SetGlobalBuffer(scales);
    GlobalTensor<int8_t> go;go.SetGlobalBuffer(codes);
    LocalTensor<float> smoothing(TPosition::VECCALC,smoothOffset,1536);
    DataCopy(smoothing,gs,width);
    const uint32_t active=worker+workers<rows?2:1;
    for(uint32_t bank=0;bank<active;++bank) {
        SetFlag<HardEvent::V_MTE2>(bank);
        SetFlag<HardEvent::MTE3_V>(bank);
        Prefetch(source,worker+bank*workers,bank,width);
    }
    for(uint32_t row=worker,bank=0;row<rows;row+=workers,bank^=1U) {
        const uint32_t offset=scratchOffset+bank*bankBytes;
        LocalTensor<bfloat16_t> input(TPosition::VECCALC,offset,3072);
        LocalTensor<float> values(TPosition::VECCALC,offset+inputBytes,1536);
        LocalTensor<int8_t> output(TPosition::VECCALC,offset+inputBytes+valueBytes,packetBytes);
        LocalTensor<float> scale(TPosition::VECCALC,offset+inputBytes+valueBytes+width,8);
        WaitFlag<HardEvent::MTE2_V>(bank);
        WaitFlag<HardEvent::MTE3_V>(bank);
        Row<Pack32,NativeRatio>(reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(smoothing.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(values.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int8_t*>(output.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(scale.GetPhyAddr()),width/64);
        SetFlag<HardEvent::V_MTE2>(bank);
        SetFlag<HardEvent::V_MTE3>(bank);
        WaitFlag<HardEvent::V_MTE3>(bank);
        DataCopy(go[uint64_t(row)*stride],output,width);
        DataCopyPad(goScale[row],scale,DataCopyExtParams{1U,4U,0U,0U,0U});
        SetFlag<HardEvent::MTE3_V>(bank);
        if(row+2*workers<rows)Prefetch(source,row+2*workers,bank,width);
    }
    for(uint32_t bank=0;bank<active;++bank) {
        WaitFlag<HardEvent::V_MTE2>(bank);
        WaitFlag<HardEvent::MTE3_V>(bank);
    }
}
}
#endif
}
