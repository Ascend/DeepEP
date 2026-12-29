#pragma once
#include <kernel_operator.h>
#include "layout.hpp"
namespace MegaMoeLiquid::InputH256 {
#ifdef __DAV_C310_VEC__
using namespace AscendC;
using namespace AscendC::Reg;
constexpr CastTrait extend={RegLayout::ZERO,SatMode::UNKNOWN,MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
constexpr CastTrait asFloat={RegLayout::ZERO,SatMode::UNKNOWN,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr CastTrait roundBF={RegLayout::ZERO,SatMode::NO_SAT,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr CastTrait roundFP4={RegLayout::ZERO,SatMode::UNKNOWN,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
__simd_callee__ inline void Load64(RegTensor<float>& dst,__ubuf__ int8_t* x,RegTensor<float>& scale,MaskReg& mask){
    RegTensor<int8_t> bytes;RegTensor<int32_t> i32;RegTensor<bfloat16_t> bf;
    LoadAlign<int8_t,LoadDist::DIST_UNPACK4_B8>(bytes,x);Cast<int32_t,int8_t,extend>(i32,bytes,mask);Cast<float,int32_t,asFloat>(dst,i32,mask);
    Mul(dst,dst,scale,mask);Cast<bfloat16_t,float,roundBF>(bf,dst,mask);Cast<float,bfloat16_t,extend>(dst,bf,mask);
}
__simd_callee__ inline void Slice64(RegTensor<bfloat16_t>& result,RegTensor<float>& v,__ubuf__ uint8_t* outscale,MaskReg& mask,MaskReg& lo){
    RegTensor<bfloat16_t> bf;RegTensor<float> abs,z,a,b,maximum,norm;RegTensor<uint32_t> ea,eb,exp,factor,c254;
    Muls(v,v,0.0625f,mask);Cast<bfloat16_t,float,roundBF>(bf,v,mask);Cast<float,bfloat16_t,extend>(v,bf,mask);Abs(abs,v,mask);Duplicate(z,0.f);
    Select(a,abs,z,lo);Select(b,z,abs,lo);ReduceMax(a,a,mask);ReduceMax(b,b,mask);
    ShiftRights(ea,reinterpret_cast<RegTensor<uint32_t>&>(a),int16_t(23),mask);ShiftRights(eb,reinterpret_cast<RegTensor<uint32_t>&>(b),int16_t(23),mask);
    Maxs(ea,ea,2U,mask);Maxs(eb,eb,2U,mask);Adds(ea,ea,~1U,mask);Adds(eb,eb,~1U,mask);
    auto first=CreateMask<uint8_t,MaskPattern::VL1>();StoreAlign<uint8_t,StoreDist::DIST_FIRST_ELEMENT_B8>(outscale,reinterpret_cast<RegTensor<uint8_t>&>(ea),first);StoreAlign<uint8_t,StoreDist::DIST_FIRST_ELEMENT_B8>(outscale+1,reinterpret_cast<RegTensor<uint8_t>&>(eb),first);
    Duplicate(ea,ea,mask);Duplicate(eb,eb,mask);Select(exp,ea,eb,lo);Duplicate(c254,254U);Sub(factor,c254,exp,mask);ShiftLefts(factor,factor,int16_t(23),mask);Mul(norm,v,reinterpret_cast<RegTensor<float>&>(factor),mask);
    // E2M1 uses positive zero for both signs of any magnitude rounding to code zero.
    Abs(abs,norm,mask);MaskReg nonzero;Compares<float,CMPMODE::GT>(nonzero,abs,0.25f,mask);Select(norm,norm,z,nonzero);Cast<bfloat16_t,float,roundBF>(result,norm,mask);
}
__simd_callee__ inline void Encode128(RegTensor<float>& a,RegTensor<float>& b,__ubuf__ uint8_t* code,__ubuf__ uint8_t* sf,MaskReg& mask,MaskReg& lo){
    RegTensor<bfloat16_t> x,y,packed,unused;RegTensor<fp4x2_e2m1_t> q;Slice64(x,a,sf,mask,lo);Slice64(y,b,sf+2,mask,lo);
    DeInterleave(packed,unused,x,y);auto halfMask=CreateMask<bfloat16_t,MaskPattern::ALL>();Cast<fp4x2_e2m1_t,bfloat16_t,roundFP4>(q,packed,halfMask);
    StoreAlign<uint8_t,StoreDist::DIST_PACK4_B32>(code,reinterpret_cast<RegTensor<uint8_t>&>(q),halfMask);
}
__simd_vf__ inline void Row(__ubuf__ int8_t* x,__ubuf__ float* scale,__ubuf__ uint8_t* packet,uint16_t n){
    auto mask=CreateMask<float,MaskPattern::ALL>();uint32_t half=32;auto lo=UpdateMask<float>(half);RegTensor<float> s,a,b,c,d,e0,o0,e1,o1;
    for(uint16_t r=0;r<n;++r){LoadAlign<float,LoadDist::DIST_BRC_B32>(s,scale+r);
        for(uint16_t group=0;group<15;++group){auto* base=x+r*3840+group*256;Load64(a,base,s,mask);Load64(b,base+64,s,mask);Load64(c,base+128,s,mask);Load64(d,base+192,s,mask);
            // Split even/odd, then concatenate sums followed by differences. After eight steps all eight index bits return to their original positions.
            for(uint16_t stage=0;stage<8;++stage){DeInterleave(e0,o0,a,b);DeInterleave(e1,o1,c,d);Add(a,e0,o0,mask);Add(b,e1,o1,mask);Sub(c,e0,o0,mask);Sub(d,e1,o1,mask);}
            auto* dst=packet+r*2048+group*128;auto* ds=packet+r*2048+1920+group*8;Encode128(a,b,dst,ds,mask,lo);Encode128(c,d,dst+64,ds+4,mask,lo);
        }
    }
}
__aicore__ inline void Ids(GM_ADDR ids,GM_ADDR wire,const Config& c,const Layout& l,uint32_t worker){
    if(worker!=1)return;GlobalTensor<int32_t> src,dst;src.SetGlobalBuffer((__gm__ int32_t*)ids);dst.SetGlobalBuffer((__gm__ int32_t*)(wire+l.routes));LocalTensor<int32_t> tmp(TPosition::VECCALC,0,4096);DataCopy(tmp,src,c.bs*8);SetFlag<HardEvent::MTE2_MTE3>(2);WaitFlag<HardEvent::MTE2_MTE3>(2);DataCopy(dst,tmp,c.bs*8);SetFlag<HardEvent::MTE3_S>(2);WaitFlag<HardEvent::MTE3_S>(2);
}
__aicore__ inline void Run(GM_ADDR x,GM_ADDR sc,GM_ADDR wire,const Config& c,const Layout& l,uint32_t worker,uint32_t workers){
    GlobalTensor<int8_t> src;src.SetGlobalBuffer((__gm__ int8_t*)x);GlobalTensor<float> scale;scale.SetGlobalBuffer((__gm__ float*)sc);GlobalTensor<uint8_t> dest;dest.SetGlobalBuffer(wire+l.input);
    LocalTensor<int8_t> in(TPosition::VECCALC,16*1024,4*3840);LocalTensor<float> s(TPosition::VECCALC,32*1024,8);LocalTensor<uint8_t> packet(TPosition::VECCALC,34*1024,4*2048);
    const uint32_t start=c.bs*worker/workers,end=c.bs*(worker+1)/workers;
    for(uint32_t first=start;first<end;first+=4){const uint32_t n=end-first<4?end-first:4;
        DataCopyPad(in,src[first*3840],DataCopyExtParams{1U,n*3840,0U,0U,0U},DataCopyPadExtParams<int8_t>{false,0,0,0});DataCopyPad(s,scale[first],DataCopyExtParams{1U,n*4,0U,0U,0U},DataCopyPadExtParams<float>{false,0,0,0});SetFlag<HardEvent::MTE2_V>(2);WaitFlag<HardEvent::MTE2_V>(2);
        Row((__ubuf__ int8_t*)in.GetPhyAddr(),(__ubuf__ float*)s.GetPhyAddr(),(__ubuf__ uint8_t*)packet.GetPhyAddr(),n);SetFlag<HardEvent::V_MTE3>(2);WaitFlag<HardEvent::V_MTE3>(2);
        DataCopyPad(dest[first*2040],packet,DataCopyExtParams{uint16_t(n),2040U,0U,0U,0U});SetFlag<HardEvent::MTE3_MTE2>(2);WaitFlag<HardEvent::MTE3_MTE2>(2);
    }
}
#endif
}
