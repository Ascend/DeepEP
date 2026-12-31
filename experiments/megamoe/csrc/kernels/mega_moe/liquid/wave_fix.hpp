#pragma once
#include "layout.hpp"
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <simt_api/device_functions.h>
#include <simt_api/device_sync_functions.h>
namespace MegaMoeLiquid::WaveFix {
constexpr uint32_t channels=24*3840, scaleL1=448*1024;
__aicore__ inline GM_ADDR Coeff(GM_ADDR s,const Layout& l){return s+l.sc-uint64_t(channels)*12;}
__aicore__ inline GM_ADDR Residual(GM_ADDR s,const Layout& l){return s+l.sc-uint64_t(channels)*4;}
#ifdef __DAV_C310_VEC__
using namespace AscendC;
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void Build(__gm__ uint32_t* in,__gm__ uint64_t* words,
    __gm__ uint32_t* residual,uint32_t w,uint32_t workers){
    for(uint32_t i=w*256+Simt::GetThreadIdx<0>();i<channels;i+=workers*256){
        const uint32_t bits=in[i],exp=bits&0x7f800000U;
        words[i]=(117U<<23)|(exp?(bits&0x807fe000U):0U);
        residual[i]=exp?exp:bits;
    }
    Simt::ThreadFence();
}
__aicore__ inline void Prepare(GM_ADDR s,GM_ADDR ch,const Layout& l,uint32_t w,uint32_t workers){
    Simt::VF_CALL<Build>(Simt::Dim3{256},(__gm__ uint32_t*)ch,(__gm__ uint64_t*)Coeff(s,l),
        (__gm__ uint32_t*)Residual(s,l),w,workers);
    SetFlag<HardEvent::V_S>(3);WaitFlag<HardEvent::V_S>(3);DataSyncBarrier<MemDsbT::DDR>();
}
#endif
#ifdef __DAV_C310_CUBE__
__aicore__ inline void Prefetch(__gm__ uint64_t* words,uint16_t blocks=1){
    AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(6);
    copy_gm_to_cbuf_align_v2((__cbuf__ uint32_t*)scaleL1,(__gm__ uint32_t*)words,0,blocks,256*8,0,0,true,0,28U*256*8,256U*8);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(6);
}
__aicore__ inline void Store(__gm__ half* out,uint32_t n,uint32_t m,uint32_t ix,uint32_t count){
    if(!ix)AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(6);
    copy_cbuf_to_fbuf((__fbuf__ uint64_t*)0,(__cbuf__ uint64_t*)scaleL1+ix*256,1,256*8/64,0,0);
    set_fpc(0);
    asc_copy_l0c2gm(out,(__cc__ int32_t*)0,256,m,n,(m+15)/16*16,asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
        asc_unit_flag_mode::DISABLE,QuantMode_t::VDEQF16,asc_relu_pre_mode::NONE,false,true,false,false);
    if(ix+1==count)AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(6);
}
#endif
}
