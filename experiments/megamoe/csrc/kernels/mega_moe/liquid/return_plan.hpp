#pragma once
#include <kernel_operator.h>
#include "layout.hpp"
namespace MegaMoeLiquid::ReturnPlan {
#ifdef __DAV_C310_VEC__
using namespace AscendC;
using namespace AscendC::Reg;
// 0: empty; single: (local expert << 4) | (slot+1); all ones: use sorted multihit path.
__aicore__ inline void Classify(__ubuf__ uint32_t* ids,__ubuf__ uint32_t* output,uint32_t base,uint32_t experts,uint32_t n) {
    __VEC_SCOPE__ {
        auto active=UpdateMask<uint32_t>(n);RegTensor<int32_t> lanes;Arange(lanes,0);
        RegTensor<uint32_t> stride,id,local,zero,one,many,count,desc,hit,packed;
        Muls(stride,reinterpret_cast<RegTensor<uint32_t>&>(lanes),8U,active);
        Duplicate(zero,0U);Duplicate(one,1U);Duplicate(many,~0U);Duplicate(count,0U);Duplicate(desc,0U);
        for(uint16_t slot=0;slot<8;++slot) {
            Gather<uint32_t,uint32_t,uint32_t>(id,ids+slot,stride,active);
            Adds(local,id,0U-base,active);MaskReg owned;Compares<uint32_t,CMPMODE::LT>(owned,local,experts,active);
            Select(hit,one,zero,owned);Add(count,count,hit,active);
            Muls(packed,local,16U,active);Adds(packed,packed,uint32_t(slot)+1,active);Select(desc,packed,desc,owned);
        }
        MaskReg multi;Compares<uint32_t,CMPMODE::GT>(multi,count,1U,active);Select(desc,many,desc,multi);
        StoreAlign(output,desc,active);
    }
}
__aicore__ inline void Run(GM_ADDR routes,GM_ADDR scratch,const Config& c,const Layout& l,uint32_t worker,uint32_t workers) {
    LocalTensor<uint32_t> keys(TPosition::VECCALC,16*1024,64*8),out(TPosition::VECCALC,18*1024,64);
    GlobalTensor<uint32_t> gi,go;gi.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(routes));go.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(scratch+l.peerValues));
    const uint32_t tokens=c.world*c.bs;
    for(uint32_t t=worker*64;t<tokens;t+=workers*64) {
        const uint32_t n=tokens-t<64?tokens-t:64;
        DataCopy(keys,gi[t*8],n*8);SetFlag<HardEvent::MTE2_V>(3);WaitFlag<HardEvent::MTE2_V>(3);
        Classify(reinterpret_cast<__ubuf__ uint32_t*>(keys.GetPhyAddr()),reinterpret_cast<__ubuf__ uint32_t*>(out.GetPhyAddr()),c.rank*c.experts,c.experts,n);
        SetFlag<HardEvent::V_MTE3>(3);WaitFlag<HardEvent::V_MTE3>(3);
        DataCopyPad(go[t],out,DataCopyExtParams{1U,n*4,0U,0U,0U});SetFlag<HardEvent::MTE3_MTE2>(3);WaitFlag<HardEvent::MTE3_MTE2>(3);
    }
}
#endif
}
