#pragma once
#include "active_rows.hpp"
#include "vector.hpp"
namespace MegaMoeLiquid::InboxHoles {
#ifdef __DAV_C310_VEC__
using namespace AscendC;
// For one 16-token slab and one sending rank, an absent source slot must contain
// this generation's zero packet. A present slot is written solely by its sender.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void Masks(__gm__ const int32_t* ids,__ubuf__ uint32_t* masks,uint32_t bs,uint32_t worker,uint32_t workers){
    const uint32_t lane=Simt::GetThreadIdx<0>(),slabs=(bs+15)/16;uint32_t i=0;
    for(uint32_t j=worker;j<16*slabs;j+=workers,++i){const uint32_t peer=j/slabs,t=j%slabs*16+lane;bool miss=lane<16 && t<bs;
        if(miss){
#pragma unroll
            for(uint32_t k=0;k<8;++k)if(uint32_t(ids[t*8+k])-peer*24<24)miss=false;
        }
        const uint32_t bits=Simt::WarpBallotSync(miss);if(!lane)masks[i]=bits;
    }
}
__aicore__ inline void Clear(GM_ADDR wire,__gm__ const int32_t* ids,const Config& c,const Layout& l,uint32_t worker,uint32_t workers){
    static_assert(64*1024 < 80*1024 && 80*1024+32*4 <= PrivateReturn::at);
    const uint32_t slabs=(c.bs+15)/16,stride=l.returnStride;
    LocalTensor<uint32_t> masks(TPosition::VECCALC,80*1024,32);
    LocalTensor<int8_t> zeros(TPosition::VECCALC,0,64*1024);
    Simt::VF_CALL<Masks>(Simt::Dim3{32},ids,reinterpret_cast<__ubuf__ uint32_t*>(masks.GetPhyAddr()),c.bs,worker,workers);
    SetFlag<HardEvent::V_S>(3);WaitFlag<HardEvent::V_S>(3);
    SimdPeer::ZeroPacket(reinterpret_cast<__ubuf__ int32_t*>(zeros.GetPhyAddr()),(16*stride+255)/256);SimdPeer::Fence<HardEvent::V_MTE3>();
    GlobalTensor<int8_t> dst;dst.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(wire)+l.returned);uint32_t i=0;
    for(uint32_t j=worker;j<16*slabs;j+=workers,++i){uint32_t bits=masks.GetValue(i);const uint32_t base=(j/slabs*c.capacity+j%slabs*16)*stride;
        while(bits){const uint32_t start=__builtin_ctz(bits);bits&=bits-1;uint32_t n=1,step=1;
            if(bits){const uint32_t second=__builtin_ctz(bits);step=second-start;bits&=bits-1;n=2;
                while(bits && uint32_t(__builtin_ctz(bits))==start+n*step){bits&=bits-1;++n;}}
            DataCopyPad(dst[base+start*stride],zeros,DataCopyExtParams{uint16_t(n),stride,0U,(step-1)*stride,0U});
        }
    }
    SimdPeer::Fence<HardEvent::MTE3_S>();
}
#endif
}
