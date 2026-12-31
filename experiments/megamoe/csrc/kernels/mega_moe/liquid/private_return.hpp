#pragma once
#include "peer_simd.hpp"
namespace MegaMoeLiquid::PrivateReturn {
#ifdef __DAV_C310_VEC__
using namespace AscendC;
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
constexpr uint32_t at=113*1024,pitch=25,maxLocal=256;
#else
constexpr uint32_t at=112*1024,pitch=25,maxLocal=256;
#endif
static_assert(at+maxLocal*pitch*4<=168*1024);
// Four dense expert rows per warp. Within each eight-lane group a slot's
// ordinal is its position in the (expert, original slot) order.
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void Describe(__gm__ const uint32_t* ids,__gm__ const int32_t* routes,__gm__ const uint32_t* tags,
    __gm__ const uint32_t* weights,__ubuf__ uint32_t* page,uint32_t rows,uint32_t worker,uint32_t workers,uint32_t rank,uint32_t bs,uint32_t cap){
    const uint32_t tid=Simt::GetThreadIdx<0>(),slot=tid%8,base=(tid%32)&~7U;
    const uint32_t per=worker<rows?(rows-1-worker)/workers+1:0;
    for(uint32_t off=0;off<per;off+=32){const uint32_t ix=off+tid/8,row=worker+ix*workers;const bool valid=ix<per;
        uint32_t id=valid && !slot?ids[row]:0;id=Simt::WarpShflSync(id,base);
        const uint32_t src=id/(cap*8),token=id/8%cap,job=src*bs+token;
        uint32_t tag=valid && !slot?tags[job]:0;tag=Simt::WarpShflSync(tag,base);auto* rec=page+ix*pitch;
        if(tag==~0U){const uint32_t e=uint32_t(routes[8*job+slot])-rank*24,key=e<24?8*e+slot:~0U;
            uint32_t smallest=~0U,ord=0;
#pragma unroll
            for(uint32_t s=0;s<8;++s){const uint32_t k=Simt::WarpShflSync(key,base+s);smallest=k<smallest?k:smallest;ord+=k<key;}
            const uint32_t bits=Simt::WarpBallotSync(key!=~0U),hits=Simt::Popc((bits>>base)&255U);
            const bool owner=(id%8)==(smallest%8);
            if(!slot)rec[0]=owner?(hits<<24)|(src<<16)|token:0;
            if(owner && key!=~0U){rec[1+3*ord]=slot==id%8?(e<<16)|row:0x80000000U|(e<<16)|slot;rec[2+3*ord]=weights[8*job+slot];}
        }else if(valid && !slot){const uint32_t e=tag>>4;rec[0]=(1U<<24)|(src<<16)|token;rec[1]=(e<<16)|row;rec[2]=weights[8*job+id%8];}
    }
}
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void Factors(__ubuf__ uint32_t* page,__gm__ const uint32_t* map,__gm__ const uint32_t* scales,
    uint32_t count,uint32_t cap){const uint32_t tid=Simt::GetThreadIdx<0>(),part=tid%8;for(uint32_t i=tid/8;i<count;i+=32){auto* r=page+i*pitch;const uint32_t token=r[0];
        if(part<(token>>24)){const uint32_t v=r[1+part*3],exp=(v>>16)&255U;
            const uint32_t row=(v&0x80000000U)?map[(((token>>16)&255U)*cap+(token&65535U))*8+(v&7U)]:(v&65535U);
            r[1+part*3]=(exp<<16)|row;r[3+part*3]=scales[row];}}
}
__aicore__ inline LocalTensor<uint32_t> Page(){return LocalTensor<uint32_t>(TPosition::VECCALC,at,maxLocal*pitch);}
__aicore__ inline void Prepare(GM_ADDR scratch,const Config& c,const Layout& l,uint32_t rows,uint32_t w,uint32_t workers){
    auto* ids=(__gm__ uint32_t*)(scratch+l.identities);auto* tags=(__gm__ uint32_t*)(scratch+l.peerValues);
    Simt::VF_CALL<InverseRows>(Simt::Dim3{threads},(__gm__ int32_t*)ids,(__gm__ int32_t*)(scratch+l.rowMap),rows,w,workers);
    Simt::VF_CALL<Describe>(Simt::Dim3{256},ids,(__gm__ int32_t*)(scratch+l.routeTable),tags,tags+c.world*c.capacity,(__ubuf__ uint32_t*)Page().GetPhyAddr(),rows,w,workers,c.rank,c.bs,c.capacity);
    SimdPeer::Fence<HardEvent::V_S>();DataSyncBarrier<MemDsbT::DDR>();
}
__aicore__ inline void Bind(GM_ADDR scratch,const Config& c,const Layout& l,uint32_t rows,uint32_t w,uint32_t workers){
    const uint32_t n=w<rows?(rows-1-w)/workers+1:0;
    Simt::VF_CALL<Factors>(Simt::Dim3{256},(__ubuf__ uint32_t*)Page().GetPhyAddr(),(__gm__ uint32_t*)(scratch+l.rowMap),(__gm__ uint32_t*)(scratch+l.sa2),n,c.capacity);
    SimdPeer::Fence<HardEvent::V_S>();
}
#endif
}
