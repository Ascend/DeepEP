#pragma once
#include "vector.hpp"
namespace MegaMoeLiquid {
#ifdef __DAV_C310_VEC__
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void InverseRows(
    __gm__ const int32_t* identities, __gm__ int32_t* rowMap, uint32_t rows,
    uint32_t worker, uint32_t workers) {
    for (uint32_t row=worker*threads+Simt::GetThreadIdx<0>();row<rows;row+=workers*threads)
        rowMap[identities[row]]=row;
    Simt::ThreadFence();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void PeerCombine(
    __gm__ const uint64_t* peers, __gm__ const int32_t* routes, __gm__ const int32_t* rowMap,
    __gm__ const int32_t* dot, __gm__ const float* channels, __gm__ const float* scales,
    __gm__ float* temporary, Config c, Layout l, uint32_t worker, uint32_t workers) {
    const uint32_t tid=Simt::GetThreadIdx<0>(),lane=tid%32;
    for(uint32_t job=(c.bs<=10 ? worker+workers*(tid/32) : worker*8+tid/32);job<c.world*c.bs;job+=workers*8) {
        const uint32_t source=job/c.bs,token=job%c.bs;
        int32_t order[8];uint32_t hits=0;
        for(uint32_t slot=0;slot<c.topk;++slot){
            int32_t e=routes[job*c.topk+slot];
            if(e>=int32_t(c.rank*c.experts) && e<int32_t((c.rank+1)*c.experts)) {
                uint32_t pos=hits;
                while(pos && routes[job*c.topk+order[pos-1]]>e){order[pos]=order[pos-1];--pos;}
                order[pos]=slot;++hits;
            }
        }
        auto* probability=reinterpret_cast<__gm__ const float*>(peers[source]+l.probabilities)+token*c.topk;
        auto* values=temporary+uint64_t(job)*c.hidden;
        float maximum=0.0f;
        for(uint32_t col=lane;col<c.hidden;col+=32){
            float sum=0.0f;
            for(uint32_t hit=0;hit<hits;++hit){
                uint32_t slot=order[hit],expert=routes[job*c.topk+slot]-c.rank*c.experts;
                uint32_t row=rowMap[(source*c.capacity+token)*c.topk+slot];
                float value=(float(dot[uint64_t(row)*l.paddedH+col])*channels[uint64_t(expert)*l.paddedH+col])*scales[row];
                value=float(Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(value));
                sum=sum+value*probability[slot];
            }
            values[col]=sum;maximum=Simt::Max(maximum,Simt::Abs(sum));
        }
        float scale=RowScale(Simt::WarpReduceMaxSync(maximum));
        auto* packet=reinterpret_cast<__gm__ uint8_t*>(peers[source])+l.returned+
            (uint64_t(c.rank)*c.capacity+token)*l.returnStride;
        Simt::ThreadFence();
        for(uint32_t col=lane;col<c.hidden;col+=32)
            reinterpret_cast<__gm__ int8_t*>(packet)[col]=RowCode(values[col],Simt::Max(scale,1e-30f));
        if(lane==0)*reinterpret_cast<__gm__ float*>(packet+c.hidden)=scale;
    }
    Simt::ThreadFence();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void PeerFold(
    __gm__ const uint8_t* wire, __gm__ bfloat16_t* y, Config c, Layout l,
    uint32_t worker,uint32_t workers){
    for(uint32_t j=worker*threads+Simt::GetThreadIdx<0>();j<c.bs*c.hidden;j+=workers*threads){
        const uint32_t token=j/c.hidden,col=j%c.hidden;float sum=0.0f;
        for(uint32_t peer=0;peer<c.world;++peer){
            auto* packet=wire+l.returned+(uint64_t(peer)*c.capacity+token)*l.returnStride;
            float scale=*reinterpret_cast<__gm__ const float*>(packet+c.hidden);
            sum=sum+float(reinterpret_cast<__gm__ const int8_t*>(packet)[col])*scale;
        }
        y[j]=Simt::Cast<bfloat16_t,float,RoundMode::CAST_RINT>(sum);
    }
    Simt::ThreadFence();
}
#endif
}
