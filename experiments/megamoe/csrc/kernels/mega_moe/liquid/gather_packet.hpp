// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include "layout.hpp"
#include "cycle_trace.hpp"
namespace MegaMoeLiquid::GatherPacket {
constexpr uint32_t banks = 4;
constexpr uint32_t chunk = 8;
#ifdef __DAV_C310_VEC__
using namespace AscendC;
// Packet read uses one remote DMA for MXFP4 codes and E8M0 scale bytes.
// Four independent UB banks overlap inbound and outbound MTE operations.
__aicore__ inline void Prefetch(__gm__ uint64_t* peers, __gm__ int32_t* identities,
    uint32_t row, uint32_t bank, const Config& c, const Layout& l) {
    const uint32_t bytes=c.hidden/2+c.hidden/32, bankBytes=Align(bytes,32);
    LocalTensor<uint8_t> packet(TPosition::VECCALC,16384+bank*bankBytes,bankBytes);
    uint32_t id=ReadGmBypassDCache(identities+row);
    uint32_t source=id/(c.capacity*c.topk),token=id%(c.capacity*c.topk)/c.topk;
    GlobalTensor<uint8_t> remote;
    remote.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(peers[source])+l.input+uint64_t(token)*bytes);
    WaitFlag<HardEvent::MTE3_MTE2>(bank);
    DataCopyPad(packet,remote,DataCopyExtParams{1U,bytes,0U,0U,0U},DataCopyPadExtParams<uint8_t>{false,0,0,0});
    SetFlag<HardEvent::MTE2_MTE3>(bank);
}
__aicore__ inline void CopyRows(__gm__ uint64_t* peers, GM_ADDR scratch, __gm__ int32_t* identities,
    uint32_t first,uint32_t step,uint32_t count,const Config& c,const Layout& l) {
    const uint32_t bankBytes=Align(c.hidden/2+c.hidden/32,32);
    const uint32_t active=count<banks?count:banks;
    for(uint32_t b=0;b<active;++b)SetFlag<HardEvent::MTE3_MTE2>(b);
    for(uint32_t b=0;b<active;++b)Prefetch(peers,identities,first+b*step,b,c,l);
    for(uint32_t i=0;i<count;++i){
        const uint32_t b=i%banks,row=first+i*step;
        LocalTensor<uint8_t> packet(TPosition::VECCALC,16384+b*bankBytes,bankBytes);
        GlobalTensor<uint8_t> codes,scales;
        codes.SetGlobalBuffer(scratch+l.a1+uint64_t(row)*c.hidden/2);
        scales.SetGlobalBuffer(scratch+l.sa1+uint64_t(row)*c.hidden/32);
        WaitFlag<HardEvent::MTE2_MTE3>(b);
        DataCopyPad(codes,packet,DataCopyExtParams{1U,c.hidden/2,0U,0U,0U});
        DataCopyPad(scales,packet[c.hidden/2],DataCopyExtParams{1U,c.hidden/32,0U,0U,0U});
        SetFlag<HardEvent::MTE3_MTE2>(b);
        if(i+banks<count)Prefetch(peers,identities,first+(i+banks)*step,b,c,l);
    }
    for(uint32_t b=0;b<active;++b)WaitFlag<HardEvent::MTE3_MTE2>(b);
}
// A chunk belongs to one expert in stable source order. Merge only verified
// runs from one peer; arbitrary routes, duplicates and short tails remain valid.
__aicore__ inline void CopyChunk(__gm__ uint64_t* peers,GM_ADDR scratch,__gm__ int32_t* identities,
    uint32_t row,uint32_t count,const Config& c,const Layout& l){
    const uint32_t codeBytes=c.hidden/2,scaleBytes=c.hidden/32,bytes=codeBytes+scaleBytes;
    const uint32_t pitch=Align(bytes,32);
    LocalTensor<uint8_t> packet(TPosition::VECCALC,16384,chunk*pitch);
    uint32_t keys[chunk];
    for(uint32_t i=0;i<count;++i) keys[i]=ReadGmBypassDCache(identities+row+i)/c.topk;
    for(uint32_t i=0;i<count;){
        const uint32_t key=keys[i],peer=key/c.capacity,limit=(peer+1)*c.capacity;
        uint32_t n=1,step=1;
        if(i+1<count && keys[i+1]>key && keys[i+1]<limit){
            step=keys[i+1]-key; n=2;
            while(i+n<count && keys[i+n]<limit && keys[i+n]==key+n*step) ++n;
        }
        GlobalTensor<uint8_t> remote;
        remote.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(peers[peer])+l.input+uint64_t(key-peer*c.capacity)*bytes);
        DataCopyPad(packet[i*pitch],remote,DataCopyExtParams{uint16_t(n),bytes,(step-1)*bytes,0U,0U},
            DataCopyPadExtParams<uint8_t>{false,0,0,0});
        i+=n;
    }
    SetFlag<HardEvent::MTE2_MTE3>(0);WaitFlag<HardEvent::MTE2_MTE3>(0);
    GlobalTensor<uint8_t> codes,scales;
    codes.SetGlobalBuffer(scratch+l.a1+uint64_t(row)*codeBytes);
    scales.SetGlobalBuffer(scratch+l.sa1+uint64_t(row)*scaleBytes);
    DataCopyPad(codes,packet,DataCopyExtParams{uint16_t(count),codeBytes,(pitch-uint32_t(Align(codeBytes,32)))/32,0U,0U});
    DataCopyPad(scales,packet[codeBytes],DataCopyExtParams{uint16_t(count),scaleBytes,(pitch-uint32_t(Align(scaleBytes,32)))/32,0U,0U});
    SetFlag<HardEvent::MTE3_MTE2>(0);WaitFlag<HardEvent::MTE3_MTE2>(0);
}
// Each expert starts a new range in (row / chunk + expert) space. Two
// consecutive experts may share floor(row/chunk); adding expert separates them.
__aicore__ inline void Reset(GM_ADDR scratch,const Config& c,const Layout& l,uint32_t rows,
    uint32_t worker,uint32_t workers){
    auto* ready=reinterpret_cast<__gm__ uint32_t*>(scratch+l.qc);
    const uint32_t slots=(rows+chunk-1)/chunk+c.experts;
    for(uint32_t slot=worker;slot<slots;slot+=workers)WriteGmBypassDCache(ready+uint64_t(slot)*16,0U);
    DataSyncBarrier<MemDsbT::DDR>();
}
template<bool MergeRuns = false,class Timer>
__aicore__ inline void Wave(__gm__ uint64_t* peers,GM_ADDR scratch,const Config& c,const Layout& l,
    uint32_t worker,uint32_t workers,const Timer& timer,
    uint32_t firstExpert=0,uint32_t lastExpert=0){
    auto* starts=reinterpret_cast<__gm__ int32_t*>(scratch+l.starts);
    auto* identities=reinterpret_cast<__gm__ int32_t*>(scratch+l.identities);
    auto* ready=reinterpret_cast<__gm__ uint32_t*>(scratch+l.qc);
    uint32_t job=worker;bool first=true;
    for(uint32_t e=firstExpert;e<(lastExpert?lastExpert:c.experts);++e){
        uint32_t begin=ReadGmBypassDCache(starts+e),end=ReadGmBypassDCache(starts+e+1);
        uint32_t jobs=(end-begin+chunk-1)/chunk;
        for(;job<jobs;job+=workers){
            uint32_t row=begin+job*chunk,m=end-row<chunk?end-row:chunk;
            timer.Detail(FinePoint::DispatchBegin,e,row,0,m);
            if constexpr (MergeRuns) CopyChunk(peers,scratch,identities,row,m,c,l);
            else CopyRows(peers,scratch,identities,row,1,m,c,l);
            PipeBarrier<PIPE_ALL>();DataSyncBarrier<MemDsbT::DDR>();
            WriteGmBypassDCache(ready+uint64_t(row/chunk+e)*16,1U);
            timer.Detail(FinePoint::DispatchEnd,e,row,0,m);
            if(first){timer.Mark(CyclePoint::FirstGatherPublish);first=false;}
        }
        job-=jobs;
    }
}
#endif
#ifdef __DAV_C310_CUBE__
__aicore__ inline void Wait(GM_ADDR scratch,const Layout& l,uint32_t row,uint32_t m,uint32_t expert){
    auto* ready=reinterpret_cast<__gm__ uint32_t*>(scratch+l.qc);
    for(uint32_t offset=0;offset<m;offset+=chunk)
        while(AscendC::ReadGmBypassDCache(ready+uint64_t((row+offset)/chunk+expert)*16)!=1U){}
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif
}
