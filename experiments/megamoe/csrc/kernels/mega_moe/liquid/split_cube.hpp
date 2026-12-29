// Copyright (c) 2026, Lu Lu
#pragma once
#include "expert_wave.hpp"

namespace MegaMoeLiquid {
namespace SplitCube {
constexpr uint32_t firstCores = 18, secondCores = 10, vectors = 2 * firstCores, waves = 4;
// Per-producer monotonically increasing wave numbers. Only this launch uses sc.
constexpr uint32_t act = firstCores, down = act + vectors, feeder = down + secondCores;
constexpr uint32_t signals = feeder + 2 * secondCores;
__aicore__ inline bool BalancedGroups(__gm__ int32_t* starts, uint32_t experts, uint32_t rows) {
    uint32_t begin=0;
    for (uint32_t w=0;w<waves;++w) {
        const uint32_t end=w+1==waves ? rows : AscendC::ReadGmBypassDCache(starts+(w+1)*experts/waves);
        const uint32_t length=end-begin;
        if (8*length<rows || 8*length>3*rows) return false;
        begin=end;
    }
    return true;
}
__aicore__ inline void Publish(__gm__ uint32_t* flags, uint32_t id, uint32_t wave) {
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmBypassDCache(flags + id * 16, wave + 1);
}
__aicore__ inline void Await(__gm__ uint32_t* flags, uint32_t first, uint32_t count, uint32_t wave) {
    for (uint32_t i = first; i < first + count; ++i)
        while (AscendC::ReadGmBypassDCache(flags + i * 16) <= wave) {}
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

template<bool MergeRuns, class Timer>
__aicore__ inline void Run(GM_ADDR w1, GM_ADDR sf1, GM_ADDR w2, GM_ADDR meta2, GM_ADDR channels,
    GM_ADDR smooth, __gm__ uint64_t* peers, GM_ADDR scratch, const Config& c, const Layout& l, const Timer& timer) {
    const uint32_t core = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    const uint32_t worker = AscendC::GetBlockIdx();
    auto* flags = reinterpret_cast<__gm__ uint32_t*>(scratch + l.sc);
    auto* starts = reinterpret_cast<__gm__ int32_t*>(scratch + l.starts);
    auto* ids = reinterpret_cast<__gm__ int32_t*>(scratch + l.expertIds);
    auto* identity = reinterpret_cast<__gm__ int32_t*>(scratch + l.identities);
    auto* scales = reinterpret_cast<__gm__ float*>(scratch + l.sa2);
    auto* q = reinterpret_cast<__gm__ int8_t*>(scratch + l.a2);
    auto* dot = reinterpret_cast<__gm__ int32_t*>(scratch + l.dot);
    Config part = c; part.cores = core < firstCores ? firstCores : secondCores;
    const auto quiet = timer.DetailOnly();
    // Scene 2 split workers keep the original pack for balanced groups.
    constexpr bool pack32 = !MergeRuns;
#ifdef __DAV_C310_VEC__
    for (uint32_t i = worker; i < signals; i += 2*c.cores)
        AscendC::WriteGmBypassDCache(flags + i * 16, 0U);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
    AscendC::SyncAll<false>();
    timer.SplitBegin();
#ifdef __DAV_C310_VEC__
    // FC2 cannot consume activations yet. Its AIVs share the first group,
    // then stage the last group so mid-pipeline returns never delay its gather.
    GatherPacket::Wave<MergeRuns>(peers,scratch,c,l,worker,2*c.cores,quiet,0,c.experts/waves);
    if (core >= firstCores)
        GatherPacket::Wave<MergeRuns>(peers,scratch,c,l,worker-2*firstCores,2*secondCores,quiet,
                           (waves-1)*c.experts/waves,c.experts);
    auto send = [&](uint32_t begin, uint32_t end) __aicore__ {
        timer.Detail(FinePoint::ReturnBegin,0,begin,0,end);
        SimdReturn::RunOverlap<4,pack32>(dot+uint64_t(begin)*l.paddedH,reinterpret_cast<__gm__ float*>(channels),
            scales+begin,ids+begin,end-begin,c.hidden,uint32_t(l.paddedH),worker,vectors,peers,identity+begin,
            l.returned,l.returnStride,c.capacity*c.topk,timer,begin);
        timer.Detail(FinePoint::ReturnEnd,0,begin,0,end);
    };
    uint32_t previous = 0;
#endif
    for (uint32_t w = 0; w < waves; ++w) {
        const uint32_t first = w*c.experts/waves, last = (w+1)*c.experts/waves;
        const uint32_t t = 4+4*w;
        timer.Detail(FinePoint::Wave,first,0,last, w);
        timer.WaveMark(t);
        if (core < firstCores) {
#ifdef __DAV_C310_CUBE__
            Gmm1<true,true>(w1,sf1,scratch,part,l,quiet,0,0,first,last);
            timer.Detail(FinePoint::PublishBegin,first,0,core,w);
            Publish(flags,core,w);
            timer.Detail(FinePoint::PublishEnd,first,0,core,w);
            timer.WaveMark(t+1);
#else
            const uint32_t begin = AscendC::ReadGmBypassDCache(starts+first);
            const uint32_t end = AscendC::ReadGmBypassDCache(starts+last);
            if (w+2 < waves)
                GatherPacket::Wave<MergeRuns>(peers,scratch,c,l,worker,vectors,quiet,last,(w+2)*c.experts/waves);
            timer.WaveMark(20+w);
            timer.Detail(FinePoint::WaveReadyBegin,first,begin,0,w);
            Await(flags,0,firstCores,w);
            timer.Detail(FinePoint::WaveReadyEnd,first,begin,0,w);
            timer.WaveMark(t+1);
            timer.Detail(FinePoint::ActivationBegin,first,begin,0,w);
            SimdActivation::Run<pack32>(reinterpret_cast<__gm__ bfloat16_t*>(scratch+l.y1)+uint64_t(begin)*c.intermediate*2,
                dot+uint64_t(begin)*l.paddedH,reinterpret_cast<__gm__ float*>(smooth),reinterpret_cast<__gm__ float*>(channels),
                scales+begin,ids+begin,q+uint64_t(begin)*l.paddedI,scales+begin,end-begin,c.intermediate,
                uint32_t(l.paddedI),uint32_t(l.paddedH),worker,vectors);
            timer.Detail(FinePoint::ActivationEnd,first,begin,0,w);
            timer.Detail(FinePoint::PublishBegin,first,begin,act+worker,w);
            Publish(flags,act+worker,w);
            timer.Detail(FinePoint::PublishEnd,first,begin,act+worker,w);
            timer.WaveMark(t+2);
            if (w) {
                timer.Detail(FinePoint::WaveReadyBegin,first,previous,down,w-1);
                Await(flags,down,secondCores,w-1);
                timer.Detail(FinePoint::WaveReadyEnd,first,previous,down,w-1);
                send(previous,begin);
            }
            previous = begin;
            timer.WaveMark(t+3);
#endif
        } else {
            const uint32_t local = core-firstCores;
#ifdef __DAV_C310_CUBE__
            timer.Detail(FinePoint::WaveReadyBegin,first,0,act,w);
            Await(flags,act,vectors,w);
            timer.Detail(FinePoint::WaveReadyEnd,first,0,act,w);
#endif
            timer.WaveMark(t+1);
            Gmm::Run<false,true>(q,w2,meta2,starts,dot,part,l,quiet,nullptr,0,first,last,firstCores);
#ifdef __DAV_C310_CUBE__
            timer.Detail(FinePoint::PublishBegin,first,0,down+local,w);
            Publish(flags,down+local,w);
            timer.Detail(FinePoint::PublishEnd,first,0,down+local,w);
            // Each AIV must consume all empty-slot tokens before this Cube
            // initializes the next wave's intra-block event ring.
            timer.Detail(FinePoint::WaveReadyBegin,first,0,feeder+2*local,w);
            Await(flags,feeder+2*local,2,w);
            timer.Detail(FinePoint::WaveReadyEnd,first,0,feeder+2*local,w);
#else
            Publish(flags,feeder+worker-2*firstCores,w);
#endif
            timer.WaveMark(t+2);
        }
    }
#ifdef __DAV_C310_VEC__
    if (core < firstCores) {
        timer.Detail(FinePoint::WaveReadyBegin,c.experts,previous,down,waves-1);
        Await(flags,down,secondCores,waves-1);
        timer.Detail(FinePoint::WaveReadyEnd,c.experts,previous,down,waves-1);
        send(previous,AscendC::ReadGmBypassDCache(starts+c.experts));
    }
#endif
    timer.WaveMark(26);
}
}  // namespace SplitCube
}  // namespace MegaMoeLiquid
