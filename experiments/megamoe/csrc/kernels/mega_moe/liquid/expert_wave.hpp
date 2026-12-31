// Copyright (c) 2026, Lu Lu
#pragma once
#include "gather_packet.hpp"
#include "gmm1.hpp"
#include "gmm2.hpp"
#include "activation_simd.hpp"
#include "return_simd.hpp"

namespace MegaMoeLiquid {
template<uint32_t ReturnBanks, class Timer>
__aicore__ inline void ExpertWave(
    GM_ADDR w1, GM_ADDR sf1, GM_ADDR w2, GM_ADDR meta2, GM_ADDR channels, GM_ADDR smooth,
    __gm__ uint64_t* peers, GM_ADDR scratch, const Config& c, const Layout& l, const Timer& timer) {
    auto* starts = reinterpret_cast<__gm__ int32_t*>(scratch+l.starts);
    auto* identities = reinterpret_cast<__gm__ int32_t*>(scratch+l.identities);
    auto* expertIds = reinterpret_cast<__gm__ int32_t*>(scratch+l.expertIds);
#ifdef __DAV_C310_VEC__
    const uint32_t worker = AscendC::GetBlockIdx(), workers = c.cores*2;
#endif
    const auto quiet = timer.DetailOnly();
    // All peers derive the same boundary from this replay's device prefixes.
    const uint32_t rows = AscendC::ReadGmByPassDCache(starts+c.experts);
    // With an ordinary row load, first-wave return is shorter than the next GMM1.
    // A 3:2 split moves extra returned rows into that overlap. Hot ranks retain 1:1.
    const uint32_t target2 = ReturnBanks == 4 ? (6*rows+2)/5 : rows;
    uint32_t split = ReturnBanks == 4 ? (3*c.experts)/5 : c.experts/2;
    uint32_t firstRows = AscendC::ReadGmByPassDCache(starts+split);
    uint32_t error = firstRows*2 > target2 ? firstRows*2-target2 : target2-firstRows*2;
    if (error > 1) {
        uint32_t low = 1, high = c.experts-1;
        while (low < high) {
            const uint32_t middle = (low+high)/2;
            const uint32_t prefix = AscendC::ReadGmByPassDCache(starts+middle);
            if (prefix*2 < target2) low = middle+1;
            else high = middle;
        }
        const uint32_t right = AscendC::ReadGmByPassDCache(starts+low);
        const uint32_t rightError = right*2 > target2 ? right*2-target2 : target2-right*2;
        if (rightError < error) { split = low; error = rightError; }
        if (low > 1) {
            const uint32_t left = AscendC::ReadGmByPassDCache(starts+low-1);
            const uint32_t leftError = left*2 > target2 ? left*2-target2 : target2-left*2;
            if (leftError < error) split = low-1;
        }
    }
    timer.WaveBegin(2);
    uint32_t previousBegin = 0, previousEnd = 0;
    for (uint32_t wave = 0; wave < 2; ++wave) {
        const uint32_t firstExpert = wave == 0 ? 0 : split;
        const uint32_t lastExpert = wave == 0 ? split : c.experts;
        const uint32_t mark = 4 + wave*4;
        timer.Detail(FinePoint::Wave,firstExpert,0,lastExpert,wave);
        timer.WaveMark(mark);
        const uint32_t begin = AscendC::ReadGmByPassDCache(starts+firstExpert);
        const uint32_t end = AscendC::ReadGmByPassDCache(starts+lastExpert);
#ifdef __DAV_C310_VEC__
        if (firstExpert == 0) {
            GatherPacket::Wave<true>(peers,scratch,c,l,worker,workers,quiet,firstExpert,lastExpert);
        } else {
            // GMM2 of the previous wave retired at the joint barrier. Return
            // those rows while Cube consumes the already-gathered next wave.
            timer.Detail(FinePoint::ReturnBegin,0,previousBegin,0,previousEnd);
            SimdReturn::RunOverlap<ReturnBanks>(reinterpret_cast<__gm__ int32_t*>(scratch+l.dot)+uint64_t(previousBegin)*l.paddedH,
                reinterpret_cast<__gm__ float*>(channels),reinterpret_cast<__gm__ float*>(scratch+l.sa2)+previousBegin,
                expertIds+previousBegin,previousEnd-previousBegin,c.hidden,uint32_t(l.paddedH),worker,workers,
                peers,identities+previousBegin,l.returned,l.returnStride,c.capacity*c.topk,timer,previousBegin);
            timer.Detail(FinePoint::ReturnEnd,0,previousBegin,0,previousEnd);
        }
        if (lastExpert < c.experts) {
            const uint32_t nextEnd = c.experts;
            GatherPacket::Wave<true>(peers,scratch,c,l,worker,workers,quiet,lastExpert,nextEnd);
        }
        timer.WaveMark(mark+1);
#else
        Gmm1<true,true>(w1,sf1,scratch,c,l,quiet,0,0,firstExpert,lastExpert);
        timer.WaveMark(mark+1);
#endif
        timer.Detail(FinePoint::ExpertGmm1SyncBegin,firstExpert,begin,0,wave);
        AscendC::SyncAll<false>();
        timer.Detail(FinePoint::ExpertGmm1SyncEnd,firstExpert,begin,0,wave);
#ifdef __DAV_C310_VEC__
        timer.Detail(FinePoint::ActivationBegin,firstExpert,begin,0,wave);
        SimdActivation::Run<true>(
            reinterpret_cast<__gm__ bfloat16_t*>(scratch+l.y1)+uint64_t(begin)*c.intermediate*2,
            reinterpret_cast<__gm__ int32_t*>(scratch+l.dot)+uint64_t(begin)*l.paddedH,
            reinterpret_cast<__gm__ float*>(smooth),reinterpret_cast<__gm__ float*>(channels),
            reinterpret_cast<__gm__ float*>(scratch+l.sa2)+begin,expertIds+begin,
            reinterpret_cast<__gm__ int8_t*>(scratch+l.a2)+uint64_t(begin)*l.paddedI,
            reinterpret_cast<__gm__ float*>(scratch+l.sa2)+begin,
            end-begin,c.intermediate,uint32_t(l.paddedI),uint32_t(l.paddedH),worker,workers);
        timer.Detail(FinePoint::ActivationEnd,firstExpert,begin,0,wave);
#endif
        timer.Detail(FinePoint::ExpertActivationSyncBegin,firstExpert,begin,0,wave);
        AscendC::SyncAll<false>();
        timer.Detail(FinePoint::ExpertActivationSyncEnd,firstExpert,begin,0,wave);
        timer.WaveMark(mark+2);
        Gmm::Run<false,true>(reinterpret_cast<__gm__ int8_t*>(scratch+l.a2),w2,meta2,starts,
            reinterpret_cast<__gm__ int32_t*>(scratch+l.dot),c,l,quiet,nullptr,0,firstExpert,lastExpert);
        timer.Detail(FinePoint::ExpertGmm2SyncBegin,firstExpert,begin,0,wave);
        AscendC::SyncAll<false>();
        timer.Detail(FinePoint::ExpertGmm2SyncEnd,firstExpert,begin,0,wave);
        timer.WaveMark(mark+3);
        previousBegin = begin;
        previousEnd = end;
    }
#ifdef __DAV_C310_VEC__
    timer.Detail(FinePoint::ReturnBegin,0,previousBegin,0,previousEnd);
    SimdReturn::RunOverlap<ReturnBanks>(reinterpret_cast<__gm__ int32_t*>(scratch+l.dot)+uint64_t(previousBegin)*l.paddedH,
        reinterpret_cast<__gm__ float*>(channels),reinterpret_cast<__gm__ float*>(scratch+l.sa2)+previousBegin,
        expertIds+previousBegin,previousEnd-previousBegin,c.hidden,uint32_t(l.paddedH),worker,workers,
        peers,identities+previousBegin,l.returned,l.returnStride,c.capacity*c.topk,timer,previousBegin);
    timer.Detail(FinePoint::ReturnEnd,0,previousBegin,0,previousEnd);
    timer.Detail(FinePoint::ExpertReturnSyncBegin,0,previousBegin,0,2);
    AscendC::SyncAll<true>();
    timer.Detail(FinePoint::ExpertReturnSyncEnd,0,previousBegin,0,2);
    timer.WaveMark(26);
#endif
}
}
