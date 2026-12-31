// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
namespace MegaMoeLiquid {
#ifdef __DAV_C310_VEC__
namespace SimdReduce {
using namespace AscendC;
using namespace AscendC::Reg;
constexpr CastTrait extend = {RegLayout::ZERO,SatMode::UNKNOWN,MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
constexpr CastTrait toFloat = {RegLayout::ZERO,SatMode::UNKNOWN,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr CastTrait toBf16 = {RegLayout::ZERO,SatMode::NO_SAT,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
__simd_vf__ inline void Row(__ubuf__ int8_t* packets, __ubuf__ float* probabilities,
    __ubuf__ bfloat16_t* output, uint32_t width, uint32_t pitch, uint16_t slots, uint32_t valid) {
    auto mask = CreateMask<float,MaskPattern::ALL>();
    RegTensor<int8_t> codes;
    RegTensor<int32_t> integers;
    RegTensor<float> value,scale,probability,sum;
    RegTensor<bfloat16_t> rounded;
    for (uint16_t block=0; block<width/64; ++block) {
        Duplicate(sum,0.0f);
        for (uint16_t slot=0; slot<slots; ++slot) {
            if (!(valid & (1U<<slot))) continue;
            LoadAlign<int8_t,LoadDist::DIST_UNPACK4_B8>(codes,packets+slot*pitch+block*64);
            Cast<int32_t,int8_t,extend>(integers,codes,mask);
            Cast<float,int32_t,toFloat>(value,integers,mask);
            LoadAlign<float,LoadDist::DIST_BRC_B32>(scale,reinterpret_cast<__ubuf__ float*>(packets+slot*pitch+width));
            LoadAlign<float,LoadDist::DIST_BRC_B32>(probability,probabilities+slot);
            Mul(value,value,scale,mask);
            // SIMT contracts the weighted accumulation into an FP32 FMA.
            MulAddDst(sum,value,probability,mask);
        }
        Cast<bfloat16_t,float,toBf16>(rounded,sum,mask);
        StoreAlign<bfloat16_t,StoreDist::DIST_PACK_B32>(output+block*64,rounded,mask);
    }
}
// Keep TopK scale/probability broadcasts in registers across column blocks.
template<bool AllValid = false>
__simd_vf__ inline void RowCached8(__ubuf__ int8_t* packets, __ubuf__ float* probabilities,
    __ubuf__ bfloat16_t* output, uint32_t width, uint32_t pitch, uint32_t valid) {
    auto mask = CreateMask<float,MaskPattern::ALL>();
    RegTensor<int8_t> codes;
    RegTensor<int32_t> integers;
    RegTensor<float> value,sum;
    RegTensor<bfloat16_t> rounded;
    RegTensor<float> scale0, probability0;
    LoadAlign<float,LoadDist::DIST_BRC_B32>(scale0,reinterpret_cast<__ubuf__ float*>(packets+0*pitch+width));
    LoadAlign<float,LoadDist::DIST_BRC_B32>(probability0,probabilities+0);
    RegTensor<float> scale1, probability1;
    LoadAlign<float,LoadDist::DIST_BRC_B32>(scale1,reinterpret_cast<__ubuf__ float*>(packets+1*pitch+width));
    LoadAlign<float,LoadDist::DIST_BRC_B32>(probability1,probabilities+1);
    RegTensor<float> scale2, probability2;
    LoadAlign<float,LoadDist::DIST_BRC_B32>(scale2,reinterpret_cast<__ubuf__ float*>(packets+2*pitch+width));
    LoadAlign<float,LoadDist::DIST_BRC_B32>(probability2,probabilities+2);
    RegTensor<float> scale3, probability3;
    LoadAlign<float,LoadDist::DIST_BRC_B32>(scale3,reinterpret_cast<__ubuf__ float*>(packets+3*pitch+width));
    LoadAlign<float,LoadDist::DIST_BRC_B32>(probability3,probabilities+3);
    RegTensor<float> scale4, probability4;
    LoadAlign<float,LoadDist::DIST_BRC_B32>(scale4,reinterpret_cast<__ubuf__ float*>(packets+4*pitch+width));
    LoadAlign<float,LoadDist::DIST_BRC_B32>(probability4,probabilities+4);
    RegTensor<float> scale5, probability5;
    LoadAlign<float,LoadDist::DIST_BRC_B32>(scale5,reinterpret_cast<__ubuf__ float*>(packets+5*pitch+width));
    LoadAlign<float,LoadDist::DIST_BRC_B32>(probability5,probabilities+5);
    RegTensor<float> scale6, probability6;
    LoadAlign<float,LoadDist::DIST_BRC_B32>(scale6,reinterpret_cast<__ubuf__ float*>(packets+6*pitch+width));
    LoadAlign<float,LoadDist::DIST_BRC_B32>(probability6,probabilities+6);
    RegTensor<float> scale7, probability7;
    LoadAlign<float,LoadDist::DIST_BRC_B32>(scale7,reinterpret_cast<__ubuf__ float*>(packets+7*pitch+width));
    LoadAlign<float,LoadDist::DIST_BRC_B32>(probability7,probabilities+7);
    for (uint16_t block=0;block<width/64;++block) {
        Duplicate(sum,0.0f);
        if (AllValid || (valid & (1U<<0))) {
            LoadAlign<int8_t,LoadDist::DIST_UNPACK4_B8>(codes,packets+0*pitch+block*64);
            Cast<int32_t,int8_t,extend>(integers,codes,mask);
            Cast<float,int32_t,toFloat>(value,integers,mask);
            Mul(value,value,scale0,mask);
            MulAddDst(sum,value,probability0,mask);
        }
        if (AllValid || (valid & (1U<<1))) {
            LoadAlign<int8_t,LoadDist::DIST_UNPACK4_B8>(codes,packets+1*pitch+block*64);
            Cast<int32_t,int8_t,extend>(integers,codes,mask);
            Cast<float,int32_t,toFloat>(value,integers,mask);
            Mul(value,value,scale1,mask);
            MulAddDst(sum,value,probability1,mask);
        }
        if (AllValid || (valid & (1U<<2))) {
            LoadAlign<int8_t,LoadDist::DIST_UNPACK4_B8>(codes,packets+2*pitch+block*64);
            Cast<int32_t,int8_t,extend>(integers,codes,mask);
            Cast<float,int32_t,toFloat>(value,integers,mask);
            Mul(value,value,scale2,mask);
            MulAddDst(sum,value,probability2,mask);
        }
        if (AllValid || (valid & (1U<<3))) {
            LoadAlign<int8_t,LoadDist::DIST_UNPACK4_B8>(codes,packets+3*pitch+block*64);
            Cast<int32_t,int8_t,extend>(integers,codes,mask);
            Cast<float,int32_t,toFloat>(value,integers,mask);
            Mul(value,value,scale3,mask);
            MulAddDst(sum,value,probability3,mask);
        }
        if (AllValid || (valid & (1U<<4))) {
            LoadAlign<int8_t,LoadDist::DIST_UNPACK4_B8>(codes,packets+4*pitch+block*64);
            Cast<int32_t,int8_t,extend>(integers,codes,mask);
            Cast<float,int32_t,toFloat>(value,integers,mask);
            Mul(value,value,scale4,mask);
            MulAddDst(sum,value,probability4,mask);
        }
        if (AllValid || (valid & (1U<<5))) {
            LoadAlign<int8_t,LoadDist::DIST_UNPACK4_B8>(codes,packets+5*pitch+block*64);
            Cast<int32_t,int8_t,extend>(integers,codes,mask);
            Cast<float,int32_t,toFloat>(value,integers,mask);
            Mul(value,value,scale5,mask);
            MulAddDst(sum,value,probability5,mask);
        }
        if (AllValid || (valid & (1U<<6))) {
            LoadAlign<int8_t,LoadDist::DIST_UNPACK4_B8>(codes,packets+6*pitch+block*64);
            Cast<int32_t,int8_t,extend>(integers,codes,mask);
            Cast<float,int32_t,toFloat>(value,integers,mask);
            Mul(value,value,scale6,mask);
            MulAddDst(sum,value,probability6,mask);
        }
        if (AllValid || (valid & (1U<<7))) {
            LoadAlign<int8_t,LoadDist::DIST_UNPACK4_B8>(codes,packets+7*pitch+block*64);
            Cast<int32_t,int8_t,extend>(integers,codes,mask);
            Cast<float,int32_t,toFloat>(value,integers,mask);
            Mul(value,value,scale7,mask);
            MulAddDst(sum,value,probability7,mask);
        }
        Cast<bfloat16_t,float,toBf16>(rounded,sum,mask);
        StoreAlign<bfloat16_t,StoreDist::DIST_PACK_B32>(output+block*64,rounded,mask);
    }
}
template<HardEvent E> __aicore__ inline void Fence(){SetFlag<E>(3);WaitFlag<E>(3);}
template<typename Index>
__aicore__ inline void Run(__gm__ uint8_t* wire, __gm__ Index* ids, __gm__ float* probabilities,
    __gm__ bfloat16_t* y, uint32_t bs, uint32_t h, uint32_t k, uint64_t stride,
    uint32_t experts, uint32_t worker, uint32_t workers) {
    // Small batches distribute columns; large batches amortize metadata over a full row.
    const uint32_t tile = bs<=10 ? 128U : h, tiles = h/tile, pitch = tile+32;
    LocalTensor<int8_t> packets(TPosition::VECCALC,16384,33024);
    LocalTensor<float> weights(TPosition::VECCALC,50176,8);
    LocalTensor<bfloat16_t> out(TPosition::VECCALC,50688,4096);
    GlobalTensor<int8_t> source; source.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(wire));
    GlobalTensor<bfloat16_t> target;target.SetGlobalBuffer(y);
    for(uint32_t job=worker;job<bs*tiles;job+=workers) {
        const uint32_t row=job/tiles,column=job%tiles*tile;
        uint32_t valid=0;
        for(uint32_t slot=0;slot<k;++slot) {
            const Index id=ReadGmBypassDCache(ids+row*k+slot);
            if(id<0 || id>=experts)continue;
            valid|=1U<<slot;
            union{uint32_t u;float f;} probability;
            probability.u=ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(probabilities)+row*k+slot);
            weights.SetValue(slot,probability.f);
            const uint64_t offset=uint64_t(row*k+slot)*stride;
            if(tile==h) {
                DataCopyPad(packets[slot*pitch],source[offset],DataCopyExtParams{1U,tile+4U,0U,0U,0U},DataCopyPadExtParams<int8_t>{false,0,0,0});
            } else {
                DataCopy(packets[slot*pitch],source[offset+column],tile);
                DataCopyPad(packets[slot*pitch+tile],source[offset+h],DataCopyExtParams{1U,4U,0U,0U,0U},DataCopyPadExtParams<int8_t>{false,0,0,0});
            }
        }
        Fence<HardEvent::S_V>();
        Fence<HardEvent::MTE2_V>();
        Row(reinterpret_cast<__ubuf__ int8_t*>(packets.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr()),tile,pitch,k,valid);
        Fence<HardEvent::V_MTE3>();
        DataCopy(target[uint64_t(row)*h+column],out,tile);
        Fence<HardEvent::MTE3_MTE2>();
        Fence<HardEvent::V_S>();
    }
}

// Small batches distribute 256-column tiles; four DMA descriptors load
// all codes, scales, probabilities and IDs for one TopK reduction tile.
template<typename Index>
__aicore__ inline void RunTiled(__gm__ uint8_t* wire, __gm__ Index* ids, __gm__ float* probabilities,
    __gm__ bfloat16_t* y, uint32_t bs, uint32_t h, uint32_t k, uint64_t stride,
    uint32_t experts, uint32_t worker, uint32_t workers) {
    constexpr uint32_t tile = 256, pitch = tile+32;
    const uint32_t tiles = h/tile;
    LocalTensor<int8_t> packets(TPosition::VECCALC,16384,pitch*8);
    LocalTensor<float> weights(TPosition::VECCALC,19008,8);
    LocalTensor<Index> localIds(TPosition::VECCALC,19040,8);
    LocalTensor<bfloat16_t> out(TPosition::VECCALC,19200,tile);
    GlobalTensor<int8_t> source; source.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(wire));
    GlobalTensor<bfloat16_t> target;target.SetGlobalBuffer(y);
    GlobalTensor<Index> globalIds;globalIds.SetGlobalBuffer(ids);
    GlobalTensor<float> globalWeights;globalWeights.SetGlobalBuffer(probabilities);
    for (uint32_t job=worker;job<bs*tiles;job+=workers) {
        const uint32_t row=job/tiles, column=job%tiles*tile;
        const uint64_t offset=uint64_t(row*k)*stride;
        DataCopyPad(localIds,globalIds[row*k],DataCopyExtParams{1U,uint32_t(k*sizeof(Index)),0U,0U,0U},
                    DataCopyPadExtParams<Index>{false,0,0,0});
        DataCopyPad(weights,globalWeights[row*k],DataCopyExtParams{1U,k*4U,0U,0U,0U},
                    DataCopyPadExtParams<float>{false,0,0,0});
        DataCopyPad(packets,source[offset+column],DataCopyExtParams{uint16_t(k),tile,uint32_t(stride-tile),1U,0U},
                    DataCopyPadExtParams<int8_t>{false,0,0,0});
        DataCopyPad(packets[tile],source[offset+h],DataCopyExtParams{uint16_t(k),4U,uint32_t(stride-4),tile/32,0U},
                    DataCopyPadExtParams<int8_t>{false,0,0,0});
        Fence<HardEvent::MTE2_S>();
        uint32_t valid=0;
        for(uint32_t slot=0;slot<k;++slot) {
            const Index id=localIds.GetValue(slot);
            if(id>=0 && id<experts)valid|=1U<<slot;
        }
        Fence<HardEvent::MTE2_V>();
        if(valid==255U) RowCached8<true>(reinterpret_cast<__ubuf__ int8_t*>(packets.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr()),tile,pitch,valid);
        else RowCached8(reinterpret_cast<__ubuf__ int8_t*>(packets.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr()),tile,pitch,valid);
        Fence<HardEvent::V_MTE3>();
        DataCopy(target[uint64_t(row)*h+column],out,tile);
        Fence<HardEvent::MTE3_MTE2>();
    }
}

constexpr uint32_t bankBytes=48*1024;
template<typename Index>
__aicore__ inline void PrefetchBulk(GlobalTensor<int8_t> source, GlobalTensor<Index> globalIds,
    GlobalTensor<float> globalWeights, uint32_t h, uint32_t k, uint64_t stride, uint32_t row, uint32_t bank) {
    LocalTensor<int8_t> packets(TPosition::VECCALC,16384+bank*bankBytes,33024);
    LocalTensor<float> weights(TPosition::VECCALC,50176+bank*bankBytes,8);
    LocalTensor<Index> localIds(TPosition::VECCALC,50208+bank*bankBytes,8);
    WaitFlag<HardEvent::MTE3_MTE2>(bank);
    const uint64_t offset=uint64_t(row*k)*stride;
    DataCopyPad(localIds,globalIds[row*k],DataCopyExtParams{1U,uint32_t(k*sizeof(Index)),0U,0U,0U},
                DataCopyPadExtParams<Index>{false,0,0,0});
    DataCopyPad(weights,globalWeights[row*k],DataCopyExtParams{1U,k*4U,0U,0U,0U},
                DataCopyPadExtParams<float>{false,0,0,0});
    DataCopyPad(packets,source[offset],DataCopyExtParams{uint16_t(k),h+4U,uint32_t(stride-h-4),0U,0U},
                DataCopyPadExtParams<int8_t>{false,0,0,0});
    SetFlag<HardEvent::MTE2_S>(bank);
    SetFlag<HardEvent::MTE2_V>(bank);
}

// Bulk transfer of the TopK packets. Row() skips masked slots before loading
// any code or scale, including when the symmetric window holds stale bytes.
template<typename Index>
__aicore__ inline void RunBulk(__gm__ uint8_t* wire, __gm__ Index* ids, __gm__ float* probabilities,
    __gm__ bfloat16_t* y, uint32_t bs, uint32_t h, uint32_t k, uint64_t stride,
    uint32_t experts, uint32_t worker, uint32_t workers) {
    const uint32_t pitch = h + 32;
    // Two complete TopK rows fit in UB. Load the next into a separate bank
    // while Vector consumes the current row; release a bank after output DMA.
    static_assert(50688+bankBytes+4096*sizeof(bfloat16_t)<=128*1024);
    GlobalTensor<int8_t> source; source.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(wire));
    GlobalTensor<bfloat16_t> target;target.SetGlobalBuffer(y);
    GlobalTensor<Index> globalIds;globalIds.SetGlobalBuffer(ids);
    GlobalTensor<float> globalWeights;globalWeights.SetGlobalBuffer(probabilities);
    const uint32_t active=worker>=bs ? 0 : (worker+workers<bs ? 2 : 1);
    for(uint32_t bank=0;bank<active;++bank) {
        SetFlag<HardEvent::MTE3_MTE2>(bank);
        PrefetchBulk(source,globalIds,globalWeights,h,k,stride,worker+bank*workers,bank);
    }
    for(uint32_t row=worker,bank=0;row<bs;row+=workers,bank^=1) {
        LocalTensor<int8_t> packets(TPosition::VECCALC,16384+bank*bankBytes,33024);
        LocalTensor<float> weights(TPosition::VECCALC,50176+bank*bankBytes,8);
        LocalTensor<Index> localIds(TPosition::VECCALC,50208+bank*bankBytes,8);
        LocalTensor<bfloat16_t> out(TPosition::VECCALC,50688+bank*bankBytes,4096);
        WaitFlag<HardEvent::MTE2_S>(bank);
        uint32_t valid=0;
        for(uint32_t slot=0;slot<k;++slot) {
            const Index id=localIds.GetValue(slot);
            if(id>=0 && id<experts)valid|=1U<<slot;
        }
        WaitFlag<HardEvent::MTE2_V>(bank);
        if(k==8 && valid==255U) RowCached8<true>(reinterpret_cast<__ubuf__ int8_t*>(packets.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr()),h,pitch,valid);
        else if(k==8) RowCached8(reinterpret_cast<__ubuf__ int8_t*>(packets.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr()),h,pitch,valid);
        else Row(reinterpret_cast<__ubuf__ int8_t*>(packets.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(weights.GetPhyAddr()),
            reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr()),h,pitch,k,valid);
        Fence<HardEvent::V_MTE3>();
        DataCopy(target[uint64_t(row)*h],out,h);
        SetFlag<HardEvent::MTE3_MTE2>(bank);
        if(row+2*workers<bs) PrefetchBulk(source,globalIds,globalWeights,h,k,stride,row+2*workers,bank);
    }
    for(uint32_t bank=0;bank<active;++bank) WaitFlag<HardEvent::MTE3_MTE2>(bank);
}
}
#endif
}
