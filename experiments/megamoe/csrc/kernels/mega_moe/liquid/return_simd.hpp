// Copyright (c) 2026, Lu Lu
#pragma once
#include "quant_pack.hpp"
#include "cycle_trace.hpp"
namespace MegaMoeLiquid {
#ifdef __DAV_C310_VEC__
// Quantize one complete row in Vector registers; keep dequantized values in
// UB for the second pass. The BF16 rounding and compensated divisions match
// the SIMT recipe. Scratch starts after the compiler-reserved 16 KiB.
namespace SimdReturn {
using namespace AscendC;
using namespace AscendC::Reg;
constexpr CastTrait toFloat = {RegLayout::ZERO,SatMode::UNKNOWN,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr CastTrait toBf16 = {RegLayout::ZERO,SatMode::NO_SAT,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr CastTrait fromBf16 = {RegLayout::ZERO,SatMode::UNKNOWN,MaskMergeMode::ZEROING,RoundMode::UNKNOWN};
constexpr DivSpecificMode preciseDiv = {MaskMergeMode::ZEROING,true};
template<bool Pack32>
__simd_vf__ inline void Row(__ubuf__ int32_t* dots, __ubuf__ float* channels,
    __ubuf__ int8_t* codes, __ubuf__ float* scaleOut, float inputScale, uint16_t loops) {
    auto mask=CreateMask<float,MaskPattern::ALL>();
    auto one=CreateMask<float,MaskPattern::VL1>();
    RegTensor<int32_t> dot;
    RegTensor<float> value,channel,absolute,maximum;
    RegTensor<bfloat16_t> rounded;
    Duplicate(maximum,1e-12f);
    for (uint16_t i=0;i<loops;++i) {
        LoadAlign(dot,dots+i*64);
        LoadAlign(channel,channels+i*64);
        Cast<float,int32_t,toFloat>(value,dot,mask);
        Muls(value,value,inputScale,mask);
        Mul(value,value,channel,mask);
        Cast<bfloat16_t,float,toBf16>(rounded,value,mask);
        Cast<float,bfloat16_t,fromBf16>(value,rounded,mask);
        Abs(absolute,value,mask);
        Max(maximum,maximum,absolute,mask);
        StoreAlign(reinterpret_cast<__ubuf__ float*>(dots)+i*64,value,mask);
    }
    ReduceMax(maximum,maximum,mask);
    Duplicate(maximum,maximum,mask);
    RegTensor<float> factor,negativeFactor,inverseFactor,scale,remainder,reciprocal,ones;
    Duplicate(factor,127.0f); Duplicate(negativeFactor,-127.0f);
    Duplicate(inverseFactor,1.0f/127.0f); Duplicate(ones,1.0f);
    Div<float,&preciseDiv>(scale,maximum,factor,mask);
    Adds(remainder,maximum,0.0f,mask);
    MulAddDst(remainder,scale,negativeFactor,mask);
    MulAddDst(scale,remainder,inverseFactor,mask);
    Div<float,&preciseDiv>(reciprocal,ones,scale,mask);
    StoreAlign<float,StoreDist::DIST_FIRST_ELEMENT_B32>(scaleOut,scale,one);
    RegTensor<float> ratio,negativeRatio;
    for (uint16_t i=0;i<loops;++i) {
        LoadAlign(value,reinterpret_cast<__ubuf__ float*>(dots)+i*64);
        Mul(ratio,value,reciprocal,mask);
        Muls(negativeRatio,ratio,-1.0f,mask);
        Adds(remainder,value,0.0f,mask);
        MulAddDst(remainder,negativeRatio,scale,mask);
        MulAddDst(ratio,remainder,reciprocal,mask);
        Mins(ratio,ratio,127.0f,mask); Maxs(ratio,ratio,-127.0f,mask);
        QuantPack::Store<Pack32>(codes+i*64,ratio,mask);
    }
}
template<HardEvent E> __aicore__ inline void Fence(){SetFlag<E>(3);WaitFlag<E>(3);}
template<bool Send = false>
__aicore__ inline void Run(__gm__ int32_t* dot, __gm__ float* channels,
    __gm__ float* inScales, __gm__ int32_t* experts, __gm__ int8_t* codes,
    __gm__ float* scales,uint32_t rows,uint32_t width,uint32_t paddedH,
    uint32_t worker,uint32_t workers,
    __gm__ uint64_t* peers = nullptr, __gm__ int32_t* identities = nullptr,
    uint64_t returnedOffset = 0, uint64_t returnStride = 0, uint32_t slots = 0) {
    LocalTensor<int32_t> dots(TPosition::VECCALC,16384,4096);
    LocalTensor<float> chan(TPosition::VECCALC,32768,4096);
    // The row and its scale form one packet, sent directly from UB.
    LocalTensor<int8_t> out(TPosition::VECCALC,49152,4128);
    LocalTensor<float> scale(TPosition::VECCALC,49152+width,8);
    GlobalTensor<int32_t> gd; gd.SetGlobalBuffer(dot);
    GlobalTensor<float> gc,gs; gc.SetGlobalBuffer(channels);gs.SetGlobalBuffer(scales);
    GlobalTensor<int8_t> go;go.SetGlobalBuffer(codes);
    uint32_t lastExpert=0xffffffffU;
    for(uint32_t row=worker;row<rows;row+=workers){
        uint32_t expert=ReadGmBypassDCache(experts+row);
        union { uint32_t u; float f; } inputBits;
        inputBits.u=ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(inScales)+row);
        float inputScale=inputBits.f;
        DataCopy(dots,gd[uint64_t(row)*paddedH],width);
        if(expert!=lastExpert)DataCopy(chan,gc[uint64_t(expert)*paddedH],width);
        lastExpert=expert;
        Fence<HardEvent::MTE2_V>();
        Row<false>(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(chan.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(scale.GetPhyAddr()),inputScale,width/64);
        Fence<HardEvent::V_MTE3>();
        if constexpr (Send) {
            uint32_t id = ReadGmBypassDCache(identities+row);
            GlobalTensor<int8_t> remote;
            remote.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(peers[id/slots])
                + returnedOffset + uint64_t(id%slots)*returnStride);
            DataCopyPad(remote,out,DataCopyExtParams{1U,width+4U,0U,0U,0U});
        } else {
            DataCopy(go[uint64_t(row)*width],out,width);
            DataCopyPad(gs[row],scale,DataCopyExtParams{1U,4U,0U,0U,0U});
        }
        Fence<HardEvent::MTE3_MTE2>();
    }
}

// Keep input DMA, row quantization and peer writes live for separate rows.
// Input banks are released by V; output banks are released independently by MTE3.
constexpr uint32_t overlapScratch = 16 * 1024;
constexpr uint32_t overlapDotBytes = 4096 * sizeof(int32_t);
constexpr uint32_t overlapChanBytes = 4096 * sizeof(float);
constexpr uint32_t overlapPacketBytes = 4128;
constexpr uint32_t overlapBankBytes = overlapDotBytes + overlapChanBytes + overlapPacketBytes;
static_assert(overlapScratch + 2 * overlapBankBytes <= 128 * 1024);

template<class Timer>
__aicore__ inline void PrefetchReturn(
    GlobalTensor<int32_t> gd, GlobalTensor<float> gc, __gm__ int32_t* experts,
    uint32_t row, uint32_t bank, uint32_t width, uint32_t paddedH,
    uint32_t& cachedExpert, const Timer& timer, bool sample, uint32_t rowBase) {
    const uint32_t offset = overlapScratch + bank * overlapBankBytes;
    LocalTensor<int32_t> dots(TPosition::VECCALC, offset, 4096);
    LocalTensor<float> chan(TPosition::VECCALC, offset + overlapDotBytes, 4096);
    const uint32_t expert = ReadGmBypassDCache(experts + row);
    if (sample) timer.Detail(FinePoint::ReturnInputBankBegin,expert,rowBase+row,bank);
    WaitFlag<HardEvent::V_MTE2>(bank);
    if (sample) timer.Detail(FinePoint::ReturnInputBankEnd,expert,rowBase+row,bank);
    if (sample) timer.Detail(FinePoint::ReturnLoadBegin,expert,rowBase+row,bank);
    DataCopy(dots, gd[uint64_t(row) * paddedH], width);
    if (expert != cachedExpert) DataCopy(chan, gc[uint64_t(expert) * paddedH], width);
    cachedExpert = expert;
    SetFlag<HardEvent::MTE2_V>(bank);
    if (sample) timer.Detail(FinePoint::ReturnLoadEnd,expert,rowBase+row,bank);
}

template<uint32_t Banks = 2, bool Pack32 = true, class Timer>
__aicore__ inline void RunOverlap(
    __gm__ int32_t* dot, __gm__ float* channels, __gm__ float* inScales,
    __gm__ int32_t* experts, uint32_t rows, uint32_t width, uint32_t paddedH,
    uint32_t worker, uint32_t workers, __gm__ uint64_t* peers, __gm__ int32_t* identities,
    uint64_t returnedOffset, uint64_t returnStride, uint32_t slots,
    const Timer& timer, uint32_t rowBase = 0) {
    static_assert(Banks == 2 || Banks == 4);
    static_assert(overlapScratch + Banks * overlapBankBytes <= 248 * 1024);
    GlobalTensor<int32_t> gd; gd.SetGlobalBuffer(dot);
    GlobalTensor<float> gc; gc.SetGlobalBuffer(channels);
    // Contiguous ranges preserve per-bank expert channel reuse.
    const uint32_t firstRow = uint64_t(rows) * worker / workers;
    const uint32_t lastRow = uint64_t(rows) * (worker + 1) / workers;
    const uint32_t available = lastRow - firstRow;
    if (!available) return;
    const uint32_t active = available < Banks ? available : Banks;
    uint32_t cachedExpert[Banks];
    for (uint32_t bank = 0; bank < Banks; ++bank) cachedExpert[bank] = 0xffffffffU;
    for (uint32_t bank = 0; bank < active; ++bank) {
        SetFlag<HardEvent::V_MTE2>(bank);
        SetFlag<HardEvent::MTE3_V>(bank);
        PrefetchReturn(gd, gc, experts, firstRow + bank, bank,
                       width, paddedH, cachedExpert[bank],timer,bank<2,rowBase);
    }
    for (uint32_t row = firstRow, bank = 0; row < lastRow; ++row, bank = (bank+1) % Banks) {
        // Capture two startup rows and their first bank reuse. All later rows
        // remain uninstrumented; the final drain is retained for every lane.
        const uint32_t ordinal = row-firstRow;
        const bool sample = ordinal < 2 || (ordinal >= Banks && ordinal < Banks+2);
        const uint32_t expert = cachedExpert[bank];
        const uint32_t offset = overlapScratch + bank * overlapBankBytes;
        LocalTensor<int32_t> dots(TPosition::VECCALC, offset, 4096);
        LocalTensor<float> chan(TPosition::VECCALC, offset + overlapDotBytes, 4096);
        LocalTensor<int8_t> out(TPosition::VECCALC, offset + overlapDotBytes + overlapChanBytes, overlapPacketBytes);
        LocalTensor<float> scale(TPosition::VECCALC, offset + overlapDotBytes + overlapChanBytes + width, 8);
        union { uint32_t u; float f; } inputBits;
        inputBits.u = ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(inScales) + row);
        const uint32_t id = ReadGmBypassDCache(identities + row);
        GlobalTensor<int8_t> remote;
        remote.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(peers[id / slots])
                              + returnedOffset + uint64_t(id % slots) * returnStride);
        if (sample) timer.Detail(FinePoint::ReturnInputReadyBegin,expert,rowBase+row,bank);
        WaitFlag<HardEvent::MTE2_V>(bank);
        if (sample) timer.Detail(FinePoint::ReturnInputReadyEnd,expert,rowBase+row,bank);
        if (sample) timer.Detail(FinePoint::ReturnOutputBankBegin,expert,rowBase+row,bank);
        WaitFlag<HardEvent::MTE3_V>(bank);
        if (sample) timer.Detail(FinePoint::ReturnOutputBankEnd,expert,rowBase+row,bank);
        if (sample) timer.Detail(FinePoint::ReturnVectorBegin,expert,rowBase+row,bank);
        Row<Pack32>(reinterpret_cast<__ubuf__ int32_t*>(dots.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(chan.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int8_t*>(out.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(scale.GetPhyAddr()), inputBits.f, width / 64);
        if (sample) timer.Detail(FinePoint::ReturnVectorEnd,expert,rowBase+row,bank);
        SetFlag<HardEvent::V_MTE2>(bank);
        if (sample) timer.Detail(FinePoint::ReturnVectorReadyBegin,expert,rowBase+row,bank);
        SetFlag<HardEvent::V_MTE3>(bank);
        WaitFlag<HardEvent::V_MTE3>(bank);
        if (sample) timer.Detail(FinePoint::ReturnVectorReadyEnd,expert,rowBase+row,bank);
        // Every slot reserves returnStride bytes. Padding is not consumed.
        if (sample) timer.Detail(FinePoint::ReturnSendBegin,expert,rowBase+row,bank);
        DataCopy(remote, out, uint32_t(returnStride));
        SetFlag<HardEvent::MTE3_V>(bank);
        if (sample) timer.Detail(FinePoint::ReturnSendEnd,expert,rowBase+row,bank);
        if (row + Banks < lastRow) {
            PrefetchReturn(gd, gc, experts, row + Banks, bank, width, paddedH,
                           cachedExpert[bank],timer,ordinal<2,rowBase);
        }
    }
    timer.Detail(FinePoint::ReturnDrainBegin,0,rowBase+firstRow,0,active);
    for (uint32_t bank = 0; bank < active; ++bank) {
        WaitFlag<HardEvent::V_MTE2>(bank);
        WaitFlag<HardEvent::MTE3_V>(bank);
    }
    timer.Detail(FinePoint::ReturnDrainEnd,0,rowBase+firstRow,0,active);
}
}
#endif
}
