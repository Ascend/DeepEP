// Copyright (c) 2026, Lu Lu
// AscendC UB vector helpers for Atlas A3 MegaMoE:
//   1. Dynamic per-token INT8 quantization (s_x = max(|x|) / 127)
//   2. MSD decomposition (INT8 -> high INT4 + low INT4) for W4A8 Cube MMAD
//   3. Dequantization + SwiGLU activation (+ optional clamp) + intermediate quantization
//   4. FP32 TopK-weighted Combine reduction
//
// All column operations tile in chunks of kColChunk = 1024 elements, keeping total UB
// consumption strictly bounded (~52 KiB << 192 KiB A3 UB limit) for arbitrary H and I.

#pragma once

#include "kernel_operator.h"
#include "tiling_a3.hpp"

namespace deepep::megamoe::a3::device {

constexpr uint32_t kColChunk = 1024U;
constexpr uint32_t kRouteScanChunk = 4096U;
constexpr int16_t kLowNibbleMask = 0x0F0F;
constexpr uint32_t kMaskElements = 128U;        // 128 * int16_t == 256B vector repeat
constexpr uint32_t kMaskBytesPerRepeat = 256U;  // 256 INT8 elements per repeat
constexpr float kHighNibbleScale = 0.0625F;     // 1 / 16
constexpr float kLowNibbleBias = -8.0F;

struct AivUbScratch {
    AscendC::TBuf<AscendC::TPosition::VECCALC> fp32Buf0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> fp32Buf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> fp32Buf2;
    AscendC::TBuf<AscendC::TPosition::VECCALC> fp32Buf3;
    AscendC::TBuf<AscendC::TPosition::VECCALC> i32Buf0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> i32Buf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bf16Buf0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bf16Buf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> halfBuf0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> halfBuf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> i8Buf0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> i4HighBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> i4LowBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> routeScanBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> routeOutBuf;

    __aicore__ inline void Init(AscendC::TPipe& pipe)
    {
        pipe.InitBuffer(fp32Buf0, kColChunk * sizeof(float));
        pipe.InitBuffer(fp32Buf1, kColChunk * sizeof(float));
        pipe.InitBuffer(fp32Buf2, kColChunk * sizeof(float));
        pipe.InitBuffer(fp32Buf3, kColChunk * sizeof(float));
        pipe.InitBuffer(i32Buf0, kColChunk * sizeof(int32_t));
        pipe.InitBuffer(i32Buf1, kColChunk * sizeof(int32_t));
        pipe.InitBuffer(bf16Buf0, kColChunk * sizeof(bfloat16_t));
        pipe.InitBuffer(bf16Buf1, kColChunk * sizeof(bfloat16_t));
        pipe.InitBuffer(halfBuf0, kColChunk * sizeof(half));
        pipe.InitBuffer(halfBuf1, kColChunk * sizeof(half));
        pipe.InitBuffer(i8Buf0, kColChunk * sizeof(int8_t));
        pipe.InitBuffer(i4HighBuf, kColChunk / 2U);
        pipe.InitBuffer(i4LowBuf, kColChunk / 2U);
        pipe.InitBuffer(maskBuf, kMaskElements * sizeof(int16_t));
        pipe.InitBuffer(scalarBuf, 64U);
        pipe.InitBuffer(routeScanBuf, kRouteScanChunk * sizeof(int32_t));
        pipe.InitBuffer(routeOutBuf, kRouteScanChunk * sizeof(int32_t));

        auto mask = maskBuf.Get<int16_t>();
        AscendC::Duplicate(mask, kLowNibbleMask, static_cast<int32_t>(kMaskElements));
        AscendC::PipeBarrier<PIPE_V>();
    }
};

__aicore__ inline void InvalidateSingleCacheLine(__gm__ void* addr)
{
    AscendC::GlobalTensor<uint8_t> gt;
    gt.SetGlobalBuffer(reinterpret_cast<GM_ADDR>(addr));
    AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(
        gt);
}

__aicore__ inline void StoreScalarFloatToGm(AivUbScratch& ub, __gm__ float* dst, float value)
{
    auto local = ub.scalarBuf.Get<float>();
    local.SetValue(0U, value);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::GlobalTensor<float> gt;
    gt.SetGlobalBuffer(dst);
    AscendC::DataCopyPad(gt, local, {1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void StoreScalarInt32ToGm(AivUbScratch& ub, __gm__ int32_t* dst, int32_t value)
{
    auto local = ub.scalarBuf.Get<int32_t>();
    local.SetValue(0U, value);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::GlobalTensor<int32_t> gt;
    gt.SetGlobalBuffer(dst);
    AscendC::DataCopyPad(gt, local, {1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U});
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void StoreRoutedRowMetaToGm(AivUbScratch& ub, __gm__ RoutedRowMeta* dst, uint32_t srcRank,
                                              uint32_t srcToken, uint32_t kSlot)
{
    auto local = ub.scalarBuf.Get<uint32_t>();
    local.SetValue(0U, srcRank);
    local.SetValue(1U, srcToken);
    local.SetValue(2U, kSlot);
    local.SetValue(3U, 0U);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::GlobalTensor<uint32_t> gt;
    gt.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dst));
    AscendC::DataCopyPad(gt, local, {1U, static_cast<uint32_t>(sizeof(RoutedRowMeta)), 0U, 0U, 0U});
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline float LoadScalarFloatFromGm(__gm__ const float* src)
{
    InvalidateSingleCacheLine(const_cast<__gm__ float*>(src));
    return *src;
}

// Convert local FP32 vector [count] (count % 64 == 0) into INT8 in ub.i8Buf0 using precomputed invScale = 127 / maxAbs.
__aicore__ inline void QuantizeFp32ChunkToInt8(AivUbScratch& ub, const AscendC::LocalTensor<float>& srcFp32,
                                               float invScale, uint32_t count)
{
    auto scaledFp32 = ub.fp32Buf3.Get<float>();
    auto tmpInt32 = ub.i32Buf1.Get<int32_t>();
    auto tmpHalf = ub.halfBuf0.Get<half>();
    auto dstInt8 = ub.i8Buf0.Get<int8_t>();

    AscendC::Muls(scaledFp32, srcFp32, invScale, static_cast<int32_t>(count));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(tmpInt32, scaledFp32, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(count));
    AscendC::SetDeqScale(static_cast<half>(1.0F));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(tmpHalf, tmpInt32, AscendC::RoundMode::CAST_ROUND, static_cast<int32_t>(count));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(dstInt8, tmpHalf, AscendC::RoundMode::CAST_TRUNC, static_cast<int32_t>(count));
    AscendC::PipeBarrier<PIPE_V>();
}

// Split ub.i8Buf0 [count] (count % 64 == 0) into MSD high INT4 (ub.i4HighBuf) and low INT4 (ub.i4LowBuf):
//   q_int8 == 16 * q_high + (q_low + 8), with q_high in [-8, 7], q_low in [-8, 7].
__aicore__ inline void SplitInt8ChunkToMsdInt4(AivUbScratch& ub, uint32_t count)
{
    auto quantI8 = ub.i8Buf0.Get<int8_t>();
    auto highHalf = ub.halfBuf0.Get<half>();
    auto lowHalf = ub.halfBuf1.Get<half>();
    auto lowHalfCast = ub.fp32Buf3.Get<half>();
    auto mask = ub.maskBuf.Get<int16_t>();
    auto highI4 = ub.i4HighBuf.Get<AscendC::int4b_t>();
    auto lowI4 = ub.i4LowBuf.Get<AscendC::int4b_t>();

    AscendC::Cast(highHalf, quantI8, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(count));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(highHalf, highHalf, static_cast<half>(kHighNibbleScale), static_cast<int32_t>(count));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(highI4, highHalf, AscendC::RoundMode::CAST_FLOOR, static_cast<int32_t>(count));
    AscendC::PipeBarrier<PIPE_V>();

    const uint32_t repeats = count / kMaskBytesPerRepeat;
    const uint32_t tailShorts = (count % kMaskBytesPerRepeat) / sizeof(int16_t);
    if (repeats > 0U) {
        AscendC::And(lowHalf.ReinterpretCast<int16_t>(), quantI8.ReinterpretCast<int16_t>(), mask, kMaskElements,
                     repeats, {1U, 1U, 1U, 8U, 8U, 0U});
    }
    if (tailShorts > 0U) {
        AscendC::And(lowHalf.ReinterpretCast<int16_t>()[repeats * kMaskElements],
                     quantI8.ReinterpretCast<int16_t>()[repeats * kMaskElements], mask, tailShorts, 1U,
                     {1U, 1U, 1U, 8U, 8U, 0U});
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(lowHalfCast, lowHalf.ReinterpretCast<int8_t>(), AscendC::RoundMode::CAST_NONE,
                  static_cast<int32_t>(count));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(highHalf, lowHalfCast, static_cast<half>(kLowNibbleBias), static_cast<int32_t>(count));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(lowI4, highHalf, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(count));
    AscendC::PipeBarrier<PIPE_V>();
}

// Dynamically quantize one BF16 row [cols] from GM to INT8 (or MSD 2xINT4 rows) in GM and write its FP32 dequant scale.
template <bool EmitMsdInt4>
__aicore__ inline void QuantizeBf16GmRow(AivUbScratch& ub, __gm__ const bfloat16_t* srcBf16, __gm__ int8_t* dstQuant,
                                         __gm__ float* dstScale, uint32_t cols)
{
    AscendC::GlobalTensor<bfloat16_t> gmIn;
    gmIn.SetGlobalBuffer(const_cast<__gm__ bfloat16_t*>(srcBf16));
    auto inBf16 = ub.bf16Buf0.Get<bfloat16_t>();
    auto inFp32 = ub.fp32Buf0.Get<float>();
    auto absFp32 = ub.fp32Buf1.Get<float>();
    auto redMax = ub.scalarBuf.Get<float>();

    float rowMax = 0.0F;
    for (uint32_t offset = 0U; offset < cols; offset += kColChunk) {
        const uint32_t len = (offset + kColChunk <= cols) ? kColChunk : (cols - offset);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(inBf16, gmIn[offset], len);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(inFp32, inBf16, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(len));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(absFp32, inFp32, static_cast<int32_t>(len));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax(redMax, absFp32, absFp32, static_cast<int32_t>(len));
        AscendC::PipeBarrier<PIPE_ALL>();
        const float chunkMax = redMax.GetValue(0U);
        if (chunkMax > rowMax) {
            rowMax = chunkMax;
        }
    }

    const float invScale = (rowMax > 0.0F) ? (127.0F / rowMax) : 127.0F;
    const float dequantScale = (rowMax > 0.0F) ? (rowMax / 127.0F) : (1.0F / 127.0F);

    AscendC::GlobalTensor<int8_t> gmOut;
    gmOut.SetGlobalBuffer(dstQuant);
    const uint32_t halfRowBytes = cols / 2U;

    for (uint32_t offset = 0U; offset < cols; offset += kColChunk) {
        const uint32_t len = (offset + kColChunk <= cols) ? kColChunk : (cols - offset);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(inBf16, gmIn[offset], len);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(inFp32, inBf16, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(len));
        AscendC::PipeBarrier<PIPE_V>();
        QuantizeFp32ChunkToInt8(ub, inFp32, invScale, len);
        if constexpr (EmitMsdInt4) {
            SplitInt8ChunkToMsdInt4(ub, len);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gmOut[offset / 2U], ub.i4HighBuf.Get<int8_t>(), len / 2U);
            AscendC::DataCopy(gmOut[halfRowBytes + offset / 2U], ub.i4LowBuf.Get<int8_t>(), len / 2U);
        } else {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gmOut[offset], ub.i8Buf0.Get<int8_t>(), len);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    StoreScalarFloatToGm(ub, dstScale, dequantScale);
}

// Unpack one INT8 GM row [cols] into MSD 2xINT4 rows (high row [cols/2 bytes], low row [cols/2 bytes]).
__aicore__ inline void ConvertInt8GmRowToMsdInt4(AivUbScratch& ub, __gm__ const int8_t* srcInt8, __gm__ int8_t* dstMsd,
                                                 uint32_t cols)
{
    AscendC::GlobalTensor<int8_t> gmIn;
    AscendC::GlobalTensor<int8_t> gmOut;
    gmIn.SetGlobalBuffer(const_cast<__gm__ int8_t*>(srcInt8));
    gmOut.SetGlobalBuffer(dstMsd);
    auto i8Local = ub.i8Buf0.Get<int8_t>();
    const uint32_t halfRowBytes = cols / 2U;

    for (uint32_t offset = 0U; offset < cols; offset += kColChunk) {
        const uint32_t len = (offset + kColChunk <= cols) ? kColChunk : (cols - offset);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(i8Local, gmIn[offset], len);
        AscendC::PipeBarrier<PIPE_ALL>();
        SplitInt8ChunkToMsdInt4(ub, len);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gmOut[offset / 2U], ub.i4HighBuf.Get<int8_t>(), len / 2U);
        AscendC::DataCopy(gmOut[halfRowBytes + offset / 2U], ub.i4LowBuf.Get<int8_t>(), len / 2U);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// Compute FP32 SwiGLU(gate, up) = (clamp(gate) / (1 + exp(-clamp(gate)))) * clamp(up) in-place into dstFp32.
__aicore__ inline void ComputeSwigluChunkFp32(AivUbScratch& ub, AscendC::LocalTensor<float>& dstFp32,
                                              AscendC::LocalTensor<float>& gateFp32,
                                              AscendC::LocalTensor<float>& upFp32, uint32_t len, float clampLimit)
{
    const int32_t n = static_cast<int32_t>(len);
    if (clampLimit > 0.0F && clampLimit < 1.0e38F) {
        AscendC::Mins(gateFp32, gateFp32, clampLimit, n);
        AscendC::Mins(upFp32, upFp32, clampLimit, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(upFp32, upFp32, -clampLimit, n);
        AscendC::PipeBarrier<PIPE_V>();
    }
    auto tmp = ub.fp32Buf3.Get<float>();
    AscendC::Muls(tmp, gateFp32, -1.0F, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(tmp, tmp, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp, tmp, 1.0F, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(dstFp32, gateFp32, tmp, n);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(dstFp32, dstFp32, upFp32, n);
    AscendC::PipeBarrier<PIPE_V>();
}

// Load and dequantize one [offset, offset + len) chunk of GMM1 output (either Gate or Up branch) into dstFp32.
template <MmaMode Mode>
__aicore__ inline void LoadGmm1BranchChunkFp32(AivUbScratch& ub, AscendC::LocalTensor<float>& dstFp32,
                                               GM_ADDR gmm1OutRowBase, uint32_t branchColOffset, uint32_t twoI,
                                               uint32_t len, __gm__ const float* wScaleBase,
                                               __gm__ const float* biasBase, float tokenScale)
{
    const int32_t n = static_cast<int32_t>(len);
    if constexpr (Mode == MmaMode::kBf16) {
        AscendC::GlobalTensor<float> gmOut;
        gmOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gmm1OutRowBase));
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(dstFp32, gmOut[branchColOffset], len);
        AscendC::PipeBarrier<PIPE_ALL>();
    } else if constexpr (Mode == MmaMode::kW8A8) {
        AscendC::GlobalTensor<int32_t> gmAcc;
        AscendC::GlobalTensor<float> gmScale;
        gmAcc.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(gmm1OutRowBase));
        gmScale.SetGlobalBuffer(const_cast<__gm__ float*>(wScaleBase));
        auto accI32 = ub.i32Buf0.Get<int32_t>();
        auto wScale = ub.fp32Buf3.Get<float>();

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(accI32, gmAcc[branchColOffset], len);
        AscendC::DataCopy(wScale, gmScale[branchColOffset], len);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Cast(dstFp32, accI32, AscendC::RoundMode::CAST_NONE, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(dstFp32, dstFp32, wScale, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(dstFp32, dstFp32, tokenScale, n);
        AscendC::PipeBarrier<PIPE_V>();
        if (biasBase != nullptr) {
            AscendC::GlobalTensor<float> gmBias;
            gmBias.SetGlobalBuffer(const_cast<__gm__ float*>(biasBase));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(wScale, gmBias[branchColOffset], len);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(dstFp32, dstFp32, wScale, n);
            AscendC::PipeBarrier<PIPE_V>();
        }
    } else {
        // W4A8 MSD: even row holds C_high, odd row (+twoI elements) holds C_low.
        // H = ((16 * C_high + C_low) * s_W + msd_bias) * s_X.
        AscendC::GlobalTensor<int32_t> gmAcc;
        AscendC::GlobalTensor<float> gmScale;
        gmAcc.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(gmm1OutRowBase));
        gmScale.SetGlobalBuffer(const_cast<__gm__ float*>(wScaleBase));
        auto hiI32 = ub.i32Buf0.Get<int32_t>();
        auto loI32 = ub.i32Buf1.Get<int32_t>();
        auto auxFp32 = ub.fp32Buf3.Get<float>();

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(hiI32, gmAcc[branchColOffset], len);
        AscendC::DataCopy(loI32, gmAcc[twoI + branchColOffset], len);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Cast(dstFp32, hiI32, AscendC::RoundMode::CAST_NONE, n);
        AscendC::Cast(auxFp32, loI32, AscendC::RoundMode::CAST_NONE, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(dstFp32, dstFp32, 16.0F, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(dstFp32, dstFp32, auxFp32, n);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(auxFp32, gmScale[branchColOffset], len);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Mul(dstFp32, dstFp32, auxFp32, n);
        AscendC::PipeBarrier<PIPE_V>();

        if (biasBase != nullptr) {
            AscendC::GlobalTensor<float> gmBias;
            gmBias.SetGlobalBuffer(const_cast<__gm__ float*>(biasBase));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(auxFp32, gmBias[branchColOffset], len);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(dstFp32, dstFp32, auxFp32, n);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Muls(dstFp32, dstFp32, tokenScale, n);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

// Process one row of GMM1 output [2 * I] -> SwiGLU -> GMM2 input [I] (+ per-row actScale for W8A8/W4A8).
template <MmaMode Mode>
__aicore__ inline void RunSwigluRow(AivUbScratch& ub, GM_ADDR gmm1OutRowBase, GM_ADDR gmm2InRowBase,
                                    __gm__ float* dstActScale, uint32_t intermediate, __gm__ const float* w1Scale,
                                    __gm__ const float* w1Bias, float tokenScale, float clampLimit)
{
    const uint32_t twoI = 2U * intermediate;
    auto gateFp32 = ub.fp32Buf0.Get<float>();
    auto upFp32 = ub.fp32Buf1.Get<float>();
    auto actFp32 = ub.fp32Buf2.Get<float>();

    if constexpr (Mode == MmaMode::kBf16) {
        AscendC::GlobalTensor<bfloat16_t> gmDst;
        gmDst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gmm2InRowBase));
        auto outBf16 = ub.bf16Buf0.Get<bfloat16_t>();
        for (uint32_t offset = 0U; offset < intermediate; offset += kColChunk) {
            const uint32_t len = (offset + kColChunk <= intermediate) ? kColChunk : (intermediate - offset);
            LoadGmm1BranchChunkFp32<Mode>(ub, gateFp32, gmm1OutRowBase, offset, twoI, len, nullptr, nullptr, 1.0F);
            LoadGmm1BranchChunkFp32<Mode>(ub, upFp32, gmm1OutRowBase, intermediate + offset, twoI, len, nullptr,
                                          nullptr, 1.0F);
            ComputeSwigluChunkFp32(ub, actFp32, gateFp32, upFp32, len, clampLimit);
            AscendC::Cast(outBf16, actFp32, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(len));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gmDst[offset], outBf16, len);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    } else {
        // Pass 1: find row max(|SwiGLU|) across chunks of kColChunk.
        auto absFp32 = ub.fp32Buf3.Get<float>();
        auto redMax = ub.scalarBuf.Get<float>();
        float rowMax = 0.0F;
        for (uint32_t offset = 0U; offset < intermediate; offset += kColChunk) {
            const uint32_t len = (offset + kColChunk <= intermediate) ? kColChunk : (intermediate - offset);
            LoadGmm1BranchChunkFp32<Mode>(ub, gateFp32, gmm1OutRowBase, offset, twoI, len, w1Scale, w1Bias, tokenScale);
            LoadGmm1BranchChunkFp32<Mode>(ub, upFp32, gmm1OutRowBase, intermediate + offset, twoI, len, w1Scale, w1Bias,
                                          tokenScale);
            ComputeSwigluChunkFp32(ub, actFp32, gateFp32, upFp32, len, clampLimit);
            AscendC::Abs(absFp32, actFp32, static_cast<int32_t>(len));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax(redMax, absFp32, absFp32, static_cast<int32_t>(len));
            AscendC::PipeBarrier<PIPE_ALL>();
            const float chunkMax = redMax.GetValue(0U);
            if (chunkMax > rowMax) {
                rowMax = chunkMax;
            }
        }
        const float invScale = (rowMax > 0.0F) ? (127.0F / rowMax) : 127.0F;
        const float dequantScale = (rowMax > 0.0F) ? (rowMax / 127.0F) : (1.0F / 127.0F);

        // Pass 2: quantize SwiGLU output to INT8 (W8A8) or MSD 2xINT4 (W4A8).
        AscendC::GlobalTensor<int8_t> gmDst;
        gmDst.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(gmm2InRowBase));
        const uint32_t halfRowBytes = intermediate / 2U;
        for (uint32_t offset = 0U; offset < intermediate; offset += kColChunk) {
            const uint32_t len = (offset + kColChunk <= intermediate) ? kColChunk : (intermediate - offset);
            LoadGmm1BranchChunkFp32<Mode>(ub, gateFp32, gmm1OutRowBase, offset, twoI, len, w1Scale, w1Bias, tokenScale);
            LoadGmm1BranchChunkFp32<Mode>(ub, upFp32, gmm1OutRowBase, intermediate + offset, twoI, len, w1Scale, w1Bias,
                                          tokenScale);
            ComputeSwigluChunkFp32(ub, actFp32, gateFp32, upFp32, len, clampLimit);
            QuantizeFp32ChunkToInt8(ub, actFp32, invScale, len);
            if constexpr (Mode == MmaMode::kW4A8) {
                SplitInt8ChunkToMsdInt4(ub, len);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(gmDst[offset / 2U], ub.i4HighBuf.Get<int8_t>(), len / 2U);
                AscendC::DataCopy(gmDst[halfRowBytes + offset / 2U], ub.i4LowBuf.Get<int8_t>(), len / 2U);
            } else {
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(gmDst[offset], ub.i8Buf0.Get<int8_t>(), len);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        StoreScalarFloatToGm(ub, dstActScale, dequantScale);
    }
}

// Dequantize (or copy for BF16) one GMM2 output row [hidden] into target BF16 GM address (e.g., remote SHMEM combine
// slot).
template <MmaMode Mode>
__aicore__ inline void WriteGmm2RowToBf16Gm(AivUbScratch& ub, GM_ADDR gmm2OutRowBase, __gm__ bfloat16_t* dstBf16,
                                            uint32_t hidden, __gm__ const float* w2Scale, __gm__ const float* w2Bias,
                                            float actScale)
{
    AscendC::GlobalTensor<bfloat16_t> gmDst;
    gmDst.SetGlobalBuffer(dstBf16);
    auto outBf16 = ub.bf16Buf0.Get<bfloat16_t>();
    auto fp32Vec = ub.fp32Buf0.Get<float>();

    if constexpr (Mode == MmaMode::kBf16) {
        AscendC::GlobalTensor<bfloat16_t> gmSrc;
        gmSrc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gmm2OutRowBase));
        for (uint32_t offset = 0U; offset < hidden; offset += kColChunk) {
            const uint32_t len = (offset + kColChunk <= hidden) ? kColChunk : (hidden - offset);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(outBf16, gmSrc[offset], len);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gmDst[offset], outBf16, len);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    } else {
        for (uint32_t offset = 0U; offset < hidden; offset += kColChunk) {
            const uint32_t len = (offset + kColChunk <= hidden) ? kColChunk : (hidden - offset);
            LoadGmm1BranchChunkFp32<Mode>(ub, fp32Vec, gmm2OutRowBase, offset, hidden, len, w2Scale, w2Bias, actScale);
            AscendC::Cast(outBf16, fp32Vec, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(len));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(gmDst[offset], outBf16, len);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

}  // namespace deepep::megamoe::a3::device
