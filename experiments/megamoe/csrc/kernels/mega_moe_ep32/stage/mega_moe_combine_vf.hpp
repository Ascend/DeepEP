// Copyright (c) 2026, Lu Lu
#ifndef MEGA_MOE_COMBINE_VF_H
#define MEGA_MOE_COMBINE_VF_H

#include "kernel_operator.h"
#ifdef DEEPEP_EP32_NATIVE
#include "kernels/mega_moe_common/common/mega_moe_peermem.hpp"
#endif

namespace MegaMoeImpl {
#if defined(DEEPEP_EP32_PACKTAIL) && !defined(DEEPEP_EP32_FP32_RETURN)
// One remote partial per original token, with a 32-byte trailer. Reuse the
// retired row buffers so the maximum workspace and the QP epochs stay unchanged.
constexpr AscendC::Reg::CastTrait return_round = {AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait return_expand = {AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr unsigned RETURN_H = 4096, RETURN_BYTES = RETURN_H + 32;
__simd_vf__ inline void EncodeReturnVF(__ubuf__ float* sum, __ubuf__ int8_t* codes)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<float,MaskPattern::ALL>();
    RegTensor<float> peak, value, scale, reciprocal, one;
    Duplicate(peak, 1.0e-30f);
    for (uint16_t i = 0; i < RETURN_H/64; ++i) {
        LoadAlign(value, sum + i*64);
        Abs(value, value, mask);
        Max(peak, peak, value, mask);
    }
    ReduceMax(peak, peak, mask);
    Duplicate(peak, peak, mask);
    Muls(scale, peak, 1.0f/127.0f, mask);
    Duplicate(one, 1.0f);
    Div(reciprocal, one, scale, mask);
    uint32_t trailer = 8;
    auto eight = UpdateMask<float>(trailer);
    StoreAlign(reinterpret_cast<__ubuf__ float*>(codes + RETURN_H), scale, eight);
    for (uint16_t i = 0; i < RETURN_H/64; ++i) {
        RegTensor<int32_t> q;
        LoadAlign(value, sum + i*64);
        Mul(value, value, reciprocal, mask);
        Maxs(value, value, -127.f, mask);
        Mins(value, value, 127.f, mask);
        Cast<int32_t,float,return_round>(q, value, mask);
        StoreAlign<int8_t,StoreDist::DIST_PACK4_B32>(codes+i*64,reinterpret_cast<RegTensor<int8_t>&>(q),mask);
    }
}

__simd_vf__ inline void DecodeReturnVF(__ubuf__ int8_t* codes, __ubuf__ float* output)
{
    using namespace AscendC::Reg;
    auto mask = CreateMask<float,MaskPattern::ALL>();
    RegTensor<float> scale, value;
    LoadAlign<float,LoadDist::DIST_BRC_B32>(scale,reinterpret_cast<__ubuf__ float*>(codes+RETURN_H));
    for (uint16_t i=0; i<RETURN_H/64; ++i) {
        RegTensor<int32_t> q;
        LoadAlign<int8_t,LoadDist::DIST_UNPACK4_B8>(reinterpret_cast<RegTensor<int8_t>&>(q),codes+i*64);
        ShiftLefts(q,q,static_cast<int16_t>(24),mask);
        ShiftRights(q,q,static_cast<int16_t>(24),mask);
        Cast<float,int32_t,return_expand>(value,q,mask);
        Mul(value,value,scale,mask);
        StoreAlign(output+i*64,value,mask);
    }
}
#endif

// Consume one ascending run without shifting by 32 for a full top-k mask.
__aicore__ inline uint32_t TakeSlotRun(uint32_t& bits, uint32_t& start, uint32_t limit = 32U)
{
    start = __builtin_ctz(bits);
    const uint32_t run = bits >> start;
    const uint32_t length = ~run ? __builtin_ctz(~run) : 32U;
    const uint32_t count = length < limit ? length : limit;
    bits &= ~((0xffffffffU >> (32U - count)) << start);
    return count;
}

constexpr AscendC::Reg::CastTrait GATEWAY_COMBINE_CAST_TO_FP32 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};

// Each selected row owns packets consecutive 32B tails in the snapshot. Holes
// retain their row positions but must never be read. Only lane zero of ready
// accumulates bits; no packet/row result crosses back to Scalar inside this VF.
__simd_vf__ inline void CheckGatewayCombinePacketsVF(__ubuf__ uint32_t* tails, __ubuf__ uint32_t* status,
                                                     uint32_t packets, uint32_t topK, uint32_t mask, uint32_t sequence)
{
    constexpr uint32_t lanes = AscendC::GetVecLen() / sizeof(uint32_t);
    auto full = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    uint32_t single = 1U;
    auto firstLane = AscendC::Reg::UpdateMask<uint32_t>(single);
    AscendC::Reg::RegTensor<uint32_t> values, staleLanes, total, one, bit, ready;
    AscendC::Reg::RegTensor<int32_t> indices;
    AscendC::Reg::Duplicate(one, 1U, full);
    AscendC::Reg::Duplicate(ready, 0U, full);
    for (uint32_t topk = 0U; topk < topK; ++topk) {
        const uint32_t rowBit = uint32_t{1} << topk;
        if ((mask & rowBit) == 0U) continue;
        AscendC::Reg::Duplicate(staleLanes, 0U, full);
        for (uint32_t packet = 0U; packet < packets; packet += lanes) {
            uint32_t remaining = packets - packet;
            auto active = AscendC::Reg::UpdateMask<uint32_t>(remaining);
            AscendC::Reg::Arange(indices, static_cast<int32_t>(packet));
            AscendC::Reg::Muls(indices, indices, 8, full);
            AscendC::Reg::Adds(indices, indices, 7, full);
            AscendC::Reg::Gather(values, tails + topk * packets * 8U,
                                 reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(indices), active);
            AscendC::Reg::MaskReg stale;
            AscendC::Reg::Compares<uint32_t, AscendC::CMPMODE::NE>(stale, values, sequence, active);
            AscendC::Reg::Add<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(staleLanes, staleLanes, one, stale);
        }
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(total, staleLanes, full);
        AscendC::Reg::MaskReg rowReady;
        AscendC::Reg::Compares<uint32_t, AscendC::CMPMODE::EQ>(rowReady, total, 0U, firstLane);
        AscendC::Reg::Duplicate(bit, rowBit, full);
        AscendC::Reg::Add<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(ready, ready, bit, rowReady);
    }
    AscendC::Reg::UnalignRegForStore store;
    AscendC::Reg::StoreUnAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(status, ready, store, 1U);
    AscendC::Reg::StoreUnAlignPost(status, store, 0);
}

// One expert row per VF preserves the existing input prefetch schedule and
// top-k order. Keep Mul and Add separate: contracting them into FMA or adding
// the first product to zero changes the original FP32 rounding/signed zero.
template <bool First>
__simd_vf__ inline void AccumulateGatewayCombineRowVF(__ubuf__ bfloat16_t* input, __ubuf__ float* sum,
                                                      __ubuf__ float* weight, uint32_t hidden)
{
    constexpr uint32_t lanes = AscendC::GetVecLen() / sizeof(float);
    AscendC::Reg::RegTensor<bfloat16_t> bf16;
    AscendC::Reg::RegTensor<float> value, scale, accumulated;
    AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(scale, weight);
    for (uint32_t offset = 0U; offset < hidden; offset += lanes) {
        uint32_t remaining = hidden - offset;
        auto active = AscendC::Reg::UpdateMask<float>(remaining);
        // Input/sum slots reserve a full final vector even for h % 64 == 32.
        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(bf16, input + offset);
        AscendC::Reg::Cast<float, bfloat16_t, GATEWAY_COMBINE_CAST_TO_FP32>(value, bf16, active);
        AscendC::Reg::Mul(value, value, scale, active);
        if constexpr (!First) {
            AscendC::Reg::LoadAlign(accumulated, sum + offset);
            AscendC::Reg::Add(value, accumulated, value, active);
        }
        AscendC::Reg::StoreAlign(sum + offset, value, active);
    }
}

template <bool First>
__simd_callee__ inline void AddOutputRow(AscendC::Reg::RegTensor<float>& sum, __ubuf__ bfloat16_t* src,
                                         AscendC::Reg::RegTensor<float>& weight, AscendC::Reg::MaskReg& active)
{
    using namespace AscendC::Reg;
    RegTensor<bfloat16_t> raw;
    RegTensor<float> value;
    AscendC::Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, src);
    AscendC::Reg::Cast<float, bfloat16_t, GATEWAY_COMBINE_CAST_TO_FP32>(value, raw, active);
    if constexpr (First) Mul(sum, value, weight, active);
    else {
        Mul(value, value, weight, active);
        Add(sum, sum, value, active);
    }
}

constexpr AscendC::Reg::CastTrait FINAL_BF16 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

#ifdef DEEPEP_EP32_TOKEN_INT8
template <unsigned N>
__simd_vf__ inline void SparseRemoteVF(__ubuf__ bfloat16_t* rows, __ubuf__ float* weights, __ubuf__ float* out,
                                       uint32_t ids)
{
    using namespace AscendC::Reg;
    static_assert(N >= 1 && N <= 8 && RETURN_H == 4096U);
    auto active = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> w0;
    if constexpr (N > 0U)
        LoadAlign<float, LoadDist::DIST_BRC_B32>(w0, weights + ((ids >> 0U) & 7U));
    RegTensor<float> w1;
    if constexpr (N > 1U)
        LoadAlign<float, LoadDist::DIST_BRC_B32>(w1, weights + ((ids >> 3U) & 7U));
    RegTensor<float> w2;
    if constexpr (N > 2U)
        LoadAlign<float, LoadDist::DIST_BRC_B32>(w2, weights + ((ids >> 6U) & 7U));
    RegTensor<float> w3;
    if constexpr (N > 3U)
        LoadAlign<float, LoadDist::DIST_BRC_B32>(w3, weights + ((ids >> 9U) & 7U));
    RegTensor<float> w4;
    if constexpr (N > 4U)
        LoadAlign<float, LoadDist::DIST_BRC_B32>(w4, weights + ((ids >> 12U) & 7U));
    RegTensor<float> w5;
    if constexpr (N > 5U)
        LoadAlign<float, LoadDist::DIST_BRC_B32>(w5, weights + ((ids >> 15U) & 7U));
    RegTensor<float> w6;
    if constexpr (N > 6U)
        LoadAlign<float, LoadDist::DIST_BRC_B32>(w6, weights + ((ids >> 18U) & 7U));
    RegTensor<float> w7;
    if constexpr (N > 7U)
        LoadAlign<float, LoadDist::DIST_BRC_B32>(w7, weights + ((ids >> 21U) & 7U));
    for (uint32_t i = 0; i < RETURN_H; i += AscendC::GetVecLen() / sizeof(float)) {
        RegTensor<float> sum;
        Duplicate(sum, 0.0F, active);
        if constexpr (N > 0U)
            AddOutputRow<false>(sum, rows + 0U * 4352U + i, w0, active);
        if constexpr (N > 1U)
            AddOutputRow<false>(sum, rows + 1U * 4352U + i, w1, active);
        if constexpr (N > 2U)
            AddOutputRow<false>(sum, rows + 2U * 4352U + i, w2, active);
        if constexpr (N > 3U)
            AddOutputRow<false>(sum, rows + 3U * 4352U + i, w3, active);
        if constexpr (N > 4U)
            AddOutputRow<false>(sum, rows + 4U * 4352U + i, w4, active);
        if constexpr (N > 5U)
            AddOutputRow<false>(sum, rows + 5U * 4352U + i, w5, active);
        if constexpr (N > 6U)
            AddOutputRow<false>(sum, rows + 6U * 4352U + i, w6, active);
        if constexpr (N > 7U)
            AddOutputRow<false>(sum, rows + 7U * 4352U + i, w7, active);
        StoreAlign(out + i, sum, active);
    }
}
template <unsigned Count, unsigned Step, bool Incoming>
__simd_vf__ inline void CompactFinishVF(__ubuf__ bfloat16_t* rows, __ubuf__ float* weights, __ubuf__ float* remote,
                                        __ubuf__ int8_t* codes, uint32_t positions)
{
    using namespace AscendC::Reg;
    auto active = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> w0;
    if constexpr (Count > 0U)
        AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w0, weights + ((positions >> 0U) & 7U));
    RegTensor<float> w1;
    if constexpr (Count > 1U)
        AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w1, weights + ((positions >> 3U) & 7U));
    RegTensor<float> w2;
    if constexpr (Count > 2U)
        AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w2, weights + ((positions >> 6U) & 7U));
    RegTensor<float> w3;
    if constexpr (Count > 3U)
        AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w3, weights + ((positions >> 9U) & 7U));
    RegTensor<float> w4;
    if constexpr (Count > 4U)
        AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w4, weights + ((positions >> 12U) & 7U));
    RegTensor<float> w5;
    if constexpr (Count > 5U)
        AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w5, weights + ((positions >> 15U) & 7U));
    RegTensor<float> w6;
    if constexpr (Count > 6U)
        AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w6, weights + ((positions >> 18U) & 7U));
    RegTensor<float> w7;
    if constexpr (Count > 7U)
        AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w7, weights + ((positions >> 21U) & 7U));
    for (uint32_t i = 0; i < 4096U; i += AscendC::GetVecLen() / sizeof(float)) {
        RegTensor<float> sum, value;
        RegTensor<bfloat16_t> raw;
        if constexpr (Count > 0U)
            AddOutputRow<true>(sum, rows + 1U * Step + i, w0, active);
        if constexpr (Count > 1U)
            AddOutputRow<false>(sum, rows + 2U * Step + i, w1, active);
        if constexpr (Count > 2U)
            AddOutputRow<false>(sum, rows + 3U * Step + i, w2, active);
        if constexpr (Count > 3U)
            AddOutputRow<false>(sum, rows + 4U * Step + i, w3, active);
        if constexpr (Count > 4U)
            AddOutputRow<false>(sum, rows + 5U * Step + i, w4, active);
        if constexpr (Count > 5U)
            AddOutputRow<false>(sum, rows + 6U * Step + i, w5, active);
        if constexpr (Count > 6U)
            AddOutputRow<false>(sum, rows + 7U * Step + i, w6, active);
        if constexpr (Count > 7U)
            AddOutputRow<false>(sum, rows + 8U * Step + i, w7, active);
        if constexpr (Incoming) {
            if constexpr (Count == 0U)
                LoadAlign(sum, remote + i);
            else {
                LoadAlign(value, remote + i);
                Add(sum, sum, value, active);
            }
        } else if constexpr (Count == 0U)
            Duplicate(sum, 0.0F, active);
        AscendC::Reg::Cast<bfloat16_t, float, FINAL_BF16>(raw, sum, active);
        AscendC::Reg::DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(rows + i, raw, active);
    }
}
#endif

__simd_vf__ inline void OutputStripeVF(__ubuf__ bfloat16_t* rows, __ubuf__ float* weights, __ubuf__ float* remote,
                                       uint32_t mask, bool incoming, uint32_t top, uint32_t shared,
                                       uint32_t stride, uint32_t n)
{
    using namespace AscendC::Reg;
    auto active = CreateMask<float, MaskPattern::ALL>();
    for (uint32_t i = 0; i < n; i += AscendC::GetVecLen() / sizeof(float)) {
        RegTensor<float> sum, value, weight;
        RegTensor<bfloat16_t> raw;
        bool first = true;
        for (uint32_t k = 0; k < top; ++k) {
            if (!(mask & (1U << k))) continue;
            AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(weight, weights + k);
            if (first) AddOutputRow<true>(sum, rows + (1U + k) * stride + i, weight, active);
            else AddOutputRow<false>(sum, rows + (1U + k) * stride + i, weight, active);
            first = false;
        }
        if (incoming) {
            if (first) LoadAlign(sum, remote + i);
            else {
                LoadAlign(value, remote + i);
                Add(sum, sum, value, active);
            }
        } else if (first) Duplicate(sum, 0.0F, active);
        for (uint32_t e = 0; e < shared; ++e) {
            AscendC::Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, rows + (1U + top + e) * stride + i);
            AscendC::Reg::Cast<float, bfloat16_t, GATEWAY_COMBINE_CAST_TO_FP32>(value, raw, active);
            Add(sum, sum, value, active);
        }
        AscendC::Reg::Cast<bfloat16_t, float, FINAL_BF16>(raw, sum, active);
        AscendC::Reg::DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(rows + i, raw, active);
    }
}

// One to six adjacent contributions, with a live FP32 sum across gaps and DMA batches.
__simd_vf__ inline void GatewaySegmentVF(__ubuf__ bfloat16_t* input, __ubuf__ float* weights,
                                         __ubuf__ float* output, uint32_t rows, uint32_t stride,
                                         uint32_t hidden, bool first)
{
    using namespace AscendC::Reg;
    auto active = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> w0, w1, w2, w3, w4, w5;
    AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w0, weights);
    if (rows > 1) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w1, weights + 1);
    if (rows > 2) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w2, weights + 2);
    if (rows > 3) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w3, weights + 3);
    if (rows > 4) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w4, weights + 4);
    if (rows > 5) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w5, weights + 5);
    for (uint32_t i = 0; i < hidden; i += AscendC::GetVecLen() / sizeof(float)) {
        RegTensor<float> sum;
        if (first) AddOutputRow<true>(sum, input + i, w0, active);
        else {
            LoadAlign(sum, output + i);
            AddOutputRow<false>(sum, input + i, w0, active);
        }
        if (rows > 1) AddOutputRow<false>(sum, input + 1U * stride + i, w1, active);
        if (rows > 2) AddOutputRow<false>(sum, input + 2U * stride + i, w2, active);
        if (rows > 3) AddOutputRow<false>(sum, input + 3U * stride + i, w3, active);
        if (rows > 4) AddOutputRow<false>(sum, input + 4U * stride + i, w4, active);
        if (rows > 5) AddOutputRow<false>(sum, input + 5U * stride + i, w5, active);
        StoreAlign(output + i, sum, active);
    }
}

// The DMA has removed packet tails and already applied the first selected slot.
template <uint32_t Rows, uint32_t Stride, uint32_t Hidden>
__simd_vf__ inline void DedicatedGatewaySumVF(__ubuf__ bfloat16_t* input, __ubuf__ float* weights,
                                              __ubuf__ float* output)
{
    static_assert(Rows >= 2U && Rows <= 8U && Stride >= Hidden && Hidden % 64U == 0U);
    using namespace AscendC::Reg;
    auto active = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> w0, w1, w2, w3, w4, w5, w6, w7;
    AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w0, weights);
    AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w1, weights + 1U);
    if constexpr (Rows > 2U) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w2, weights + 2U);
    if constexpr (Rows > 3U) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w3, weights + 3U);
    if constexpr (Rows > 4U) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w4, weights + 4U);
    if constexpr (Rows > 5U) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w5, weights + 5U);
    if constexpr (Rows > 6U) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w6, weights + 6U);
    if constexpr (Rows > 7U) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w7, weights + 7U);
    for (uint32_t i = 0; i < Hidden; i += AscendC::GetVecLen() / sizeof(float)) {
        RegTensor<float> sum;
        AddOutputRow<true>(sum, input + i, w0, active);
        AddOutputRow<false>(sum, input + Stride + i, w1, active);
        if constexpr (Rows > 2U) AddOutputRow<false>(sum, input + 2U * Stride + i, w2, active);
        if constexpr (Rows > 3U) AddOutputRow<false>(sum, input + 3U * Stride + i, w3, active);
        if constexpr (Rows > 4U) AddOutputRow<false>(sum, input + 4U * Stride + i, w4, active);
        if constexpr (Rows > 5U) AddOutputRow<false>(sum, input + 5U * Stride + i, w5, active);
        if constexpr (Rows > 6U) AddOutputRow<false>(sum, input + 6U * Stride + i, w6, active);
        if constexpr (Rows > 7U) AddOutputRow<false>(sum, input + 7U * Stride + i, w7, active);
        StoreAlign(output + i, sum, active);
    }
}

// Shared by gateway return and local unpermute. A scatter mask stays on the row-by-row path.
__aicore__ inline uint32_t ConsecutiveSlots(uint32_t mask, uint32_t& start)
{
    if (!mask) return 0;
    start = __builtin_ctz(mask);
    const uint32_t run = mask >> start;
    return (run & (run + 1U)) ? 0U : __builtin_popcount(run);
}

#ifdef DEEPEP_EP32_NATIVE
__simd_vf__ inline void SumConsecutiveVF(__ubuf__ bfloat16_t* input, __ubuf__ float* weights,
                                         __ubuf__ float* output, uint32_t rows, uint32_t stride)
{
    using namespace AscendC::Reg;
    auto active = CreateMask<float, MaskPattern::ALL>();
    for (uint32_t i = 0; i < NATIVE_H; i += AscendC::GetVecLen() / sizeof(float)) {
        RegTensor<float> sum, value, weight;
        RegTensor<bfloat16_t> raw;
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(weight, weights + r);
            AscendC::Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, input + r * stride + i);
            AscendC::Reg::Cast<float, bfloat16_t, GATEWAY_COMBINE_CAST_TO_FP32>(value, raw, active);
            if (!r) {
                Mul(sum, value, weight, active);
            } else {
                Mul(value, value, weight, active);
                Add(sum, sum, value, active);
            }
        }
        StoreAlign(output + i, sum, active);
    }
}
#ifdef DEEPEP_EP32_DIRECT96

// Negative Count retains the original sparse selection order. Only the selected VF runs.
template <int Count, bool Remote>
__simd_vf__ inline void FinishOutputVF(__ubuf__ bfloat16_t* rows, __ubuf__ float* weights,
                                      __ubuf__ float* remote, uint32_t start, uint32_t mask)
{
    using namespace AscendC::Reg;
    constexpr uint32_t h = Direct96::Active::hidden;
    auto active = CreateMask<float, MaskPattern::ALL>();
    auto* input = rows + (start + 1U) * h;
    RegTensor<float> w0, w1, w2, w3, w4, w5;
    if constexpr (Count > 0) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w0, weights + start);
    if constexpr (Count > 1) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w1, weights + start + 1U);
    if constexpr (Count > 2) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w2, weights + start + 2U);
    if constexpr (Count > 3) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w3, weights + start + 3U);
    if constexpr (Count > 4) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w4, weights + start + 4U);
    if constexpr (Count > 5) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w5, weights + start + 5U);
    for (uint32_t i = 0; i < h; i += AscendC::GetVecLen() / sizeof(float)) {
        RegTensor<float> sum, value;
        RegTensor<bfloat16_t> raw;
        if constexpr (Count < 0) {
            bool first = true;
            for (uint32_t k = 0; k < Direct96::Active::topK; ++k) {
                if (!(mask & (1U << k))) continue;
                AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w0, weights + k);
                if (first) AddOutputRow<true>(sum, input + k * h + i, w0, active);
                else AddOutputRow<false>(sum, input + k * h + i, w0, active);
                first = false;
            }
        }
        if constexpr (Count > 0) AddOutputRow<true>(sum, input + i, w0, active);
        if constexpr (Count > 1) AddOutputRow<false>(sum, input + h + i, w1, active);
        if constexpr (Count > 2) AddOutputRow<false>(sum, input + 2U * h + i, w2, active);
        if constexpr (Count > 3) AddOutputRow<false>(sum, input + 3U * h + i, w3, active);
        if constexpr (Count > 4) AddOutputRow<false>(sum, input + 4U * h + i, w4, active);
        if constexpr (Count > 5) AddOutputRow<false>(sum, input + 5U * h + i, w5, active);
        if constexpr (!Count && !Remote) Duplicate(sum, 0.0F, active);
        if constexpr (Remote) {
            if constexpr (!Count) LoadAlign(sum, remote + i);
            else {
                LoadAlign(value, remote + i);
                Add(sum, sum, value, active);
            }
        }
#if DEEPEP_EP32_NATIVE_S > 0
        AscendC::Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, rows + (1U + Direct96::Active::topK) * h + i);
        AscendC::Reg::Cast<float, bfloat16_t, GATEWAY_COMBINE_CAST_TO_FP32>(value, raw, active);
        Add(sum, sum, value, active);
#endif
        AscendC::Reg::Cast<bfloat16_t, float, FINAL_BF16>(raw, sum, active);
        AscendC::Reg::DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(rows + i, raw, active);
    }
}

template <bool Remote>
__aicore__ inline void FinishOutput(__ubuf__ bfloat16_t* rows, __ubuf__ float* weights,
                                    __ubuf__ float* remote, uint32_t mask)
{
    using namespace AscendC;
    mask &= (1U << Direct96::Active::topK) - 1U;
    const uint32_t start = mask ? __builtin_ctz(mask) : 0U;
    const uint32_t bits = mask >> start;
    // A single run is a low-bit prefix after shifting away the empty slots.
    switch (bits) {
        case 0: return asc_vf_call<FinishOutputVF<0, Remote>>(rows, weights, remote, start, mask);
        case 1: return asc_vf_call<FinishOutputVF<1, Remote>>(rows, weights, remote, start, mask);
        case 3: return asc_vf_call<FinishOutputVF<2, Remote>>(rows, weights, remote, start, mask);
        case 7: return asc_vf_call<FinishOutputVF<3, Remote>>(rows, weights, remote, start, mask);
        case 15: return asc_vf_call<FinishOutputVF<4, Remote>>(rows, weights, remote, start, mask);
        case 31: return asc_vf_call<FinishOutputVF<5, Remote>>(rows, weights, remote, start, mask);
        case 63:
            if constexpr (!Remote) return asc_vf_call<FinishOutputVF<6, false>>(rows, weights, remote, start, mask);
            break;
    }
    asc_vf_call<FinishOutputVF<-1, Remote>>(rows, weights, remote, 0U, mask);
}
#endif
#endif

}  // namespace MegaMoeImpl
#endif
