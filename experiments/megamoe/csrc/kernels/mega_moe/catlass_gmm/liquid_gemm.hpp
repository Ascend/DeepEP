// LiquidQuant W4A8 (arXiv:2509.01229, sec. 4), Ascend 950 EP32 implementation.
// Low and high nibbles are paired across K32 planes. One uint16 product
// represents two independent byte products since each expanded byte <= 255.
#pragma once
#include "kernel_operator.h"
#include <c_api/asc_simd.h>
#include "kernels/mega_moe_common/catlass_gmm/resource.hpp"
#include "kernels/mega_moe_common/epilogue/quant/mxfp8_quant.hpp"

namespace MegaMoeImpl::Liquid {
#ifdef __DAV_C310_VEC__
__simd_vf__ inline void Expand(__ubuf__ uint8_t* src, __ubuf__ uint8_t* params,
                               __ubuf__ uint16_t* dst, uint16_t columns, uint16_t stepShift)
{
    using namespace AscendC::Reg;
    RegTensor<uint16_t> mask, rotation, ones;
    RegTensor<uint8_t> nibbles;
    auto allBytes = CreateMask<uint8_t, MaskPattern::ALL>();
    auto all = CreateMask<uint16_t, MaskPattern::ALL>();
    auto* meta = reinterpret_cast<__ubuf__ uint16_t*>(params);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(mask, 15, all);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(rotation, 0x8080, all);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(ones, 255, all);
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(nibbles, 15, allBytes);
    uint16_t vectors = columns / 8;
    for (uint16_t i = 0; i < vectors; ++i) {
        auto offset = CreateAddrReg<uint16_t>(i, 8);
        RegTensor<uint16_t> steps, minima, lo, hi, step0, step1;
        LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(steps, meta, offset);
        LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(minima, meta + columns, offset);
        ShiftRights(steps, steps, static_cast<int16_t>(stepShift), all);
        And(lo, minima, ones, all);
        ShiftRights(hi, minima, int16_t(8), all);
        Muls(lo, lo, uint16_t(257), all);
        Muls(hi, hi, uint16_t(257), all);
        And(step0, steps, mask, all);
        ShiftRights(step1, steps, int16_t(4), all);
        And(step1, step1, mask, all);
        Adds(step0, step0, uint16_t(1), all);
        Adds(step1, step1, uint16_t(1), all);
        // Keep independent registers for both K64 groups. Each pair stores k and k+32.
        const uint32_t plane = static_cast<uint32_t>(columns) * 32U;
        auto row = CreateAddrReg<uint8_t>(i, 256);
        RegTensor<uint8_t> codes0, codes1, low0, low1, high0, high1;
        RegTensor<uint16_t> a0, a1, a2, a3;
        LoadAlign<uint8_t, LoadDist::DIST_NORM>(codes0, src, row);
        LoadAlign<uint8_t, LoadDist::DIST_NORM>(codes1, src + plane, row);
        And(low0, codes0, nibbles, allBytes);
        And(low1, codes1, nibbles, allBytes);
        ShiftRights(high0, codes0, int16_t(4), allBytes);
        ShiftRights(high1, codes1, int16_t(4), allBytes);
        a0 = lo;
        a1 = lo;
        a2 = hi;
        a3 = hi;
        MulAddDst(a0, reinterpret_cast<RegTensor<uint16_t>&>(low0), step0, all);
        MulAddDst(a1, reinterpret_cast<RegTensor<uint16_t>&>(high0), step0, all);
        MulAddDst(a2, reinterpret_cast<RegTensor<uint16_t>&>(low1), step1, all);
        MulAddDst(a3, reinterpret_cast<RegTensor<uint16_t>&>(high1), step1, all);
        Xor(a0, a0, rotation, all);
        Xor(a1, a1, rotation, all);
        Xor(a2, a2, rotation, all);
        Xor(a3, a3, rotation, all);
        auto* out = reinterpret_cast<__ubuf__ uint8_t*>(dst);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(out, reinterpret_cast<RegTensor<uint8_t>&>(a0), row, allBytes);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(out + plane, reinterpret_cast<RegTensor<uint8_t>&>(a1), row, allBytes);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(out + 2U * plane, reinterpret_cast<RegTensor<uint8_t>&>(a2), row, allBytes);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(out + 3U * plane, reinterpret_cast<RegTensor<uint8_t>&>(a3), row, allBytes);
    }
}

#endif

constexpr AscendC::Reg::CastTrait kRoundInt = {
    AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};

// The calibrated mode folds the layer activation scale into the FIX multiplier.
// Only the byte layout of the existing transport is reused.
template <uint16_t ReciprocalBits>
__aicore__ inline void Quant(__ubuf__ bfloat16_t* src, __ubuf__ uint16_t* scale,
                             __ubuf__ uint16_t* reciprocal, __ubuf__ int8_t* dst, uint32_t elements)
{
    using namespace AscendC::Reg;
    static_assert(ReciprocalBits == 0x4300 || ReciprocalBits == 0x4380);
    constexpr float factor = ReciprocalBits == 0x4300 ? 128.0f : 256.0f;
    __VEC_SCOPE__ {
        auto full = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t i = 0; i < elements / 64U; ++i) {
            RegTensor<bfloat16_t> input;
            RegTensor<float> v;
            RegTensor<int32_t> code;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(input, src + i * 64U);
            Cast<float, bfloat16_t, MxQuant::CAST_BF16_TO_FP32_ZERO_LAYOUT>(v, input, full);
            Muls(v, v, factor, full);
            Maxs(v, v, -128.0f, full);
            Mins(v, v, 127.0f, full);
            Cast<int32_t, float, kRoundInt>(code, v, full);
            StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(dst + i * 64U,
                reinterpret_cast<RegTensor<int8_t>&>(code), full);
        }
        RegTensor<uint16_t> zero;
        auto all = CreateMask<uint16_t, MaskPattern::ALL>();
        Duplicate<uint16_t, MaskMergeMode::ZEROING>(zero, 0, all);
        uint32_t left = elements / 64U;
        for (uint16_t i = 0; i < (elements + 8191U) / 8192U; ++i) {
            auto active = UpdateMask<uint16_t>(left);
            StoreAlign<uint16_t, StoreDist::DIST_NORM_B16>(scale + 128U * i, zero, active);
        }
    }
}

// Same AIV0/AIC event ownership as the EP32 A8W4 pipeline. Each K256 tile
// occupies one L1 slot. AIV0 expands two K128 stripes in four rotating banks.
// The AIV1 dispatch, activation and combine workspace stays independent.
struct TilePipeline {
    uint32_t slot = 0;
    uint32_t scaleBank = 0;

    __aicore__ inline void Begin()
    {
        slot = scaleBank = 0;
#ifdef __DAV_C310_CUBE__
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(1);
#endif
    }

    __aicore__ inline void End()
    {
#ifdef __DAV_C310_CUBE__
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(1);
#endif
    }
    using Resource = Catlass::Gemm::Block::MegaMoeResource;

    __aicore__ inline void Produce(GM_ADDR weights, GM_ADDR metadata, uint32_t n, uint32_t k,
                                   uint32_t col, uint32_t cols)
    {
#ifdef __DAV_C310_VEC__
        using namespace AscendC;
        GlobalTensor<uint8_t> w, p;
        w.SetGlobalBuffer(weights + (col / 256U) * 128U * k + (col % 256U) * 32U);
        p.SetGlobalBuffer(metadata + col * 2U);
        // Fill two banks in advance so MTE2 can run across the current vector and L1 stores.
        const uint32_t stripes = k / 128U;
        auto load = [&](uint32_t stripe, uint32_t bank) __aicore__ {
            LocalTensor<uint8_t> packed(TPosition::VECCALC, bank * 16384U, 16384U);
            LocalTensor<uint8_t> params(TPosition::VECCALC, 196608U + bank * 1024U, 1024U);
            WaitFlag<HardEvent::V_MTE2>(bank);
            if (cols == 256U) {
                DataCopy(packed, w[stripe * 16384U], 16384U);
            } else {
                DataCopyPad(packed, w[stripe * 16384U], {2U, cols * 32U, (256U - cols) * 32U, 0U, 0U},
                            {false, 0U, 0U, 0U});
            }
            DataCopyPad(params, p[(stripe / 2U) * 6U * n],
                        {2U, cols * 2U, ((1U + (stripe & 1U)) * n - cols) * 2U, 0U, 0U},
                        {false, 0U, 0U, 0U});
            SetFlag<HardEvent::MTE2_V>(bank);
        };
        load(0, slot * 2);
        load(1, slot * 2 + 1);
        for (uint32_t begin = 0; begin < k; begin += 256U) {
            for (uint32_t part = 0; part < 2; ++part) {
                const uint32_t bank = slot * 2 + part;
                const uint32_t stripe = begin / 128U + part;
                if (stripe + 2U < stripes) load(stripe + 2U, bank ^ 2U);
                auto* output = reinterpret_cast<__ubuf__ uint16_t*>(65536U + bank * 32768U);
                WaitFlag<HardEvent::MTE2_V>(bank);
                WaitFlag<HardEvent::MTE3_V>(bank);
                asc_vf_call<Expand>(reinterpret_cast<__ubuf__ uint8_t*>(bank * 16384U),
                                    reinterpret_cast<__ubuf__ uint8_t*>(196608U + bank * 1024U), output,
                                    static_cast<uint16_t>(cols), static_cast<uint16_t>(part * 8U));
                SetFlag<HardEvent::V_MTE2>(bank);
                SetFlag<HardEvent::V_MTE3>(bank);
                WaitFlag<HardEvent::V_MTE3>(bank);
                if (!part) CrossCoreWaitFlag<4, PIPE_MTE3>(8 + slot);
                auto* b = reinterpret_cast<__cbuf__ uint8_t*>(slot * 262144U + part * cols * 128U);
                copy_ubuf_to_cbuf(b, reinterpret_cast<__ubuf__ uint8_t*>(output), 0, 1, cols * 4U, 0, 0);
                SetFlag<HardEvent::MTE3_V>(bank);
            }
            CrossCoreSetFlag<4, PIPE_MTE3>(6 + slot);
            slot ^= 1U;
        }
#endif
    }

    __aicore__ inline void Compute(GM_ADDR x, GM_ADDR meta, GM_ADDR y, uint32_t n, uint32_t k, uint32_t m,
                                   uint32_t col, uint32_t outCol, uint32_t rows, uint32_t cols)
    {
#ifdef __DAV_C310_CUBE__
        using namespace AscendC;
        Resource resource;
        const uint32_t mb = (rows + 15U) / 16U, nb = cols / 16U;
        auto* input = reinterpret_cast<__gm__ int8_t*>(x) + m * k;
        auto* acc = reinterpret_cast<__cc__ int32_t*>(0);
        auto scales = resource.l1Buf.GetBufferByByte<uint64_t>(224U * 1024U + scaleBank * 2048U);
        GlobalTensor<uint64_t> channel;
        channel.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(meta + (k / 32U - 8U) * n) + col);
        // The previous tile may still be converting its accumulator on FIX.
        WaitFlag<HardEvent::FIX_MTE2>(scaleBank);
        DataCopy(scales, channel, cols);
        SetFlag<HardEvent::MTE2_FIX>(0);
        asc_set_gm2l1_nz_para(1, 1, mb * 16, 0);
        auto load = [&](uint32_t begin, uint32_t bank) __aicore__ {
            auto* a = reinterpret_cast<__cbuf__ int8_t*>(bank * 262144U + 131072U);
            WaitFlag<HardEvent::MTE1_MTE2>(bank);
            asc_copy_gm2l1_nd2nz(a, input + begin, k, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
                                 rows, 256U, 0, false);
            SetFlag<HardEvent::MTE2_MTE1>(bank);
        };
        load(0, slot);
        for (uint32_t begin = 0; begin < k; begin += 256U) {
            if (begin + 256U < k) load(begin + 256U, slot ^ 1U);
            auto* a = reinterpret_cast<__cbuf__ int8_t*>(slot * 262144U + 131072U);
            auto* b = reinterpret_cast<__cbuf__ int8_t*>(slot * 262144U);
            WaitFlag<HardEvent::MTE2_MTE1>(slot);
            for (uint32_t part = 0; part < 2; ++part) {
                auto* l = reinterpret_cast<__ca__ int8_t*>(part * 32768U);
                auto* r = reinterpret_cast<__cb__ int8_t*>(part * 32768U);
                WaitFlag<HardEvent::M_MTE1>(part);
                asc_copy_l12l0a(l, a, 0, part * 4, mb, 4, mb, mb);
                if (!part) CrossCoreWaitFlag<4, PIPE_MTE1>(6 + slot);
                asc_copy_l12l0b(r, b, 0, part * 4, nb, 4, nb, nb);
                if (part) CrossCoreSetFlag<4, PIPE_MTE1>(8 + slot);
                SetFlag<HardEvent::MTE1_M>(part);
                WaitFlag<HardEvent::MTE1_M>(part);
                const bool last = begin + 256U == k && part == 1;
                const auto flag = last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
                asc_mmad(acc, l, r, rows, 128U, cols, flag, true, false, !begin && !part);
                SetFlag<HardEvent::M_MTE1>(part);
            }
            SetFlag<HardEvent::MTE1_MTE2>(slot);
            slot ^= 1U;
        }
        WaitFlag<HardEvent::MTE2_FIX>(0);
        GlobalTensor<bfloat16_t> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y) + m * n + outCol);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fix;
        fix.nSize = cols;
        fix.mSize = rows;
        fix.srcStride = mb * 16U;
        fix.dstStride = n;
        fix.quantPre = QuantMode_t::VQS322BF16_PRE;
        fix.unitFlag = 3;
        auto c = resource.l0CBuf.GetBufferByByte<int32_t>(0);
        Fixpipe<bfloat16_t, int32_t, CFG_ROW_MAJOR>(output, c, scales, fix);
        SetFlag<HardEvent::FIX_MTE2>(scaleBank);
        scaleBank ^= 1U;
#endif
    }
};
} // namespace MegaMoeImpl::Liquid
