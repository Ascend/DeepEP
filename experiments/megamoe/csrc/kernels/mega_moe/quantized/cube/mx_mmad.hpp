// C310 MX instruction sequences adapted from DeepGEMM-Ascend-public via DeepEP.
// Copyright (c) 2026 DeepSeek. MIT license, see ../LICENSE.DeepSeek.
#pragma once

#include "../common/mega_moe_panel_schedule.hpp"
#include <type_traits>

namespace MegaMoePanel::mx {

// The FP8 shared projection sets the maximum footprint. FP4 keeps the
// same slot addresses, so a change of precision never requires a reset.
constexpr uint32_t Page = 64U * 1024U;
constexpr uint32_t Bank = Page / 2;
constexpr uint32_t Pages = 3;
constexpr uint32_t Columns = 256;
constexpr uint32_t Slice = 256;
constexpr uint32_t ScalePairs = 32;
constexpr uint32_t ScalePage = Columns * ScalePairs * sizeof(int16_t);
constexpr uint32_t ScalePages = 4;
constexpr uint32_t BBase = Pages * Page;
constexpr uint32_t AExp = 2 * BBase;
constexpr uint32_t BExp = AExp + ScalePages * ScalePage;
static_assert(BExp + ScalePages * ScalePage == 512 * 1024);
static_assert(Pages + ScalePages <= 8);

// Packed divides the halves across AIVs. A short A8 panel only uses
// one half of AIV1, so its two existing slots can alternate by issue ID.
struct UpSlot {
    uint32_t half, sequence;
    bool alternate;
    __aicore__ inline uint32_t bank() const
    {
        return Packed || alternate ? (sequence & 1U) : half;
    }
    __aicore__ inline uint32_t credit() const
    {
        return Packed ? half + 4U * bank() : bank();
    }
};

// A W4 routed panel and its SF panel use identical (expert, column) keys.
// G1 weights already carry gate/up pairs, including the shared expert.
struct Projection {
    uint32_t k, index;
    __gm__ uint8_t* data;
    __gm__ int16_t* scale;

    __aicore__ inline Projection(const Flow& f, const Tile& t)
        : k(t.up ? f.width() : f.inner()),
          index(t.column + (t.shared ? 0U : t.expert * (t.up ? f.upCols() : f.downCols()))),
          data(t.shared ? (t.up ? f.a.sw1 : f.a.sw2) : (t.up ? f.a.w1 : f.a.w2)),
          scale(t.shared ? (t.up ? f.a.ss1 : f.a.ss2) : (t.up ? f.a.s1 : f.a.s2))
    {
    }

    __aicore__ inline __gm__ uint8_t* page(uint32_t offset, uint32_t packing) const
    {
        return data + (index * k + offset) * (Columns / packing);
    }
};

template <typename T>
__aicore__ inline __cbuf__ T* l1(uint32_t bytes)
{
    return reinterpret_cast<__cbuf__ T*>(static_cast<uintptr_t>(bytes));
}

__aicore__ inline void nz(uint32_t stride)
{
    asc_set_gm2l1_nz_para((static_cast<uint64_t>(stride) << 32) | 0x10001ULL);
}

// Weight and activation exponents are kept as adjacent E8M0 pairs. Every
// matrix gets one 32-pair slot, including the short last chunk of G2.
__aicore__ inline void readExponents(uint32_t bytes, __gm__ int16_t* src, uint32_t pairs, uint32_t rows,
                                     uint32_t rowBytes, asc_load_l2_cache_mode hint)
{
    nz(ScalePairs);
    auto* dst = l1<int16_t>(bytes);
    if (rowBytes) {
        // Only G1 has row-major input scales.
        asc_copy_gm2l1_dn2nz(dst, src, rowBytes, hint, pairs, rows, 0, false);
    } else {
        asc_copy_gm2l1_nd2nz(dst, src, Columns * sizeof(int16_t), hint, pairs, rows, 0, false);
    }
}

// Up to 64 rows of FP8 fit four consecutive K256 slabs in one L1 page.
// A column fractal occupies the same number of bytes in FP4 and FP8.
template <bool FourBit, bool Compact>
__aicore__ inline void readInput(uint32_t slot, __gm__ uint8_t* src, uint32_t pitch, uint32_t rows, uint32_t left)
{
    using Transfer = std::conditional_t<FourBit, int8_t, float8_e4m3_t>;
    constexpr uint32_t height = Compact ? 64U : Columns;
    constexpr uint32_t span = Compact ? 4U * Slice : (FourBit ? 2U * Slice : Slice);
    static_assert(span * height / (FourBit ? 2U : 1U) <= Page);
    const uint32_t cols = left < span ? left : span;
    nz(height);
    asc_copy_gm2l1_nd2nz(l1<Transfer>(Page * slot), reinterpret_cast<__gm__ Transfer*>(src), pitch,
                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, rows, FourBit ? cols / 2 : cols, 0, false);
}

// A 256 x 256 FP4 operand occupies one 32 KiB bank, so each K256 step
// uses one full-width MMAD. FP8 needs two N128 stripes and halves K for
// long M. The L0C footprint of either variant never exceeds 256 KiB.
template <bool FourBit, bool Short, bool Compact = false>
struct Matrix {
    using Operand = std::conditional_t<FourBit, float4_e2m1x2_t, float8_e4m3_t>;
    static constexpr uint32_t M = FourBit || !Short ? 256 : 128;
    static constexpr uint32_t N = FourBit ? Columns : Columns / 2;
    static constexpr uint32_t K = FourBit ? Slice : Bank / M;
    static constexpr uint32_t Stripes = Columns / N;
    static constexpr uint32_t Frac = FourBit ? 64 : 32;
    static constexpr uint32_t Pairs = K / 64;
    static_assert(M * K / (FourBit ? 2U : 1U) <= Bank && N * K / (FourBit ? 2U : 1U) <= Bank);
    static_assert(M * Columns * sizeof(float) <= 256U * 1024U);

    __aicore__ static inline __cc__ float* accum(uint32_t stripe, uint32_t halfM = 0)
    {
        const uintptr_t elements = stripe * M * N + halfM * 128U * 16U;
        return reinterpret_cast<__cc__ float*>(elements * sizeof(float));
    }

    __aicore__ static inline void multiply(const Flow& f, const Tile& t, uint32_t serial, uint32_t page,
                                           uint32_t sfPage, uint32_t aBank, uint32_t k, bool last, uint32_t inputPage,
                                           bool second = false)
    {
        const uint32_t aligned = (t.rows + 15U) & ~15U;
        // Both A and B remain in NZ with a 256-row stride. The second
        // K256 strip starts four FP4 fractals later in this same page.
        const uint32_t kFractal = (k % Slice) / Frac + (FourBit && second ? Slice / Frac : 0U);
        const uint32_t sf = (k / 64U) % ScalePairs;
        const uint32_t aOffset = aBank * Bank;
        auto* a = reinterpret_cast<__ca__ Operand*>(static_cast<uintptr_t>(aOffset));
        // FP4 binds both operands to one credit. For FP8 the preceding
        // K step has already waited on both B slots, protecting the A
        // slot used two steps earlier as well.
        if constexpr (FourBit) waitFlag<PIPE_M, PIPE_MTE1>(aBank);
        constexpr uint32_t aStride = Compact ? 4U : 16U;
        const uint32_t aFractal = Compact ? (k % (4U * Slice)) / Frac : kFractal;
        asc_copy_l12l0a(a, l1<Operand>(inputPage * Page), 0, aFractal, aligned / 16, K / Frac, aStride, aligned / 16);
        if (!sf) waitFlag<PIPE_MTE2, PIPE_MTE1>(Pages + sfPage);
        asc_copy_l12l0a_mx(aOffset / 16, l1<fp8_e8m0_t>(AExp + sfPage * ScalePage), 0, sf, aligned / 16, Pairs,
                           ScalePairs, Pairs);
#pragma unroll
        for (uint32_t n = 0; n < Stripes; ++n) {
            const uint32_t bBank = FourBit ? aBank : n;
            auto* b = reinterpret_cast<__cb__ Operand*>(static_cast<uintptr_t>(bBank * Bank));
            if constexpr (!FourBit) waitFlag<PIPE_M, PIPE_MTE1>(bBank);
            // B readiness only gates the first B read in this K256 page.
            // Its sibling may still be expanding while A and its scales load.
            if constexpr (!Packed) {
                if (!t.shared && !n && !kFractal) take<PIPE_MTE1>(0, page);
            }
            asc_copy_l12l0b(b, l1<Operand>(BBase + page * Page), n * N / 16, kFractal, N / 16, K / Frac, 16, N / 16);
            asc_copy_l12l0b_mx(bBank * Bank / 16, l1<fp8_e8m0_t>(BExp + sfPage * ScalePage), n * N / 16, sf, N / 16,
                               Pairs, ScalePairs, Pairs);
            fence<PIPE_MTE1, PIPE_M>(bBank);
            asc_mmad_mx(accum(n), a, b, aligned, K, N,
                        last ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP, true, false,
                        k == 0);
            signal<PIPE_M, PIPE_MTE1>(bBank);
            if (last) fix(f, t, serial, n, aligned);
        }
    }

    // Each destination consumes one credit for all 256 columns, regardless
    // of how many FIX instructions are needed to fill its row.
    __aicore__ static inline void fix(const Flow& f, const Tile& t, uint32_t serial, uint32_t n, uint32_t aligned)
    {
        asc_set_l0c2gm_nz2nd(1, 0, 0);
        if (!t.up) {
            const uint32_t event = 2U + (serial & 1U);
            auto* dst = f.output(t.shared, t.block) + t.column * Columns + n * N;
            if (!n) take<PIPE_FIX>(1, event);
            asc_copy_l0c2gm(dst, accum(n), N, t.rows, f.width(), aligned, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                            asc_unit_flag_mode::ENABLE_UPDATE, asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false,
                            true, false, false);
            if (n + 1 == Stripes) arrive<PIPE_FIX>(1, event);
            return;
        }
#pragma unroll
        for (uint32_t halfM = 0; halfM < (Short ? 1U : 2U); ++halfM) {
            const uint32_t consumer = Packed ? halfM : 1U;
            const uint32_t valid = !Short && halfM == 0 ? 128 : t.rows - halfM * 128;
            const UpSlot slot{halfM, serial, !Packed && Short && f.a.bs <= 64U};
            const uintptr_t offset = slot.bank() * Page;
            if (!n) take<PIPE_FIX>(consumer, slot.credit());
            auto* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(offset + n * N * sizeof(bfloat16_t));
            asc_copy_l0c2ub(dst, accum(n, halfM), N, valid, Columns, aligned, consumer,
                            asc_dual_dst_mode::DUAL_DST_DISABLE, asc_unit_flag_mode::ENABLE_UPDATE,
                            asc_quant_mode::F322BF16, asc_relu_pre_mode::NONE, false, true, false, false);
            if (n + 1 == Stripes) arrive<PIPE_FIX>(consumer, slot.credit());
        }
    }
};
}  // namespace MegaMoePanel::mx
