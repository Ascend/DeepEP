// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
#ifndef MEGA_MOE_CATLASS_MX_MATMUL_H
#define MEGA_MOE_CATLASS_MX_MATMUL_H

#include "tensor_api/tensor.h"
#include "catlass/detail/alignment.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "block_mmad_mx.hpp"

namespace MegaMoeImpl::GmmKernel {

// Paired FP4 activation reserves the same UB band on both AIVs. The memory
// below it belongs to Dispatch/Combine and the upper region holds peer routes.
inline constexpr uint32_t FP4_PAIR_UB = 112U * 1024U;
inline constexpr uint32_t FP4_PAIR_ROWS = 128U;

template <class Base, bool NativeFP4>
struct MxStageTileCopy : Base {
    template <class TensorC>
    struct CopyL0CToDst {
        static constexpr AscendC::FixpipeConfig splitFix{AscendC::CO2Layout::ROW_MAJOR, true};

        template <class TensorL0C>
        __aicore__ inline void operator()(const TensorC& dst, const TensorL0C& src, uint8_t unitFlag = 0,
                                          bool dstAiv1 = false)
        {
            if constexpr (TensorC::position == AscendC::TPosition::VECCALC) {
                Catlass::Gemm::Tile::CopyL0CToUBTla<Catlass::Arch::Ascend950, TensorL0C, TensorC,
                                                    Catlass::Gemm::Tile::CopyL0CToUBMode::NO_SPLIT,
                                                    Catlass::Gemm::Tile::ScaleGranularity::NO_QUANT, false>
                    copy;
                if constexpr (NativeFP4) {
                    // Keep a single M256 MMAD. The two FIX writes have independent
                    // destinations but share the original, padded L0C column stride.
                    const uint32_t m = tla::get<0>(dst.shape());
                    auto* ub = reinterpret_cast<__ubuf__ bfloat16_t*>(dst.data().GetPhyAddr());
                    if (m > FP4_PAIR_ROWS && ub == reinterpret_cast<__ubuf__ bfloat16_t*>(FP4_PAIR_UB)) {
                        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> part{};
                        AscendC::LocalTensor<bfloat16_t> output(AscendC::TPosition::VECCALC, FP4_PAIR_UB,
                                                                FP4_PAIR_ROWS * 256U);
                        part.dualDstCtl = 0U;
                        part.nSize = tla::get<1>(dst.shape());
                        part.dstStride = 256U;
                        part.srcStride = tla::get<1, 1>(src.stride()) / tla::get<0, 0>(src.stride());
                        part.unitFlag = unitFlag;
                        part.quantPre = ::QuantMode_t::QF322BF16_PRE;
                        part.deqScalar = 0x3f800000ULL;  // Native FP4 is not expanded.
                        for (uint32_t lane = 0; lane < 2U; ++lane) {
                            const uint32_t start = FP4_PAIR_ROWS * lane;
                            const auto offset = src.layout()(tla::MakeCoord(start, 0U));
                            part.subBlockId = lane;
                            part.mSize = lane == 0U ? FP4_PAIR_ROWS : m - start;
                            AscendC::Fixpipe<bfloat16_t, float, splitFix>(output, src.data()[offset], part);
                        }
                        return;
                    }
                }
                copy(dst, src, dstAiv1, unitFlag);
            } else {
                typename Base::template CopyL0CToDst<TensorC> copy;
                copy(dst, src, unitFlag);
            }
        }
    };
};

// Adapter for the stage's tensor-API views. Slices already carry their byte
// offsets; reconstruct TLA views with the parent strides, never compact a tile.
template <class Config, bool NativeFP4 = false>
class CatlassMxMatmul {
    using A = typename Config::ElementAType;
    using B = typename Config::ElementBType;
    using C = typename Config::ElementCType;
    using SA = typename Config::ElementMxScaleAType;
    using SB = typename Config::ElementMxScaleBType;
    using Arch = Catlass::Arch::Ascend950;
    using Row = Catlass::layout::RowMajor;
    using Col = Catlass::layout::ColumnMajor;
    using BLayout = std::conditional_t<Config::IS_WEIGHT_NZ, Catlass::layout::nZ, Catlass::layout::ColumnMajor>;
    using SALayout = decltype(tla::MakeMxScaleLayout<SA, Row, false>(uint32_t{}, uint32_t{}));
    // Weight scales are [N, ceil(K/64), 2]: contiguous K-scale pairs for each N.
    using SBLayout = decltype(tla::MakeMxScaleLayout<SB, Col, true>(uint32_t{}, uint32_t{}));
    using TileCopy = MxStageTileCopy<
        Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch, A, Row, B, BLayout, SA, SALayout, SB, SBLayout, C, Row, void>,
        NativeFP4>;
    // Keep both double-buffered operands at the FP8 byte footprint. FP4
    // processes twice as many K elements per transfer and loads longer scale strips.
    static constexpr uint32_t TILE = 256U;
    static constexpr uint32_t OPERANDS = 2U * (TILE + TILE) * TILE;
    static constexpr uint32_t FP4_SCALES =
        2U * TILE * (sizeof(SA) + sizeof(SB)) * (2U * TILE / Catlass::MX_SCALE_GROUP_NUM);

public:
    static_assert(!NativeFP4 || (!Config::IS_WEIGHT_NZ && Catlass::SizeOfBits<A>::value == 4U &&
                                 Catlass::SizeOfBits<B>::value == 4U),
                  "A4W4 requires packed ND tensors");
    static_assert(!NativeFP4 || Arch::L1_SIZE >= OPERANDS + FP4_SCALES);
    static constexpr uint32_t L1K = NativeFP4 ? 2U * TILE : TILE;
    static constexpr uint32_t L0K = L1K / 2U;
    static constexpr uint32_t SCALE_STRIPS = NativeFP4 ? (Arch::L1_SIZE - OPERANDS) / FP4_SCALES : 2U;

private:
    using Policy = Catlass::Gemm::MmadMx<Arch, !NativeFP4, SCALE_STRIPS, 1, false, 2, 2, 2, 2>;
    using L1 = tla::Shape<tla::Int<TILE>, tla::Int<TILE>, tla::Int<L1K>>;
    using L0 = tla::Shape<tla::Int<TILE>, tla::Int<TILE>, tla::Int<L0K>>;
    using Block = Catlass::Gemm::Block::MegaMoeBlockMmadMx<Policy, L1, L0, A, B, C, void, TileCopy>;
    Catlass::Gemm::Block::MegaMoeResource resource_;
    Block block_;
    uint32_t k_ = 0;
    uint32_t n_ = 0;

    template <class Element, class Tensor, class Layout>
    __aicore__ inline auto GlobalView(const Tensor& src, const Layout& layout)
    {
        AscendC::GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(src.Data().Get()));
        const bool bypass =
            src.Engine().GetCacheMode() == static_cast<uint8_t>(AscendC::Te::CacheMode::CACHE_MODE_DISABLE);
        gm.SetL2CacheHint(bypass ? AscendC::CacheMode::CACHE_MODE_DISABLE : AscendC::CacheMode::CACHE_MODE_NORMAL);
        return tla::MakeTensor(gm, layout, Catlass::Arch::PositionGM{});
    }

public:
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = BlockShape;
    struct L1Params {
        uint64_t kL1;
        uint64_t scaleKL1;
        uint32_t l1BufNum = 2;
    };

    __aicore__ inline CatlassMxMatmul() : block_(resource_) {}
    __aicore__ inline ~CatlassMxMatmul()
    {
        // FP4 disables unit flags. Block drains FIX_M for every L0C slot.
        if constexpr (!NativeFP4) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
        }
    }
    __aicore__ inline void Init(const ProblemShape& shape, const BlockShape&, const L1Params&, bool, bool)
    {
        n_ = AscendC::Std::get<1>(shape);
        k_ = AscendC::Std::get<2>(shape);
    }

    template <class TA, class TB, class TSA, class TSB, class TBias, class TC, class InputReady = Catlass::EmptyClass>
    __aicore__ inline void operator()(TA& a, TB& b, TSA& sa, TSB& sb, TBias&, TC& c, const BlockShape& shape,
                                      InputReady inputReady = {}, bool dstAiv1 = false)
    {
        const uint32_t rows = AscendC::Std::get<0>(shape);
        const uint32_t cols = AscendC::Std::get<1>(shape);
        const uint32_t k = AscendC::Std::get<2>(shape);
        const uint32_t scaleK = ::CeilDiv(k_, 64U) * 2U;
        auto av = GlobalView<A>(a, tla::MakeLayout<A, Row>(rows, k_));
        auto bv = GlobalView<B>(b, tla::MakeLayout<B, BLayout>(k_, n_));
        auto sav = GlobalView<SA>(sa, tla::MakeMxScaleLayout<SA, Row, false>(rows, scaleK));
        auto sbv = GlobalView<SB>(sb, tla::MakeMxScaleLayout<SB, Col, true>(scaleK, n_));
        auto at = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(rows, k));
        auto bt = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(k, cols));
        auto sat = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(rows, scaleK));
        auto sbt = tla::GetTile(sbv, tla::MakeCoord(0, 0), tla::MakeShape(scaleK, cols));
        if constexpr (std::is_same_v<AscendC::Te::GetMemLocation<TC>, AscendC::Te::Location::UB>) {
            AscendC::LocalTensor<C> ub(AscendC::TPosition::VECCALC, reinterpret_cast<uint64_t>(c.Data().Get()),
                                       rows * 256U);
            auto cv = tla::MakeTensor(ub, tla::MakeLayout<C, Row>(rows, 256U), Catlass::Arch::PositionUB{});
            auto ct = tla::GetTile(cv, tla::MakeCoord(0, 0), tla::MakeShape(rows, cols));
            block_(at, bt, ct, Catlass::GemmCoord{rows, cols, k}, sat, sbt, Catlass::EmptyClass{}, inputReady, dstAiv1);
        } else {
            auto cv = GlobalView<C>(c, tla::MakeLayout<C, Row>(rows, n_));
            auto ct = tla::GetTile(cv, tla::MakeCoord(0, 0), tla::MakeShape(rows, cols));
            block_(at, bt, ct, Catlass::GemmCoord{rows, cols, k}, sat, sbt, Catlass::EmptyClass{}, inputReady);
        }
    }
};
}  // namespace MegaMoeImpl::GmmKernel
#endif
