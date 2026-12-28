// SPDX-License-Identifier: MIT

#ifndef DEEPEP_EP_GMM_FUSED_PACKED_MXFP8_HPP
#define DEEPEP_EP_GMM_FUSED_PACKED_MXFP8_HPP

#include "tiling_validation.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"

namespace deepep::ep_gmm_fused {

// Transport and export each E4M3 row with its E8M0 suffix. The scheduler
// sees the physical pitch P, while the Cube consumes only K = P - 256.
// B is physically [expert, N, P], so both operands use contiguous K groups.
struct PackedMxBlock {
    using ArchTag = Catlass::Arch::Ascend950;
    using ElementA = float8_e4m3_t;
    using ElementB = float8_e4m3_t;
    using ElementC = bfloat16_t;
    using Scale = float8_e8m0_t;
    using Row = Catlass::layout::RowMajor;
    using Col = Catlass::layout::ColumnMajor;
    using ScaleA = decltype(tla::MakeMxScaleLayout<Scale, Row, false>(uint32_t{}, int64_t{}));
    using ScaleB = decltype(tla::MakeMxScaleLayout<Scale, Col, true>(int64_t{}, uint32_t{}));
    using TileCopy = Catlass::Gemm::Tile::PackedMxTileCopyTla<ArchTag, ElementA, Row, ElementB, Col, Scale, ScaleA,
                                                              Scale, ScaleB, ElementC, Row, void>;
    using LayoutA = typename TileCopy::LayoutA;
    using LayoutB = typename TileCopy::LayoutB;
    using LayoutC = typename TileCopy::LayoutC;
    using DispatchPolicy = Catlass::Gemm::MmadMx<ArchTag, true, 2, 1, false, 2, 2, 2, 2>;
    using L1TileShape = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<256>>;
    using L0TileShape = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<128>>;
    using Mmad = Catlass::Gemm::Block::BlockMmadTla<DispatchPolicy, L1TileShape, L0TileShape, ElementA, ElementB,
                                                    ElementC, void, TileCopy>;

    CATLASS_DEVICE explicit PackedMxBlock(Catlass::Arch::Resource<ArchTag>& resource) : block(resource) {}

    template <class A, class B, class C>
    CATLASS_DEVICE void operator()(A& a, B& b, C& c, const Catlass::GemmCoord& physical)
    {
        const uint32_t k = physical.k() - TilingValidation::kMxTrailerBytes;
        // GetTile keeps the parent GM origin and coordinates. Use those same
        // coordinates for the scales, including the rank/stage offset of A.
        const int64_t pitchA = tla::get<0>(a.stride());
        const int64_t pitchB = tla::get<1>(b.stride());
        auto sa = tla::MakeTensor(a.data()[k].template ReinterpretCast<Scale>(),
                                  tla::MakeMxScaleLayout<Scale, Row, false>(physical.m(), pitchA), a.coord(),
                                  Catlass::Arch::PositionGM{});
        auto sb = tla::MakeTensor(b.data()[k].template ReinterpretCast<Scale>(),
                                  tla::MakeMxScaleLayout<Scale, Col, true>(pitchB, physical.n()), b.coord(),
                                  Catlass::Arch::PositionGM{});
        block(a, b, c, Catlass::GemmCoord{physical.m(), physical.n(), k}, sa, sb);
    }

private:
    Mmad block;
};

}  // namespace deepep::ep_gmm_fused
#endif
