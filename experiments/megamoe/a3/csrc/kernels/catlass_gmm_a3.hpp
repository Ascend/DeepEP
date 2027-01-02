// Copyright (c) 2026, Lu Lu
// Clean CATLASS AtlasA2 (CATLASS_ARCH=2201) GEMM wrappers for Atlas A3 MegaMoE.

#pragma once

#include "kernel_operator.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "tiling_a3.hpp"

namespace deepep::megamoe::a3::device {

// Tile shapes verified against AtlasA2 L1 (512 KiB), L0A (64 KiB), L0B (64 KiB), and L0C (128 KiB).
template <MmaMode Mode>
struct GemmTraits;

template <>
struct GemmTraits<MmaMode::kBf16> {
    using ElementA = bfloat16_t;
    using ElementB = bfloat16_t;
    using ElementGmm1Out = float;
    using ElementGmm2Out = bfloat16_t;
    using L1TileShape = Catlass::GemmShape<128, 256, 128>;
    using L0TileShape = Catlass::GemmShape<128, 256, 64>;
    static constexpr uint32_t kTileM = 128U;
    static constexpr uint32_t kTileN = 256U;
};

template <>
struct GemmTraits<MmaMode::kW8A8> {
    using ElementA = int8_t;
    using ElementB = int8_t;
    using ElementGmm1Out = int32_t;
    using ElementGmm2Out = int32_t;
    using L1TileShape = Catlass::GemmShape<128, 256, 256>;
    using L0TileShape = Catlass::GemmShape<128, 256, 128>;
    static constexpr uint32_t kTileM = 128U;
    static constexpr uint32_t kTileN = 256U;
};

template <>
struct GemmTraits<MmaMode::kW4A8> {
    using ElementA = AscendC::int4b_t;
    using ElementB = AscendC::int4b_t;
    using ElementGmm1Out = int32_t;
    using ElementGmm2Out = int32_t;
    using L1TileShape = Catlass::GemmShape<128, 128, 256>;
    using L0TileShape = Catlass::GemmShape<128, 128, 128>;
    static constexpr uint32_t kTileM = 128U;
    static constexpr uint32_t kTileN = 128U;
};

// Runs a grouped or single-expert GEMM on AIC cores, striping (expert, mTile, nTile) evenly across aicNum cores.
// Canonical weights [E, N, K] map directly to ColumnMajor B[K, N] with leading dimension K (zero transposes).
template <MmaMode Mode, typename ElementC, typename LayoutB>
__aicore__ inline void RunGroupedGemmOnAic(Catlass::Arch::Resource<Catlass::Arch::AtlasA2>& resource, GM_ADDR aBaseAddr,
                                           GM_ADDR bBaseAddr, GM_ADDR cBaseAddr, const __gm__ int32_t* expertRowOffsets,
                                           uint32_t numExperts, uint32_t fixedRowsPerExpert, uint32_t n, uint32_t k,
                                           uint32_t aicIdx, uint32_t aicNum)
{
    using Traits = GemmTraits<Mode>;
    using ElementA = typename Traits::ElementA;
    using ElementB = typename Traits::ElementB;
    using DispatchPolicy = Catlass::Gemm::MmadAtlasA2Pingpong<false>;
    using AType = Catlass::Gemm::GemmType<ElementA, Catlass::layout::RowMajor>;
    using BType = Catlass::Gemm::GemmType<ElementB, LayoutB>;
    using CType = Catlass::Gemm::GemmType<ElementC, Catlass::layout::RowMajor>;
    using BlockMmad = Catlass::Gemm::Block::BlockMmad<DispatchPolicy, typename Traits::L1TileShape,
                                                      typename Traits::L0TileShape, AType, BType, CType>;

    constexpr uint32_t kTileM = Traits::kTileM;
    constexpr uint32_t kTileN = Traits::kTileN;
    constexpr uint32_t kRowMultiplier = (Mode == MmaMode::kW4A8) ? 2U : 1U;

    BlockMmad blockMmad(resource);

    AscendC::GlobalTensor<ElementA> gmA;
    AscendC::GlobalTensor<ElementB> gmB;
    AscendC::GlobalTensor<ElementC> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(aBaseAddr));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(bBaseAddr));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(cBaseAddr));

    const uint32_t nTiles = (n + kTileN - 1U) / kTileN;
    const uint64_t weightElementsPerExpert = static_cast<uint64_t>(n) * k;
    uint32_t globalTileIdx = 0U;

    for (uint32_t e = 0U; e < numExperts; ++e) {
        const uint32_t logicalRowStart =
            (expertRowOffsets != nullptr) ? static_cast<uint32_t>(expertRowOffsets[e]) : (e * fixedRowsPerExpert);
        const uint32_t logicalRows = (expertRowOffsets != nullptr)
                                         ? static_cast<uint32_t>(expertRowOffsets[e + 1U] - expertRowOffsets[e])
                                         : fixedRowsPerExpert;
        if (logicalRows == 0U) {
            continue;
        }
        const uint32_t mStart = logicalRowStart * kRowMultiplier;
        const uint32_t mRows = logicalRows * kRowMultiplier;
        const uint32_t mTiles = (mRows + kTileM - 1U) / kTileM;

        Catlass::layout::RowMajor layoutA(mRows, k, k);
        LayoutB layoutB(k, n);
        Catlass::layout::RowMajor layoutC(mRows, n, n);

        const uint64_t aExpertOffset = static_cast<uint64_t>(mStart) * k;
        const uint64_t bExpertOffset = static_cast<uint64_t>(e) * weightElementsPerExpert;
        const uint64_t cExpertOffset = static_cast<uint64_t>(mStart) * n;

        for (uint32_t mTile = 0U; mTile < mTiles; ++mTile) {
            const uint32_t mOffset = mTile * kTileM;
            const uint32_t mActual = (mOffset + kTileM <= mRows) ? kTileM : (mRows - mOffset);
            for (uint32_t nTile = 0U; nTile < nTiles; ++nTile) {
                if ((globalTileIdx % aicNum) == aicIdx) {
                    const uint32_t nOffset = nTile * kTileN;
                    const uint32_t nActual = (nOffset + kTileN <= n) ? kTileN : (n - nOffset);
                    Catlass::MatrixCoord coordA{mOffset, 0U};
                    Catlass::MatrixCoord coordB{0U, nOffset};
                    Catlass::MatrixCoord coordC{mOffset, nOffset};
                    Catlass::GemmCoord actualShape{mActual, nActual, k};
                    blockMmad(gmA[aExpertOffset + layoutA.GetOffset(coordA)], layoutA,
                              gmB[bExpertOffset + layoutB.GetOffset(coordB)], layoutB,
                              gmC[cExpertOffset + layoutC.GetOffset(coordC)], layoutC, actualShape);
                }
                ++globalTileIdx;
            }
        }
    }
}

}  // namespace deepep::megamoe::a3::device
