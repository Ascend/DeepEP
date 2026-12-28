// Copyright (c) 2026, Lu Lu
// Modified by zhu-mingzhe71 2026

#ifndef DEEPEP_EP_GMM_FUSED_DISPATCH_LAUNCH_HPP
#define DEEPEP_EP_GMM_FUSED_DISPATCH_LAUNCH_HPP

#include "all_to_allv_grouped_mat_mul_udma_device.hpp"
#include "../../udma_kernel.hpp"

namespace deepep::ep_gmm_fused {
namespace {

uint32_t RoundUp(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

template <class Config>
int DispatchWithConfig(const LaunchArgs& args, const DispatchTiling& tiling)
{
    const Catlass::GemmCoord shape{args.m, args.n, args.k};
    Catlass::MatrixCoord commBlockShape{tiling.commBlockM, RoundUp(shape.k(), tiling.k0)};
    Catlass::MatrixCoord commTileShape{tiling.localCopyTileRows, tiling.k0};
    using Kernel = typename Config::Kernel;
    if (tiling.m0 != Config::kM0 || tiling.n0 != Config::kN0 || tiling.k0 != Config::kK0 ||
        tiling.workspaceStages != Config::kWorkspaceStages || tiling.mSplit != Config::kMSplit) {
        return ACL_ERROR_INVALID_PARAM;
    }
    typename Kernel::Arguments arguments{
        shape,
        args.rank,
        args.worldSize,
        tiling.commInterval,
        args.worldSize,
        args.expertNum,
        args.outputRows,
        args.x,
        args.weight,
        args.output,
        args.send,
        args.recv,
        args.workspace,
        commBlockShape,
        commTileShape,
        args.exported,
        args.metadata,
        tiling.stageRows,
        tiling.exportCoreCount,
        tiling.selfCopyCores,
    };
    LaunchUdmaKernel<Kernel>(args, arguments);
    return 0;
}

template <uint32_t M, uint32_t N, uint32_t Stages>
int DispatchExport(const LaunchArgs& args, const DispatchTiling& tiling)
{
    if (tiling.mSplit == 2) {
        return DispatchWithConfig<Bf16AllToAllVGroupedMatMulUdmaConfig<M, N, 256, true, Stages, 2>>(args, tiling);
    }
    if (tiling.mSplit == 4) {
        return DispatchWithConfig<Bf16AllToAllVGroupedMatMulUdmaConfig<M, N, 256, true, Stages, 4>>(args, tiling);
    }
    return DispatchWithConfig<Bf16AllToAllVGroupedMatMulUdmaConfig<M, N, 256, true, Stages, 1>>(args, tiling);
}

template <uint32_t M, uint32_t N>
int DispatchBf16(const LaunchArgs& args, const DispatchTiling& tiling)
{
    if (!args.exportRows) {
        return DispatchWithConfig<Bf16AllToAllVGroupedMatMulUdmaConfig<M, N, 256>>(args, tiling);
    }
    return tiling.workspaceStages == 3 ? DispatchExport<M, N, 3>(args, tiling) : DispatchExport<M, N, 2>(args, tiling);
}

}  // namespace

// Instantiate each family of BF16 kernel variants in its own translation unit.
int DispatchBf16_128x256(const LaunchArgs& args, const DispatchTiling& tiling);
int DispatchBf16_256x128(const LaunchArgs& args, const DispatchTiling& tiling);
int DispatchBf16_256x256(const LaunchArgs& args, const DispatchTiling& tiling);

}  // namespace deepep::ep_gmm_fused
#endif
