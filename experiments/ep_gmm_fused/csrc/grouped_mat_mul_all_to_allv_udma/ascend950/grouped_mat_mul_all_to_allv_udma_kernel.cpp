// Copyright (c) 2026, Lu Lu
// Modified by zhu-mingzhe71 2026

#include "grouped_mat_mul_all_to_allv_udma_device.hpp"
#include "../../udma_kernel.hpp"

namespace deepep::ep_gmm_fused {
namespace {

template <class T>
struct TypeTag {
    using type = T;
};

}  // namespace

int LaunchCombine(const LaunchArgs& args, const CombineTiling& tiling, uint32_t localCopyColumns)
{
    const Catlass::GemmCoord shape{args.m, args.n, args.k};
    Catlass::MatrixCoord commCoreSplit{tiling.commDataSplit, tiling.commNpuSplit};
    Catlass::MatrixCoord commBlockShape{tiling.commBlockM, args.n};
    Catlass::MatrixCoord commTileShape{tiling.localCopyTileRows, localCopyColumns};
    int status = 0;
    auto launchWithConfig = [&](auto tag) {
        using Config = typename decltype(tag)::type;
        using Kernel = typename Config::Kernel;
        if (tiling.m0 != Config::kM0 || tiling.n0 != Config::kN0 || tiling.k0 != Config::kK0 ||
            tiling.workspaceStages != Config::kWorkspaceStages) {
            status = ACL_ERROR_INVALID_PARAM;
            return;
        }
        typename Kernel::Arguments arguments{
            shape,         args.rank,      args.worldSize, tiling.commInterval, args.worldSize,   args.expertNum,
            args.x,        args.weight,    args.output,    args.send,           args.recv,        args.workspace,
            commCoreSplit, commBlockShape, commTileShape,  args.outputRows,     tiling.stageRows, tiling.selfCopyCores,
        };
        LaunchUdmaKernel<Kernel>(args, arguments);
    };
    if (args.mx) {
        launchWithConfig(TypeTag<MxGroupedMatMulAllToAllVUdmaConfig>{});
    } else if (tiling.kernelVariant == KernelVariant::kM0_256N0_256) {
        if (tiling.workspaceStages == 3) {
            launchWithConfig(TypeTag<GroupedMatMulAllToAllVUdmaM0_256N0_256WS3Config>{});
        } else {
            launchWithConfig(TypeTag<GroupedMatMulAllToAllVUdmaM0_256N0_256Config>{});
        }
    } else if (tiling.kernelVariant == KernelVariant::kM0_256) {
        if (tiling.workspaceStages == 3) {
            launchWithConfig(TypeTag<GroupedMatMulAllToAllVUdmaM0_256WS3Config>{});
        } else {
            launchWithConfig(TypeTag<GroupedMatMulAllToAllVUdmaM0_256Config>{});
        }
    } else if (tiling.workspaceStages == 3) {
        launchWithConfig(TypeTag<GroupedMatMulAllToAllVUdmaDefaultWS3Config>{});
    } else {
        launchWithConfig(TypeTag<GroupedMatMulAllToAllVUdmaDefaultConfig>{});
    }
    return status;
}

}  // namespace deepep::ep_gmm_fused
