// Copyright (c) 2026, Lu Lu
// Modified by zhu-mingzhe71 2026

#include "dispatch_launch.hpp"

namespace deepep::ep_gmm_fused {

int LaunchDispatch(const LaunchArgs& args, const DispatchTiling& tiling)
{
    if (args.mx) {
        return DispatchWithConfig<MxAllToAllVGroupedMatMulUdmaConfig>(args, tiling);
    }
    if (tiling.kernelVariant == KernelVariant::kM0_256N0_256) {
        return DispatchBf16_256x256(args, tiling);
    }
    if (tiling.kernelVariant == KernelVariant::kM0_256) {
        return DispatchBf16_256x128(args, tiling);
    }
    return DispatchBf16_128x256(args, tiling);
}

}  // namespace deepep::ep_gmm_fused
