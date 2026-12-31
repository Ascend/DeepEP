// Copyright (c) 2026, Lu Lu
// Modified by zhu-mingzhe71 2026

#include "dispatch_launch.hpp"

namespace deepep::ep_gmm_fused {

int DispatchBf16_256x256(const LaunchArgs& args, const DispatchTiling& tiling)
{
    return DispatchBf16<256, 256>(args, tiling);
}

}  // namespace deepep::ep_gmm_fused
