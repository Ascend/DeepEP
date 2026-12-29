// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include "kernels/mega_moe_urma/catlass_gmm/segmented_row_layout.hpp"
#include "catlass/catlass.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace UrmaMegaMoeImpl::GmmKernel {

// The default policy compiles out all segmented paths in the main MegaMoE
// instantiations. It does not add runtime branches or alter their unit flags.
struct ContiguousRowIO {
    static constexpr bool kGatherInput = false;
    static constexpr bool kScatterOutput = false;
    static constexpr bool kMayOutputToUb = false;
};

}  // namespace UrmaMegaMoeImpl::GmmKernel
