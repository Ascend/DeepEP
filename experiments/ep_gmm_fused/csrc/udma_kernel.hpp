// Copyright (c) 2026, Lu Lu
// Modified by zhu-mingzhe71 2026

#ifndef DEEPEP_EP_GMM_FUSED_UDMA_KERNEL_HPP
#define DEEPEP_EP_GMM_FUSED_UDMA_KERNEL_HPP

#include "launch.hpp"
#include "catccos/dgemm/device/kernel_adapter.hpp"

namespace deepep::ep_gmm_fused {

// Keep AscendC launch syntax out of the ATen translation units.
template <class Kernel>
void LaunchUdmaKernel(const LaunchArgs& args, const typename Kernel::Arguments& arguments)
{
    const auto params = Kernel::ToUnderlyingArguments(arguments);
    // As in CatCCOS DeviceDGemm::Run, zero means no explicit FFTS sync base.
    if (args.fftsAddress == 0) {
        Catccos::DGemm::Device::KernelAdapter<Kernel><<<args.blockDim, nullptr, args.stream>>>(params, nullptr);
    } else {
        Catccos::DGemm::Device::KernelAdapter<Kernel>
            <<<args.blockDim, nullptr, args.stream>>>(params, args.fftsAddress, nullptr);
    }
}

}  // namespace deepep::ep_gmm_fused
#endif
