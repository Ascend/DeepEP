// SPDX-License-Identifier: MIT
#ifndef DEEPEP_EP_GMM_FUSED_LAUNCH_HPP
#define DEEPEP_EP_GMM_FUSED_LAUNCH_HPP

#include <acl/acl.h>
#include <cstdint>

namespace deepep::ep_gmm_fused {

// Only POD values cross the ATen / AscendC boundary. An OpCommand may
// enqueue the launch after the host-side validation frame has returned.
struct LaunchArgs {
    uint32_t m, n, k, rank, worldSize, expertNum, outputRows, blockDim;
    aclrtStream stream;
    uint64_t fftsAddress;
    bool mx;
    uint8_t *x, *weight, *output, *send, *recv, *workspace;
    // A zero-row export can have a null data pointer. The protocol must
    // still be identical on every rank.
    bool exportRows{false};
    uint8_t* exported{nullptr};
    uint8_t* metadata{nullptr};
};

enum class KernelVariant {
    kM0_128,
    kM0_256,
    kM0_256N0_256,
};

struct DispatchTiling {
    KernelVariant kernelVariant;
    uint32_t m0;
    uint32_t n0;
    uint32_t k0;
    uint32_t commInterval;
    uint32_t commTileM;
    uint32_t commBlockM;
    // These two values are retained from the tuning record. The migrated
    // CatCCOS UDMA kernel ABI does not consume either legacy host field.
    uint32_t commNpuSplit;
    uint32_t commDataSplit;
    // Physical pipeline controls introduced by CatCCOS 54522865. Keeping
    // these explicit decouples communication capacity from legacy tiling
    // fields and lets workspace depth/worker pools evolve independently.
    uint32_t stageRows;
    uint32_t workspaceStages;
    uint32_t localCopyTileRows;
    uint32_t mSplit;
    uint32_t exportCoreCount;
    uint32_t selfCopyCores;
};

int LaunchDispatch(const LaunchArgs& args, const DispatchTiling& tiling);

struct CombineTiling {
    KernelVariant kernelVariant;
    uint32_t m0;
    uint32_t n0;
    uint32_t k0;
    uint32_t commInterval;
    uint32_t commTileM;
    uint32_t commBlockM;
    uint32_t commNpuSplit;
    uint32_t commDataSplit;
    uint32_t stageRows;
    uint32_t workspaceStages;
    uint32_t localCopyTileRows;
    uint32_t selfCopyCores;
};

int LaunchCombine(const LaunchArgs& args, const CombineTiling& tiling, uint32_t localCopyColumns);

}  // namespace deepep::ep_gmm_fused
#endif
