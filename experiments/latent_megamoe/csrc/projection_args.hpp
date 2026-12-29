#pragma once
#include <cstdint>

// Zero input selects the internal routed-only step of the composed forward.
// All addresses refer to the current stream.
// The routed plan stays at D with zero shared experts. These optional
// addresses describe the independent H-wide shared branch of the same launch.
struct LatentSharedArgs {
    uint64_t w1, w2, s1, s2, scratch, flags, second;
    uint32_t experts, weightList, intermediate, reserved;
};

struct ProjectionArgs {
    uint64_t input, down, norm, up, shared, output;
    uint32_t rows, hidden, latent;
    float eps;
    LatentSharedArgs mx;
    uint64_t downScale, upScale, quant, quantScale;
    uint64_t routerGate, routerBias;
};
static_assert(sizeof(ProjectionArgs) == 184);
