// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_SHARED_HD __host_aicore__
#else
#define MEGAMOE_SHARED_HD
#endif

namespace MegaMoeImpl {

constexpr uint32_t kSharedActivationRows = 512;
constexpr uint32_t kSharedDownRows = 128;
constexpr uint32_t kSharedDownColumns = 256;
constexpr uint32_t kBf16SharedDownRows = kSharedDownRows;
constexpr uint32_t kBf16SharedDownColumns = kSharedDownColumns;
constexpr uint32_t kMxSharedBackwardRows = 256;

MEGAMOE_SHARED_HD inline constexpr uint32_t SharedActivationChunks(uint32_t rows)
{
    return 1 + (rows - 1) / kSharedActivationRows;
}

MEGAMOE_SHARED_HD inline constexpr uint32_t SharedDownRowGroups(uint32_t rows)
{
    return 1 + (rows - 1) / kSharedDownRows;
}

struct SharedMXPair {
    uint64_t data, scale;
};

enum class SharedWaveFlag : uint32_t { InputHandshake, GateUpDone, ActivationDone, RoutedTilePending, Count };
enum class Bf16SharedForwardFlag : uint32_t { RouteReady, GateUpDone, RoutedTileSubmitted, ActivationDone, Count };

// One dense local MLP. Gate and Up are separate [M,F] planes.
struct SharedBF16Args {
    uint64_t x, w1, w2, gateUp, activation, output;
    uint64_t dy, dh, dz, dx, dxGate, dxUp, dw1, dw2;
    uint64_t forwardFlags;
    uint32_t m, h, f, recompute;
    float limit;
    uint32_t megatron;
    uint32_t separateOutput;  // Shared Y and dX have independent destinations.
    uint32_t useRoutedQuantizedInput;
    uint32_t quantizeBackwardTokens;
    SharedMXPair mxX, mxW1, mxW2, mxActivation;
    SharedMXPair mxDy, mxW1T, mxW2T, mxXToken, mxDyToken;
    SharedMXPair mxDz, mxDzToken, mxActivationToken;
    uint64_t waveFlags;
    uint32_t fp32WeightGrad;
    uint32_t transposeWeightGrad;
    // Optional persisted MXFP8 planes. gateUp is then forward-only BF16 scratch.
    uint64_t savedGateUp;
    uint32_t rowMajorForward;
    uint32_t interleavedDgrad;
};

MEGAMOE_SHARED_HD constexpr uint64_t SharedBackwardWaveCounters(const SharedBF16Args& args)
{
    if (!args.f) return 0;
    // MX weights have no BF16 address; routed MX dY is installed on-device.
    const uint64_t rows = args.mxDy.data || args.useRoutedQuantizedInput
                              ? kMxSharedBackwardRows : kBf16SharedDownRows;
    const uint64_t groups = (uint64_t(args.m) + rows - 1) / rows;
    // dHp and dZ use separate banks. Fused dY and recomputed X each publish another.
    const uint64_t banks = 2U + (args.quantizeBackwardTokens ? 1U + args.recompute : 0U);
    return banks * groups;
}

}  // namespace MegaMoeImpl

#undef MEGAMOE_SHARED_HD
