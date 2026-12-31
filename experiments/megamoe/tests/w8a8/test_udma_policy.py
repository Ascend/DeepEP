# Copyright (c) 2026, Lu Lu

"""Host-side C++ contract tests for W8A8 UDMA transport and FlexBal policy selection."""

import subprocess

import pytest

from experiments.megamoe.tests.w8a8._compile import compile_harness


@pytest.mark.parametrize("udma", [False, True])
def test_training_udma_policy(tmp_path, w8a8_includes, udma):
    source = r"""
#include <cassert>
#include <cstdint>
#include "w8a8_udma_policy.hpp"

struct FakeTiling {
    uint32_t udmaStages = 0;
    uint32_t mGroupsPerWave = 2;
    uint32_t aicNum = 32;
    uint32_t moeExpertPerRank = 8;
    uint32_t scratchWaveSlots = 0;
    uint32_t hiddenDim = 3584;
    uint32_t h = 3584;
    uint32_t bs = 4096;
    uint32_t topK = 8;
    uint32_t epWorldSize = 32;
    uint32_t dispatchRanksPerNode = 8;
};

int main() {
    using namespace deepep::megamoe;
    using namespace MegaMoeTransport;

    const uint32_t full = W8A8TrainingTransport(kW8A8Default);
#ifdef DEEPEP_MEGAMOE_UDMA
    assert(UseW8A8UdmaTuning(full) && UseW8A8UdmaSchedule(full));
    assert(W8A8MxRowBytes(full, ForwardDispatch, 3584, false) == ((3584U + 3584U / 32U + 127U) & ~127U));
    assert(W8A8MxRowBytes(full, ForwardDispatch, 3584, true) == 0U);
#else
    assert(!UseW8A8UdmaTuning(full) && !UseW8A8UdmaSchedule(full));
    assert(W8A8MxRowBytes(full, ForwardDispatch, 3584, false) == 0U);
#endif

    // Verify FlexLaunch forward and backward masks are deterministic.
    const uint32_t fwd = FlexLaunch(kW8A8Default, false, true, true, false, ~0U, true);
    const uint32_t bwd = FlexLaunch(kW8A8Default, true, true, true, false);
#ifdef DEEPEP_MEGAMOE_UDMA
    assert((fwd & flexbal::kForwardPipeline) == flexbal::kForwardPipeline);
    assert((bwd & flexbal::kBackwardPipeline) == flexbal::kBackwardPipeline);
#else
    assert(fwd == 0U && bwd == 0U);
#endif

    // Verify FlexBackwardTransport for large-weight (H>=5120, F>=2048) vs standard shapes.
    MegaMoeTrainW8A8::TrainParams p{};
    p.world = 32; p.experts = 24; p.tokens = 4096; p.topk = 6;
    p.hidden = 7168; p.ffn = 3072; p.mapStride = 6;
    p.saveMode = MegaMoeTrainW8A8::kSaveBf16;
    p.fp32WeightGrad = 1; p.flexbalFastPath = 1; p.balanceMap = 1; p.replaySourceX = 1;
    p.udmaStages = bwd;
    p.shared.f = 3072; p.shared.m = 4096; p.shared.quantizeBackwardTokens = 1;
    const uint32_t flags = FlexBackwardTransport(p);
#ifdef DEEPEP_MEGAMOE_UDMA
    assert((flags & flexbal::kOwnerDwGet) != 0U);
    assert((flags & flexbal::kMixedW1Pull) != 0U);
    assert((flags & flexbal::kOwnerAllPeerGet) != 0U);
#else
    assert(flags == 0U);
#endif
    return 0;
}
"""
    defines = ["DEEPEP_MEGAMOE_UDMA"] if udma else []
    binary = compile_harness(tmp_path, "policy", source, w8a8_includes["flexbal"], defines)
    subprocess.run([str(binary)], check=True, timeout=10)
