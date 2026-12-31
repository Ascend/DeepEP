// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#include <cassert>
#include <initializer_list>
#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_specialization.hpp"

using namespace MegaMoeUrma;

template <uint32_t Ep, uint32_t Weights = 0>
using Flash = MegaMoeSpec<kMaxTokensPerRank * 6, 5120, 2304, 6, 384 / Ep, Ep, Weights, 32, 64, 2>;

// The activation writer and both ScaleA copy paths share a JIT policy.
// In particular, a smaller live BS does not change a plan's GM layout.
template <uint32_t Tokens, uint32_t Ep = 8, uint32_t Weights = 1, uint32_t Cores = 32, uint32_t Shared = 2>
using Preweighted = MegaMoeSpec<Tokens * 6, 5120, 2304, 6, 384 / Ep, Ep, Weights, Cores, 2 * Cores, Shared>;

static_assert(Preweighted<1024>::kMnScaleA && Preweighted<1024>::kReuseNz);
static_assert(Preweighted<4096>::kMnScaleA && !Preweighted<4096>::kReuseNz);
static_assert(!Preweighted<2048>::kMnScaleA && !Preweighted<2048>::kReuseNz);
static_assert(!Preweighted<1024, 4>::kMnScaleA && !Preweighted<1024, 8, 0>::kMnScaleA);
static_assert(!Preweighted<1024, 8, 1, 28>::kMnScaleA && !Preweighted<1024, 8, 1, 32, 1>::kMnScaleA);

static void CheckDispatchAndReorder()
{
    Arguments a{};
    a.zeroReorderMode = 1;
    a.gmm2CapacityRows = 12288;
    a.config.receiveRows = a.gmm2CapacityRows;
    for (uint32_t bs : {1U, 128U, 256U, 512U, 1024U, 2048U, 4096U, 8192U, kMaxTokensPerRank}) {
        a.config.bs = bs;
        a.directUrmaChannels = 0;
        assert(!ZeroPackActive(a) && !ZeroReorderActive(a));
        a.directUrmaChannels = 1;
        assert(ZeroPackActive(a) && ZeroReorderActive(a));
    }
    // Exceeding the linear GMM2 buffer changes Combine only.
    ++a.config.receiveRows;
    assert(ZeroPackActive(a) && !ZeroReorderActive(a));
    assert(!ZeroPackUseMultiSge<Flash<8>>(a));
    a.scaleMultiSge = 1;
    assert(ZeroPackUseMultiSge<Flash<8>>(a));
    using WithRouteWeight = Flash<8, 1>;
    assert(!ZeroPackUseMultiSge<WithRouteWeight>(a));
    a.directUrmaChannels = 0;
    assert(!ZeroPackUseMultiSge<Flash<8>>(a));
}

static void CheckDualAivLimits()
{
    Arguments a{};
    a.directUrmaChannels = 1;
    a.zeroReorderMode = 1;
    a.config.receiveRows = a.gmm2CapacityRows = 4096;
    a.zeroPackFlags = kZeroPackAsymAuto << kZeroPackAsymShift;
    // EP8 at BS 256 has exactly 32 rows/expert, filling 160 KiB of L1A.
    a.config.bs = 256;
    assert(StreamingDualAivActive<Flash<8>>(a, 16));
    assert(!StreamingDualAivActive<Flash<8>>(a, 17));
    ++a.config.bs;
    assert(!StreamingDualAivActive<Flash<8>>(a));
    assert(StreamingDualAivActive<Flash<4>>(a));
    ++a.config.receiveRows;
    assert(!StreamingDualAivActive<Flash<4>>(a));
}

static void CheckWaveSchedule()
{
    Arguments a{};
    a.zeroPackFlags = kZeroPackWaveFat3 << kZeroPackWaveShift;
    // The three-wave selector must not be interpreted as a group count.
    assert(ResolveFatWaveMode(a) == 2);
    assert(ResolveWaveGroups<Flash<4>>(a) == 16);
    assert(ResolveWaveGroups<Flash<8>>(a) == 8);
    a.asymSchedFlags = 7U << kAsymSchedCombPeriodShift;
    for (uint32_t tasks : {6U, 12U}) {
        a.config.computeTaskCount = tasks;
        for (uint32_t tile = 0; tile < 3; ++tile) {
            assert(IsGmm2DetourTile(a, true, 2, tile, 3) == (tasks == 12 && tile == 2));
        }
    }
}

int main()
{
    CheckDispatchAndReorder();
    CheckDualAivLimits();
    CheckWaveSchedule();
}
