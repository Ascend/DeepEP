// Copyright (c) 2026, FlexBal contributors

#include <array>
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <numeric>

#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_balance_layout.hpp"
#include "experiments/megamoe/csrc/kernels/mega_moe/common/moonep_rank_layout.hpp"

namespace {
struct Region {
    uint64_t offset, bytes;
};

void Check(uint32_t world, uint32_t hidden, uint32_t ffn, uint32_t home, uint32_t replicas)
{
    const MegaMoeBalance::WindowLayout layout(world, hidden, ffn, home, replicas);
    const uint64_t w1Plane = uint64_t(hidden) * ffn * 2 * sizeof(uint16_t);
    const uint64_t w2Plane = uint64_t(hidden) * ffn * sizeof(uint16_t);
    assert(layout.weight1Elements * sizeof(uint16_t) == w1Plane);
    assert(layout.weight2Elements * sizeof(uint16_t) == w2Plane);
    // Arrival(rank) and Counter(AIV) use separate 64-byte cache lines. A
    // bypass load/store of the first uint32 in either line cannot alias.
    assert(layout.counterOffset >= uint64_t(world) * MegaMoeBalance::kReadyLineInts * sizeof(uint32_t));
    for (uint32_t lane = 0; lane < MegaMoeBalance::kMaxVectorCores; ++lane) {
        const uint64_t counter =
            layout.counterOffset + uint64_t(lane) * MegaMoeBalance::kReadyLineInts * sizeof(uint32_t);
        assert(counter % 64 == 0 && counter + sizeof(uint32_t) <= layout.controlBytes);
    }
    const MegaMoeBalance::RankWindow rankWindow(world, home);
    const MegaMoeBalance::RankWorkspace work(MegaMoeBalance::RankExpertStride(world, home), world);
    assert(rankWindow.counters == world * 64 && rankWindow.counts == rankWindow.counters + 32 * 64);
    assert(rankWindow.admission >= rankWindow.counts + world * home * 4);
    assert(rankWindow.admission % 64 == 0 && rankWindow.bytes == rankWindow.admission + 64);
    assert(work.size - work.status == int(world) && work.status % 2 == 0);
    if (world > 8 && replicas) {
        assert(layout.listStride >= world * replicas * 4 && layout.listStride % 64 == 0);
        assert(layout.workerListsOffset + layout.listStride * MegaMoeBalance::kMaxVectorCores <= layout.controlBytes);
    } else {
        assert(layout.listStride == 0);
    }
    if (replicas) {
        const uint64_t d1 = MegaMoeBalance::GradientTilesPerPlane(2 * ffn, hidden);
        const uint64_t d2 = MegaMoeBalance::GradientTilesPerPlane(hidden, ffn);
        assert(MegaMoeBalance::GradientTileIndex(2 * ffn - 1, hidden - 1, hidden) + 1 == d1);
        assert(MegaMoeBalance::GradientTileIndex(hidden - 1, ffn - 1, ffn) + 1 == d2);
        assert(layout.epochOffset >= layout.counterOffset + uint64_t(MegaMoeBalance::kMaxVectorCores) * 64);
        assert(layout.activeOffset >= layout.epochOffset + 64);
        assert(layout.tileReadyOffset >= layout.activeOffset + (home + replicas) * sizeof(uint32_t));
        assert(layout.tileReadyOffset % 64 == 0);
        assert(layout.tileReadyOffset + (home + replicas) * (d1 + d2) * 64 <= layout.inboxReadyOffset);
        assert(layout.inboxReadyOffset % 64 == 0);
        assert(layout.inboxReadyOffset + 2ULL * replicas * MegaMoeBalance::kMaxVectorCores * 64 <= layout.weight1Offset);
    }
    const std::array<Region, 6> regions{{
        {0, uint64_t(world) * 64},
        {layout.counterOffset, uint64_t(MegaMoeBalance::kMaxVectorCores) * 64},
        {layout.weight1Offset, uint64_t(home) * w1Plane},
        {layout.weight2Offset, uint64_t(home) * w2Plane},
        {layout.grad1Offset, uint64_t(replicas) * w1Plane},
        {layout.grad2Offset, uint64_t(replicas) * w2Plane},
    }};
    for (const auto& region : regions) {
        assert(region.offset % 512 == 0);
        assert(region.offset <= layout.totalBytes);
        assert(region.bytes <= layout.totalBytes - region.offset);
    }
    for (size_t first = 0; first < regions.size(); ++first) {
        for (size_t second = first + 1; second < regions.size(); ++second) {
            if (regions[first].bytes && regions[second].bytes) {
                assert(regions[first].offset + regions[first].bytes <= regions[second].offset ||
                       regions[second].offset + regions[second].bytes <= regions[first].offset);
            }
        }
    }
    assert(layout.totalBytes % 512 == 0);
    assert(layout.totalBytes == layout.controlBytes + uint64_t(home + replicas) * (w1Plane + w2Plane));
    assert(layout.totalBytes <= uint64_t(std::numeric_limits<int64_t>::max()));

    // Appended windows can start above 4 GiB. Every host/device field and
    // address sum must retain that high word, including the S=0 end offsets.
    constexpr uint64_t base = (uint64_t(1) << 33) + 2 * 1024 * 1024;
    for (const auto& region : regions) {
        assert(base + region.offset >= base);
        assert(base + region.offset + region.bytes <= base + layout.totalBytes);
    }
    if (replicas == 0) {
        assert(layout.grad1Offset == layout.grad2Offset);
        assert(layout.grad2Offset == layout.totalBytes);
    }
}
}  // namespace

static void CheckOwnerRotation()
{
    using namespace MegaMoeBalance;
    constexpr uint32_t dw1 = GradientTilesPerPlane(3584, 3584);
    constexpr uint32_t dw2 = GradientTilesPerPlane(3584, 1792);
    static_assert(dw1 == 392 && dw2 == 196);
    for (uint32_t active = 1; active <= 8; ++active) {
        for (uint32_t first : {dw1, dw2}) {
            uint32_t lanes[32], loads[32]{};
            for (uint32_t w = 0; w < 32; ++w) lanes[w] = w;
            for (uint32_t tiles : {first, dw1 + dw2 - first}) {
                for (uint32_t e = 0; e < active; ++e) {
                    unsigned hits[dw1]{};
                    for (uint32_t w = 0; w < 32; ++w) {
                        for (uint32_t j = lanes[w]; j < tiles; j += 32) {
                            ++hits[j];
                            ++loads[w];
                        }
                        lanes[w] = NextOwnerLane32(lanes[w], tiles);
                    }
                    for (uint32_t j = 0; j < tiles; ++j) assert(hits[j] == 1);
                }
            }
            const auto total = active * (dw1 + dw2);
            for (auto load : loads) assert(load == total / 32 || load == (total + 31) / 32);
        }
    }
}

static void CheckRankRouteSlices()
{
    for (int cores : {1, 7, 32, 56}) {
        for (int width = 1; width <= 32; ++width) {
            for (int rows = 0; rows <= 513; ++rows) {
                const int items = rows * width;
                const int slice = MegaMoeBalance::RankRouteSlice(items, cores, width);
                assert(slice % 8 == 0 && slice % width == 0);
                assert(slice * cores >= items);
                assert((slice - std::lcm(8, width)) * cores < items);
            }
        }
    }
}

int main()
{
    CheckRankRouteSlices();
    CheckOwnerRotation();
    static_assert(MegaMoeBalance::kForwardDescriptorWords == 10);
    static_assert(MegaMoeBalance::kRankWindowBytes == 3648);
    static_assert(!MegaMoeBalance::SupportsWorldSize(0) && !MegaMoeBalance::SupportsWorldSize(1) &&
                  MegaMoeBalance::SupportsWorldSize(12) && !MegaMoeBalance::SupportsWorldSize(129) &&
                  !MegaMoeBalance::SupportsWorldSize(256));
    static_assert(MegaMoeBalance::SupportsWorldSize(128) && MegaMoeBalance::SupportsRankPlanner(128));
    static_assert(MegaMoeBalance::SupportsRankPlanner(16));
    static_assert(!MegaMoeBalance::SupportsRankPlanner(4) && !MegaMoeBalance::SupportsRankPlanner(256));
    static_assert(MegaMoeBalance::RankWindow(128, 7).bytes == 13888);
    static_assert(MegaMoeBalance::kReadyLineInts * sizeof(int32_t) == 64);
    static_assert(MegaMoeBalance::kBaseOffset == 0 && MegaMoeBalance::kWeight1Offset == 1 &&
                  MegaMoeBalance::kWeight2Offset == 2 && MegaMoeBalance::kPhysicalMap == 3 &&
                  MegaMoeBalance::kReady == 4 && MegaMoeBalance::kHomeExperts == 5 &&
                  MegaMoeBalance::kPhysicalExperts == 6 && MegaMoeBalance::kAicWorkers == 7);
    uint32_t cases = 0;
    for (const auto world : {2U, 4U, 8U, 16U, 32U, 64U, 128U}) {
        assert(MegaMoeBalance::SupportsWorldSize(world));
        for (const auto hidden : {256U, 5120U, 7168U, 131072U})
            for (const auto ffn : {256U, 1536U, 2048U, 131072U})
                for (const auto home : {1U, 32U})
                    for (const auto replicas : {0U, 1U, 32U}) {
                        Check(world, hidden, ffn, home, replicas);
                        ++cases;
                    }
    }
    Check(16, 4096, 2048, 18, 18);
    ++cases;
    Check(128, 3584, 3072, 7, 7);
    ++cases;
    assert(cases == 674);
    std::cout << "PASS balance layout: " << cases << " configurations\n";
}
