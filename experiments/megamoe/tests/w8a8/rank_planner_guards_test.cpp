// Copyright (c) 2026, FlexBal contributors
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <type_traits>

#include "kernels/mega_moe/common/moonep_placement.hpp"
#include "kernels/mega_moe/common/moonep_placement_v4.hpp"
#include "kernels/mega_moe/common/moonep_rank_layout.hpp"

using namespace MegaMoeBalance;

// Both planner ABIs reserve an EP8 histogram for the maximum home count.
// Only protocol 6 has an admission line and the extra admission timestamps.
#ifdef DEEPEP_MEGAMOE_W8A8_FLEXBAL
static_assert(!std::is_constructible_v<RankWorkspace, int>);
constexpr RankWorkspace ep8 = {32, 8};
static_assert(kRankMarkCount == 31 && HIST_BEGIN == 1);
static_assert(sizeof(RankWindow) == 12 && RankWindow(8, 4).bytes == 3584);
static_assert(RankWindow(4, 3).bytes == 2368);
#else
constexpr RankWorkspace ep8(32);
static_assert(kRankMarkCount == 45 && HIST_BEGIN == 15);
static_assert(sizeof(RankWindow) == 16 && RankWindow(8, 4).bytes == 3648);
static_assert(RankWindow(4, 3).admission == 2368 && RankWindow(4, 3).bytes == 2432);
#endif
static_assert(ep8.prefix == 256 && ep8.size == ep8.status + 8);

static void CheckQuotaSlices()
{
    // In EP4/E12, all 28 spare workers can run. A positive sentinel in
    // two destinations of any padding column would divide by a zero sum.
    constexpr int logical = 12, stride = RankExpertStride(4, 3);
    static_assert(stride == 16);
    for (int worker = 0; worker < 28; ++worker) {
        const auto slice = SourceQuotaSlice(logical, 28, worker);
        assert(slice.count == (worker < logical ? 1 : 0));
    }
    for (int world = 2; world < int(kRankBlocks); ++world) {
        for (int home = 1; home <= 128; ++home) {
            const int experts = world * home;
            for (int workers = 1; workers <= int(kRankBlocks) - world; ++workers) {
                int next = 0;
                for (int lane = 0; lane < workers; ++lane) {
                    const auto slice = SourceQuotaSlice(experts, workers, lane);
                    assert(slice.first == next && slice.count >= 0);
                    next += slice.count;
                    assert(next <= experts);
                }
                assert(next == experts);
            }
        }
    }
}

static void CheckFallback(const int32_t* counts, int home, int seq, int topk, int capacity)
{
    constexpr int world = 8;
    const int experts = world * home;
    V4StepTimeConfig cfg;
    cfg.seq = seq;
    cfg.topk = topk;
    V4EvalCtx ctx;
    InitV4Ctx(ctx, world, home, home, capacity, cfg);
    int32_t dest[kV4MaxExperts * world]{};
    for (int e = 0; e < experts; ++e) dest[e * world + e / home] = counts[e];
    const bool identity = RepairCapacityV4(ctx, dest);
    BuildAcyclicPairSpreadStartV4(ctx, counts, cfg.tileRows, dest);
    const bool spread = RepairCapacityV4(ctx, dest);
    bool done[kV4NumStarts];
    assert(!InitV4Groups(identity, spread, done));
    assert(done[0] && done[1]);

    // EP8's host MoonEP implementation mirrors the ordinary rank solver.
    // Check both conservation and slot capacity regardless of old contents.
    for (int poison : {0, -256, 1}) {
        for (int& value : dest) value = poison;
        int copies[kV4MaxExperts];
        assert(PlaceMoonEp(counts, home, capacity, dest, copies));
        int loads[world]{};
        for (int e = 0; e < experts; ++e) {
            int total = 0;
            for (int d = 0; d < world; ++d) {
                const int rows = dest[e * world + d];
                assert(rows >= 0);
                if (rows && d != e / home) {
                    int listed = 0;
                    for (int i = 0; i < home; ++i) listed += copies[d * home + i] == e;
                    assert(listed == 1);
                }
                loads[d] += rows;
                total += rows;
            }
            assert(total == counts[e]);
        }
        for (int load : loads) assert(load == seq * topk && load <= capacity);
    }
}

int main()
{
    CheckQuotaSlices();
    for (int mask = 0; mask < 4; ++mask) {
        bool done[kV4NumStarts];
        assert(InitV4Groups(mask & 1, mask >> 1, done) == (mask != 0));
        assert(done[0] == !(mask & 1) && done[1] == !(mask & 2));
    }
    const int32_t tiny[8] = {257, 257, 254, 256, 256, 256, 256, 256};
    CheckFallback(tiny, 1, 256, 1, 256);
    const int32_t topOne[8] = {4872, 4872, 4872, 4872, 4872, 4872, 1768, 1768};
    CheckFallback(topOne, 1, 4096, 1, 4864);
    int32_t topEight[64];
    for (int e = 0; e < 64; ++e) topEight[e] = e < 16 ? 5120 : (e < 56 ? 4352 : 768);
    CheckFallback(topEight, 8, 4096, 8, 32768);
}
