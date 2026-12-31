// Copyright (c) 2026, Lu Lu
#include <cassert>
#include <cstdint>
#include <type_traits>

#include "kernels/mega_moe/balance/moonep_rank_layout.hpp"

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

int main()
{
    CheckQuotaSlices();
}
