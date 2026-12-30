// Copyright (c) 2026, FlexBal contributors
#include "kernels/mega_moe/common/mega_moe_forward_transport.hpp"
#define __aicore__
#include "kernels/mega_moe/common/mega_moe_route_experts.hpp"
#undef __aicore__
#include <algorithm>
#include <array>
#include <cassert>
#include <numeric>
#include <random>
#include <vector>

namespace {
using MegaMoeImpl::SplitRouteExperts;
using namespace MegaMoeTransport;
constexpr uint32_t kMode = kFlexRouteSplit | kFlexDirectRows | kFlexProduce | kFlexCombine | 31U;
constexpr uint32_t kWorld = 32U, kAivs = 64U;
constexpr uint32_t kTokens = 4096U, kTopK = 8U;
using Counters = std::array<uint32_t, kAivs>;

void CheckLaunch()
{
    constexpr uint32_t core = kFlexProduce | kFlexFix | kFlexCombine | kFlexShared;
    for (auto ep : {8U, 16U, 32U, 64U, 128U}) {
        const auto slots = 2U * 256U / ep;
        const auto bf = FlexForwardCapabilities(ep, slots, kTokens, kTopK, 3584, 1792, 32, 6, false);
        const auto mx = FlexForwardCapabilities(ep, slots, kTokens, kTopK, 3584, 1792, 32, 6, true);
        assert((bf & core) == core && (bf & kFlexDirectRows) && (bf & kFlexFold));
        assert(!(bf & kFlexSaveBatch) && (bf | kFlexSaveBatch) == mx);
        assert(bool(bf & kFlexFold) == FitsFlexFold(ep, slots, kTokens, kTopK, 3584));
        assert(bool(bf & kFlexRouteSplit) == (ep <= 128U));
        assert(bool(bf & kFlexPeerCut) == (ep >= 32 && ep <= 128));
    }
    for (auto ep : {32U, 64U, 128U}) {
        const auto slots = 2U * 384U / ep;
        const auto bf = FlexForwardCapabilities(ep, slots, kTokens, 6, 7168, 2304, 32, 4, false);
        assert((bf & core) == core && (bf & kFlexDirectRows));
        constexpr auto fold = kFlexFold | kFlexFoldCutoff | kFlexFinalPacked | kFlexSharedEarly;
        assert((bf & fold) == fold && (bf & kFlexMetaBatch) && !(bf & kFlexSaveBatch));
        assert(bool(bf & kFlexRouteSplit) == (ep <= 128U));
        assert(FitsFlexFold(ep, slots, kTokens, 6, 7168));
    }
    // Drop just the layout- or queue-dependent bits. An oversize Wave
    // still permits direct GET, GMM and Shared Down scheduling.
    constexpr auto wide = FlexForwardCapabilities(16, 32, 8192, 8, 3584, 1792, 32, 6, false);
    static_assert((wide & core) == core && (wide & kFlexFoldCutoff));
    constexpr auto finalOnly = FlexForwardCapabilities(16, 32, 8192, 10, 3584, 1792, 32, 6, false);
    static_assert((finalOnly & (kFlexFold | kFlexFinalPacked)) == (kFlexFold | kFlexFinalPacked) && !(finalOnly & kFlexFoldCutoff));
    constexpr auto large = FlexForwardCapabilities(16, 32, 4096, 8, 3584, 1024, 32, 8, false);
    static_assert((large & kFlexDirectRows) && !(large & (kFlexCombine | kFlexFold | kFlexDeferQuiet)));
    static_assert(!FlexForwardCapabilities(8, 66, 4096, 8, 3584, 1792, 32, 6, true));
    static_assert(!FlexForwardCapabilities(32, 15, 4096, 8, 3584, 1792, 32, 6, false));
    static_assert(!FlexForwardCapabilities(32, 16, 4096, 8, 3584, 1920, 32, 6, true));
    static_assert(!FlexForwardCapabilities(32, 16, 4096, 8, 3584, 1792, 0, 6, false));
    static_assert(FitsFlexFold(16, 32, kTokens * 2, kTopK, 3584));
    static_assert(!FitsFlexFold(16, 32, 8193, 6, 3584));
    static_assert(!FitsFlexFold(16, 32, 8192, 9, 3584));
    static_assert(FitsFlexFold(16, 32, kTokens, 6, 3584));
    static_assert(FitsFlexFold(16, 32, kTokens, kTopK, 7168));
    static_assert(UseForwardRouteSplit(kMode, kWorld, kAivs, false));
    static_assert(!UseForwardRouteSplit(kMode, kWorld, kAivs, true));
    for (uint32_t bit = 1; bit; bit <<= 1) {
        bool required = bit & (kMode | kDiagInputs | kDiagActivation | kDiagPublish);
        assert(UseForwardRouteSplit(kMode ^ bit, kWorld, kAivs, false) == !required);
    }
    for (uint32_t n : {1U, 8U, 16U, 32U, 48U, 64U, 96U, 128U, 256U}) {
        assert(UseForwardRouteSplit(kMode, n, kAivs, false) == (n <= 128U && (n & (n - 1U)) == 0U));
        assert(UseForwardRouteSplit(kMode, kWorld, n, false) == (n == kAivs));
    }
}

void CheckSharedDown()
{
    constexpr uint32_t workers = 32;
    for (auto groups : {1U, 3U, 16U, 17U, 32U, 35U}) {
        for (auto tiles : {1U, 7U, 14U, 17U, 28U}) {
            std::vector<uint32_t> seen(groups * tiles);
            const uint32_t lanes = workers % groups == 0 ? workers / groups : 0U;
            const bool grouped = lanes && tiles % lanes == 0U;
            const uint32_t columns = grouped ? tiles / lanes : 0U;
            for (uint32_t lane = 0; lane < workers; ++lane) {
                const auto first = grouped ? lane / lanes * tiles + lane % lanes * columns : lane;
                const auto limit = grouped ? first + columns : groups * tiles;
                const auto stride = grouped ? 1U : workers;
                const auto gap = lane % 3U ? SharedDownGapSpan(first, limit, stride) : 0U;
                for (auto j = first; j < first + gap; j += stride) ++seen.at(j);
                for (auto j = first + gap; j < limit; j += stride) ++seen.at(j);
            }
            for (auto n : seen) assert(n == 1U);
        }
    }
}

// Emulate the direct path's stable compact routes and epoch-tagged counts.
// Random sender order makes omissions or duplicate ownership observable.
// AIV1-only input increments both physical counters. Full-AIV input increments
// each counter once. In both cases the output handshake uses all 64 AIVs.
void Replay(uint32_t world, uint32_t slots, const std::vector<int>& ids, uint32_t batch, bool split,
            Counters& counters, std::mt19937& rng)
{
    const uint32_t jobs = split ? kAivs : kAivs / 2;
    const uint32_t experts = world * slots;
    std::vector<uint32_t> counts(experts);
    std::vector<std::vector<uint32_t>> written(experts);
    std::array<uint32_t, kAivs> lanes;
    std::iota(lanes.begin(), lanes.end(), 0U);
    std::shuffle(lanes.begin(), lanes.end(), rng);
    for (auto lane : lanes) {
        if (!split && lane % 2 == 0) continue;
        const auto range = SplitRouteExperts(experts, split ? lane : lane / 2, jobs);
        // Same UB as the paired job, even when the quotient is odd and a
        // range crosses the destination rank boundary.
        assert(range.count <= SplitRouteExperts(experts, lane / 2, kAivs / 2).count);
        assert(range.begin >= 0 && uint32_t(range.begin + range.count) <= experts);
        const uint32_t epoch = ((counters[lane] + 1U) & 127U) | 128U;
        for (int i = 0; i < range.count; ++i) {
            const int expert = range.begin + i;
            assert(!counts[expert]);
            auto& output = written[expert];
            for (uint32_t start = 0; start < ids.size(); start += batch) {
                auto end = std::min<size_t>(start + batch, ids.size());
                for (uint32_t pos = start; pos < end; ++pos)
                    if (ids[pos] == expert) output.push_back(pos);
            }
            assert(output.size() <= kTokens);
            counts[expert] = (epoch << 24U) | uint32_t(output.size());
        }
    }
    // Every expert has exactly one publisher (also zero-count experts)
    // before any rank handshake. Even lanes with no work join both barriers.
    for (auto c : counts) assert(c >> 24U);
    std::shuffle(lanes.begin(), lanes.end(), rng);
    for (auto lane : lanes) {
        if (split) ++counters[lane];
        else if (lane % 2) counters[lane] = ++counters[lane - 1];
    }
    const uint32_t expected = (counters[0] & 127U) | 128U;
    for (auto c : counters) assert(c == counters[0]);
    std::vector<uint32_t> consumed(experts);
    for (uint32_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0) continue;
        auto e = ids[i];
        assert(consumed[e] < written[e].size() && written[e][consumed[e]] == i);
        ++consumed[e];
    }
    for (uint32_t e = 0; e < experts; ++e)
        assert(counts[e] == ((expected << 24U) | consumed[e]));
    for (auto& c : counters) ++c;
}

void CheckRoutes(uint32_t world, uint32_t slots)
{
    std::mt19937 rng(slots);
    Counters counters;
    counters.fill(126);
    std::vector<int> ids(kTokens * kTopK, -1);
    Replay(world, slots, ids, 256U, false, counters, rng);
    for (uint32_t token = 0; token < kTokens; ++token) {
        // One full-capacity expert, partial groups, guest slots, masked IDs.
        ids[token * kTopK] = 0;
        uint32_t first = rng() % (slots * world - 1);
        for (uint32_t i = 1; i < kTopK; ++i)
            if (rng() % 7) ids[token * kTopK + i] = 1 + (first + i) % (slots * world - 1);
    }
    Replay(world, slots, ids, 3328U, true, counters, rng);
    Replay(world, slots, ids, 6144U, false, counters, rng);
    Replay(world, slots, ids, 1024U, true, counters, rng);
    for (auto c : counters) assert(c == 134U);
}
}  // namespace

int main()
{
    CheckLaunch();
    CheckSharedDown();
    for (uint32_t slots : {1U, 3U, 8U, 15U, 16U, 17U}) CheckRoutes(kWorld, slots);
    CheckRoutes(16U, 32U);
    CheckRoutes(8U, 32U);
    CheckRoutes(8U, 64U);
    CheckRoutes(64U, 12U);
    CheckRoutes(128U, 6U);
}
