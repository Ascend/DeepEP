// Copyright (c) 2026, FlexBal contributors
#include "kernels/mega_moe/common/mega_moe_forward_gmm2.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <random>
#include <set>
#include <vector>

using namespace MegaMoeImpl;
using namespace MegaMoeTransport;
namespace {
struct Range { uint32_t first, end; };

// With no scratch ring, Dispatch and guest W1/W2 publication can all
// progress before the first blocking Combine. Construct a topological
// order for every lane independently, even if ready probes disagree:
//   G1[k] = 4k, Activation[k] = 4k+1, G2[k] = 4(k+depth) +/- 1.
// Thus every stripe producer of Activation[k] precedes every G2 consumer,
// including cross-lane waits. Every G2 can publish before final Combine.
template <class Visit>
void Order(uint32_t depth, const std::vector<Range>& waves, uint32_t mask, Visit visit)
{
    ForwardGmm2Queue<Range> q{depth};
    uint32_t issued = 0, next = 0;
    int previous = -1;
    bool early = false;
    auto finish = [&](uint32_t index, const Range& r) {
        assert(index == next++ && index < waves.size());
        assert(r.first == waves[index].first && r.end == waves[index].end);
        int stage = 4 * int(index + depth) + (early ? -1 : 1);
        assert(previous < stage && 4 * int(index) + 1 < stage);
        previous = stage;
        visit(r, 14U);
    };
    for (const auto& r : waves) {
        early = issued >= depth && (mask & (1U << (issued % 32)));
        if (early) finish(issued - depth, q.pending);
        assert(previous < int(4 * issued));
        previous = int(4 * issued);
        visit(r, 7U);
        q.Advance(issued, r, early, finish);
        ++issued;
    }
    early = false;
    q.Drain(issued, finish);
    assert(next == issued && previous < int(4 * (issued + depth)));
    if (issued) assert(q.last.first == waves.back().first && q.last.end == waves.back().end);
}

// Reconstruct the swizzled stripe owners across expert cuts. Check the
// complete activation and Combine row counters, including partial 128s,
// independently of AIV1's original six-group Dispatch cuts.
void Replay(const std::vector<uint32_t>& counts, uint32_t depth, uint32_t seed)
{
    struct Group { uint32_t expert, rows, activation = 0, combine = 0; };
    std::vector<Group> groups;
    std::set<uint32_t> lines;
    uint32_t offset = 0;
    for (uint32_t e = 0; e < counts.size(); ++e) {
        for (uint32_t row = 0; row < counts[e]; row += 256) {
            assert(lines.insert((offset + row) / 256 + e).second);
            groups.push_back({e, std::min(256U, counts[e] - row)});
        }
        offset += counts[e];
    }
    std::vector<Range> waves;
    const uint32_t n = groups.size();
    for (uint32_t i = 0; i < n;) {
        uint32_t end = std::min(n, i + (n - i <= 6 ? 3U : 6U));
        waves.push_back({i, end});
        i = end;
    }
    std::mt19937 rng(seed);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        Order(depth, waves, rng(), [&](const Range& r, uint32_t stripes) {
            for (uint32_t i = r.first; i < r.end;) {
                uint32_t j = i + 1;
                while (j < r.end && groups[j].expert == groups[i].expert) ++j;
                for (uint32_t t = (lane - i * stripes) % 32; t < (j - i) * stripes; t += 32) {
                    uint32_t base = t / (3 * stripes) * 3;
                    auto& group = groups[i + base + (t - base * stripes) % std::min(3U, j - i - base)];
                    if (stripes == 7) group.activation += (group.rows + 127) / 128;
                    else ++group.combine;
                }
                i = j;
            }
        });
    }
    for (auto g : groups) {
        assert(g.activation == 7 * ((g.rows + 127) / 128));
        assert(g.combine == 14);
    }
}
}  // namespace

int main()
{
    constexpr uint32_t enabled = 31U | kFlexDirectRows | kFlexProduce | kFlexCombine | kFlexGmm2Lag2;
    static_assert(ForwardGmm2Depth(enabled, 0U, true) == 2U);
    static_assert(ForwardGmm2Depth(enabled, 0U, false) == 1U);
    for (uint32_t slot : {1U, 2U, 3U, 8U}) assert(ForwardGmm2Depth(enabled, slot, true) == 1U);
    for (uint32_t bit = 1; bit; bit <<= 1) {
        if ((enabled | kDiagInputs | kDiagActivation | kDiagPublish) & bit)
            assert(ForwardGmm2Depth(enabled ^ bit, 0U, true) == 1U);
    }

    std::mt19937 rng(1216);
    for (uint32_t depth : {1U, 2U}) {
        std::vector<Range> waves;
        for (uint32_t n = 0; n <= 12; ++n) {
            for (uint32_t mask = 0; mask < (1U << n); ++mask)
                Order(depth, waves, mask, [](Range, uint32_t) {});
            waves.push_back({n, n + 1});
        }
        for (uint32_t n = 0; n <= 72; ++n) Replay({256U * n}, depth, rng());
        Replay({0, 1, 128, 129, 255, 256, 257, 0, 2049, 513, 0, 32767}, depth, rng());
        for (uint32_t i = 0; i < 256; ++i) {
            std::vector<uint32_t> rows(16);
            for (auto& count : rows) count = (rng() % 4) ? 1U + rng() % 6000 : 0U;
            Replay(rows, depth, rng());
        }
    }
}
