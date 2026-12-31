// Copyright (c) 2026, Lu Lu

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#include "kernels/mega_moe/stage/mega_moe_staged_wave_backward.hpp"

using Plan = MegaMoeImpl::StagedBackwardWavePlan<256>;

int main()
{
    std::mt19937 rng(1224);
    for (unsigned test = 0; test < 2048; ++test) {
        const unsigned total = test == 0 ? 65536 : test == 1 ? 32768 : 1 + rng() % 100000;
        for (unsigned lanes : {8U, 16U, 32U, 36U}) {
            std::vector<unsigned> load(lanes);
            std::vector<unsigned char> seen(total);
            unsigned base = 0, tiles = 0;
            for (unsigned e = 0; e < 16; ++e) {
                unsigned m = e == 15 ? total - base : rng() % (total - base + 1);
                if (test < 2) m = total / 16;
                if (!m) continue;
                const unsigned nt = (m + 255) / 256;
                Plan plan(m, 1792, 32, rng() % m, tiles, 1 + rng() % nt);
                std::vector<unsigned> ready(nt);
                for (unsigned w = 0; w < lanes; ++w) {
                    unsigned prev = 0;
                    const unsigned lane = (lanes % 8U == 0U) ? (w ^ 4U) : (w + 4U) % lanes;
                    plan.ForEachDyStripe(base, lane, lanes, [&](unsigned row, unsigned first, unsigned count) {
                        assert(count && count <= 128 && first + count <= m && first >= row && first + count <= row + 256);
                        const unsigned ordinal = plan.VisitOrdinal(row / 256);
                        assert(ordinal >= prev && (plan.pivot + plan.TileOffset(ordinal)) % nt == row / 256);
                        prev = ordinal;
                        for (unsigned i = 0; i < count; ++i) assert(!seen[base + first + i]++);
                        ready[row / 256] += count;
                        load[w] += count;
                    });
                }
                for (unsigned t = 0; t < nt; ++t) assert(ready[t] == std::min(256U, m - t * 256));
                base += m;
                tiles += nt;
            }
            assert(std::count(seen.begin(), seen.end(), 1) == total);
            const auto bounds = std::minmax_element(load.begin(), load.end());
            assert(*bounds.second - *bounds.first <= 128);
            if (test < 2 && total % (lanes * 128U) == 0U) {
                assert(*bounds.first == total / lanes && *bounds.second == total / lanes);
                std::printf("rows=%u lanes=%u min=%u max=%u\n", total, lanes, *bounds.first, *bounds.second);
            }
        }
    }
}
