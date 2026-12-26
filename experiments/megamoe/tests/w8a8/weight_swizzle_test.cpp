#define MEGA_MOE_HOST_TEST
#include "common/mega_moe_weight_swizzle.hpp"
#include <cassert>
#include <vector>
#include <iostream>

int main()
{
    uint64_t cases = 0;
    for (uint32_t ms = 1; ms <= 65; ++ms) {
        for (uint32_t ns = 1; ns <= 65; ++ns) {
            std::vector<int> seen(ms * ns, 0);
            for (uint32_t core = 0; core < 32; ++core) {
                for (uint32_t job = core; job < ms * ns; job += 32) {
                    auto c = MegaMoeTrainW8A8::SwizzleWeightTile(job, ms, ns);
                    assert(c.m < ms && c.n < ns);
                    // Lock down the traversal order as well as unique ownership.
                    const uint32_t start = c.m - c.m % 4;
                    if (start + 4 <= ms) {
                        assert(job == start * ns + 4 * c.n + c.m % 4);
                    } else {
                        assert(job == c.m * ns + c.n);
                    }
                    ++seen[c.m * ns + c.n];
                }
            }
            for (int visits : seen) assert(visits == 1);
            ++cases;
        }
    }
    std::cout << "PASS " << cases << " complete tile-ownership grids\n";
}
