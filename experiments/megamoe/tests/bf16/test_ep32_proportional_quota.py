# Copyright (c) 2026, FlexBal contributors
"""Execute the real legacy and EP32 SIMT quota function bodies with host lanes."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_ep32_quota_device_body_matches_legacy_boundaries(tmp_path):
    cc = shutil.which("g++") or shutil.which("clang++")
    if cc is None:
        pytest.skip("C++17 compiler is required")
    root = Path(__file__).resolve().parents[2]
    source = (root / "csrc/kernels/mega_moe/moonep_rank.cpp").read_text()
    simt = source[source.index("// EP32, eight experts per owner.") : source.index("// Locality-aware source quota:")]
    executable = tmp_path / "quota"
    test = tmp_path / "quota.cpp"
    test.write_text(
        r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#define __simt_vf__
#define __launch_bounds__(n)
#define __gm__
#define __ubuf__
thread_local struct Lane { uint32_t x; } threadIdx;
class Barrier {
    std::mutex mutex;
    std::condition_variable cv;
    int arrivals = 0, epoch = 0;
public:
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        const int start = epoch;
        if (++arrivals == 256) {
            arrivals = 0;
            ++epoch;
            cv.notify_all();
        } else {
            cv.wait(lock, [&] { return epoch != start; });
        }
    }
};
Barrier barrier;
void asc_syncthreads() { barrier.wait(); }
"""
        + simt
        + r"""
int main()
{
    constexpr int ranks = 32, home = 8, E = ranks * home;
    std::array<int32_t, E * ranks> sources{}, alloc{}, expected{}, actual{};
    std::array<int32_t, home * (6 * ranks + 1) + 2> scratch{};
    const int firsts[] = {0, 8, 120, 248};
    const int localRanks[] = {0, 1, 15, 31};
    auto runLegacy = [&](int first, int rank) {
        expected.fill(-99);
        for (int thread = 0; thread < home; ++thread) {
            threadIdx.x = thread;
            BuildSourceQuotaBoundaries<ranks>(sources.data(), alloc.data(), expected.data(), E, first, home, rank, ranks);
        }
    };
    for (int fixture = 0; fixture < 4; ++fixture) {
        const int first = firsts[fixture];
        for (int rank = 0; rank < ranks; ++rank) {
            for (int e = 0; e < home; ++e) {
                // Empty, tied/sparse, very skewed, and products above int32.
                const int rows = e == 0 ? 0 : e == 1 ? 64 : e == 2 ? (rank == 9 ? 50000 : 0) :
                    e == 3 ? (rank % 3 ? 0 : 71) : e >= 6 ? 65536 : 100 + (rank * 173 + e * 31 + fixture) % 801;
                sources[rank * E + first + e] = rows;
            }
        }
        for (int e = 0; e < home; ++e) {
            int total = 0;
            for (int rank = 0; rank < ranks; ++rank) total += sources[rank * E + first + e];
            std::vector<int> destinations;
            for (int rank = 0; rank < ranks; ++rank) {
                if ((rank + fixture) % (e == 2 ? 4 : e == 3 ? 7 : 3) == 0) destinations.push_back(rank);
            }
            if (e == 1) destinations = {16};  // Unsplit must leave the old boundaries untouched.
            if (e >= 6) { destinations.clear(); for (int r = 0; r < ranks; ++r) destinations.push_back(r); }
            const int n = destinations.size();
            for (int i = 0; i < n; ++i) {
                alloc[destinations[i] * E + first + e] = total / n + (i < total % n);
            }
        }
        runLegacy(first, localRanks[fixture]);
        actual.fill(-99);
        scratch.fill(-123);
        std::vector<std::thread> lanes;
        for (int lane = 0; lane < home * ranks; ++lane) {
            lanes.emplace_back([&, lane] {
                threadIdx.x = lane;
                BuildEp32ProportionalBoundaries(sources.data(), alloc.data(), actual.data(), scratch.data() + 1,
                                                    first, localRanks[fixture]);
            });
        }
        for (auto& t : lanes) t.join();
        assert(actual == expected);
        assert(scratch.front() == -123 && scratch.back() == -123);
    }
    // Owner batches are exactly-once with or without spare mapping lanes.
    for (int workers : {8, 16, 28, 32, 40, 48, 56}) {
        std::array<int, ranks> writes{};
        const int laneBegin = workers > ranks ? ranks : 0;
        for (int lane = laneBegin; lane < workers; ++lane) {
            for (int owner = lane - laneBegin; owner < ranks; owner += workers - laneBegin) ++writes[owner];
        }
        assert(std::all_of(writes.begin(), writes.end(), [](int n) { return n == 1; }));
    }
}
"""
    )
    subprocess.run([cc, "-std=c++17", "-O2", "-pthread", str(test), "-o", str(executable)], check=True, timeout=90)
    subprocess.run([str(executable)], check=True, timeout=90)
