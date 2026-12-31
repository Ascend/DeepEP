// Copyright (c) 2026, Lu Lu
// Check the actual fixed-proxy send, drain and gather helpers on the CPU.
#include "common/mega_moe_dense_x_relay.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <random>
#include <vector>

namespace {
constexpr uint32_t kRanks = 64, kWidth = 8, kWorkers = 32, kRows = 8192, kRowBytes = 3072;
constexpr uint64_t kPlane = uint64_t(kRows) * kRowBytes, kBase = 512;

struct IO {
    uint32_t sender, worker;
    std::array<int, kRanks> pending{};
    uint32_t sends = 0;
    void SendSpan(uint32_t peer, uint64_t to, uint64_t from, uint32_t bytes)
    {
        assert(peer < kRanks && peer / kWidth != sender / kWidth && peer % kWidth == sender % kWidth);
        assert(!pending[peer] && bytes == kPlane / kWorkers && from == worker * bytes);
        assert(to == kBase + sender / kWidth * kPlane + from);
        pending[peer] = 1;
        ++sends;
    }
    void Finish(uint32_t peer)
    {
        assert(peer < kRanks && pending[peer] == 1);
        pending[peer] = 0;
    }
};
}  // namespace

int main()
{
    assert(!DenseXRelay::MakeLayout(0, 0, 1, 0).Remote(1));
    for (uint32_t s = 0; s < kRanks; ++s) {
        auto layout = DenseXRelay::MakeLayout(kBase, s, kRanks, kWidth);
        for (uint32_t lane = 0; lane < kWorkers; ++lane) {
            IO io{s, lane};
            DenseXRelay::Post(layout, io, s, lane, kWorkers, kRows, kRowBytes);
            assert(io.sends == kRanks / kWidth - 1);
            DenseXRelay::Drain(layout, io);
            for (int q : io.pending) assert(!q);
        }
    }
    std::mt19937 rng(20261224);
    for (int sample = 0; sample < 1100; ++sample) {
        std::vector<uint32_t> ids(sample % 257);
        uint32_t token = 0, covered = 0, queued = 0;
        for (auto& id : ids) id = (token += rng() % 3);
        if (sample % 3 == 0) std::shuffle(ids.begin(), ids.end(), rng);
        DenseXRelay::GatherRuns(ids.size(), [&](uint32_t i) { return ids.at(i); },
            [&](uint32_t out, uint32_t in, uint32_t length, bool submit) {
                assert(length && covered == out);
                for (uint32_t j = 0; j < length; ++j) {
                    assert(ids.at(covered) == in + j);
                    ++covered;
                }
                ++queued;
                assert(submit == (queued == 32 || covered == ids.size()));
                if (submit) queued = 0;
            });
        assert(covered == ids.size() && queued == 0);
    }
    std::cout << "EP64 fixed proxy: 2048 worker schedules and 1100 gather cases passed\n";
}
