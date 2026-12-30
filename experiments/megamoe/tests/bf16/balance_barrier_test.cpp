// Copyright (c) 2026, FlexBal contributors
// CPU interleaving model for the private SHMEM balance barrier. This checks
// protocol ordering, not hardware DMA completion or cache visibility.

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_balance_layout.hpp"

namespace {

class BarrierModel {
public:
    BarrierModel(uint32_t world, uint32_t workers, uint32_t phases, uint32_t initial, bool equality = false)
        : world_(world), workers_(workers), phases_(phases), initial_(initial), equality_(equality),
          completed_(world, 0), states_(world * world, 0), arrivals_(world * world, initial),
          announced_(world * world, 0)
    {
    }

    // One rank/peer pair models the AIV responsible for that peer. Sending
    // and observing are separate events, and different AIVs can be delayed
    // independently. The all-AIV local barrier releases only when all peers
    // have been observed; extra workers with no peers add no dependency.
    bool Step(uint32_t rank, uint32_t peer)
    {
        if (completed_[rank] == phases_) return false;
        const uint32_t target = completed_[rank] + 1U;
        const uint32_t expected = initial_ + target;
        auto& state = states_[rank * world_ + peer];
        if (state == 0) {
            if (peer >= workers_ && states_[rank * world_ + peer - workers_] == 0) return false;
            arrivals_[peer * world_ + rank] = expected;
            announced_[peer * world_ + rank] = target;
            state = 1;
            return true;
        }
        if (state == 2) return false;
        // A lane publishes its entire stride before waiting for its first peer.
        for (uint32_t other = peer % workers_; other < world_; other += workers_)
            if (states_[rank * world_ + other] == 0) return false;
        if (peer >= workers_ && states_[rank * world_ + peer - workers_] != 2) return false;
        const uint32_t observed = arrivals_[rank * world_ + peer];
        const bool reached = equality_ ? observed == expected : MegaMoeBalance::EpochReached(observed, expected);
        if (!reached) return false;
        // Use an unwrapped generation as an independent safety oracle: a
        // stale arrival must never release a waiter, including near wrap.
        assert(announced_[rank * world_ + peer] >= target);
        state = 2;
        for (uint32_t other = 0; other < world_; ++other) {
            if (states_[rank * world_ + other] != 2) return true;
        }
        for (uint32_t other = 0; other < world_; ++other) {
            assert(announced_[rank * world_ + other] >= target);
            states_[rank * world_ + other] = 0;
        }
        completed_[rank] = target;
        return true;
    }

    bool Done() const
    {
        return std::all_of(completed_.begin(), completed_.end(), [&](uint32_t value) { return value == phases_; });
    }

    uint32_t Completed(uint32_t rank) const { return completed_[rank]; }

private:
    uint32_t world_, workers_, phases_, initial_;
    bool equality_;
    std::vector<uint32_t> completed_, states_, arrivals_, announced_;
};

void ReproduceOverwrittenArrival(bool equality, uint32_t initial)
{
    BarrierModel model(2, 2, 5, initial, equality);
    assert(model.Step(0, 0));  // Rank 0 enters phase 1 and observes itself.
    assert(model.Step(0, 0));
    assert(model.Step(0, 1));  // Its peer waiter is delayed after publication.
    assert(model.Step(1, 0));
    assert(model.Step(1, 0));
    assert(model.Step(1, 1));
    assert(model.Step(1, 1));  // Rank 1 completes phase 1.
    assert(model.Completed(0) == 0 && model.Completed(1) == 1);
    assert(model.Step(1, 0));  // Phase 2 overwrites rank 0's unread phase 1.

    for (uint32_t round = 0; round < 32; ++round)
        for (uint32_t rank = 0; rank < 2; ++rank)
            for (uint32_t peer = 0; peer < 2; ++peer) model.Step(rank, peer);
    if (equality) {
        assert(!model.Done());
        assert(model.Completed(0) == 0 && model.Completed(1) == 1);
    } else {
        assert(model.Done());
    }
}

void CheckAsynchronousSchedule(uint32_t world, uint32_t workers, uint32_t initial, uint32_t seed)
{
    // Repeated publication (2 barriers) and reduction (3 barriers), including
    // call boundaries with no intervening payload work, as for empty replicas.
    constexpr uint32_t phases = 13 * (2 + 3);
    BarrierModel model(world, workers, phases, initial);
    std::mt19937 random(seed);
    std::vector<std::pair<uint32_t, uint32_t>> jobs;
    for (uint32_t rank = 0; rank < world; ++rank)
        for (uint32_t peer = 0; peer < world; ++peer) jobs.emplace_back(rank, peer);
    for (uint32_t round = 0; round < phases * (8 + world / workers) && !model.Done(); ++round) {
        // Bursts create a fast rank; the shuffled sweep then provides fairness.
        const uint32_t fast = random() % world;
        for (uint32_t step = 0; step < world * 4; ++step) model.Step(fast, random() % world);
        std::shuffle(jobs.begin(), jobs.end(), random);
        for (const auto& job : jobs) model.Step(job.first, job.second);
    }
    assert(model.Done());
}

}  // namespace

int main()
{
    constexpr uint32_t maximum = std::numeric_limits<uint32_t>::max();
    static_assert(MegaMoeBalance::EpochReached(0U, 0U));
    static_assert(MegaMoeBalance::EpochReached(1U, 0U));
    static_assert(!MegaMoeBalance::EpochReached(0U, 1U));
    static_assert(MegaMoeBalance::EpochReached(0U, maximum));
    static_assert(!MegaMoeBalance::EpochReached(maximum, 0U));
    static_assert(MegaMoeBalance::EpochReached(0x80000000U, 0x7fffffffU));
    static_assert(!MegaMoeBalance::EpochReached(0x7fffffffU, 0x80000000U));

    uint32_t schedules = 0;
    for (const uint32_t initial : {0U, maximum - 1U, 0x7ffffffeU}) {
        ReproduceOverwrittenArrival(true, initial);
        ReproduceOverwrittenArrival(false, initial);
        for (const uint32_t world : {2U, 4U, 8U, 16U, 32U, 64U})
            for (uint32_t seed = 0; seed < 64; ++seed) {
                CheckAsynchronousSchedule(world, world, initial, seed);
                ++schedules;
                if (world >= 16) {
                    CheckAsynchronousSchedule(world, world == 64 ? 32 : 8, initial, seed);
                    ++schedules;
                }
            }
        // The planner uses 32 lanes for 128 peers. Exercise four peers per
        // lane at every epoch boundary without quadrupling the CPU test time.
        for (uint32_t seed = 0; seed < 2; ++seed) {
            CheckAsynchronousSchedule(128, 32, initial, seed);
            ++schedules;
        }
    }
    assert(schedules == 1734);
    std::cout << "PASS balance barrier: overwritten arrival and " << schedules << " asynchronous schedules\n";
}
