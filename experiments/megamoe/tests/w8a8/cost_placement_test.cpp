// Copyright (c) 2026, FlexBal contributors
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <random>

#include "moonep_cost_placement.hpp"

using namespace MegaMoeBalance;

using Counts = std::array<int32_t, kCostMaxMoves>;

int CheckPlacement(const Counts& counts, int home, int capacity, RankPlacementCost cost)
{
    Counts scratch = counts;
    std::array<PlacementMove, kCostMaxMoves> moves{};
    const int selected = ChoosePlacementMoves(scratch.data(), home, capacity, cost, moves.data());
    if (selected < 0) return selected;

    std::array<std::array<int32_t, kCostRanks>, kCostMaxMoves> alloc{};
    std::array<int32_t, kCostRanks> replicas{};
    for (int expert = 0; expert < kCostRanks * home; ++expert) alloc[expert][expert / home] = counts[expert];
    for (int i = 0; i < selected; ++i) {
        const auto [expert, worker, rows] = moves[i];
        const int owner = expert / home;
        assert(expert >= 0 && expert < kCostRanks * home);
        assert(worker >= 0 && worker < kCostRanks && worker != owner);
        assert(rows > 0 && rows <= alloc[expert][owner] && alloc[expert][worker] == 0);
        alloc[expert][owner] -= rows;
        alloc[expert][worker] = rows;
        assert(++replicas[worker] <= home);
    }
    std::array<int32_t, kCostRanks> loads{};
    for (int expert = 0; expert < kCostRanks * home; ++expert) {
        int32_t sum = 0;
        for (int rank = 0; rank < kCostRanks; ++rank) {
            sum += alloc[expert][rank];
            loads[rank] += alloc[expert][rank];
        }
        assert(sum == counts[expert]);
    }
    assert(*std::max_element(loads.begin(), loads.end()) <= capacity);
    return selected;
}

int main()
{
    static_assert(kCostRanks == 8);
    constexpr RankPlacementCost p1{500, 400000, 140000, 1100000};
    Counts counts{};
    for (int rank = 0; rank < kCostRanks; ++rank) counts[rank * 8] = 32768;
    assert(CheckPlacement(counts, 8, 71168, p1) == 0);
    counts[0] += 7 * 960;
    for (int rank = 1; rank < kCostRanks; ++rank) counts[rank * 8] -= 960;
    assert(CheckPlacement(counts, 8, 71168, p1) == 0);
    assert(CheckPlacement(counts, 8, 32768, p1) == 7);
    assert(CheckPlacement(counts, 8, 32767, p1) < 0);

    counts[0] += 7 * 4500;
    for (int rank = 1; rank < kCostRanks; ++rank) counts[rank * 8] -= 4500;
    assert(CheckPlacement(counts, 8, 71168, p1) == 7);

    const Counts multiple{2420, 124, 650, 720, 856, 912, 1080, 1430};
    assert(CheckPlacement(multiple, 1, 8192, {1000, 480000, 70000, 60000}) == 1);

    const int32_t twin[kCostRanks]{39322, 27000, 39322, 31000, 31000, 31000, 31750, 31750};
    counts = {};
    for (int rank = 0; rank < kCostRanks; ++rank) counts[rank * 8] = twin[rank];
    assert(CheckPlacement(counts, 8, 71168, {533, 189180, 108134, 496463}) == 5);
    assert(CheckPlacement(counts, 8, 71168, {533, 189180, 108134, 496463, 136448}) == 7);

    // Recorded P1 skew. With headroom only two replicas justify their cost.
    const Counts asymmetric{
        8997, 4331, 4332, 4332, 4331, 4334, 4332, 4333,
        3538, 3518, 3541, 3537, 3532, 3512, 3497, 3575,
        3887, 3895, 3907, 3907, 3898, 3891, 3888, 3895,
        4075, 4075, 4075, 4075, 4075, 4075, 4074, 4074,
        4084, 4084, 4084, 4084, 4083, 4083, 4083, 4083,
        4086, 4086, 4085, 4085, 4085, 4085, 4085, 4085,
        4090, 4090, 4090, 4090, 4090, 4090, 4089, 4089,
        4093, 4093, 4092, 4092, 4092, 4092, 4092, 4092};
    constexpr RankPlacementCost calibrated{533, 189180, 108134, 496463, 136448};
    assert(CheckPlacement(asymmetric, 8, 71168, calibrated) == 2);
    assert(CheckPlacement(asymmetric, 8, 32768, calibrated) == 7);

    std::mt19937 rng(1234);
    for (const int home : {1, 7, 8, 16, 32}) {
        for (int sample = 0; sample < 1000; ++sample) {
            for (int expert = 0; expert < kCostRanks * home; ++expert) {
                counts[expert] = (rng() % 9) ? (rng() % 5000) : 0;
            }
            assert(CheckPlacement(counts, home, 160000, p1) >= 0);
        }
    }
    std::cout << "PASS fixed, partial, full, capacity and 5000 placements\n";
}
