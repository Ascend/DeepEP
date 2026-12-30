// Copyright (c) 2026, FlexBal contributors
#pragma once

#include "mega_moe_balance_layout.hpp"

namespace MegaMoeBalance {

// The calibrated policy is EP8-only. Never size its device scratch for generic EP128.
constexpr int kCostRanks = kMoonEpWorld;
constexpr int kCostMaxMoves = kCostRanks * kMaxHomeExperts;

struct RankPlacementCost {
    int32_t rowNs;
    int32_t ownerReplicaNs;
    int32_t workerReplicaNs;
    int32_t activeNs;
    int32_t uncertaintyNs = 0;
};

struct PlacementMove {
    int32_t expert;
    int32_t worker;
    int32_t rows;
};

#if defined(__NPU_DEVICE__)
#define COST_INLINE __aicore__ inline
#else
#define COST_INLINE inline
#endif

COST_INLINE int64_t CostAlignedRows(int32_t rows)
{
    return (int64_t(rows) + 63) & ~int64_t(63);
}

COST_INLINE int64_t PlacementTime(const int32_t* loads, const int64_t* padded, const int32_t* sends,
                                  const int32_t* accepts, int32_t capacity, RankPlacementCost cost,
                                  bool active)
{
    int64_t completion = 0;
    for (int r = 0; r < kCostRanks; ++r) {
        if (loads[r] > capacity) return -1;
        const int64_t time = padded[r] * cost.rowNs + int64_t(sends[r]) * cost.ownerReplicaNs +
                             int64_t(accepts[r]) * cost.workerReplicaNs;
        if (time > completion) completion = time;
    }
    return completion + (active ? cost.activeNs : 0);
}

// Search nested candidate placements between fixed home and balanced loads.
// Each move transfers one expert segment into a fresh replica slot. Counts is
// scratch owned by the caller. A negative result leaves admission to MoonEP.
COST_INLINE int32_t ChoosePlacementMoves(int32_t* counts, int32_t home, int32_t capacity,
                                         RankPlacementCost cost, PlacementMove* moves)
{
    if (home < 1 || home > int32_t(kMaxHomeExperts)) return -1;
    int32_t loads[kCostRanks]{};
    int64_t padded[kCostRanks]{};
    int32_t sends[kCostRanks]{};
    int32_t accepts[kCostRanks]{};
    int64_t total = 0;
    for (int rank = 0; rank < kCostRanks; ++rank) {
        for (int slot = 0; slot < home; ++slot) {
            const int32_t rows = counts[rank * home + slot];
            loads[rank] += rows;
            padded[rank] += CostAlignedRows(rows);
        }
        total += loads[rank];
    }
    const int32_t target = (total + kCostRanks - 1) / kCostRanks;
    if (target > capacity) return -1;
    int64_t bestTime = PlacementTime(loads, padded, sends, accepts, capacity, cost, false);
    int32_t best = bestTime >= 0 ? 0 : -1;
    int64_t balancedTime = bestTime;
    int32_t balanced = best;

    for (int i = 0; i < kCostRanks * home; ++i) {
        int owner = 0;
        int worker = -1;
        for (int r = 0; r < kCostRanks; ++r) {
            if (loads[r] > loads[owner]) owner = r;
            if (loads[r] < target && accepts[r] < home && (worker < 0 || loads[r] < loads[worker])) worker = r;
        }
        if (worker < 0 || loads[owner] <= target) break;

        int expert = owner * home;
        for (int e = expert + 1; e < (owner + 1) * home; ++e) {
            if (counts[e] > counts[expert]) expert = e;
        }
        const int32_t previous = counts[expert];
        int32_t rows = loads[owner] - target;
        const int32_t room = target - loads[worker];
        if (rows > room) rows = room;
        if (rows > previous) rows = previous;
        if (rows <= 0) break;

        counts[expert] -= rows;
        loads[owner] -= rows;
        loads[worker] += rows;
        padded[owner] += CostAlignedRows(previous - rows) - CostAlignedRows(previous);
        padded[worker] += CostAlignedRows(rows);
        ++sends[owner];
        ++accepts[worker];
        moves[i] = {expert, worker, rows};

        const int64_t time = PlacementTime(loads, padded, sends, accepts, capacity, cost, true);
        if (time >= 0) {
            balancedTime = time;
            balanced = i + 1;
            if (bestTime < 0 || time < bestTime) {
                bestTime = time;
                best = i + 1;
            }
        }
    }
    // Once the replica path is profitable, retain the most balanced plan
    // when the expected benefit of stopping earlier is below model resolution.
    if (cost.uncertaintyNs > 0 && best > 0 && balancedTime - bestTime <= cost.uncertaintyNs) return balanced;
    return best;
}

#undef COST_INLINE
}  // namespace MegaMoeBalance
