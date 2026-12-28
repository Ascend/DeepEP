// Copyright (c) 2026, FlexBal contributors
#pragma once
#include <cstdint>

// Historical EP8 MoonEP placement and its 1.15x home bypass.
// Counts and destinations are int32; the caller bounds the total number of routes.
namespace MegaMoeBalance {
#if defined(__NPU_DEVICE__)
#define MOONEP_INLINE __aicore__ inline
#else
#define MOONEP_INLINE inline
#endif

MOONEP_INLINE int Largest(const int* values, int n)
{
    int result = 0;
    for (int i = 1; i < n; ++i) {
        if (values[i] > values[result]) result = i;
    }
    return result;
}

MOONEP_INLINE bool PlaceMoonEp(const int* counts, int home, int capacity, int* destinations, int* copies)
{
    constexpr int ranks = 8;
    int load[ranks]{};
    int total = 0;
    for (int e = 0; e < ranks * home; ++e) {
        load[e / home] += counts[e];
        total += counts[e];
        copies[e] = -1;
        for (int d = 0; d < ranks; ++d) destinations[e * ranks + d] = (d == e / home) ? counts[e] : 0;
    }
    if (total % ranks != 0) return false;
    const int target = total / ranks;
    if (target > capacity) return false;
    const int peak = load[Largest(load, ranks)];
    if (int64_t(peak) * 1000 <= int64_t(target) * 1150 && peak <= capacity) return true;
    int transfers[ranks][ranks]{};
    for (int d = 0; d < ranks; ++d) load[d] -= target;
    for (int step = 0; step < ranks * ranks; ++step) {
        const int donor = Largest(load, ranks);
        if (load[donor] <= 0) break;
        int receiver = 0;
        for (int d = 1; d < ranks; ++d) {
            if (load[d] < load[receiver]) receiver = d;
        }
        transfers[donor][receiver] = -load[receiver];
        load[donor] += load[receiver];
        load[receiver] = 0;
    }
    for (int owner = 0; owner < ranks; ++owner) {
        int remaining[32];
        for (int j = 0; j < home; ++j) remaining[j] = counts[owner * home + j];
        for (;;) {
            const int d = Largest(transfers[owner], ranks);
            const int wanted = transfers[owner][d];
            if (!wanted) break;
            const int j = Largest(remaining, home);
            const int moved = wanted < remaining[j] ? wanted : remaining[j];
            if (!moved) return false;
            const int e = owner * home + j;
            destinations[e * ranks + owner] -= moved;
            destinations[e * ranks + d] += moved;
            remaining[j] -= moved;
            transfers[owner][d] -= moved;
        }
    }
    for (int d = 0; d < ranks; ++d) {
        int used = 0;
        for (int e = 0; e < ranks * home; ++e) {
            const int rows = destinations[e * ranks + d];
            if (e / home == d || rows == 0) continue;
            if (used >= home) return false;
            int pos = used++;
            // Historical tie break is descending logical expert id.
            while (pos > 0) {
                int previous = copies[d * home + pos - 1];
                if (destinations[previous * ranks + d] > rows) break;
                copies[d * home + pos] = previous;
                --pos;
            }
            copies[d * home + pos] = e;
        }
    }
    return true;
}
#undef MOONEP_INLINE
}  // namespace MegaMoeBalance
