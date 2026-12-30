// Copyright (c) 2026, FlexBal contributors
#pragma once
#include <cstdint>

// EP32 experimental placement. All ranks use the same integer tie breaks.
// Each worker builds a candidate privately. Failure leaves the incumbent intact.
namespace MegaMoeBalance {
#ifdef __NPU_DEVICE__
#define OC_INLINE __aicore__ inline
#else
#define OC_INLINE inline
#endif
namespace OwnerCost {
constexpr int Ranks = 32, Home = 8, Experts = Ranks * Home, Avg = 4096 * 8;
struct Candidate {
    int count = 0;
    int expert[Ranks], receiver[Ranks], rows[Ranks];
};
struct Cost {
    int peak = 0, cross = 0, replicas = 0, waste = 0;
    OC_INLINE int64_t Key() const {
        return (((int64_t(peak) * 8193 + cross) * 8193 + replicas) << 22) + waste;
    }
};
OC_INLINE int Max(int x, int y) { return x > y ? x : y; }
OC_INLINE int Min(int x, int y) { return x < y ? x : y; }
OC_INLINE int Jitter(int seed, int o, int d, int n) {
    if (seed % 4 == 0) return 0;
    uint32_t x = uint32_t((seed * 32 + o) * 32 + d) * 65537U + uint32_t(n);
    x = (x ^ (x >> 16)) * 0x7feb352dU;
    x = (x ^ (x >> 15)) * 0x846ca68bU;
    return (x ^ (x >> 16)) & 1023U;
}

// The matrix is already in UB, in destination-major order. Keep the scalar
// scratch bounded by the EP32 geometry instead of materializing 32 matrices.
template<class Matrix>
OC_INLINE int64_t Trial(Matrix& a, int seed, int capacity, Candidate& out) {
    constexpr int64_t invalid = INT64_MAX;
    int avail[Experts] = {}, load[Ranks] = {}, sent[Ranks] = {}, recv[Ranks] = {};
    uint32_t used[Experts] = {};
    int lo = 0, hi = 0, total = 0;
    Cost base, next;
    for (int d = 0; d < Ranks; ++d) {
        int destination = 0;
        for (int e = 0; e < Experts; ++e) {
            int v = a.GetValue(d * Experts + e);
            if (v < 0 || v > 131072) return invalid;
            if (!v) continue;
            avail[e] += v;
            destination += v;
            base.waste += (-v) & 255;
            if (d != e / Home) {
                base.peak = Max(base.peak, ++sent[e / Home]);
                ++base.replicas;
                base.cross += (e / Home / 8 != d / 8);
            }
        }
        if (destination > capacity) return invalid;
        total += destination;
        lo = Min(lo, destination - Avg);
        hi = Max(hi, destination - Avg);
    }
    if (total != Ranks * Avg || !base.peak || lo < -256 || hi > 256) return invalid;
    for (int r = 0; r < Ranks; ++r) {
        sent[r] = 0;
        load[r] = -Avg;
        for (int e = r * Home; e < (r + 1) * Home; ++e) load[r] += avail[e];
    }
    const int fan = 2 + (seed >= 16);
    out.count = 0;
    for (int step = 0; step <= Ranks; ++step) {
        bool done = true;
        int room = -1, second = -1, biggest = -1;
        for (int j = 0; j < Ranks; ++j) {
            int q = hi - load[j];
            if (q > room) { second = room; room = q; biggest = j; }
            else second = Max(second, q);
            if (load[j] < lo || load[j] > hi) done = false;
        }
        if (done) {
            for (int e = 0; e < Experts; ++e) next.waste += (-avail[e]) & 255;
            return next.Key() < base.Key() ? next.Key() : invalid;
        }
        if (step == Ranks || step >= base.replicas) return invalid;
        int best = -1, id = -1, target = -1, amount = 0;
        for (int o = 0; o < Ranks; ++o) {
            int x = load[o];
            if (x <= 0 || sent[o] >= fan) continue;
            int large = 0;
            for (int i = 0; i < Home; ++i) large = Max(large, avail[o * Home + i]);
            for (int d = 0; d < Ranks; ++d) {
                int y = load[d];
                if ((x <= hi && y >= lo) || y >= 0 || recv[d] >= Home) continue;
                int close = (2 * lo <= x+y && x+y <= 2 * hi) ? (x-y)/2 : Min(x,-y);
                int n = Min(Min(large, x-lo), Min(hi-y, close));
                if (n <= 0) continue;
                bool du = x-n <= hi, dv = y+n >= lo;
                if (!du && sent[o] == fan-2 && x-n-hi > (biggest == d ? second : room)) continue;
                if ((!du && sent[o]+1 >= fan) || (!dv && recv[d] == Home-1)) continue;
                int priority = 2600 * (int(du && x > hi) + int(dv && y < lo)) + 3600 * n / Avg +
                    (seed%4)*650*(o/8 == d/8) + (seed/4%4+1)*Min(1000, Max(0,x-hi)*1000/22938) +
                    Jitter(seed,o,d,n);
                if (priority <= best) continue;
                int chosen = -1;
                for (int e = o*Home; e < (o+1)*Home; ++e) {
                    if (avail[e] >= n && !(used[e] & (1U << d)) &&
                        (chosen < 0 || avail[e] < avail[chosen])) chosen = e;
                }
                if (chosen < 0) continue;
                id = chosen; target = d; amount = n; best = priority;
            }
        }
        if (id < 0) return invalid;
        int owner = id / Home;
        avail[id] -= amount;
        load[owner] -= amount;
        load[target] += amount;
        ++recv[target];
        used[id] |= 1U << target;
        out.expert[step] = id;
        out.receiver[step] = target;
        out.rows[step] = amount;
        ++out.count;
        ++next.replicas;
        next.peak = Max(next.peak, ++sent[owner]);
        next.cross += owner/8 != target/8;
        next.waste += (-amount) & 255;
    }
    return invalid;
}
}  // namespace OwnerCost
#undef OC_INLINE
}  // namespace MegaMoeBalance
