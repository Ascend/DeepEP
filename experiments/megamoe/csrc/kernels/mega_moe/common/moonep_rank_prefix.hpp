// Rank-prefix solver from unknown_ai/MoonEP at 9a2060026b5b37b77e0dfac9295e9408b74889bf.
// See ../moonep_rank.LICENSE. Only the fixed EP8 scratch bound is specialized.
#pragma once
#include <cstdint>

// Shared by the pinned upstream patch, host audit and AscendC CA harness.
// Accessors provide GetValue/SetValue so the same algorithm uses UB on device.
#ifndef MOONEP_PREFIX_INLINE
#define MOONEP_PREFIX_INLINE inline
#endif
namespace MoonEPRankPrefix {
constexpr int MaxRanks = 8;  // MegaMoE's online rank planner is EP8.

// One common magnitude order interleaves the two signs. Zero entries in each
// prefix make this equivalent to sorting supply and demand independently.
struct Order {
    int32_t rank[MaxRanks], position[MaxRanks];
};
template<class Balance>
MOONEP_PREFIX_INLINE bool Before(Balance balance, int a, int b) {
    const int av=balance.GetValue(a), bv=balance.GetValue(b);
    const int aa=av<0?-av:av, bb=bv<0?-bv:bv;
    return aa>bb || (aa==bb && a<b);
}
template<class Balance,class IntPtr>
MOONEP_PREFIX_INLINE void Sift(Balance balance, IntPtr order, int root, int size) {
    while (2*root+1<size) {
        int child=2*root+1;
        if(child+1<size && Before(balance,order[child],order[child+1]))++child;
        if(!Before(balance,order[root],order[child]))break;
        const int saved=order[root];order[root]=order[child];order[child]=saved;
        root=child;
    }
}
template<class Balance,class IntPtr,class RankOrder>
MOONEP_PREFIX_INLINE void Prefixes(Balance balance, int ranks, IntPtr supply,
                                  IntPtr demand, RankOrder& order) {
    for(int i=0;i<ranks;++i)order.rank[i]=i;
    // In-place heapsort: O(R log R), no recursion or temporary rank arrays.
    for(int i=ranks/2-1;i>=0;--i)Sift(balance,order.rank,i,ranks);
    for(int end=ranks-1;end>0;--end) {
        const int saved=order.rank[0];order.rank[0]=order.rank[end];order.rank[end]=saved;
        Sift(balance,order.rank,0,end);
    }
    supply[0] = demand[0] = 0;
    for (int i = 0; i < ranks; ++i) {
        const int r=order.rank[i], v=balance.GetValue(r);
        order.position[r]=i;
        supply[i + 1] = supply[i] + (v > 0 ? v : 0);
        demand[i + 1] = demand[i] + (v < 0 ? -v : 0);
    }
}

template<class IntPtr>
MOONEP_PREFIX_INLINE int UpperEnd(IntPtr prefix, int ranks, int value) {
    int lo = 0, hi = ranks;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (prefix[mid + 1] <= value) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Direct endpoint formula for the per-deficit chain. It never forwards an
// imported expert: returned source always sends its own home experts.
template<class IntPtr,class RankOrder>
MOONEP_PREFIX_INLINE int Incoming(IntPtr supply, IntPtr demand,
                                  int ranks, int targetRank, int& amount, const RankOrder& order) {
    const int target=order.position[targetRank];
    amount = 0;
    if (demand[target + 1] > demand[target]) {
        amount = demand[target + 1] - demand[target];
        return order.rank[UpperEnd(supply, ranks, demand[target])];
    }
    if (supply[target + 1] == supply[target]) return -1;
    const int boundary = supply[target + 1];
    const int receiver = UpperEnd(demand, ranks, boundary);
    if (receiver == ranks || boundary == demand[receiver]) return -1;
    amount = demand[receiver + 1] - boundary;
    return order.rank[UpperEnd(supply, ranks, boundary)];
}

template<class Quota,class IntPtr,class RankOrder>
MOONEP_PREFIX_INLINE void Quotas(IntPtr supply, IntPtr demand,
                                 int ranks, int owner, Quota quota, const RankOrder& order) {
    for (int d = 0; d < ranks; ++d) {
        int amount;
        const int source = Incoming(supply, demand, ranks, d, amount, order);
        quota.SetValue(d, source == owner ? amount : 0);
    }
}

template<class Alloc, class Quota>
MOONEP_PREFIX_INLINE void Select(Alloc alloc, Quota quota, int ranks, int home,
                                 int owner, int stride) {
    // Destination-rank order; re-evaluate the largest remaining expert after
    // every take. Equal counts retain the lower expert ID.
    for (int d = 0; d < ranks; ++d) {
        int need = quota.GetValue(d);
        while (need > 0) {
            int selected = 0;
            int remaining = alloc.GetValue(owner * stride);
            for (int e = 1; e < home; ++e) {
                const int value = alloc.GetValue(owner * stride + e);
                if (value > remaining) { selected = e; remaining = value; }
            }
            const int take = need < remaining ? need : remaining;
            // Validated conserved inputs guarantee take > 0.
            if (take <= 0) return;
            alloc.SetValue(d * stride + selected,
                           alloc.GetValue(d * stride + selected) + take);
            alloc.SetValue(owner * stride + selected, remaining - take);
            need -= take;
        }
    }
}
} // namespace MoonEPRankPrefix
