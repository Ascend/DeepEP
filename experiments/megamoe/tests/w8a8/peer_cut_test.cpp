// Copyright (c) 2026, FlexBal contributors
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <random>
#include "kernels/mega_moe/common/mega_moe_w8a8_peer_cut.hpp"

namespace {
using namespace MegaMoeImpl;
using namespace MegaMoeTransport;

struct Prefix {
    uint32_t values[64]{};
    mutable uint32_t reads = 0;
    uint32_t GetValue(uint32_t i) const {
        assert(i < 64);
        ++reads;
        return values[i];
    }
};

struct Counts {
    Prefix prefix{};
    uint32_t expertRankBegin;
    uint32_t Get(uint32_t p) const {
        const uint32_t i = expertRankBegin + p;
        return prefix.GetValue(i) - (i ? prefix.GetValue(i - 1) : 0U);
    }
};

// Compare complete transfers. This includes every saved route run boundary,
// partial first/last peers and the exact ordinal chosen for each owner.
void Visit(const Counts& counts, const PeerRowLimits& limits, uint32_t rank, uint32_t slot, uint32_t a,
           uint32_t b, uint32_t lo, uint32_t hi, ForwardPeerCutCache& cache)
{
    assert(a <= lo && lo < hi && hi <= b && b <= limits.total);
    const auto mode = kFlexDirectRows | kFlexPeerCut;
    const auto* state = UseForwardPeerCut(mode, 32, 8, limits, a, b)
        ? cache.Prepare(counts, limits, slot, a, b, lo) : nullptr;
    PeerTransferCursor<Counts> original(counts, limits, a, b, lo, hi, 32, rank, 8);
    PeerTransferCursor<Counts> candidate(counts, limits, a, b, lo, hi, 32, rank, 8, state);
    PeerTransfer x{}, y{};
    while (original.Next(x)) {
        const bool next = candidate.Next(y);
        assert(next);
        assert(x.destinationRow == lo && y.destinationRow == lo && x.rowCount == y.rowCount);
        assert(x.sourceRank == y.sourceRank && x.sourceOrdinalBegin == y.sourceOrdinalBegin);
        lo += x.rowCount;
    }
    assert(lo == hi && !candidate.Next(y));
    if (state) cache.resume = candidate.IrregularState();
}

void CheckCuts(const Counts& counts, const PeerRowLimits& limits, uint32_t rows)
{
    const auto reference = GetPeerRowCut(counts, 32, limits, rows);
    const auto fast = ForwardPeerCut32(counts, limits, rows);
    assert(reference.rounds == fast.rounds && reference.extraPeers == fast.extraPeers);
}
}  // namespace

int main()
{
    constexpr auto mode = kFlexDirectRows | kFlexPeerCut;
    const PeerRowLimits sparse{2048, 0, 2048};
    assert(UseForwardPeerCut(mode, 32, 8, sparse, 0, 1536));
    assert(UseForwardPeerCut(mode, 64, 8, sparse, 0, 1536));
    assert(UseForwardPeerCut(mode, 128, 8, sparse, 0, 1536));
    assert(!UseForwardPeerCut(mode, 32, 8, {4096, 128, 128}, 0, 1536));
    assert(!UseForwardPeerCut(mode, 16, 8, sparse, 0, 1536));
    assert(!UseForwardPeerCut(mode, 32, 4, sparse, 0, 1536));
    assert(!UseForwardPeerCut(kFlexDirectRows, 32, 8, sparse, 0, 1536));
    assert(!UseForwardPeerCut(kFlexPeerCut, 32, 8, sparse, 0, 1536));
    std::mt19937 rng(1216);
    ForwardPeerCutCache cache{};
    for (uint32_t epoch = 0; epoch < 256; ++epoch) {
        cache = {};  // The same physical slots can hold a new placement.
        for (uint32_t slot : {0U, 8U, 15U}) {
            Counts counts{};
            counts.expertRankBegin = slot ? 32U : 0U;
            uint32_t offset = slot ? 7851U : 0U;
            if (slot) counts.prefix.values[31] = offset;
            for (uint32_t j = 0; j < 32; ++j) {
                uint32_t n = rng() % 350U;
                if (epoch % 4 == 0) n = j == 13 ? 32767 : 0;
                if (epoch % 4 == 1) n = j % 3 ? 0 : j * 3;
                if (epoch % 4 == 2) n = 97;
                if (!epoch) n = 0;
                offset += n;
                counts.prefix.values[counts.expertRankBegin + j] = offset;
            }
            const auto limits = GetPeerRowLimits(counts, 32);
            const uint32_t total = static_cast<uint32_t>(limits.total);
            CheckCuts(counts, limits, 0);
            CheckCuts(counts, limits, total);
            if (!total) continue;
            for (uint32_t j = 0; j < 64; ++j) CheckCuts(counts, limits, rng() % total);
            const uint32_t rank = epoch % 32U;
            for (uint32_t a = 0, b; a < total; a = b) {
                b = std::min(total, a + 1U + uint32_t(rng() % 1536U));
                auto visit = [&](uint32_t lo) {
                    Visit(counts, limits, rank, slot, a, b, lo, std::min(b, lo + 24U), cache);
                };
                visit(a);
                visit(a + (b - a) / 2);
                visit(b - 1);
                visit(a);  // Reverse visit, possibly inside a partially consumed peer.
                visit(a + uint32_t(rng() % (b - a)));
            }
        }
    }
}
