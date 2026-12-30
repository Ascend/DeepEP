// Copyright (c) 2026, FlexBal contributors
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "csrc/kernels/common/mega_moe_peer_rows.hpp"

struct MockCounts {
    std::vector<uint32_t> values;
    uint32_t Get(uint32_t peer) const { return values[peer]; }
};

static void Check(const MockCounts& counts, uint32_t peers, uint32_t ranksPerNode, uint32_t rows)
{
    MegaMoeImpl::PeerRowLimits limits = MegaMoeImpl::GetPeerRowLimits(counts, peers);
    const uint32_t step = rows > 4096U ? rows / 256U : 1U;
    for (uint32_t prefix = 0; prefix <= rows + 8; prefix += step) {
        const auto reference = MegaMoeImpl::GetPeerRowCut(counts, peers, limits, prefix);
        const auto fast = MegaMoeImpl::FastPeerRowCut(counts, peers, limits, prefix);
        assert(fast.rounds == reference.rounds && fast.extraPeers == reference.extraPeers);
        if (peers == 32U) {
            const auto fast32 = MegaMoeImpl::FastPeerRowCut32(counts, limits, prefix);
            assert(fast32.rounds == reference.rounds && fast32.extraPeers == reference.extraPeers);
        }
    }
    for (uint32_t prefix : {0U, 1U, rows / 4U, rows / 2U, rows - (rows > 0U ? 1U : 0U), rows, rows + 8U}) {
        const auto reference = MegaMoeImpl::GetPeerRowCut(counts, peers, limits, prefix);
        const auto fast = MegaMoeImpl::FastPeerRowCut(counts, peers, limits, prefix);
        assert(fast.rounds == reference.rounds && fast.extraPeers == reference.extraPeers);
    }
    // Full transfer enumeration must match the generic cursor exactly.
    const uint32_t begin = rows / 3, end = rows;
    std::vector<MegaMoeImpl::PeerTransfer> generic, fast;
    MegaMoeImpl::PeerTransferCursor<MockCounts> slow(counts, limits, begin, end, begin, end, peers, 0, ranksPerNode, false);
    MegaMoeImpl::PeerTransferCursor<MockCounts> quick(counts, limits, begin, end, begin, end, peers, 0, ranksPerNode, true);
    MegaMoeImpl::PeerTransfer transfer{};
    while (slow.Next(transfer)) generic.push_back(transfer);
    while (quick.Next(transfer)) fast.push_back(transfer);
    assert(generic.size() == fast.size());
    for (size_t i = 0; i < generic.size(); ++i) {
        assert(generic[i].sourceRank == fast[i].sourceRank);
        assert(generic[i].sourceOrdinalBegin == fast[i].sourceOrdinalBegin);
        assert(generic[i].rowCount == fast[i].rowCount);
        assert(generic[i].destinationRow == fast[i].destinationRow);
    }
}

int main()
{
    std::mt19937 rng(12345);
    for (uint32_t peers : {2U, 4U, 8U, 16U, 32U, 64U, 128U}) {
        const uint32_t rpn = peers >= 8U ? 8U : peers;
        MockCounts counts{std::vector<uint32_t>(peers, 0U)};
        // Balanced and boundary cases.
        for (uint32_t value : {0U, 1U, 17U, 128U}) {
            std::fill(counts.values.begin(), counts.values.end(), value);
            Check(counts, peers, rpn, value * peers);
        }
        // Skewed distributions including zero-count peers and 2-3 hot peers.
        const int trials = peers == 32U ? 200 : 40;
        for (int trial = 0; trial < trials; ++trial) {
            uint32_t rows = 0;
            for (uint32_t p = 0; p < peers; ++p) {
                const uint32_t r = rng() % 5;
                uint32_t v = 0;
                if (r == 0) v = 0;
                else if (r == 1) v = 1 + rng() % 64;
                else if (r == 2) v = 64 + rng() % 512;
                else if (r == 3) v = 512 + rng() % 4096;
                else v = 4096 + rng() % 8192;
                counts.values[p] = v;
                rows += v;
            }
            Check(counts, peers, rpn, rows);
        }
        // One heavy peer plus small remainder.
        counts.values[0] = 32768;
        uint32_t sum = 32768;
        for (uint32_t p = 1; p < peers; ++p) {
            counts.values[p] = p;
            sum += p;
        }
        Check(counts, peers, rpn, sum);
    }
    std::cout << "PASS BF16 fast 32-peer skew cut matches generic cuts\n";
}
