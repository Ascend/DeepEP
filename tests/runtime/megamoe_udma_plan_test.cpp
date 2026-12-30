// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#include <cassert>
#include <cstdint>
#include <iostream>

#include "runtime/megamoe_udma_plan.hpp"
#include "../../experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_udma_qp.hpp"

namespace {

static_assert(MegaMoeUdmaPlan::SparseLanesFromMode(0U) == 0U);
static_assert(MegaMoeUdmaPlan::SparseLanesFromMode(1U) == 4U);
static_assert(MegaMoeUdmaPlan::SparseLanesFromMode(2U) == 4U);
static_assert(MegaMoeUdmaPlan::SparseLanesFromMode(3U) == 0U);
static_assert(MegaMoeUdmaPlan::SparseSpecFromMode(0U) == 0U);
static_assert(MegaMoeUdmaPlan::SparseSpecFromMode(1U) == 4U);
static_assert(MegaMoeUdmaPlan::SparseSpecFromMode(2U) == 12U);
static_assert(MegaMoeUdmaPlan::SparseSpecFromMode(3U) == 0U);
static_assert(MegaMoeUdmaPlan::SparseWeightLanes(4U) == 8U);
static_assert(MegaMoeUdmaPlan::SparseWeightLanes(12U) == 12U);
static_assert(!MegaMoeUdmaPlan::SparseActive(32U, 1U));
static_assert(!MegaMoeUdmaPlan::SparseActive(32U, 2U));
static_assert(!MegaMoeUdmaPlan::SparseActive(32U, 8U));
static_assert(!MegaMoeUdmaPlan::SparseActive(36U, 4U));
static_assert(MegaMoeUdmaPlan::SparseActive(32U, 4U));
static_assert(MegaMoeUdmaPlan::SparseActive(32U, 12U));

uint32_t PopCount(uint64_t x)
{
    uint32_t c = 0;
    while (x) {
        c += static_cast<uint32_t>(x & 1ULL);
        x >>= 1U;
    }
    return c;
}

void VerifyQuartets(uint64_t mask, uint32_t expectedQuartets)
{
    // Each aligned quartet contains three wide QPs and one narrow QP.
    const uint64_t narrow = mask & 0x8888888888888888ULL;
    assert(PopCount(narrow) == expectedQuartets);
    assert(mask == (narrow >> 3U) * 15U);
}

void VerifyWorld(uint32_t world, uint32_t rpn, uint32_t totalQps, uint32_t spec = 4U)
{
    using namespace MegaMoeUdmaPlan;
    constexpr uint32_t tokenQps = 32U;
    const uint32_t lanes = SparseTokenLanes(spec);
    const uint32_t weightLanesCount = SparseWeightLanes(spec);
    const bool multiNode = rpn && world > rpn && world % rpn == 0U;
    const uint32_t anchors = 0U;
    const uint32_t remote = world - 1U - anchors;
    const bool weights = totalQps > tokenQps;
    const uint32_t channels = remote * (weights ? (lanes + weightLanesCount) : lanes);
    for (uint32_t r = 0; r < world; ++r) {
        uint32_t rankChannels = 0U;
        uint64_t nodeTokens = 0ULL;
        for (uint32_t p = 0; p < world; ++p) {
            const uint64_t dense = FullPeerMask(r, p, world, rpn, tokenQps, totalQps, 0U);
            assert(dense == (r == p ? 0ULL : (1ULL << totalQps) - 1ULL));
            assert(UseUdmaForPeer(r, p, world, rpn, 0U) == (r != p));
            const uint64_t m_rp = FullPeerMask(r, p, world, rpn, tokenQps, totalQps, spec);
            const uint64_t m_pr = FullPeerMask(p, r, world, rpn, tokenQps, totalQps, spec);
            assert(m_rp == m_pr);
            assert((m_rp & ~dense) == 0ULL);
            rankChannels += PopCount(m_rp);

            const bool intra = multiNode && r / rpn == p / rpn;
            const bool udmaPeer = r != p;
            assert(UseUdmaForPeer(r, p, world, rpn, spec) == udmaPeer);
            const uint64_t tokens = TokenPeerMask(r, p, world, rpn, tokenQps, spec);
            const uint64_t replicas = WeightPeerMask(r, p, world, rpn, tokenQps, totalQps, spec);
            assert((tokens >> tokenQps) == 0ULL && (replicas & 0xffffffffULL) == 0ULL);
            assert(m_rp == (tokens | replicas));
            if (udmaPeer) {
                VerifyQuartets(tokens, lanes / 4U);
                if (weights) VerifyQuartets(replicas, weightLanesCount / 4U);
            } else {
                assert(tokens == 0ULL);
                assert(replicas == 0ULL);
            }

            if (lanes == 4U && rpn == 8U && multiNode && !intra) {
                assert((nodeTokens & tokens) == 0ULL);
                nodeTokens |= tokens;
                if (p % rpn == rpn - 1U) {
                    assert(nodeTokens == 0xffffffffULL);
                    nodeTokens = 0ULL;
                }
            }
            uint32_t tokenLanes = 0U, weightLanes = 0U;
            for (uint32_t owner = 0; owner < totalQps; ++owner) {
                const bool token = owner < tokenQps;
                const uint32_t qp = token ? MegaMoeImpl::TrainingUdmaQueueForOwner(owner, r, world, rpn, tokenQps)
                                          : owner;
                assert(qp < (token ? tokenQps : totalQps));
                uint32_t lane = 99U;
                const bool selected = token ? TokenPeerLane(r, p, qp, world, rpn, tokenQps, spec, lane)
                                            : WeightPeerLane(r, p, qp, world, rpn, tokenQps, totalQps, spec, lane);
                assert(selected == (udmaPeer && ((m_rp >> qp) & 1ULL)));
                if (!selected) continue;
                uint32_t& seen = token ? tokenLanes : weightLanes;
                const uint32_t maxLanes = token ? lanes : weightLanesCount;
                assert(lane < maxLanes && (seen & (1U << lane)) == 0U);
                seen |= 1U << lane;
            }
            assert(tokenLanes == (udmaPeer ? ((1U << lanes) - 1U) : 0U));
            assert(weightLanes == (udmaPeer && weights ? ((1U << weightLanesCount) - 1U) : 0U));
        }
        assert(rankChannels == channels);
    }
    std::cout << "OK world=" << world << " totalQps=" << totalQps << " spec=" << spec
              << " ch/rank=" << channels << "\n";
}

}  // namespace

int main()
{
    for (uint32_t spec : {4U, 12U}) {
        for (uint32_t world : {8U, 16U, 24U, 32U, 48U, 64U, 96U, 128U}) {
            for (uint32_t totalQps : {32U, 56U}) {
                VerifyWorld(world, 8U, totalQps, spec);
            }
        }
        for (uint32_t totalQps : {32U, 56U}) {
            VerifyWorld(4U, 4U, totalQps, spec);
            VerifyWorld(16U, 4U, totalQps, spec);
            VerifyWorld(32U, 0U, totalQps, spec);
        }
    }
    return 0;
}
