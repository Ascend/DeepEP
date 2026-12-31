// Copyright (c) 2026, Lu Lu
#include "direct96.hpp"
#include "arena.hpp"
#include "kernels/mega_moe_ep32/direct96/layout.hpp"

namespace deepep::megamoe_ep32 {
namespace {
using namespace MegaMoeImpl;
template<uint32_t B> using Large = Direct96::Geometry<B, 20, 8, 4096, 1536>;

// Private prefix of each native window. Distinct epoch domains allow both protocols to
// share packet inboxes and local outputs without accepting a stale packet on variant switches.
template<class D> int64_t Layout(MegaMoeArenaOffsets& a)
{
    int64_t pos = PEERMEM_DATA_OFFSET;
    auto take = [&](int64_t n) {
        const int64_t begin = pos;
        pos += Ops::Base::CeilAlign(n, int64_t{D::line});
        return begin;
    };
    a.counts = take(32 * D::countStride * sizeof(int32_t));
    a.rail = take(2 * (D::rail + CalcCombineWeightsBytes(D::tokens, D::topK)));
    a.relay = take(D::tokens * D::row);
    a.control = take((static_cast<uint32_t>(HierarchicalSignal::Count) + D::lanes - HIERARCHICAL_DISPATCH_QPS) * D::line);
    a.ready = take(D::lanes * D::line);
    a.partialRecv = take(D::tokens * D::partial);
    a.commit = take(D::queues * D::line);
    a.compact = take(((2 * D::tokens + 8) / 8) * 32);
    a.gather = take(32 * D::rail + 32 * D::line);
    a.closure = take((RETURN_PLAN_SLOT + 1) * D::line);
    a.partialSend = take(D::sendBytes + D::ticketBytes) + D::line;
    a.domain = 1;
    a.domainBits = 6;
    return Ops::Base::CeilAlign(EXCEPTION_DUMP_REGION_SIZE + pos, int64_t{D::bank});
}
template<class D> void Prepare(Direct96Tiling& plan, const Ep32TilingData& t)
{
    auto fits = [](const MegaMoeSendMaskBufferConfig& c) {
        return c.routeItemsPerBatch >= D::items && c.bufferCount * c.bufferBytes >= D::experts * D::tokens * 4U;
    };
    if (t.bs != D::tokens || t.numMaxTokensPerRank != D::tokens || t.maxOutputSize != 32 * D::items ||
        t.moeExpertPerRank != D::experts || t.topK != D::topK || t.h != D::hidden || t.hiddenDim != 2 * D::intermediate ||
        t.epWorldSize != 32 || t.dispatchRanksPerNode != 16 || !t.sharedFp8 || !NativeSplitFirstWave(&t) ||
        t.aicNum != 28 || t.blockAivNum != 56 || t.sharedExpertNum != (D::tokens == Direct96::Original::tokens ? 1U : 0U) ||
        !fits(t.sendMaskConfigForCoreWithExtraExpert) || !fits(t.sendMaskConfigForCoreWithoutExtraExpert) ||
        t.dispatchBufferConfig.copyBufferBytes < D::row || t.dispatchBufferConfig.routeItemsPerBatch < 512 ||
        CalcRailTopkIdsSlotDataBytes(t.bs, t.topK, true) != D::rail)
        throw std::invalid_argument("Invalid EP32 Direct96 plan");
    plan = t;
    auto& a = plan.arena;
    const auto base = Layout<D>(a);
    // Native arena follows the private prefix. Its raw C-row span precedes 32*C inbox rows.
    // Right-align the raw rows so that all inbox packet tails stay at packet tails.
    a.route = base + t.arena.route;
    a.quant = base + t.arena.quant;
    a.combine = base + t.arena.combine;
    a.packetSend = base + t.arena.packetSend + (t.arena.gateway - t.arena.packetSend) / 33 - D::tokens * D::row;
    a.gateway = base + t.arena.gateway;
}
}  // namespace

int64_t Direct96Bytes(uint32_t batch)
{
    MegaMoeArenaOffsets offsets{};
    if (batch == 448) return Layout<Large<448>>(offsets);
    if (batch == 512) return Layout<Large<512>>(offsets);
    return Layout<Direct96::Original>(offsets);
}

void PrepareDirect96(Direct96Tiling& plan, const Ep32TilingData& t)
{
    if (t.bs == 448) return Prepare<Large<448>>(plan, t);
    if (t.bs == 512) return Prepare<Large<512>>(plan, t);
    Prepare<Direct96::Original>(plan, t);
}
}  // namespace deepep::megamoe_ep32
