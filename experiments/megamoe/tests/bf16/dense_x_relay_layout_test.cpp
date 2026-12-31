// Copyright (c) 2026, Lu Lu
// Verify that peer payloads, local dY and remote relay slots do not overlap.
#include "common/mega_moe_dense_x_relay.hpp"
#include "common/mega_moe_workspace_backward.hpp"
#include <cassert>
#include <iostream>

using namespace MegaMoeBF16Impl;

int main()
{
    constexpr uint32_t world = 64, width = 8, hidden = 1536, rows = 8192, experts = 16;
    constexpr uint64_t plane = uint64_t(rows) * hidden * 2;
    static_assert(UseWholeRowTopkGrad(kSaveNone, hidden));
    static_assert(UseRecomputeDhpRowReady(kSaveNone, hidden));
    static_assert(!UseGmForBackwardDataGrad(kSaveNone));
    const BackwardWorkspaceLayout ws(experts, 151552, hidden, hidden * 2, 0, kSaveNone, 64);
    assert(ws.recompute && !ws.gmDataGrad);
    assert(ws.dxReadyOffset + experts * 64 <= ws.totalBytes);
    const CompactTokenCountExchangeLayout counts(world, experts, UseCompactTokenCountExchange(world, experts));
    for (uint32_t weightBytes : {2U, 4U}) {
        const PeerPayloadLayout original(counts.payloadOffset, rows, hidden, 16, weightBytes);
        assert(original.routeIndexOffset == counts.payloadOffset + plane);
        const PeerPayloadLayout payload(counts.payloadOffset, rows, hidden, 16, weightBytes, true);
        assert(payload.totalBytes == original.totalBytes + plane);
        assert(payload.routeIndexOffset >= counts.payloadOffset + 2 * plane);
        const auto base = AlignUp(payload.totalBytes, kAlignment512);
        for (uint32_t dst = 0; dst < world; ++dst) {
            const auto layout = DenseXRelay::MakeLayout(base, dst, world, width);
            for (uint32_t src = 0; src < world; ++src) {
                assert(layout.Remote(src) == (src / width != dst / width));
                if (!layout.Remote(src)) continue;
                assert(layout.Proxy(src) == dst / width * width + src % width);
                const uint64_t offset = layout.Offset(src, plane);
                assert(offset >= payload.totalBytes && offset + plane <= base + world / width * plane);
                assert(offset == base + src / width * plane);
            }
        }
    }
    std::cout << "EP64 peer layout: 8192 source/destination checks passed\n";
}
