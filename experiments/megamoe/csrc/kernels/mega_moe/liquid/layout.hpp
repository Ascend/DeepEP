// Copyright (c) 2026, Lu Lu
#pragma once
#include <cstdint>

namespace MegaMoeLiquid {

struct Config {
    uint32_t bs, capacity, hidden, intermediate, topk, experts, rank, world, cores, rotate;
};

// One definition for the Host allocation and device address arithmetic.
#if defined(__NPU_DEVICE__)
#define LIQUID_HD __aicore__ inline
#else
#define LIQUID_HD inline
#endif
LIQUID_HD uint64_t Align(uint64_t n, uint64_t a = 512) { return (n + a - 1) / a * a; }
struct Layout {
    uint64_t input, routes, probabilities, returned, wireBytes, returnStride;
    uint64_t routeTable, partialCounts, partialStarts, counts, starts, identities, expertIds, a1, sa1, y1, a2, sa2, dot, qc, sc, rowMap, peerValues, workspaceBytes;
    uint64_t rows, paddedI, paddedH;
    LIQUID_HD explicit Layout(const Config& c) {
        // Rank arrivals and per-AIV epochs occupy separate cache lines.
        input = Align(uint64_t(c.world + 2 * c.cores) * 64);
        routes = Align(input + uint64_t(c.capacity) * (c.hidden / 2 + c.hidden / 32));
        probabilities = Align(routes + uint64_t(c.capacity) * c.topk * 4);
        returned = Align(probabilities + uint64_t(c.capacity) * c.topk * 4);
        returnStride = Align(c.hidden + 4, 64);
        wireBytes = Align(returned + uint64_t(c.capacity) * c.world * returnStride, 2ULL << 20);
        // Reserve every route slot: safety must not depend on host value validation.
        rows = uint64_t(c.world) * c.capacity * c.topk;
        paddedI = Align(c.intermediate, 256);
        paddedH = Align(c.hidden, 256);
        routeTable = 0;
        partialCounts = Align(uint64_t(c.world) * c.capacity * c.topk * 4);
        partialStarts = Align(partialCounts + uint64_t(c.experts) * 16 * 4);
        counts = Align(partialStarts + uint64_t(c.experts) * 16 * 4);
        starts = Align(counts + uint64_t(c.experts) * 4);
        identities = Align(starts + uint64_t(c.experts + 1) * 4);
        expertIds = Align(identities + rows * 4);
        a1 = Align(expertIds + rows * 4);
        sa1 = Align(a1 + rows * (c.hidden / 2));
        y1 = Align(sa1 + rows * (c.hidden / 32));
        a2 = Align(y1 + rows * c.intermediate * 4);
        sa2 = Align(a2 + rows * paddedI);
        dot = Align(sa2 + rows * 4);
        qc = Align(dot + rows * paddedH * 4);
        sc = Align(qc + rows * c.hidden);
        rowMap = Align(sc + rows * 4);
        peerValues = Align(rowMap + rows * 4);
        workspaceBytes = Align(peerValues + uint64_t(c.world) * c.capacity * c.hidden * 4);
    }
};
#undef LIQUID_HD
}  // namespace MegaMoeLiquid
