// Copyright (c) 2026, Lu Lu

#pragma once
#include "../common/mega_moe_balance_layout.hpp"
namespace MegaMoeBalance {
// Per-rank histogram and its own arrival/counter lines. The pure-vector planner
// must not advance the epochs of the mixed-core weight/gradient kernels.
constexpr uint32_t kRankBlocks = 32;
// Per-lane device cycle stamps for opt-in Timer builds. Keep status as the final word per rank.
#define DEEPEP_RANK_ADMISSION_MARKS(X) \
    X(ENTRY_INIT) \
    X(VALIDATE_LOCAL) \
    X(VALIDATE_JOIN) \
    X(ADMIT_PUBLISH) \
    X(ADMIT1_LOCAL) \
    X(ADMIT1_SIGNAL) \
    X(ADMIT1_PEER) \
    X(ADMIT1_JOIN) \
    X(ADMIT_CHECK) \
    X(ADMIT2_LOCAL) \
    X(ADMIT2_SIGNAL) \
    X(ADMIT2_PEER) \
    X(ADMIT2_JOIN) \
    X(ADMIT_DONE)
#define DEEPEP_RANK_MARKS(X) \
    X(ENTRY) \
    DEEPEP_RANK_ADMISSION_MARKS(X) \
    X(HIST_BEGIN) \
    X(HIST_CORE) \
    X(HIST_JOIN) \
    X(HIST_PUBLISH) \
    X(PUBLISH_LOCAL) \
    X(PUBLISH_SIGNAL) \
    X(PUBLISH_PEER) \
    X(PUBLISH_JOIN) \
    X(GATHER_DMA) \
    X(INIT_TRANSFERS) \
    X(GATHER_JOIN) \
    X(OWNER_LOAD) \
    X(OWNER_JOIN) \
    X(DEST_QUOTA) \
    X(QUOTA_JOIN) \
    X(EXPERT_ALLOC) \
    X(ALLOC_JOIN) \
    X(REPLICA_MAP) \
    X(SOURCE_QUOTA) \
    X(SOURCE_PREFIX) \
    X(PREFIX_JOIN) \
    X(CURSOR_TOTAL) \
    X(TOTAL_JOIN) \
    X(CURSOR_PREFIX) \
    X(CURSOR_JOIN) \
    X(ROUTE_IDS) \
    X(RETIRE_LOCAL) \
    X(RETIRE_SIGNAL) \
    X(RETIRE_PEER) \
    X(RETIRE_JOIN)
enum RankMark {
#define DEEPEP_RANK_ENUM(name) name,
    DEEPEP_RANK_MARKS(DEEPEP_RANK_ENUM)
#undef DEEPEP_RANK_ENUM
    kRankMarkCount
};
constexpr int kRankTimerInts = 2 * kRankBlocks * kRankMarkCount;

// Each writer owns whole 32-byte GM blocks except for the final tail.
// Integrated admission also needs complete token rows, so round the
// per-core extent to lcm(8, rowWidth) int32 elements.
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr int RankRouteSlice(int items, int cores, int rowWidth)
{
    const int lowBit = rowWidth & -rowWidth;
    const int unit = (8 / (lowBit < 8 ? lowBit : 8)) * rowWidth;
    const int perCore = items / cores + (items % cores != 0);
    return (perCore + unit - 1) / unit * unit;
}

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr int RankExpertStride(int world, int home)
{
    return (world * home + 7) / 8 * 8;
}

// The allocation matrix only initializes logical expert columns. Keep the
// padded row stride for addressing, never for distributing quota work.
struct RankQuotaSlice {
    int first, count;
};

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#endif
constexpr RankQuotaSlice SourceQuotaSlice(int logicalExperts, int workers, int lane)
{
    const int width = (logicalExperts + workers - 1) / workers;
    const int first = lane * width;
    if (first >= logicalExperts) return {logicalExperts, 0};
    const int left = logicalExperts - first;
    return {first, left < width ? left : width};
}

struct RankWindow {
    uint32_t counters, counts;
    uint32_t admission;
    uint32_t bytes;
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#endif
    static constexpr uint32_t CountsEnd(uint32_t offset, uint32_t world, uint32_t home)
    {
        const auto stride = RankExpertStride(world, world == kMoonEpWorld ? kMaxHomeExperts : home);
        return Align(offset + stride * sizeof(int32_t), 64);
    }
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#endif
    constexpr RankWindow(uint32_t world, uint32_t home)
        : counters(world * 64),
          counts(counters + kRankBlocks * 64),
          admission(CountsEnd(counts, world, home)),
          bytes(admission + 64) {}
};
// The prior eight-peer ABI reserved a histogram for the maximum home count.
constexpr uint32_t kRankWindowBytes = RankWindow(kMoonEpWorld, kMaxHomeExperts).bytes;
struct RankWorkspace {
    int sources, prefix, balance, transfers, alloc, boundaries, slots, coreCounts, status, size;
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
    __host_aicore__
#endif
    constexpr explicit RankWorkspace(int experts, int world = 8)
        : sources(0), prefix(world * experts), balance(prefix + experts),
          transfers(Align(balance + world, 8)), alloc(Align(transfers + world * world, 8)),
          boundaries(alloc + world * experts), slots(boundaries + world * experts),
          coreCounts(slots + world * experts), status(coreCounts + 56 * (experts + 8)),
          size(status + world) {}
};
} // namespace MegaMoeBalance
