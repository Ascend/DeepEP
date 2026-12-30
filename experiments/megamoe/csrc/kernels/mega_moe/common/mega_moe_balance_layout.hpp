// Copyright (c) 2026, FlexBal contributors
// Host and device share one unified balance window layout across BF16 and W8A8.
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_BALANCE_HD __host_aicore__
#else
#define MEGAMOE_BALANCE_HD
#endif

namespace MegaMoeBalance {

constexpr uint32_t kMaxWorld = 128;
constexpr uint32_t kMoonEpWorld = 8;
constexpr uint32_t kMaxHomeExperts = 32;
constexpr uint32_t kMaxReplicaSlots = 32;
constexpr uint32_t kTrainingHomeCapacity = kMaxHomeExperts;

MEGAMOE_BALANCE_HD constexpr bool FitsBalanceSlots(int64_t world, int64_t home, int64_t copies)
{
    if (home <= 0 || copies < 0) return false;
    if (home <= kMaxHomeExperts && copies <= kMaxReplicaSlots) return true;
    return (world == 2 || world == 4) && home == 256 / world && copies == home && home <= kTrainingHomeCapacity;
}
static_assert(kMoonEpWorld * kMaxReplicaSlots >= 256, "small-world local contributor list too short");

struct HomeMask {
    uint32_t bits[kTrainingHomeCapacity / 32U]{};
    MEGAMOE_BALANCE_HD constexpr void Set(uint32_t e) { bits[e / 32U] |= 1U << (e % 32U); }
    MEGAMOE_BALANCE_HD constexpr bool Has(uint32_t e) const { return bits[e / 32U] & (1U << (e % 32U)); }
    MEGAMOE_BALANCE_HD constexpr bool Any() const
    {
        uint32_t used = 0;
        for (uint32_t i = 0; i < kTrainingHomeCapacity / 32U; ++i) used |= bits[i];
        return used != 0;
    }
};

constexpr uint32_t kMaxVectorCores = 256;
constexpr uint32_t kReadyLineInts = 16;
constexpr uint32_t kReplicaDescriptorWords = 16;
constexpr uint32_t kForwardDescriptorWords = 10;
constexpr uint32_t kCopyElements = 4096;

MEGAMOE_BALANCE_HD constexpr bool SupportsWorldSize(int64_t world)
{
    return world >= 2 && world <= kMaxWorld;
}

// Only these sizes have a native proportional rank planner specialization.
MEGAMOE_BALANCE_HD constexpr bool SupportsRankPlanner(int64_t world)
{
    return world == 8 || world == 16 || world == 32 || world == 64 || world == 128;
}

// Serial-number comparison, including UINT32_MAX -> 0. Every rank executes
// the same barrier sequence; a rank cannot complete the next barrier before
// all peers have entered it. Consequently live epochs differ by at most one,
// far below the half-range required by this unsigned, wrap-safe comparison.
MEGAMOE_BALANCE_HD constexpr bool EpochReached(uint32_t observed, uint32_t expected)
{
    return uint32_t(observed - expected) < (uint32_t(1) << 31);
}

MEGAMOE_BALANCE_HD constexpr uint64_t Align(uint64_t value, uint64_t alignment = 512)
{
    return (value + alignment - 1) / alignment * alignment;
}

// Offsets are relative to the appended balance region, not the original
// communication window. Its counters never alias the upstream count table.
constexpr uint32_t kGradTileM = 128, kGradTileN = 256;
constexpr uint32_t kEpochLineWords = 64 / sizeof(uint64_t);

MEGAMOE_BALANCE_HD constexpr uint64_t GradientTilesPerPlane(uint32_t rows, uint32_t cols)
{
    return uint64_t((rows + kGradTileM - 1) / kGradTileM) * ((cols + kGradTileN - 1) / kGradTileN);
}
// Concatenate active gradient planes into one round-robin assignment.
// Each plane keeps its original stride and contributor order.
MEGAMOE_BALANCE_HD constexpr uint32_t NextOwnerLane(uint32_t lane, uint32_t workers, uint64_t tiles)
{
    return workers ? (lane + workers - static_cast<uint32_t>(tiles % workers)) % workers : 0U;
}

MEGAMOE_BALANCE_HD constexpr uint32_t NextOwnerLane32(uint32_t lane, uint64_t tiles)
{
    return (lane - static_cast<uint32_t>(tiles)) & 31U;
}

MEGAMOE_BALANCE_HD constexpr uint64_t GradientTileIndex(uint32_t row, uint32_t col, uint32_t cols)
{
    return uint64_t(row / kGradTileM) * ((cols + kGradTileN - 1) / kGradTileN) + col / kGradTileN;
}

struct WindowLayout {
    uint64_t counterOffset;
    uint64_t epochOffset, activeOffset, tileReadyOffset;
    uint64_t inboxReadyOffset, workerListsOffset, listStride, controlBytes;
    uint64_t weight1Offset, weight2Offset, grad1Offset, grad2Offset;
    uint64_t weight1Elements, weight2Elements;
    uint64_t totalBytes;

    MEGAMOE_BALANCE_HD constexpr WindowLayout(uint32_t world, uint32_t hidden, uint32_t ffn, uint32_t home,
                                              uint32_t replicas, bool zeroCopyWeights = false,
                                              uint32_t gradElementBytes = 2)
        : counterOffset(Align(uint64_t(world) * 64)),
          epochOffset(counterOffset + uint64_t(kMaxVectorCores) * 64),
          activeOffset(epochOffset + (replicas ? 64 : 0)),
          tileReadyOffset(activeOffset + (replicas ? Align((home + replicas) * sizeof(uint32_t), 64) : 0)),
          inboxReadyOffset(replicas ? Align(tileReadyOffset + uint64_t(home + replicas) * 64 *
                      (GradientTilesPerPlane(2 * ffn, hidden) + GradientTilesPerPlane(hidden, ffn))) : epochOffset),
          workerListsOffset(inboxReadyOffset + Align(uint64_t(2) * replicas * kMaxVectorCores * 64)),
          listStride(world > kMoonEpWorld ? Align(uint64_t(world) * replicas * sizeof(uint32_t), 64) : 0),
          controlBytes(workerListsOffset + Align(kMaxVectorCores * listStride)),
          weight1Offset(controlBytes),
          weight2Offset(weight1Offset + (zeroCopyWeights ? 0ULL : Align(uint64_t(home) * 2 * ffn * hidden * 2))),
          grad1Offset(weight2Offset + (zeroCopyWeights ? 0ULL : Align(uint64_t(home) * hidden * ffn * 2))),
          grad2Offset(grad1Offset + Align(uint64_t(replicas) * 2 * ffn * hidden * gradElementBytes)),
          weight1Elements(uint64_t(2) * ffn * hidden),
          weight2Elements(uint64_t(hidden) * ffn),
          totalBytes(grad2Offset + Align(uint64_t(replicas) * hidden * ffn * gradElementBytes))
    {
    }

    // W8A8 uses registered MXFP8 weights (no mirror) and supports FP32 or BF16 dW destinations.
    MEGAMOE_BALANCE_HD static constexpr WindowLayout W8A8(uint32_t world, uint32_t hidden, uint32_t ffn,
                                                          uint32_t home, uint32_t replicas)
    {
        return WindowLayout(world, hidden, ffn, home, replicas, true, sizeof(float));
    }
};

// The BF16 tensor descriptor and the by-value replica descriptor share
// the first eight words. Ready uses [2, physical, aic, 16]
// int32 words; the first word in each 64-byte producer line is its ready bit.
enum ForwardDescriptorWord : uint32_t {
    kBaseOffset = 0,
    kWeight1Offset = 1,
    kWeight2Offset = 2,
    kPhysicalMap = 3,
    kReady = 4,
    kHomeExperts = 5,
    kPhysicalExperts = 6,
    kAicWorkers = 7,
    kInboxReadyOffset = 8,  // Nonzero for in-kernel owner pushes.
    kPeerHomeWeights = 9,   // Optional [2, kMaxWorld] uint64 device table for zero-copy VMM home weights.
    kStagedUdmaPull = 10,
    kSymW1 = 11,
    kSymS1 = 12,
    kSymW2 = 13,
    kSymS2 = 14,
    kForwardWeightSlotBase = 15,
};

struct ReplicaDescriptor {
    int64_t words[kReplicaDescriptorWords]{};

    MEGAMOE_BALANCE_HD explicit operator bool() const { return words[kReady] != 0; }
    MEGAMOE_BALANCE_HD int64_t operator[](uint32_t i) const { return words[i]; }
};

struct KernelConfig {
    uint64_t baseOffset;
    uint32_t rank, world, hidden, ffn, home, replicas;
};

}  // namespace MegaMoeBalance
#undef MEGAMOE_BALANCE_HD
