// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#include "kernel_operator.h"
#define MEGA_MOE_UDMA_PLAN_HD __host_aicore__
#else
#define MEGA_MOE_UDMA_PLAN_HD
#endif

namespace MegaMoeUdmaPlan {

// Sparse QP mode stored in udmaStages bits [30..31]:
//   0 = dense (32 token + 24 weight = 56 QPs/peer)
//   1 = on_demand / sparse4 (4 token + 8 weight = 12 QPs/peer)
//   2 = sparse4w12 / 4+12 (4 token + 12 weight = 16 QPs/peer)
enum SparseMode : uint32_t {
    kDense = 0U,
    kSparse4 = 1U,
    kSparse4W12 = 2U,
};

constexpr uint32_t kTokenWorkers = 32U;
constexpr uint32_t kSparseLanes = 4U;
constexpr uint32_t kSparseSpec4W12 = 12U;
constexpr uint32_t kSparseWeightLanes = 8U;
constexpr uint32_t kSparseWeightLanes12 = 12U;
constexpr uint32_t kWeightQuartets = 6U;
constexpr uint32_t kWeightOctets = 3U;  // 3 disjoint 8-QP octets (each = 2 full 3:1 quartets)
constexpr uint32_t kWeightHalves = 2U;  // 2 disjoint 12-QP halves (each = 3 full 3:1 quartets)
constexpr uint32_t kMinWeightQps = kWeightQuartets * 4U;  // 24 QPs (32..55)

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparseTokenLanes(uint32_t spec)
{
    return (spec == kSparseLanes || spec == kSparseSpec4W12) ? kSparseLanes : 0U;
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparseWeightLanes(uint32_t spec)
{
    return spec == kSparseLanes ? kSparseWeightLanes : (spec == kSparseSpec4W12 ? kSparseWeightLanes12 : 0U);
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparseSpecFromMode(uint32_t mode)
{
    switch (mode & 3U) {
        case kSparse4: return kSparseLanes;
        case kSparse4W12: return kSparseSpec4W12;
        default: return 0U;
    }
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparseLanesFromMode(uint32_t mode)
{
    return SparseTokenLanes(SparseSpecFromMode(mode));
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparseModeFromSpec(uint32_t spec)
{
    switch (spec) {
        case kSparseLanes: return kSparse4;
        case kSparseSpec4W12: return kSparse4W12;
        default: return kDense;
    }
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparseModeFromLanes(uint32_t lanes)
{
    return SparseModeFromSpec(lanes);
}

MEGA_MOE_UDMA_PLAN_HD constexpr bool SparseActive(uint32_t workers, uint32_t spec)
{
    return workers == kTokenWorkers && SparseTokenLanes(spec) != 0U;
}

// Every non-self peer has a UDMA allocation, including same-node peers.
MEGA_MOE_UDMA_PLAN_HD constexpr bool UseUdmaForPeer(
    uint32_t rank, uint32_t peer, uint32_t, uint32_t, uint32_t)
{
    return peer != rank;
}

// Symmetric XOR quartet in [0, 7]. For ranksPerNode == 8, every remote node's
// 8 ranks map bijectively onto all 8 quartets for any multiple-of-8 world size.
// Rotating only the low 3 node-XOR bits by 1 breaks EP16/EP32 bit-2 quartet
// locking under GetDispatchPeer's local-rank-major order while keeping every
// 8 consecutive peers collision-free on EP32, EP64, and EP128 (for all ranks),
// and preserving peer = node + (group ^ (qp >> 2)).
MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparsePeerQuartet(
    uint32_t rank, uint32_t peer, uint32_t)
{
    const uint32_t d = rank ^ peer;
    const uint32_t h3 = (d >> 3U) & 7U;
    return ((d & 7U) ^ ((h3 << 1U) | (h3 >> 2U))) & 7U;
}

// Symmetric 8-QP octet in [0, 3): two adjacent 3:1 quartets per remote peer.
MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparsePeerWeightOctet(
    uint32_t rank, uint32_t peer, uint32_t ranksPerNode)
{
    const uint32_t d = rank ^ peer;
    const uint32_t mix = (ranksPerNode == 8U) ? ((d & 7U) ^ (d >> 3U)) : (d ^ (d >> 3U));
    return mix % kWeightOctets;
}

// Symmetric 12-QP weight half in [0, 2): three adjacent 3:1 quartets per peer.
// Zero consecutive-2 collisions on EP8/16/32/64/128 under GetDispatchPeer.
MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparsePeerWeightHalf(
    uint32_t rank, uint32_t peer, uint32_t)
{
    const uint32_t d = rank ^ peer;
    return (d ^ (d >> 3U)) & 1U;
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparsePeerWeightGroup(
    uint32_t rank, uint32_t peer, uint32_t ranksPerNode, uint32_t weightLanes)
{
    return weightLanes == kSparseWeightLanes12 ? SparsePeerWeightHalf(rank, peer, ranksPerNode)
                                               : SparsePeerWeightOctet(rank, peer, ranksPerNode);
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint32_t SparseWeightGroups(uint32_t weightLanes)
{
    return weightLanes == kSparseWeightLanes12 ? kWeightHalves
                                               : (weightLanes == kSparseWeightLanes ? kWeightOctets : 0U);
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint64_t DenseMask(uint32_t qps)
{
    return qps == 0U ? 0ULL : (qps >= 64U ? ~uint64_t{0} : ((uint64_t{1} << qps) - 1ULL));
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint64_t TokenPeerMask(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t ranksPerNode, uint32_t tokenQps, uint32_t spec)
{
    (void)world;
    if (rank == peer || tokenQps == 0U) return 0ULL;
    if (!SparseActive(tokenQps, spec)) return DenseMask(tokenQps);
    const uint32_t g = SparsePeerQuartet(rank, peer, ranksPerNode);
    return uint64_t{0xFULL} << (4U * g);
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint64_t WeightPeerMask(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t ranksPerNode,
    uint32_t tokenQps, uint32_t totalQps, uint32_t spec)
{
    (void)world;
    if (rank == peer || totalQps <= tokenQps) return 0ULL;
    const uint32_t weightQps = totalQps - tokenQps;
    const uint32_t weightLanes = SparseWeightLanes(spec);
    if (tokenQps != kTokenWorkers || weightLanes == 0U || weightQps < kMinWeightQps) {
        return DenseMask(totalQps) & ~DenseMask(tokenQps);
    }
    const uint32_t wg = SparsePeerWeightGroup(rank, peer, ranksPerNode, weightLanes);
    const uint32_t base = tokenQps + weightLanes * wg;
    const uint64_t bits = (uint64_t{1} << weightLanes) - 1ULL;
    return bits << base;
}

MEGA_MOE_UDMA_PLAN_HD constexpr uint64_t FullPeerMask(
    uint32_t rank, uint32_t peer, uint32_t world, uint32_t ranksPerNode,
    uint32_t tokenQps, uint32_t totalQps, uint32_t spec)
{
    return TokenPeerMask(rank, peer, world, ranksPerNode, tokenQps, spec) |
           WeightPeerMask(rank, peer, world, ranksPerNode, tokenQps, totalQps, spec);
}

// Device helper: returns true iff `qp` belongs to `peer`'s sparse token mask,
// and outputs a bijective lane index in [0, tokenLanes).
MEGA_MOE_UDMA_PLAN_HD constexpr bool TokenPeerLane(
    uint32_t rank, uint32_t peer, uint32_t qp, uint32_t world, uint32_t ranksPerNode,
    uint32_t workers, uint32_t spec, uint32_t& lane)
{
    if (!UseUdmaForPeer(rank, peer, world, ranksPerNode, spec)) return false;
    const uint32_t lanes = SparseTokenLanes(spec);
    if (lanes == 0U) return false;
    const uint64_t mask = TokenPeerMask(rank, peer, world, ranksPerNode, workers, spec);
    if (qp >= workers || ((mask >> qp) & 1ULL) == 0ULL) return false;
    lane = qp & (lanes - 1U);
    return true;
}

// Device helper: returns true iff weight `qp` (>= tokenQps) belongs to `peer`'s
// sparse replica weight mask, and outputs a bijective lane index in [0, weightLanes).
MEGA_MOE_UDMA_PLAN_HD constexpr bool WeightPeerLane(
    uint32_t rank, uint32_t peer, uint32_t qp, uint32_t world, uint32_t ranksPerNode,
    uint32_t tokenQps, uint32_t totalQps, uint32_t spec, uint32_t& lane)
{
    if (!UseUdmaForPeer(rank, peer, world, ranksPerNode, spec)) return false;
    const uint32_t weightLanes = SparseWeightLanes(spec);
    if (weightLanes == 0U) return false;
    const uint64_t mask = WeightPeerMask(rank, peer, world, ranksPerNode, tokenQps, totalQps, spec);
    if (qp < tokenQps || qp >= totalQps || ((mask >> qp) & 1ULL) == 0ULL) return false;
    lane = (qp - tokenQps) % weightLanes;
    return true;
}

MEGA_MOE_UDMA_PLAN_HD constexpr bool WeightQpSelected(
    uint32_t rank, uint32_t peer, uint32_t qp, uint32_t world, uint32_t ranksPerNode,
    uint32_t tokenQps, uint32_t totalQps, uint32_t spec)
{
    if (spec == 0U) return true;
    uint32_t lane = 0U;
    return WeightPeerLane(rank, peer, qp, world, ranksPerNode, tokenQps, totalQps, spec, lane);
}

}  // namespace MegaMoeUdmaPlan

#undef MEGA_MOE_UDMA_PLAN_HD
