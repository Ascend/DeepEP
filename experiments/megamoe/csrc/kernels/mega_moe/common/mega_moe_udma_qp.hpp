// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#include "kernel_operator.h"
#define MEGA_MOE_UDMA_QP_HD __host_aicore__
#else
#define MEGA_MOE_UDMA_QP_HD
#endif

namespace MegaMoeImpl {
MEGA_MOE_UDMA_QP_HD constexpr uint32_t InterleavedUdmaQueue(uint32_t owner, uint32_t rank)
{
    // The 24:8 policy puts narrow-plane queues in slot 3 of each quartet.
    // Rotate the owner across ranks while keeping the physical QPs fixed.
    return (owner & ~3U) | ((owner + 3U - rank % 4U) % 4U);
}

MEGA_MOE_UDMA_QP_HD constexpr uint32_t W8A8UdmaQueueForOwner(
    uint32_t owner, uint32_t rank, uint32_t world, uint32_t ranksPerNode, uint32_t workers)
{
    // At EP16, two workers serve each peer. Stagger the narrow QP across
    // ranks on the same node, but keep two workers on the same peer distinct.
    if (workers != 32U || ranksPerNode != 8U || world < 16U || world % ranksPerNode != 0U) {
        return owner;
    }
    if (world == 16U) {
        return (owner & ~7U) | (((owner & 7U) + 2U * (rank % 4U)) & 7U);
    }
    return InterleavedUdmaQueue(owner, rank);
}

MEGA_MOE_UDMA_QP_HD constexpr uint32_t TrainingUdmaQueueForOwner(
    uint32_t owner, uint32_t rank, uint32_t world, uint32_t ranksPerNode, uint32_t workers)
{
    // At EP16, two workers serve each peer. Stagger the narrow QP across
    // ranks on full nodes, just as for one worker per peer at EP32.
    if (workers != 32U || ranksPerNode != 8U || world < 16U || world % ranksPerNode != 0U) {
        return owner;
    }
    return InterleavedUdmaQueue(owner, rank);
}

// Generalized multi-node BF16 training transport (paired weight+X GET).
// Queue depth is dynamically bounded by Bf16DispatchPairFits(rows, kIndexBatch).
template <class T>
MEGA_MOE_UDMA_QP_HD constexpr bool Bf16LargeEpTrainingTransport(const T& t)
{
    return t.dispatchRanksPerNode > 0U && t.epWorldSize > t.dispatchRanksPerNode &&
           (t.epWorldSize % t.dispatchRanksPerNode) == 0U && t.routeWeightBeforeGmm2;
}

MEGA_MOE_UDMA_QP_HD constexpr bool Bf16DispatchPairFits(uint32_t rows, uint32_t xRequestLimit)
{
    return rows != 0U && rows < xRequestLimit;  // One contiguous p request plus one X request per row.
}

// As in the W8A8 dispatch scheduler, rotate logical bands inside a quartet
// across multi-node EPs (EP16/32/64/128) on full tile-aligned waves.
// The physical worker still owns the same QP and completion counter.
MEGA_MOE_UDMA_QP_HD constexpr uint32_t Bf16ForwardQuartetBand(
    uint32_t owner, uint32_t wave, uint32_t workers, uint32_t world, uint32_t ranksPerNode, uint32_t rows)
{
    return (workers == 32U && ranksPerNode == 8U && world >= 16U && (world % 8U) == 0U && (rows % 256U) == 0U)
               ? ((owner & ~3U) | ((owner + (owner >> 2U) + wave) & 3U))
               : owner;
}
}  // namespace MegaMoeImpl

#undef MEGA_MOE_UDMA_QP_HD
