// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include "csrc/kernels/common/mega_moe_peer_rows.hpp"

namespace MegaMoeBF16Impl::Wave {
struct FirstPeerBand {
    uint32_t begin, rows;
};

// Complete, unclipped expert slice on any EP with peers >= 8 divisible by 4
// and workers >= peers / 4. Preserve GetDispatchPeer physical order while
// rotating which worker reads each 4-peer contiguous band.
template <class Counts>
MEGA_MOE_PEER_HOST_DEVICE inline FirstPeerBand SelectFirstPeerBand(
    const Counts& counts, uint32_t expert, uint32_t worker, uint32_t rank,
    uint32_t peers = 32U, uint32_t ranksPerNode = 8U, uint32_t workers = 32U)
{
    constexpr uint32_t width = 4U;
    if (peers < 8U || (peers % width) != 0U || workers < peers / width) return {};
    const uint32_t bands = peers / width;
    const uint32_t band = (worker + workers - (expert * bands) % workers) % workers;
    if (band >= bands) return {};
    const uint32_t lo = band * width, hi = lo + width;
    FirstPeerBand result{};
    for (uint32_t i = 0; i < hi; ++i) {
        const uint32_t rows = counts.Get(MegaMoeImpl::GetDispatchPeer(i, rank, peers, ranksPerNode));
        if (i < lo) result.begin += rows;
        else result.rows += rows;
    }
    return result;
}
}  // namespace MegaMoeBF16Impl::Wave
