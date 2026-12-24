#pragma once

#include "common/types.h"
#include "kernel_operator.h"

namespace ascend_deepep {

// A dispatched row represents one rank, even when several expert lanes target it.
// Walk backwards to retain the last hit, then consume those hits in forward order.
template <bool Fused>
struct CombineOrder {
    int32_t count;
    uint16_t ranks[Fused ? 1 : kCombineRouteLimit];

    __aicore__ inline void Prepare(const CombineTilingData& td, uint32_t token)
    {
        count = -1;  // Fused V1 and expanded V2 retain the rank traversal.
        if constexpr (!Fused) {
            if (td.routing_topk == 0) return;
            AscendC::GlobalTensor<topk_idx_t> row;
            row.SetGlobalBuffer(reinterpret_cast<__gm__ topk_idx_t*>(td.routing_topk_idx) +
                                uint64_t(token) * td.routing_topk);
            count = 0;
            if (td.world_size <= 64) {
                Collect<1>(td, row);
            } else {
                Collect<kCombineRankLimit / 64>(td, row);
            }
        }
    }

    __aicore__ inline int32_t Contributor(int32_t step) const
    {
        // Negative steps are the two optional bias inputs.
        return step < 0 || count < 0 ? step : ranks[count - 1 - step];
    }

private:
    template <uint32_t Words>
    __aicore__ inline void Collect(const CombineTilingData& td, AscendC::GlobalTensor<topk_idx_t>& row)
    {
        uint64_t seen[Words];
        const uint32_t words = Words == 1 ? 1U : (td.world_size + 63U) / 64U;
        for (uint32_t i = 0; i < words; ++i) seen[i] = 0;
        const uint32_t experts = td.experts_per_rank * td.world_size;
        for (uint32_t lane = td.routing_topk; lane > 0; --lane) {
            const auto expert = static_cast<uint64_t>(row.GetValue(lane - 1U));
            if (expert >= experts) continue;  // Includes masked lanes (-1).
            const uint32_t rank = static_cast<uint32_t>(expert) / td.experts_per_rank;
            const uint32_t word = Words == 1 ? 0U : rank / 64U;
            const uint64_t bit = uint64_t{1} << (rank % 64U);
            if ((seen[word] & bit) == 0) {
                seen[word] |= bit;
                ranks[count++] = static_cast<uint16_t>(rank);
            }
        }
    }
};

}  // namespace ascend_deepep
