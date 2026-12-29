// Copyright (c) 2026, Lu Lu

#pragma once

#include <cstdint>
#include <memory>

namespace MegaMoeOptimized {
struct MegaMoeOptimizedTilingData;
}

namespace deepep::megamoe {

struct PlatformInfo;

struct OptimizedPlan {
    std::shared_ptr<MegaMoeOptimized::MegaMoeOptimizedTilingData> tiling;
    int64_t workspace_bytes;
};

OptimizedPlan MakeOptimizedPlan(uint32_t bs, uint32_t h, uint32_t hidden_dim, uint32_t topk, uint32_t local_experts,
                                uint32_t world, uint32_t max_tokens, uint32_t max_recv, bool is_a8w4,
                                uint32_t shared_experts, uint32_t ranks_per_node, const PlatformInfo& platform,
                                bool route_weight_before_quant, bool variable_token_counts, bool is_a4w4 = false,
                                uint64_t ll_channels = 0, uint32_t protocol_bs = 0, bool all_equal = false,
                                bool reserve_capacity = false, uint32_t prefix = 0, bool banked = false);

struct CombinePrefix {
    uint32_t tokens{};
    int64_t workspace{};
};

CombinePrefix GetCombinePrefix(uint32_t world, uint32_t experts, uint32_t tokens, uint32_t topk, uint32_t hidden,
                               uint32_t intermediate, uint32_t bank_rows, bool is_a4w4, bool preweighted,
                               const PlatformInfo& platform, int64_t limit);
int64_t OptimizedBufferSize(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                            bool is_a4w4 = false, bool ll = false, bool preweighted = false, uint32_t banks = 1);

}  // namespace deepep::megamoe
