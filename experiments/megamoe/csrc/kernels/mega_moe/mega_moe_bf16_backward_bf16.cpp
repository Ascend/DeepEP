// Copyright (c) 2026, Lu Lu
// BF16 backward variant: BF16 TopK weights.

#include "mega_moe_bf16_backward_impl.hpp"

extern "C" void mega_moe_bf16_backward_bf16_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* grad_y, uint8_t* topk_weights, uint8_t* weight1,
    uint8_t* weight2, uint8_t* grad_x, uint8_t* grad_topk_weights, uint8_t* grad_weight1, uint8_t* grad_weight2,
    uint8_t* training_saved_state, uint8_t* dispatch_output, uint8_t* backward_workspace,
    const MegaMoeBf16TilingData* tiling, uint8_t* timer, uint8_t* physical_map, uint64_t balance_offset,
    uint32_t home_experts)
{
    mega_moe_bf16_backward<bfloat16_t><<<block_dim, nullptr, stream>>>(
        context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights, grad_weight1, grad_weight2,
        training_saved_state, dispatch_output, backward_workspace, timer, physical_map, balance_offset, home_experts,
        *tiling);
}
