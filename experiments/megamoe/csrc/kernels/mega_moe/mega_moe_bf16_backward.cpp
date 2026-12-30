// Copyright (c) 2026, Lu Lu
// MegaMoE BF16 backward entry (FP32 TopK-weight variant + host dispatcher).
// Modified by SimpleBright_Man 2026
// Modified by xixing 2026
// Modified by guofanfeng 2026

#include "mega_moe_bf16_backward_impl.hpp"

namespace {

inline void DispatchBf16Backward(uint32_t block_dim, void* stream, uint8_t* context, uint8_t* grad_y,
                                 uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2, uint8_t* grad_x,
                                 uint8_t* grad_topk_weights, uint8_t* grad_weight1, uint8_t* grad_weight2,
                                 uint8_t* training_saved_state, uint8_t* dispatch_output, uint8_t* backward_workspace,
                                 const MegaMoeBf16TilingData& tiling, uint8_t* timer, uint8_t* physical_map,
                                 uint64_t balance_offset, uint32_t home_experts)
{
#ifdef DEEPEP_MEGAMOE_BF16_DEV
    mega_moe_bf16_backward<float><<<block_dim, nullptr, stream>>>(
        context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights, grad_weight1, grad_weight2,
        training_saved_state, dispatch_output, backward_workspace, timer, physical_map, balance_offset, home_experts,
        tiling);
#else
    if (tiling.topkWeightType == 1U) {
        mega_moe_bf16_backward<float><<<block_dim, nullptr, stream>>>(
            context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights, grad_weight1, grad_weight2,
            training_saved_state, dispatch_output, backward_workspace, timer, physical_map, balance_offset,
            home_experts, tiling);
    } else {
        mega_moe_bf16_backward_bf16_do(block_dim, stream, context, grad_y, topk_weights, weight1, weight2, grad_x,
                                       grad_topk_weights, grad_weight1, grad_weight2, training_saved_state,
                                       dispatch_output, backward_workspace, &tiling, timer, physical_map,
                                       balance_offset, home_experts);
    }
#endif
}

}  // namespace

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_backward_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* grad_y, uint8_t* topk_weights, uint8_t* weight1,
    uint8_t* weight2, uint8_t* grad_x, uint8_t* grad_topk_weights, uint8_t* grad_weight1, uint8_t* grad_weight2,
    uint8_t* training_saved_state, uint8_t* dispatch_output, uint8_t* backward_workspace, const uint8_t* tiling_host,
    uint64_t ffts_addr, uint32_t split_experts, uint8_t* physical_map, uint64_t balance_offset, uint32_t home_experts)
{
    (void)ffts_addr;
    auto tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    tiling.backwardSplitExperts = split_experts;
    DispatchBf16Backward(block_dim, stream, context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights,
                         grad_weight1, grad_weight2, training_saved_state, dispatch_output, backward_workspace, tiling,
                         nullptr, physical_map, balance_offset, home_experts);
}

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_backward_timer_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* grad_y, uint8_t* topk_weights, uint8_t* weight1,
    uint8_t* weight2, uint8_t* grad_x, uint8_t* grad_topk_weights, uint8_t* grad_weight1, uint8_t* grad_weight2,
    uint8_t* training_saved_state, uint8_t* dispatch_output, uint8_t* backward_workspace, const uint8_t* tiling_host,
    uint64_t ffts_addr, uint32_t split_experts, uint8_t* timer, uint8_t* physical_map, uint64_t balance_offset,
    uint32_t home_experts)
{
    (void)ffts_addr;
    auto tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    tiling.backwardSplitExperts = split_experts;
    DispatchBf16Backward(block_dim, stream, context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights,
                         grad_weight1, grad_weight2, training_saved_state, dispatch_output, backward_workspace, tiling,
                         timer, physical_map, balance_offset, home_experts);
}
