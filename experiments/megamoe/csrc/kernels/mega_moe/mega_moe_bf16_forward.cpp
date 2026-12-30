// Copyright (c) 2026, Lu Lu
// MegaMoE BF16 forward entry (primary fp32 + save=bf16 variant + host dispatcher).
// Modified by SimpleBright_Man 2026
// Modified by xixing 2026
// Modified by guofanfeng 2026

#include "mega_moe_bf16_forward_impl.hpp"

namespace {

inline void DispatchBf16Forward(uint32_t block_dim, void* stream, uint8_t* context, uint8_t* x, uint8_t* topk_ids,
                                uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2, uint8_t* y,
                                uint8_t* expert_token_nums, uint8_t* training_saved_state, uint8_t* dispatch_output,
                                uint8_t* forward_transient_workspace, const MegaMoeBf16TilingData& tiling,
                                uint8_t* timer, uint8_t* replica_descriptor)
{
    using namespace MegaMoeBF16Impl;
#ifdef DEEPEP_MEGAMOE_BF16_DEV
    mega_moe_bf16_forward<float, kSaveBf16><<<block_dim, nullptr, stream>>>(
        context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums, training_saved_state,
        dispatch_output, forward_transient_workspace, timer, replica_descriptor, tiling);
#else
    if (tiling.topkWeightType == 1U) {
        switch (tiling.savedGateUpMode) {
            case kSaveNone:
                mega_moe_bf16_forward_fp32_none_do(block_dim, stream, context, x, topk_ids, topk_weights, weight1,
                                                   weight2, y, expert_token_nums, training_saved_state,
                                                   dispatch_output, forward_transient_workspace, &tiling, timer,
                                                   replica_descriptor);
                break;
            case kSaveBf16:
                mega_moe_bf16_forward<float, kSaveBf16><<<block_dim, nullptr, stream>>>(
                    context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums, training_saved_state,
                    dispatch_output, forward_transient_workspace, timer, replica_descriptor, tiling);
                break;
            default:
                mega_moe_bf16_forward_fp32_mxfp8_do(block_dim, stream, context, x, topk_ids, topk_weights, weight1,
                                                    weight2, y, expert_token_nums, training_saved_state,
                                                    dispatch_output, forward_transient_workspace, &tiling, timer,
                                                    replica_descriptor);
                break;
        }
    } else {
        switch (tiling.savedGateUpMode) {
            case kSaveNone:
                mega_moe_bf16_forward_bf16_none_do(block_dim, stream, context, x, topk_ids, topk_weights, weight1,
                                                   weight2, y, expert_token_nums, training_saved_state,
                                                   dispatch_output, forward_transient_workspace, &tiling, timer,
                                                   replica_descriptor);
                break;
            case kSaveBf16:
                mega_moe_bf16_forward_bf16_bf16_do(block_dim, stream, context, x, topk_ids, topk_weights, weight1,
                                                   weight2, y, expert_token_nums, training_saved_state,
                                                   dispatch_output, forward_transient_workspace, &tiling, timer,
                                                   replica_descriptor);
                break;
            default:
                mega_moe_bf16_forward_bf16_mxfp8_do(block_dim, stream, context, x, topk_ids, topk_weights, weight1,
                                                    weight2, y, expert_token_nums, training_saved_state,
                                                    dispatch_output, forward_transient_workspace, &tiling, timer,
                                                    replica_descriptor);
                break;
        }
    }
#endif
}

}  // namespace

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_forward_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* x, uint8_t* topk_ids, uint8_t* topk_weights,
    uint8_t* weight1, uint8_t* weight2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* training_saved_state,
    uint8_t* dispatch_output, uint8_t* forward_transient_workspace, const uint8_t* tiling_host, uint64_t ffts_addr,
    uint8_t* replica_descriptor)
{
    (void)ffts_addr;
    const auto& tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    DispatchBf16Forward(block_dim, stream, context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums,
                        training_saved_state, dispatch_output, forward_transient_workspace, tiling, nullptr,
                        replica_descriptor);
}

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_forward_timer_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* x, uint8_t* topk_ids, uint8_t* topk_weights,
    uint8_t* weight1, uint8_t* weight2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* training_saved_state,
    uint8_t* dispatch_output, uint8_t* forward_transient_workspace, const uint8_t* tiling_host, uint64_t ffts_addr,
    uint8_t* timer, uint8_t* replica_descriptor)
{
    (void)ffts_addr;
    const auto& tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    DispatchBf16Forward(block_dim, stream, context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums,
                        training_saved_state, dispatch_output, forward_transient_workspace, tiling, timer,
                        replica_descriptor);
}
