// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
// Modified by guofanfeng 2026
// Modified by xixing 2026

#pragma once
#include <cstdint>
#include "kernels/mega_moe/common/mega_moe_balance_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp"

namespace MegaMoeTrainW8A8 {
struct TrainParams;
}

// Host 和 Bisheng 共享唯一入口声明；FP8 scale 非空时绕过输入量化。
extern "C" void mega_moe_kernel_do(uint32_t block_dim, uint32_t ub_bytes, void* stream, bool is_a8w4, uint8_t* context,
                                   uint8_t* x, uint8_t* x_scales, uint8_t* topk_ids, uint8_t* topk_weights,
                                   uint8_t* weight1, uint8_t* weight2, uint8_t* weight_scales1, uint8_t* weight_scales2,
                                   uint8_t* shared_weight1, uint8_t* shared_weight2, uint8_t* shared_weight_scales1,
                                   uint8_t* shared_weight_scales2, uint8_t* y, uint8_t* expert_token_nums,
                                   uint8_t* workspace, uint8_t* timer, const uint8_t* tiling_host, uint64_t ffts_addr,
                                   bool shared_weight_fp8 = false);

extern "C" void mega_moe_w8a8_inference_do(uint32_t block_dim, uint32_t ub_bytes, void* stream, uint8_t* context,
                                           uint8_t* x, uint8_t* x_scales, uint8_t* ids, uint8_t* p, uint8_t* w1,
                                           uint8_t* w2, uint8_t* s1, uint8_t* s2, uint8_t* y, uint8_t* counts,
                                           uint8_t* workspace, uint8_t* staging, const uint8_t* tiling_host,
                                           uint64_t ffts_addr, const MegaMoeImpl::SharedBF16Args* shared);

extern "C" void mega_moe_w8a8_training_forward_do(uint32_t block_dim, uint32_t ub_bytes, void* stream, uint8_t* context,
                                                  uint8_t* x, uint8_t* x_scales, uint8_t* ids, uint8_t* p, uint8_t* w1,
                                                  uint8_t* w2, uint8_t* s1, uint8_t* s2, uint8_t* y, uint8_t* counts,
                                                  uint8_t* workspace, uint8_t* dispatch, uint8_t* scales,
                                                  uint8_t* routes, uint8_t* gate_up, uint8_t* staging,
                                                  const uint8_t* tiling_host, uint64_t ffts_addr, uint8_t* timer,
                                                  const MegaMoeImpl::SharedBF16Args* shared,
                                                  MegaMoeBalance::ReplicaDescriptor replica);

extern "C" void mega_moe_w8a8_backward_do(uint32_t blocks, uint32_t ub_bytes, void* stream,
                                          const MegaMoeTrainW8A8::TrainParams* params, uint64_t ffts, uint8_t* timer);

extern "C" void mega_moe_optimized_kernel_do(
    uint32_t block_dim, uint32_t ub_bytes, void* stream, bool is_a8w4, uint8_t* context, uint8_t* x, uint8_t* x_scales,
    uint8_t* topk_ids, uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2, uint8_t* weight_scales1,
    uint8_t* weight_scales2, uint8_t* shared_weight1, uint8_t* shared_weight2, uint8_t* shared_weight_scales1,
    uint8_t* shared_weight_scales2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* workspace, uint8_t* timer,
    const uint8_t* tiling_host, uint64_t ffts_addr, bool compute_replay, uint8_t* x_fp4, uint8_t* x_fp4_sf);
#if !DEEPEP_MEGAMOE_WAVE_28
extern "C" decltype(mega_moe_optimized_kernel_do) mega_moe_optimized_kernel_do_28;
#endif

extern "C" void mega_moe_bf16_forward_kernel_do(uint32_t block_dim, void* stream, uint8_t* context, uint8_t* x,
                                                uint8_t* topk_ids, uint8_t* topk_weights, uint8_t* weight1,
                                                uint8_t* weight2, uint8_t* y, uint8_t* expert_token_nums,
                                                uint8_t* training_saved_state, uint8_t* dispatch_output,
                                                uint8_t* forward_transient_workspace, const uint8_t* tiling_host,
                                                uint64_t ffts_addr, uint8_t* replica_descriptor);

extern "C" void mega_moe_bf16_backward_kernel_do(uint32_t block_dim, void* stream, uint8_t* context, uint8_t* grad_y,
                                                 uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2,
                                                 uint8_t* grad_x, uint8_t* grad_topk_weights, uint8_t* grad_weight1,
                                                 uint8_t* grad_weight2, uint8_t* training_saved_state,
                                                 uint8_t* dispatch_output, uint8_t* backward_workspace,
                                                 const uint8_t* tiling_host, uint64_t ffts_addr,
                                                 uint32_t split_experts, uint8_t* physical_map, uint64_t balance_offset,
                                                 uint32_t home_experts);

extern "C" void mega_moe_bf16_forward_timer_kernel_do(uint32_t block_dim, void* stream, uint8_t* context, uint8_t* x,
                                                      uint8_t* topk_ids, uint8_t* topk_weights, uint8_t* weight1,
                                                      uint8_t* weight2, uint8_t* y, uint8_t* expert_token_nums,
                                                      uint8_t* training_saved_state, uint8_t* dispatch_output,
                                                      uint8_t* forward_transient_workspace, const uint8_t* tiling_host,
                                                      uint64_t ffts_addr, uint8_t* timer, uint8_t* replica_descriptor);

extern "C" void mega_moe_bf16_backward_timer_kernel_do(uint32_t block_dim, void* stream, uint8_t* context,
                                                       uint8_t* grad_y, uint8_t* topk_weights, uint8_t* weight1,
                                                       uint8_t* weight2, uint8_t* grad_x, uint8_t* grad_topk_weights,
                                                       uint8_t* grad_weight1, uint8_t* grad_weight2,
                                                       uint8_t* training_saved_state, uint8_t* dispatch_output,
                                                       uint8_t* backward_workspace, const uint8_t* tiling_host,
                                                       uint64_t ffts_addr, uint32_t split_experts, uint8_t* timer,
                                                       uint8_t* physical_map, uint64_t balance_offset,
                                                       uint32_t home_experts);
