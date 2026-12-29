// Copyright (c) 2026, Lu Lu
#pragma once

#include "projection_args.hpp"

// Extended launch ABI is private to the Latent extension.
extern "C" void latent_mega_moe_kernel_do(uint32_t block_dim, uint32_t ub_bytes, void* stream, bool is_a8w4,
                                          uint8_t* context, uint8_t* x, uint8_t* x_scales, uint8_t* topk_ids,
                                          uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2,
                                          uint8_t* weight_scales1, uint8_t* weight_scales2, uint8_t* shared_weight1,
                                          uint8_t* shared_weight2, uint8_t* shared_weight_scales1,
                                          uint8_t* shared_weight_scales2, uint8_t* y, uint8_t* expert_token_nums,
                                          uint8_t* workspace, uint8_t* timer, const uint8_t* tiling_host,
                                          uint64_t ffts_addr, bool shared_weight_fp8, const ProjectionArgs& projection);

extern "C" void latent_mega_moe_optimized_kernel_do(
    uint32_t block_dim, uint32_t ub_bytes, void* stream, bool is_a8w4, uint8_t* context, uint8_t* x, uint8_t* x_scales,
    uint8_t* topk_ids, uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2, uint8_t* weight_scales1,
    uint8_t* weight_scales2, uint8_t* shared_weight1, uint8_t* shared_weight2, uint8_t* shared_weight_scales1,
    uint8_t* shared_weight_scales2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* workspace, uint8_t* timer,
    const uint8_t* tiling_host, uint64_t ffts_addr, bool compute_replay, const ProjectionArgs& projection);
