// Copyright (c) 2026, Lu Lu

#pragma once

#include "kernel_launch.hpp"
#include "mega_moe_quantized_tiling.hpp"
#include "mega_moe_optimized_tiling.hpp"
#include "quantized_tiling_abi.hpp"

namespace deepep::megamoe {

struct WeightAddresses {
    uint8_t* w1;
    uint8_t* w2;
    uint8_t* s1;
    uint8_t* s2;

    // TensorList stores four rows of device pointers, one per weight/scale.
    static WeightAddresses FromTable(int64_t* rows, int64_t experts)
    {
        return {reinterpret_cast<uint8_t*>(rows), reinterpret_cast<uint8_t*>(rows + experts),
                reinterpret_cast<uint8_t*>(rows + 2 * experts), reinterpret_cast<uint8_t*>(rows + 3 * experts)};
    }
};

struct QuantizedInputs {
    uint32_t block_dim;
    uint32_t ub_bytes;
    void* stream;
    bool is_a8w4;
    uint8_t* context;
    uint8_t* x;
    uint8_t* x_scales;
    uint8_t* topk_ids;
    uint8_t* topk_weights;
    WeightAddresses routed;
    WeightAddresses shared;
    uint8_t* y;
    uint8_t* expert_tokens;
    uint8_t* workspace;
    uint8_t* timer;
    uint64_t ffts;
};

// Keep the tiling reference and its options together until the C ABI boundary.
// The launchers synchronously copy tiling by value into the kernel packet.
enum class SharedWeightType : uint8_t { None, FP4, FP8 };
enum class ComputeMode : uint8_t { Normal, Replay };

struct LegacyLaunch {
    const MegaMoeTilingData& tiling;
    SharedWeightType shared_weight;
};

struct OptimizedLaunch {
    const MegaMoeOptimizedTilingData& tiling;
    ComputeMode compute_mode;
    uint8_t* x_fp4;
    uint8_t* x_fp4_sf;
};

inline void LaunchQuantized(const QuantizedInputs& in, const LegacyLaunch& launch)
{
    mega_moe_kernel_do(in.block_dim, in.ub_bytes, in.stream, in.is_a8w4, in.context, in.x, in.x_scales, in.topk_ids,
                       in.topk_weights, in.routed.w1, in.routed.w2, in.routed.s1, in.routed.s2, in.shared.w1,
                       in.shared.w2, in.shared.s1, in.shared.s2, in.y, in.expert_tokens, in.workspace, in.timer,
                       reinterpret_cast<const uint8_t*>(&launch.tiling), in.ffts,
                       launch.shared_weight == SharedWeightType::FP8);
}

inline void LaunchQuantized(const QuantizedInputs& in, const OptimizedLaunch& launch)
{
    mega_moe_optimized_kernel_do(in.block_dim, in.ub_bytes, in.stream, in.is_a8w4, in.context, in.x, in.x_scales,
                                 in.topk_ids, in.topk_weights, in.routed.w1, in.routed.w2, in.routed.s1, in.routed.s2,
                                 in.shared.w1, in.shared.w2, in.shared.s1, in.shared.s2, in.y, in.expert_tokens,
                                 in.workspace, in.timer, reinterpret_cast<const uint8_t*>(&launch.tiling), in.ffts,
                                 launch.compute_mode == ComputeMode::Replay, launch.x_fp4, launch.x_fp4_sf);
}

}  // namespace deepep::megamoe
