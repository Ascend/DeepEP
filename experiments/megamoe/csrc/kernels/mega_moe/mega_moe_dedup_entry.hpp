// Copyright (c) 2026, Lu Lu
// Shared entry-point generator for parallel EP4 S0 Dedup compilation units.

#pragma once

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "kernel_launch.hpp"
#include "mega_moe_quantized_tiling.hpp"
#include "common/mega_moe_constants.hpp"
#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "shmem.h"
#include "mega_moe_wave_a8w4.hpp"
#endif

#if defined(__NPU_DEVICE__)
template <uint8_t CombineMode, bool ExpertOrderFlag>
__aicore__ inline void RunMegaMoeDedupKernel(GM_ADDR context, GM_ADDR x, GM_ADDR x_scales, GM_ADDR topk_ids,
                                             GM_ADDR topk_weights, GM_ADDR weight1, GM_ADDR weight2,
                                             GM_ADDR weight_scales1, GM_ADDR weight_scales2, GM_ADDR shared_weight1,
                                             GM_ADDR shared_weight2, GM_ADDR shared_weight_scales1,
                                             GM_ADDR shared_weight_scales2, GM_ADDR y, GM_ADDR expert_token_nums,
                                             GM_ADDR workspace, GM_ADDR timer, MegaMoeTilingData& tiling,
                                             uint64_t ffts_addr)
{
    using namespace AscendC;
    InitSocState();
    util_set_ffts_config(ffts_addr);
    constexpr int32_t kDispatchE4M3 = 4;
    MegaMoeImpl::MegaMoeA8W4Wave<bfloat16_t, bfloat16_t, float, fp4x2_e2m1_t, kDispatchE4M3,
                                 CombineMode, false, false, fp4x2_e2m1_t, true, ExpertOrderFlag>
        op;
    op.Init(context, x, topk_ids, topk_weights, weight1, weight2, nullptr, weight_scales1, weight_scales2, x_scales,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, &tiling, nullptr, timer);
    op.Process();
}
#define MEGA_MOE_DEDUP_RUN(CombineMode, ExpertOrderFlag, ...) \
    RunMegaMoeDedupKernel<CombineMode, ExpertOrderFlag>(__VA_ARGS__)
#else
#define MEGA_MOE_DEDUP_RUN(CombineMode, ExpertOrderFlag, ...) ((void)0)
#endif

#define DEFINE_MEGA_MOE_DEDUP_ENTRY(KernelName, EntryName, ExpertOrderFlag)                                       \
    template <uint8_t CombineMode>                                                                                \
    __schedmode__(1) __global__ __mix__(1, 2) void KernelName(                                                    \
        GM_ADDR context, GM_ADDR x, GM_ADDR x_scales, GM_ADDR topk_ids, GM_ADDR topk_weights, GM_ADDR weight1,    \
        GM_ADDR weight2, GM_ADDR weight_scales1, GM_ADDR weight_scales2, GM_ADDR shared_weight1,                  \
        GM_ADDR shared_weight2, GM_ADDR shared_weight_scales1, GM_ADDR shared_weight_scales2, GM_ADDR y,          \
        GM_ADDR expert_token_nums, GM_ADDR workspace, GM_ADDR timer, MegaMoeTilingData tiling,                    \
        uint64_t ffts_addr)                                                                                       \
    {                                                                                                             \
        MEGA_MOE_DEDUP_RUN(CombineMode, ExpertOrderFlag,                                                          \
                           context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1,        \
                           weight_scales2, shared_weight1, shared_weight2, shared_weight_scales1,                 \
                           shared_weight_scales2, y, expert_token_nums, workspace, timer, tiling, ffts_addr);     \
    }                                                                                                             \
    extern "C" __attribute__((visibility("default"))) void EntryName(                                             \
        uint32_t block_dim, uint32_t ub_bytes, void* stream, bool is_a8w4, uint8_t* context, uint8_t* x,          \
        uint8_t* x_scales, uint8_t* topk_ids, uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2,          \
        uint8_t* weight_scales1, uint8_t* weight_scales2, uint8_t* shared_weight1, uint8_t* shared_weight2,       \
        uint8_t* shared_weight_scales1, uint8_t* shared_weight_scales2, uint8_t* y, uint8_t* expert_token_nums,   \
        uint8_t* workspace, uint8_t* timer, const uint8_t* tiling_host, uint64_t ffts_addr,                       \
        bool /*shared_weight_fp8*/)                                                                               \
    {                                                                                                             \
        (void)is_a8w4;                                                                                            \
        const auto& tiling = *reinterpret_cast<const MegaMoeTilingData*>(tiling_host);                            \
        static_assert(sizeof(MegaMoeTilingData) == 224, "MegaMoE tiling ABI changed");                            \
        if (tiling.combineQuantMode == MegaMoeImpl::MXFP8_E4M3_COMM_QUANT) {                                      \
            KernelName<MegaMoeImpl::MXFP8_E4M3_COMM_QUANT><<<block_dim, ub_bytes, stream>>>(                      \
                context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,   \
                shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y,                  \
                expert_token_nums, workspace, timer, tiling, ffts_addr);                                          \
        } else {                                                                                                  \
            KernelName<MegaMoeImpl::COMBINE_NO_QUANT><<<block_dim, ub_bytes, stream>>>(                           \
                context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,   \
                shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y,                  \
                expert_token_nums, workspace, timer, tiling, ffts_addr);                                          \
        }                                                                                                         \
    }
