// Copyright (c) 2026, Lu Lu
// Bisheng mixed-core entry with separate BF16, W8A8 and W4A8 instantiations.

#include "kernel_operator.h"
#include "tiling_a3.hpp"
#if defined(__NPU_DEVICE__) || defined(__CCE_AICORE__)
#include "mega_moe_a3_kernel.hpp"
#endif

using deepep::megamoe::a3::A3MegaMoeTiling;
using deepep::megamoe::a3::MmaMode;

#if defined(__ASC_NPU_HOST__) || defined(__NPU_ARCH__)
#define DEEPEP_A3_MIX_ENTRY __schedmode__(1) __global__ __mix__(1, 2)
#else
#define DEEPEP_A3_MIX_ENTRY __global__ __aicore__
#endif

template <MmaMode Mode>
DEEPEP_A3_MIX_ENTRY void mega_moe_a3_entry(GM_ADDR context, GM_ADDR x, GM_ADDR xScales, GM_ADDR topkIds,
                                           GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2, GM_ADDR weightScales1,
                                           GM_ADDR weightScales2, GM_ADDR bias1, GM_ADDR bias2, GM_ADDR sharedWeight1,
                                           GM_ADDR sharedWeight2, GM_ADDR sharedScales1, GM_ADDR sharedScales2,
                                           GM_ADDR sharedBias1, GM_ADDR sharedBias2, GM_ADDR y, GM_ADDR expertTokenNums,
                                           GM_ADDR workspace, A3MegaMoeTiling tiling, uint64_t fftsAddr)
{
#if defined(KERNEL_TASK_TYPE_DEFAULT) && !defined(__ASC_NPU_HOST__) && !defined(__NPU_ARCH__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
#if defined(__NPU_DEVICE__) || defined(__CCE_AICORE__)
    AscendC::SetSyncBaseAddr(fftsAddr);
    deepep::megamoe::a3::device::MegaMoeA3Op<Mode> op;
    op.Run(context, x, xScales, topkIds, topkWeights, weight1, weight2, weightScales1, weightScales2, bias1, bias2,
           sharedWeight1, sharedWeight2, sharedScales1, sharedScales2, sharedBias1, sharedBias2, y, expertTokenNums,
           workspace, tiling);
#else
    (void)context;
    (void)x;
    (void)xScales;
    (void)topkIds;
    (void)topkWeights;
    (void)weight1;
    (void)weight2;
    (void)weightScales1;
    (void)weightScales2;
    (void)bias1;
    (void)bias2;
    (void)sharedWeight1;
    (void)sharedWeight2;
    (void)sharedScales1;
    (void)sharedScales2;
    (void)sharedBias1;
    (void)sharedBias2;
    (void)y;
    (void)expertTokenNums;
    (void)workspace;
    (void)tiling;
    (void)fftsAddr;
#endif
}

extern "C" __attribute__((visibility("default"))) void mega_moe_a3_launch(
    uint32_t block_dim, void* stream, const uint8_t* context, const uint8_t* x, const uint8_t* x_scales,
    const uint8_t* topk_ids, const uint8_t* topk_weights, const uint8_t* weight1, const uint8_t* weight2,
    const uint8_t* weight_scales1, const uint8_t* weight_scales2, const uint8_t* bias1, const uint8_t* bias2,
    const uint8_t* shared_weight1, const uint8_t* shared_weight2, const uint8_t* shared_scales1,
    const uint8_t* shared_scales2, const uint8_t* shared_bias1, const uint8_t* shared_bias2, uint8_t* y,
    uint8_t* expert_token_nums, uint8_t* workspace, const A3MegaMoeTiling* tiling, uint64_t ffts_addr)
{
    auto mut = [](const uint8_t* p) { return const_cast<uint8_t*>(p); };
    const A3MegaMoeTiling t = *tiling;
    const auto mode = static_cast<MmaMode>(t.mmaMode);

    if (mode == MmaMode::kBf16) {
        mega_moe_a3_entry<MmaMode::kBf16><<<block_dim, nullptr, stream>>>(
            mut(context), mut(x), mut(x_scales), mut(topk_ids), mut(topk_weights), mut(weight1), mut(weight2),
            mut(weight_scales1), mut(weight_scales2), mut(bias1), mut(bias2), mut(shared_weight1), mut(shared_weight2),
            mut(shared_scales1), mut(shared_scales2), mut(shared_bias1), mut(shared_bias2), y, expert_token_nums,
            workspace, t, ffts_addr);
    } else if (mode == MmaMode::kW8A8) {
        mega_moe_a3_entry<MmaMode::kW8A8><<<block_dim, nullptr, stream>>>(
            mut(context), mut(x), mut(x_scales), mut(topk_ids), mut(topk_weights), mut(weight1), mut(weight2),
            mut(weight_scales1), mut(weight_scales2), mut(bias1), mut(bias2), mut(shared_weight1), mut(shared_weight2),
            mut(shared_scales1), mut(shared_scales2), mut(shared_bias1), mut(shared_bias2), y, expert_token_nums,
            workspace, t, ffts_addr);
    } else {
        mega_moe_a3_entry<MmaMode::kW4A8><<<block_dim, nullptr, stream>>>(
            mut(context), mut(x), mut(x_scales), mut(topk_ids), mut(topk_weights), mut(weight1), mut(weight2),
            mut(weight_scales1), mut(weight_scales2), mut(bias1), mut(bias2), mut(shared_weight1), mut(shared_weight2),
            mut(shared_scales1), mut(shared_scales2), mut(shared_bias1), mut(shared_bias2), y, expert_token_nums,
            workspace, t, ffts_addr);
    }
}
