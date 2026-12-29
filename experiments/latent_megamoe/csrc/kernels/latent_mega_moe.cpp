// Copyright (c) 2026, Lu Lu
// LatentMegaMoE A4W4 and A8W4 inference kernels.
// Modified by SimpleBright_Man 2026
// Modified by xixing 2026
// Modified by guofanfeng 2026

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "kernel_launch.hpp"
#include "latent_launch.hpp"
#include "latent_schedule.hpp"
#include "mega_moe_quantized_tiling.hpp"
#include "common/mega_moe_constants.hpp"
#include <type_traits>
#include <stdexcept>
#if defined(__NPU_DEVICE__)
#include "latent_projection.hpp"
#include "latent_router.hpp"
#include "mega_moe_wave_a8w8.hpp"
#include "mega_moe_wave_a8w4.hpp"
#include "common/shared_ffn_stages.hpp"
#include "latent_a4_prefill.hpp"
#endif

using namespace AscendC;

// Explicit types replace asc_opc dtype/format/tiling-key specialisation.
// A8W4's existing matmul prologue continues to interpret weights as NZ/C0_32.
// Batch scheduling preserves the old ACL schemMode=1 cross-core contract.
template <bool IsA8W4, bool FuseGateUp = false, bool SharedFp8 = false, bool DualUb = false>
__schedmode__(1) __global__
    __mix__(1, 2) void latent_mega_moe_kernel(GM_ADDR context, GM_ADDR x, GM_ADDR x_scales, GM_ADDR topk_ids,
                                              GM_ADDR topk_weights, GM_ADDR weight1, GM_ADDR weight2,
                                              GM_ADDR weight_scales1, GM_ADDR weight_scales2, GM_ADDR shared_weight1,
                                              GM_ADDR shared_weight2, GM_ADDR shared_weight_scales1,
                                              GM_ADDR shared_weight_scales2, GM_ADDR y, GM_ADDR expert_token_nums,
                                              GM_ADDR workspace, GM_ADDR timer, MegaMoeTilingData tiling,
                                              uint64_t ffts_addr, ProjectionArgs projection)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    util_set_ffts_config(ffts_addr);
    if constexpr (!IsA8W4) {
        Latent::Router::Run(projection, topk_ids, topk_weights);
    }
    if constexpr (!IsA8W4 && g_coreType == AIV) {
        if (projection.mx.experts) {
            auto* flags = reinterpret_cast<__gm__ int32_t*>(projection.mx.flags);
            const uint32_t count = 3U * GetBlockNum() + projection.mx.experts * ((projection.rows + 255U) / 256U);
            for (uint32_t i = GetBlockIdx(); i < count; i += 2U * GetBlockNum())
                WriteGmByPassDCache(flags + i * MegaMoeImpl::INT_CACHELINE, 0);
        }
    }
    if constexpr (IsA8W4) Latent::QuantInput(projection, (GM_ADDR)projection.input, projection.hidden);
    constexpr int32_t kDispatchE4M3 = 4;
    if constexpr (IsA8W4) {
        MegaMoeImpl::MegaMoeA8W4Wave<bfloat16_t, bfloat16_t, float, fp4x2_e2m1_t, kDispatchE4M3,
                                     MegaMoeImpl::COMBINE_NO_QUANT, false, FuseGateUp,
                                     std::conditional_t<SharedFp8, fp8_e4m3fn_t, fp4x2_e2m1_t>>
            op;
        op.Init(context, x, topk_ids, topk_weights, weight1, weight2, nullptr, weight_scales1, weight_scales2, x_scales,
                shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
                workspace, &tiling, nullptr, timer);
        op.PrepareProjection(projection);
        op.Process();
    } else {
        // The generic wave is specialized for packed E2M1 in both GMMs.
        MegaMoeImpl::MegaMoeA8W8Wave<bfloat16_t, bfloat16_t, float, fp4x2_e2m1_t, MegaMoeImpl::E2M1_QUANT,
                                     MegaMoeImpl::COMBINE_NO_QUANT, false, false, DualUb>
            op;
        op.Init(context, x, topk_ids, topk_weights, weight1, weight2, nullptr, weight_scales1, weight_scales2, x_scales,
                shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
                workspace, &tiling, nullptr);
        op.PrepareProjection(projection);
        if (projection.mx.experts) {
            MegaMoeImpl::RunLatentA4Shared(op, projection, tiling.clampLimit);
            return;
        }
        op.Process();
    }
    Latent::Finish(projection, y);
#endif
}

extern "C" __attribute__((visibility("default"))) void latent_mega_moe_kernel_do(
    uint32_t block_dim, uint32_t ub_bytes, void* stream, bool is_a8w4, uint8_t* context, uint8_t* x, uint8_t* x_scales,
    uint8_t* topk_ids, uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2, uint8_t* weight_scales1,
    uint8_t* weight_scales2, uint8_t* shared_weight1, uint8_t* shared_weight2, uint8_t* shared_weight_scales1,
    uint8_t* shared_weight_scales2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* workspace, uint8_t* timer,
    const uint8_t* tiling_host, uint64_t ffts_addr, bool shared_weight_fp8, const ProjectionArgs& projection)
{
    const auto& tiling = *reinterpret_cast<const MegaMoeTilingData*>(tiling_host);
    static_assert(sizeof(MegaMoeTilingData) == 224, "MegaMoE tiling ABI changed");
    if (tiling.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_MXFP4) {
        // Large prefills overlap GMM1 and delayed Combine. Keep AIV0 free for activation there.
        if (Latent::UseDualUb(tiling.bs)) {
            latent_mega_moe_kernel<false, false, false, true><<<block_dim, ub_bytes, stream>>>(
                context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
                shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
                workspace, timer, tiling, ffts_addr, projection);
            return;
        }
        latent_mega_moe_kernel<false><<<block_dim, ub_bytes, stream>>>(
            context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, timer, tiling, ffts_addr, projection);
        return;
    }
    // 按本次实际 BS 编译期特化；不改变 wave 预算、Dispatch/Combine 或共享专家策略。
    if (is_a8w4 && shared_weight_fp8 && tiling.bs <= MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS) {
        latent_mega_moe_kernel<true, true, true><<<block_dim, ub_bytes, stream>>>(
            context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, timer, tiling, ffts_addr, projection);
    } else if (is_a8w4 && shared_weight_fp8) {
        latent_mega_moe_kernel<true, false, true><<<block_dim, ub_bytes, stream>>>(
            context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, timer, tiling, ffts_addr, projection);
    } else if (is_a8w4 && tiling.bs <= MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS) {
        latent_mega_moe_kernel<true, true><<<block_dim, ub_bytes, stream>>>(
            context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, timer, tiling, ffts_addr, projection);
    } else if (is_a8w4) {
        latent_mega_moe_kernel<true, false><<<block_dim, ub_bytes, stream>>>(
            context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, timer, tiling, ffts_addr, projection);
    } else {
        throw std::invalid_argument("LatentMegaMoE requires A4W4 or A8W4 routed experts");
    }
}
