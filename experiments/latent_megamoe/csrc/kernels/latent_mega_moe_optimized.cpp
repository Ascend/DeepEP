// Copyright (c) 2026, Lu Lu
// LatentMegaMoE optimized forward entry.
// Keep the wave implementations and their tiling layout independent of the launcher.
// Modified by SimpleBright_Man 2026
#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "latent_launch.hpp"
#include "latent_schedule.hpp"
#include "quantized/mega_moe_tiling.hpp"
#include "quantized/common/mega_moe_constants.hpp"
#include "quantized/common/mega_moe_aiv1_ub_layout.hpp"
#include "quantized/common/aiv1_async_events.hpp"
#include <stdexcept>
#include <string>
#include <type_traits>
#if defined(__NPU_DEVICE__)
#include "shmem.h"
#include "latent_projection.hpp"
#include "common/shared_input_mx.hpp"
#include "quantized/mega_moe_wave_a8w4.hpp"
#endif

using namespace AscendC;

// Explicit types replace asc_opc dtype/format/tiling-key specialisation.
// A8W4's existing matmul prologue continues to interpret weights as NZ/C0_32.
// Batch scheduling preserves the old ACL schemMode=1 cross-core contract.
template <bool Preweight>
__schedmode__(1) __global__ __mix__(1, 2) void latent_mega_moe_optimized_kernel(
    GM_ADDR context, GM_ADDR x, GM_ADDR x_scales, GM_ADDR topk_ids, GM_ADDR topk_weights, GM_ADDR weight1,
    GM_ADDR weight2, GM_ADDR weight_scales1, GM_ADDR weight_scales2, GM_ADDR shared_weight1, GM_ADDR shared_weight2,
    GM_ADDR shared_weight_scales1, GM_ADDR shared_weight_scales2, GM_ADDR y, GM_ADDR expert_token_nums,
    GM_ADDR workspace, GM_ADDR timer, MegaMoeOptimizedTilingData tiling, uint64_t ffts_addr, bool compute_replay,
    ProjectionArgs projection, bool balanced_buffers)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    util_set_ffts_config(ffts_addr);
    constexpr int32_t kDispatchE4M3 = 4;
    MegaMoeOptimizedImpl::MegaMoeA8W4Wave<bfloat16_t, bfloat16_t, float, fp4x2_e2m1_t, kDispatchE4M3, true, Preweight>
        op;
    op.Init(context, x, topk_ids, topk_weights, weight1, weight2, nullptr, weight_scales1, weight_scales2, x_scales,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, &tiling, nullptr, timer);
    op.SetComputeReplay(compute_replay);
    op.SetBalancedBuffers(balanced_buffers);
    op.PrepareProjection(projection);
    op.Process();
    // ProcessOutputStage already expanded and merged the output.
    if (op.HasStripedProjection()) return;
    Latent::Finish(projection, y);
#endif
}

extern "C" __attribute__((visibility("default"))) void latent_mega_moe_optimized_kernel_do(
    uint32_t block_dim, uint32_t ub_bytes, void* stream, bool is_a8w4, uint8_t* context, uint8_t* x, uint8_t* x_scales,
    uint8_t* topk_ids, uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2, uint8_t* weight_scales1,
    uint8_t* weight_scales2, uint8_t* shared_weight1, uint8_t* shared_weight2, uint8_t* shared_weight_scales1,
    uint8_t* shared_weight_scales2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* workspace, uint8_t* timer,
    const uint8_t* tiling_host, uint64_t ffts_addr, bool compute_replay, const ProjectionArgs& projection)
{
    auto tiling = *reinterpret_cast<const MegaMoeOptimizedTilingData*>(tiling_host);
    bool balanced_buffers = false;
    static_assert(sizeof(MegaMoeOptimizedTilingData) == 256, "MegaMoE tiling ABI changed");
    if (!is_a8w4) throw std::invalid_argument("Latent optimized wave requires A8W4");
    {
        using MegaMoeOptimizedImpl::Aiv1ResidentUbLayout;
        static_assert(Aiv1ResidentUbLayout::MetaWords == MegaMoeOptimizedImpl::META_INFO_SIZE &&
                      Aiv1ResidentUbLayout::MetaWords == MegaMoeOptimizedImpl::INT32_PER_256B);
        using Events = MegaMoeOptimizedImpl::Aiv1AsyncEvents;
        auto& config = tiling.dispatchBufferConfig;
        const uint32_t weights = tiling.topkWeightsPrefetch ? tiling.topK : 0U;
        // A local tiling copy keeps the reusable plan and small batches unchanged.
        // A larger Combine ring can cost more UB than the two freed dispatch slots.
        if (tiling.bs > Latent::kPrefillRows &&
            config.bufferCount >= static_cast<int32_t>(Events::PrefillDispatchSlots)) {
            const auto candidate = MegaMoeOptimizedImpl::MakeAiv1ResidentUbLayout(
                tiling.h, tiling.epWorldSize, tiling.moeExpertPerRank, config.routeItemsPerBatch,
                Events::PrefillDispatchSlots, config.copyBufferBytes, Events::PrefillCombineSlots, 1U, weights);
            if (candidate.valid && candidate.end <= ub_bytes && candidate.end <= 256U * 1024U) {
                config.bufferCount = Events::PrefillDispatchSlots;
                balanced_buffers = true;
            }
        }
        const uint32_t slots = balanced_buffers ? Events::PrefillCombineSlots : Events::CombineSlots;
        const auto resident = MegaMoeOptimizedImpl::MakeAiv1ResidentUbLayout(
            tiling.h, tiling.epWorldSize, tiling.moeExpertPerRank, config.routeItemsPerBatch, config.bufferCount,
            config.copyBufferBytes, slots, 1U, weights);
        // 共享/路由激活使用同一64KiB credit；通信区容量错误在发射NPU前报告。
        if (!resident.valid || config.bufferCount > MegaMoeOptimizedImpl::Aiv1AsyncEvents::DispatchSlots ||
            resident.end > ub_bytes || resident.end > 256U * 1024U) {
            throw std::invalid_argument("AIV1 resident UB unsupported: BS=" + std::to_string(tiling.bs) +
                                        " H=" + std::to_string(tiling.h) + " EP=" + std::to_string(tiling.epWorldSize) +
                                        " local_experts=" + std::to_string(tiling.moeExpertPerRank) +
                                        " shared=" + std::to_string(tiling.sharedExpertNum) + " required=" +
                                        std::to_string(resident.end) + " available=" + std::to_string(ub_bytes));
        }
    }
    // 所有合法BS均使用配对权重；与host两轮Wave预算、Python权重选择一致。
    const auto launch = [&](auto preweight) {
        latent_mega_moe_optimized_kernel<decltype(preweight)::value><<<block_dim, ub_bytes, stream>>>(
            context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, timer, tiling, ffts_addr, compute_replay, projection, balanced_buffers);
    };
    if (tiling.topkWeightsPrefetch) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}
