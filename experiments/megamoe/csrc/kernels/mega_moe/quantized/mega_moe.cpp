// Copyright (c) 2026, Lu Lu
// MegaMoE direct-call entry for the shared DeepEP kernel library.
// Keep the wave implementations and their tiling layout independent of the launcher.
// Modified by SimpleBright_Man 2026
#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "mega_moe_optimized_launch.hpp"
#include "mega_moe_tiling.hpp"
#include "common/mega_moe_constants.hpp"
#include "common/ll_window_layout.hpp"
#include "common/mega_moe_aiv1_ub_layout.hpp"
#include "common/aiv1_async_events.hpp"
#include <stdexcept>
#include <string>
#include <type_traits>
#if defined(__NPU_DEVICE__)
#include "mega_moe_wave_a8w8.hpp"
#include "mega_moe_wave_a8w4.hpp"
#endif

using namespace AscendC;

// Explicit types replace asc_opc dtype/format/tiling-key specialisation.
// A8W4's existing matmul prologue continues to interpret weights as NZ/C0_32.
// Batch scheduling preserves the old ACL schemMode=1 cross-core contract.
template <bool IsA8W4, bool FuseGateUp = false, bool IsA4W4 = false, unsigned LocalExperts = 0,
          bool WithTrace = true, bool RoutedOnly = false>
__schedmode__(1) __global__
    __mix__(1, 2) void mega_moe_optimized_kernel(GM_ADDR context, GM_ADDR x, GM_ADDR x_scales, GM_ADDR topk_ids,
                                                 GM_ADDR topk_weights, GM_ADDR weight1, GM_ADDR weight2,
                                                 GM_ADDR weight_scales1, GM_ADDR weight_scales2, GM_ADDR shared_weight1,
                                                 GM_ADDR shared_weight2, GM_ADDR shared_weight_scales1,
                                                 GM_ADDR shared_weight_scales2, GM_ADDR y, GM_ADDR expert_token_nums,
                                                 GM_ADDR workspace, GM_ADDR timer, MegaMoeOptimizedTilingData launch,
                                                 uint64_t ffts_addr, bool compute_replay, GM_ADDR shared_x, GM_ADDR shared_sf)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    util_set_ffts_config(ffts_addr);
    constexpr int32_t kDispatchE4M3 = 4;
#ifdef DEEPEP_LL_LOCAL
    // The last cache line of the launch packet can also hold arguments
    // of the next asynchronous operation. Specialize a private copy.
    auto tiling = launch;
#else
    // Never write through a pointer into the kernel argument packet.
    using Tiling = std::conditional_t<RoutedOnly, MegaMoeOptimizedTilingData, MegaMoeOptimizedTilingData&>;
    Tiling tiling = launch;
#endif
    if constexpr (RoutedOnly) {
        // Expose the host-validated communication and epilogue contract to
        // the inlined Wave stages. All dimensions and slot counts stay dynamic.
        static_assert(!IsA4W4 && !WithTrace && !LocalExperts);
        tiling.sharedExpertNum = 0;
        tiling.nativeLl = tiling.peerPutMode = tiling.earlyReduce = 0;
        tiling.hybridFeatures = tiling.hybridSchedule = 0;
        tiling.topkWeightsPrefetch = tiling.variableTokenCounts = 0;
        tiling.softClamp = tiling.rmsWeight = 0;
        tiling.isPerExpertWeightTensor = tiling.sharedWeightList = false;
    }
    if constexpr (LocalExperts != 0) {
        // These shapes have passed both host and collective validation. Leave
        // BS, addresses and workspace bounds dynamic. The Wave remains shared.
        static_assert(LocalExperts == 6U || LocalExperts == 7U);
#if defined(__DAV_C310_VEC__) && !ACLSHMEM_UDMA_SUPPORTED
        aclshmemi_kernel_abort("EP64 LL requires AIV UDMA support\n");
        return;
#endif
        tiling.epWorldSize = 64;
        tiling.aicNum = 32;
        tiling.blockAivNum = 64;
        tiling.moeExpertPerRank = LocalExperts;
        tiling.sharedExpertNum = 1;
        tiling.h = 5120;
        tiling.hiddenDim = 4608;
        tiling.topK = 6;
        tiling.dispatchRanksPerNode = 8;
        tiling.numMaxTokensPerRank = 1024;
        tiling.mGroupsPerWave = 2;
        tiling.nativeLl = 1;
        tiling.earlyReduce = 1;
        tiling.topkWeightsPrefetch = 1;
        tiling.peerPutMode = 1;
        tiling.variableTokenCounts = 0;
        tiling.isPerExpertWeightTensor = false;
        tiling.sharedWeightList = false;
        tiling.a4Schedule = IsA4W4 ? 15U : 0U;
        tiling.rmsWeight = 0;
        tiling.softClamp = 0;
    }
    const auto traceBuffer = WithTrace ? timer : nullptr;
    if constexpr (IsA4W4) {
        MegaMoeOptimizedImpl::MegaMoeA8W8Wave<bfloat16_t, bfloat16_t, float, fp4x2_e2m1_t,
                                              MegaMoeOptimizedImpl::E2M1_QUANT> op;
        op.Init(context, x, topk_ids, topk_weights, weight1, weight2, nullptr, weight_scales1, weight_scales2, x_scales,
                shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
                workspace, &tiling, nullptr, shared_x, shared_sf, traceBuffer);
        op.Process();
    } else if constexpr (IsA8W4) {
        MegaMoeOptimizedImpl::MegaMoeA8W4Wave<bfloat16_t, bfloat16_t, float, fp4x2_e2m1_t, kDispatchE4M3, FuseGateUp>
            op;
        op.Init(context, x, topk_ids, topk_weights, weight1, weight2, nullptr, weight_scales1, weight_scales2, x_scales,
                shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
                workspace, &tiling, nullptr, traceBuffer);
        op.SetComputeReplay(!RoutedOnly && LocalExperts == 0U && compute_replay);
        op.Process();
    } else {
        MegaMoeOptimizedImpl::MegaMoeA8W8Wave<bfloat16_t, bfloat16_t, float, fp8_e4m3fn_t, kDispatchE4M3> op;
        op.Init(context, x, topk_ids, topk_weights, weight1, weight2, nullptr, weight_scales1, weight_scales2, x_scales,
                shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
                workspace, &tiling, nullptr);
        op.Process();
    }
#endif
}

// Keep profiling and production variants on the same launch ABI.
template <bool Packed, unsigned Local, bool Trace>
void LaunchNativePlan(uint32_t blocks, uint32_t ub, void* stream,
                             const MegaMoeOptimizedTilingData& t, uint64_t ffts, uint8_t** io);

#ifdef DEEPEP_LL_LOCAL
template <bool Packed, unsigned Local, bool Trace>
void LaunchNativePlan(uint32_t blocks, uint32_t ub, void* stream,
                             const MegaMoeOptimizedTilingData& t, uint64_t ffts, uint8_t** io)
{
    mega_moe_optimized_kernel<!Packed, !Packed, Packed, Local, Trace><<<blocks, ub, stream>>>(
        io[0], io[1], io[2], io[3], io[4], io[5], io[6], io[7], io[8], io[9], io[10], io[11], io[12],
        io[13], io[14], io[15], io[16], t, ffts, false, io[17], io[18]);
}

// Keep two trace variants in one translation unit per route shape. Avoid
// forcing the NPU compiler to serialize all eight specializations.
template void LaunchNativePlan<DEEPEP_LL_PACKED, DEEPEP_LL_LOCAL, true>(
    uint32_t, uint32_t, void*, const MegaMoeOptimizedTilingData&, uint64_t, uint8_t**);
template void LaunchNativePlan<DEEPEP_LL_PACKED, DEEPEP_LL_LOCAL, false>(
    uint32_t, uint32_t, void*, const MegaMoeOptimizedTilingData&, uint64_t, uint8_t**);
#else
template <bool Packed>
static void SelectNativePlan(uint32_t blocks, uint32_t ub, void* stream, const MegaMoeOptimizedTilingData& t,
                             uint64_t ffts, uint8_t** io)
{
    if (!NativeWave::Window::specialized(t.h, t.hiddenDim / 2U, t.topK, t.moeExpertPerRank, t.sharedExpertNum)) {
        if (io[16]) LaunchNativePlan<Packed, 0U, true>(blocks, ub, stream, t, ffts, io);
        else LaunchNativePlan<Packed, 0U, false>(blocks, ub, stream, t, ffts, io);
    } else if (t.moeExpertPerRank == 6U) {
        if (io[16]) LaunchNativePlan<Packed, 6U, true>(blocks, ub, stream, t, ffts, io);
        else LaunchNativePlan<Packed, 6U, false>(blocks, ub, stream, t, ffts, io);
    } else {
        if (io[16]) LaunchNativePlan<Packed, 7U, true>(blocks, ub, stream, t, ffts, io);
        else LaunchNativePlan<Packed, 7U, false>(blocks, ub, stream, t, ffts, io);
    }
}

extern "C" __attribute__((visibility("default"))) void mega_moe_optimized_kernel_do(
    uint32_t block_dim, uint32_t ub_bytes, void* stream, bool is_a8w4, uint8_t* context, uint8_t* x, uint8_t* x_scales,
    uint8_t* topk_ids, uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2, uint8_t* weight_scales1,
    uint8_t* weight_scales2, uint8_t* shared_weight1, uint8_t* shared_weight2, uint8_t* shared_weight_scales1,
    uint8_t* shared_weight_scales2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* workspace, uint8_t* timer,
    const uint8_t* tiling_host, uint64_t ffts_addr, bool compute_replay, uint8_t* x_fp4, uint8_t* x_fp4_sf)
{
    const auto& tiling = *reinterpret_cast<const MegaMoeOptimizedTilingData*>(tiling_host);
    static_assert(sizeof(MegaMoeOptimizedTilingData) == 248, "MegaMoE tiling ABI changed");
    const bool packed = tiling.groupedMatmulMode == MegaMoeOptimizedImpl::GROUPED_MATMUL_MODE_A4W4;
    if (tiling.nativeLl) {
        if (!tiling.llChannels || compute_replay || !x_scales || (packed && (!x_fp4 || !x_fp4_sf)) ||
            !NativeWave::Window::fits(tiling.h, tiling.topK, tiling.sharedExpertNum) ||
            !tiling.moeExpertPerRank || tiling.moeExpertPerRank > NativeWave::Window::MaxLocal ||
            tiling.hiddenDim < 512 || tiling.hiddenDim > 8192 || tiling.hiddenDim % 512 ||
            (tiling.sharedExpertNum && (!shared_weight1 || !shared_weight2 ||
                                         !shared_weight_scales1 || !shared_weight_scales2)))
            throw std::invalid_argument("Incomplete native LL plan");
        uint8_t* io[]{context, packed ? x_fp4 : x, packed ? x_fp4_sf : x_scales, topk_ids, topk_weights,
                      weight1, weight2, weight_scales1, weight_scales2, shared_weight1, shared_weight2,
                      shared_weight_scales1, shared_weight_scales2, y, expert_token_nums, workspace, timer,
                      packed ? x : nullptr, packed ? x_scales : nullptr};
        if (packed) SelectNativePlan<true>(block_dim, ub_bytes, stream, tiling, ffts_addr, io);
        else SelectNativePlan<false>(block_dim, ub_bytes, stream, tiling, ffts_addr, io);
        return;
    }
    if (packed) {
        if (!x_fp4 || !x_fp4_sf || compute_replay) throw std::invalid_argument("Invalid A4W4 input");
        mega_moe_optimized_kernel<false, false, true><<<block_dim, ub_bytes, stream>>>(
            context, x_fp4, x_fp4_sf, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, timer, tiling, ffts_addr, false, x, x_scales);
        return;
    }
    if (is_a8w4) {
        using MegaMoeOptimizedImpl::Aiv1ResidentUbLayout;
        static_assert(Aiv1ResidentUbLayout::MetaWords == MegaMoeOptimizedImpl::META_INFO_SIZE &&
                      Aiv1ResidentUbLayout::MetaWords == MegaMoeOptimizedImpl::INT32_PER_256B);
        const uint32_t slots = MegaMoeOptimizedImpl::Aiv1AsyncEvents::CombineSlots;
        const auto& config = tiling.dispatchBufferConfig;
        const auto resident = MegaMoeOptimizedImpl::MakeAiv1ResidentUbLayout(
            tiling.h, tiling.epWorldSize, tiling.moeExpertPerRank, config.routeItemsPerBatch, config.bufferCount,
            config.copyBufferBytes, slots, 1U, tiling.topkWeightsPrefetch != 0, tiling.nativeLl != 0);
        // 共享和路由激活复用同一块 UB，发射前检查它与通信区的总容量。
        if (!resident.valid || config.bufferCount > MegaMoeOptimizedImpl::Aiv1AsyncEvents::DispatchSlots ||
            resident.end > ub_bytes || resident.end > 256U * 1024U) {
            throw std::invalid_argument("AIV1 resident UB unsupported: BS=" + std::to_string(tiling.bs) +
                                        " H=" + std::to_string(tiling.h) + " EP=" + std::to_string(tiling.epWorldSize) +
                                        " local_experts=" + std::to_string(tiling.moeExpertPerRank) +
                                        " shared=" + std::to_string(tiling.sharedExpertNum) + " required=" +
                                        std::to_string(resident.end) + " available=" + std::to_string(ub_bytes));
        }
    }
    if (!timer && !compute_replay && !tiling.sharedExpertNum && !tiling.peerPutMode && !tiling.earlyReduce &&
        !tiling.hybridFeatures && !tiling.hybridSchedule && !tiling.topkWeightsPrefetch &&
        !tiling.variableTokenCounts && !tiling.softClamp && !tiling.rmsWeight &&
        !tiling.isPerExpertWeightTensor && !tiling.sharedWeightList) {
        if (is_a8w4) {
            mega_moe_optimized_kernel<true, true, false, 0, false, true><<<block_dim, ub_bytes, stream>>>(
                context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
                shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
                workspace, nullptr, tiling, ffts_addr, false, nullptr, nullptr);
        } else {
            mega_moe_optimized_kernel<false, false, false, 0, false, true><<<block_dim, ub_bytes, stream>>>(
                context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
                shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
                workspace, nullptr, tiling, ffts_addr, false, nullptr, nullptr);
        }
        return;
    }
    if (is_a8w4) {
        // 所有合法BS均使用配对权重；与host两轮Wave预算、Python权重选择一致。
        mega_moe_optimized_kernel<true, true><<<block_dim, ub_bytes, stream>>>(
            context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, timer, tiling, ffts_addr, compute_replay, nullptr, nullptr);
    } else {
        mega_moe_optimized_kernel<false><<<block_dim, ub_bytes, stream>>>(
            context, x, x_scales, topk_ids, topk_weights, weight1, weight2, weight_scales1, weight_scales2,
            shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y, expert_token_nums,
            workspace, timer, tiling, ffts_addr, compute_replay, nullptr, nullptr);
    }
}

#endif
