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
#include "common/mega_moe_window_layout.hpp"
#include "common/mega_moe_aiv1_ub_layout.hpp"
#include "common/aiv1_async_events.hpp"
#include <stdexcept>
#include <string>
#include <type_traits>
#if defined(__NPU_DEVICE__)
#include "mega_moe_wave_a4w4.hpp"
#include "mega_moe_wave_a8w8.hpp"
#include "mega_moe_wave_a8w4.hpp"
#endif

using namespace AscendC;

// Explicit types replace asc_opc dtype/format/tiling-key specialisation.
// A8W4's existing matmul prologue continues to interpret weights as NZ/C0_32.
// Batch scheduling preserves the old ACL schemMode=1 cross-core contract.
enum class WaveMode { A8W8, A8W4, A4W4 };

template <WaveMode Mode, bool Preweight, bool RoutedOnly, bool VariableRouted>
__schedmode__(1) __global__
    __mix__(1, 2) void mega_moe_optimized_kernel(GM_ADDR context, GM_ADDR x, GM_ADDR x_scales, GM_ADDR topk_ids,
                                                 GM_ADDR topk_weights, GM_ADDR weight1, GM_ADDR weight2,
                                                 GM_ADDR weight_scales1, GM_ADDR weight_scales2, GM_ADDR shared_weight1,
                                                 GM_ADDR shared_weight2, GM_ADDR shared_weight_scales1,
                                                 GM_ADDR shared_weight_scales2, GM_ADDR y, GM_ADDR expert_token_nums,
                                                 GM_ADDR workspace, GM_ADDR timer, MegaMoeOptimizedTilingData launch,
                                                 uint64_t ffts_addr, bool compute_replay, GM_ADDR shared_x,
                                                 GM_ADDR shared_sf)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    util_set_ffts_config(ffts_addr);
    constexpr bool IsA4W4 = Mode == WaveMode::A4W4;
    constexpr bool IsA8W4 = Mode == WaveMode::A8W4;
    constexpr int32_t kDispatchE4M3 = MegaMoeOptimizedImpl::MXFP8_E4M3_COMM_QUANT;
    static_assert(!Preweight || (Mode != WaveMode::A8W8 && !RoutedOnly));
    static_assert(!VariableRouted || (RoutedOnly && IsA8W4));
    // Never write through a pointer into the kernel argument packet.
    using Tiling = std::conditional_t<RoutedOnly, MegaMoeOptimizedTilingData, MegaMoeOptimizedTilingData&>;
    Tiling tiling = launch;
    if constexpr (RoutedOnly) {
        // Expose the host-validated communication and epilogue contract to
        // the inlined Wave stages. All dimensions and slot counts stay dynamic.
        static_assert(!IsA4W4);
        tiling.sharedExpertNum = 0;
        tiling.topkWeightsPrefetch = 0;
        tiling.variableTokenCounts = VariableRouted ? 1U : 0U;
        // Variable launches keep the negotiated handshake and check local
        // route IDs again on each launch, including graph replay.
        if constexpr (!VariableRouted) {
            tiling.protocolBs = tiling.bs;
            tiling.allEqual = 1U;
        }
        tiling.softClamp = tiling.rmsWeight = 0;
        tiling.isPerExpertWeightTensor = tiling.sharedWeightList = false;
    }
    const auto traceBuffer = RoutedOnly ? nullptr : timer;
    // The peer window and workspace are reused only after all local cores have
    // finished consuming the previous chunk. All ranks take the same number of steps.
    const uint32_t rows = tiling.bs;
    const uint32_t bound = tiling.protocolBs;
    const uint32_t capacity = tiling.numMaxTokensPerRank;
    const uint32_t chunks = (bound + capacity - 1U) / capacity;
    for (uint32_t part = 0; part < chunks; ++part) {
        if (chunks > 1U) {
            const uint32_t begin = part * rows / chunks;
            // At the row limit, chunks * rows can equal 2^32.
            const uint32_t end = part + 1U == chunks ? rows : (part + 1U) * rows / chunks;
            tiling.bs = end - begin;
            tiling.protocolBs = (bound + chunks - 1U) / chunks;
            tiling.accumulateCounts = part != 0U;
            // All senders choose the destination bank from the common pass index.
            // Delay reduction only when the local row geometry remains unchanged.
            tiling.combineState = part & 1U;
            if (!tiling.rmsWeight && tiling.sharedExpertNum <= 1U && rows % chunks == 0U) {
                if (part) tiling.combineState |= MegaMoeOptimizedTilingData::ConsumePrevious;
                if (part + 1U < chunks) tiling.combineState |= MegaMoeOptimizedTilingData::DeferCurrent;
            }
        }
        if constexpr (IsA4W4) {
            MegaMoeOptimizedImpl::MegaMoeA4W4Wave<Preweight> op;
            op.Init(context, x, topk_ids, topk_weights, weight1, weight2, nullptr, weight_scales1, weight_scales2,
                    x_scales, shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y,
                    expert_token_nums, workspace, &tiling, nullptr, shared_x, shared_sf, traceBuffer);
            op.Process();
        } else if constexpr (IsA8W4) {
            MegaMoeOptimizedImpl::MegaMoeA8W4Wave<bfloat16_t, bfloat16_t, float, fp4x2_e2m1_t, kDispatchE4M3, true,
                                                  Preweight>
                op;
            op.Init(context, x, topk_ids, topk_weights, weight1, weight2, nullptr, weight_scales1, weight_scales2,
                    x_scales, shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y,
                    expert_token_nums, workspace, &tiling, nullptr, traceBuffer);
            op.SetComputeReplay(!RoutedOnly && compute_replay);
            op.Process();
        } else {
            MegaMoeOptimizedImpl::MegaMoeA8W8Wave<bfloat16_t, bfloat16_t, float, fp8_e4m3fn_t, kDispatchE4M3> op;
            op.Init(context, x, topk_ids, topk_weights, weight1, weight2, nullptr, weight_scales1, weight_scales2,
                    x_scales, shared_weight1, shared_weight2, shared_weight_scales1, shared_weight_scales2, y,
                    expert_token_nums, workspace, &tiling, nullptr);
            op.Process();
        }

        if (part + 1U == chunks) break;
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<false>();
        const uint32_t elements = tiling.bs * tiling.h;
        x += IsA4W4 ? elements / 2U : (x_scales ? elements : elements * 2U);
        if (x_scales) x_scales += elements / 32U;
        if constexpr (IsA4W4) {
            shared_x += elements;
            shared_sf += elements / 32U;
        }
        topk_ids += tiling.bs * tiling.topK * sizeof(int32_t);
        topk_weights += tiling.bs * tiling.topK * sizeof(float);
        y += elements * sizeof(bfloat16_t);
    }
#endif
}

// Keep profiling and production variants on the same launch ABI.
template <unsigned Cores, bool Packed, bool Trace, bool Preweight>
void LaunchPanelKernel(uint32_t blocks, uint32_t ub, void* stream, const MegaMoeOptimizedTilingData& t, uint64_t ffts,
                       uint8_t** io);

template <bool Packed, bool Preweight>
static void LaunchPanel(uint32_t blocks, uint32_t ub, void* stream, const MegaMoeOptimizedTilingData& t, uint64_t ffts,
                        uint8_t** io)
{
    if (blocks == 28) {
        if (io[16])
            LaunchPanelKernel<28, Packed, true, Preweight>(blocks, ub, stream, t, ffts, io);
        else
            LaunchPanelKernel<28, Packed, false, Preweight>(blocks, ub, stream, t, ffts, io);
    } else {
        if (io[16])
            LaunchPanelKernel<32, Packed, true, Preweight>(blocks, ub, stream, t, ffts, io);
        else
            LaunchPanelKernel<32, Packed, false, Preweight>(blocks, ub, stream, t, ffts, io);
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
    static_assert(sizeof(MegaMoeOptimizedTilingData) == 256, "MegaMoE tiling ABI changed");
    const bool packed = tiling.groupedMatmulMode == MegaMoeOptimizedImpl::GROUPED_MATMUL_MODE_A4W4;
    if (tiling.panelPipeline) {
        if (!tiling.peerChannels || compute_replay || !x_scales || (packed && (!x_fp4 || !x_fp4_sf)) ||
            !MegaMoePanel::Window::fits(tiling.h, tiling.topK, tiling.sharedExpertNum) ||
            !MegaMoePanel::Window::validGroup(tiling.epWorldSize, tiling.moeExpertPerRank) || tiling.hiddenDim < 512 ||
            tiling.hiddenDim > 8192 || tiling.hiddenDim % 512 ||
            (tiling.sharedExpertNum &&
             (!shared_weight1 || !shared_weight2 || !shared_weight_scales1 || !shared_weight_scales2)))
            throw std::invalid_argument("Incomplete native LL plan");
        uint8_t* io[]{context,
                      packed ? x_fp4 : x,
                      packed ? x_fp4_sf : x_scales,
                      topk_ids,
                      topk_weights,
                      weight1,
                      weight2,
                      weight_scales1,
                      weight_scales2,
                      shared_weight1,
                      shared_weight2,
                      shared_weight_scales1,
                      shared_weight_scales2,
                      y,
                      expert_token_nums,
                      workspace,
                      timer,
                      packed ? x : nullptr,
                      packed ? x_scales : nullptr};
        if (packed) {
            if (tiling.topkWeightsPrefetch)
                LaunchPanel<true, true>(block_dim, ub_bytes, stream, tiling, ffts_addr, io);
            else
                LaunchPanel<true, false>(block_dim, ub_bytes, stream, tiling, ffts_addr, io);
        } else {
            if (tiling.topkWeightsPrefetch)
                LaunchPanel<false, true>(block_dim, ub_bytes, stream, tiling, ffts_addr, io);
            else
                LaunchPanel<false, false>(block_dim, ub_bytes, stream, tiling, ffts_addr, io);
        }
        return;
    }
    if (packed && (!x_fp4 || !x_fp4_sf || compute_replay)) throw std::invalid_argument("Invalid A4W4 input");
    if (is_a8w4 && !packed) {
        using MegaMoeOptimizedImpl::Aiv1ResidentUbLayout;
        static_assert(Aiv1ResidentUbLayout::MetaWords == MegaMoeOptimizedImpl::META_INFO_SIZE &&
                      Aiv1ResidentUbLayout::MetaWords == MegaMoeOptimizedImpl::INT32_PER_256B);
        const uint32_t slots = MegaMoeOptimizedImpl::Aiv1AsyncEvents::CombineSlots;
        const auto& config = tiling.dispatchBufferConfig;
        const auto resident = MegaMoeOptimizedImpl::MakeAiv1ResidentUbLayout(
            tiling.h, tiling.epWorldSize, tiling.moeExpertPerRank, config.routeItemsPerBatch, config.bufferCount,
            config.copyBufferBytes, slots, 1U, MegaMoeOptimizedImpl::RouteWeightCount(tiling));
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
    // Choose an instantiation on the host. The matrix pipeline and the place
    // where the route weight is consumed are compile-time choices on device.
    const bool pre = tiling.topkWeightsPrefetch != 0;
    const bool plain = !timer && !compute_replay && !tiling.sharedExpertNum && !pre && !tiling.softClamp &&
                       !tiling.rmsWeight && !tiling.isPerExpertWeightTensor && !tiling.sharedWeightList;
    auto launch = [&](auto mode, auto beforeQuant, auto routedOnly, auto variableRouted) {
        constexpr auto precision = decltype(mode)::value;
        constexpr bool fp4 = precision == WaveMode::A4W4;
        constexpr bool simple = decltype(routedOnly)::value;
        mega_moe_optimized_kernel<precision, decltype(beforeQuant)::value, simple, decltype(variableRouted)::value>
            <<<block_dim, ub_bytes, stream>>>(
                context, fp4 ? x_fp4 : x, fp4 ? x_fp4_sf : x_scales, topk_ids, topk_weights, weight1, weight2,
                weight_scales1, weight_scales2, shared_weight1, shared_weight2, shared_weight_scales1,
                shared_weight_scales2, y, expert_token_nums, workspace, simple ? nullptr : timer, tiling, ffts_addr,
                compute_replay, fp4 ? x : nullptr, fp4 ? x_scales : nullptr);
    };
    auto select = [&](auto mode) {
        if constexpr (decltype(mode)::value != WaveMode::A8W8) {
            if (pre) return launch(mode, std::true_type{}, std::false_type{}, std::false_type{});
        }
        if constexpr (decltype(mode)::value == WaveMode::A8W4) {
            if (plain && tiling.variableTokenCounts)
                return launch(mode, std::false_type{}, std::true_type{}, std::true_type{});
        }
        if constexpr (decltype(mode)::value != WaveMode::A4W4) {
            if (plain) return launch(mode, std::false_type{}, std::true_type{}, std::false_type{});
        }
        launch(mode, std::false_type{}, std::false_type{}, std::false_type{});
    };
    if (packed)
        select(std::integral_constant<WaveMode, WaveMode::A4W4>{});
    else if (is_a8w4)
        select(std::integral_constant<WaveMode, WaveMode::A8W4>{});
    else
        select(std::integral_constant<WaveMode, WaveMode::A8W8>{});
}
