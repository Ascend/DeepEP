// Copyright (c) 2026, Lu Lu
// MegaMoE direct-call entries for the shared DeepEP kernel library.
// Keep the wave implementations and their tiling layout independent of the launcher.
// Modified by SimpleBright_Man 2026
// Modified by xixing 2026
// Modified by guofanfeng 2026

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "kernel_launch.hpp"
#include "common/mega_moe_constants.hpp"

using namespace AscendC;

// The Host pass needs only the launch signatures and shared tiling layout.
#include "mega_moe_bf16_tiling.hpp"
#if defined(__NPU_DEVICE__)
#include "kernel_operator.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "stage/mega_moe_shared_bf16.hpp"
#include "mega_moe_bf16_backward.hpp"
#endif

template <typename TopkWeightT>
__mix__(1, 2) __global__ __aicore__
    void mega_moe_bf16_backward(GM_ADDR context, GM_ADDR gradY, GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2,
                                GM_ADDR gradX, GM_ADDR gradTopkWeights, GM_ADDR gradWeight1, GM_ADDR gradWeight2,
                                GM_ADDR trainingSavedState, GM_ADDR dispatchOutput, GM_ADDR backwardWorkspace,
                                GM_ADDR timerAddr, GM_ADDR physicalMap, uint64_t balanceOffset, uint32_t homeExperts,
                                MegaMoeBf16TilingData tilingData)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    MegaMoeTrainTimerDevice timer;
    timer.Init(timerAddr);
    timer.Start(MegaMoeTrainTimer::KERNEL_TIMING);
    MegaMoeImpl::MegaMoeBF16Backward<TopkWeightT> op;
    op.Init(context, gradY, topkWeights, weight1, weight2, gradX, gradTopkWeights, gradWeight1, gradWeight2,
            trainingSavedState, dispatchOutput, backwardWorkspace, &tilingData);
    if (tilingData.bf16Switches & kMegaMoeBf16ClearBwdControl) {
        op.ClearControlInKernel(backwardWorkspace);
        MegaMoeSharedBF16::Fence();
    }
    if (physicalMap) op.SetGradientMap(physicalMap, balanceOffset, homeExperts);
    op.SetTimer(timer.Enabled() ? &timer : nullptr);
    const bool hasShared = tilingData.shared.w1 != 0ULL;
    const bool publishDyDuringShared = hasShared && tilingData.replaySourceX != 0ULL;
    const bool overlapNoReplayDuringShared = hasShared && tilingData.replaySourceX == 0ULL;
    const bool hasInKernelRestore = tilingData.restoreReplicasInKernel != 0U && physicalMap != nullptr;
    const bool isSaveNone = tilingData.savedGateUpMode == MegaMoeBF16Impl::kSaveNone;
    const bool useGmDataGrad = MegaMoeBF16Impl::UseGmForBackwardDataGrad(tilingData.savedGateUpMode);
    const bool deferredSharedGrads = overlapNoReplayDuringShared && useGmDataGrad;
    const bool decoupledBeforeProcess = overlapNoReplayDuringShared && !useGmDataGrad;
    // In saved-mode fused shared+replay (useGmDataGrad && !isSaveNone), defer replica
    // W2 prefetch to Process()'s dynamic W2PanelStepper instead of blocking all 32 AICs
    // behind a synchronous 64-AIV RestoreReplicasDuringShared() inside MegaMoeSharedBF16::Backward.
    const bool deferReplayW2ToStepper =
        publishDyDuringShared && hasInKernelRestore && useGmDataGrad && !isSaveNone &&
        tilingData.expertPerRank <= 64U;
    const bool w2PreRestored = hasShared && hasInKernelRestore && !deferredSharedGrads && !deferReplayW2ToStepper;
    const bool w1PreRestored = hasShared && hasInKernelRestore && isSaveNone;
    if (deferredSharedGrads) {
        MegaMoeSharedBF16::BackwardPipelinedEntry(tilingData.shared, op.SharedSyncAddr(), &timer);
    } else if (decoupledBeforeProcess) {
        MegaMoeSharedBF16::BackwardDecoupled(
            tilingData.shared, op.SharedSyncAddr(), &timer,
            [&]() __aicore__ { op.RunAiv0CommDuringShared(hasInKernelRestore, isSaveNone); });
        op.AdvanceAiv1SyncCounter(2);
    } else if (hasShared) {
        MegaMoeSharedBF16::Backward(tilingData.shared, &timer,
            [&]() __aicore__ { if (publishDyDuringShared) op.PublishReplay(); },
            [&]() __aicore__ {
                if (publishDyDuringShared) {
                    op.FetchReplayAndPublishDy();
                    if (hasInKernelRestore && !deferReplayW2ToStepper) {
                        op.RestoreReplicasDuringShared(isSaveNone ? MegaMoeBackwardRestore::RestoreStage::kBoth
                                                                  : MegaMoeBackwardRestore::RestoreStage::kW2Only);
                    }
                }
            },
            publishDyDuringShared && tilingData.savedGateUpMode == MegaMoeBF16Impl::kSaveBf16
                ? op.SharedSyncAddr() : nullptr);
    } else if (tilingData.replaySourceX) {
        if constexpr (g_coreType == AscendC::AIV) {
            op.PublishReplay();
            if (!op.Hy4Pipe()) op.FetchReplay();
        }
        // HY4 fetches X and dY together in Process. Its per-expert counters
        // replace the whole-replay fence before GMM1 recomputation.
        if (!op.Hy4Pipe()) MegaMoeSharedBF16::Fence();
    }
    op.Process(op.Hy4Pipe() || publishDyDuringShared || decoupledBeforeProcess, decoupledBeforeProcess,
               w2PreRestored, w1PreRestored, deferredSharedGrads);
    if (timer.Enabled()) AscendC::PipeBarrier<PIPE_ALL>();
    timer.End(MegaMoeTrainTimer::KERNEL_TIMING);
    timer.FlushDynamicCounts();
#endif
}

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_backward_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* grad_y, uint8_t* topk_weights, uint8_t* weight1,
    uint8_t* weight2, uint8_t* grad_x, uint8_t* grad_topk_weights, uint8_t* grad_weight1, uint8_t* grad_weight2,
    uint8_t* training_saved_state, uint8_t* dispatch_output, uint8_t* backward_workspace, const uint8_t* tiling_host,
    uint64_t ffts_addr, uint32_t split_experts, uint8_t* physical_map, uint64_t balance_offset, uint32_t home_experts)
{
    (void)ffts_addr;
    auto tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    tiling.backwardSplitExperts = split_experts;
    if (tiling.topkWeightType == 1U) {
        mega_moe_bf16_backward<float><<<block_dim, nullptr, stream>>>(
            context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights, grad_weight1, grad_weight2,
            training_saved_state, dispatch_output, backward_workspace, nullptr, physical_map, balance_offset, home_experts, tiling);
    } else {
        mega_moe_bf16_backward<bfloat16_t><<<block_dim, nullptr, stream>>>(
            context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights, grad_weight1, grad_weight2,
            training_saved_state, dispatch_output, backward_workspace, nullptr, physical_map, balance_offset, home_experts, tiling);
    }
}

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_backward_timer_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* grad_y, uint8_t* topk_weights, uint8_t* weight1,
    uint8_t* weight2, uint8_t* grad_x, uint8_t* grad_topk_weights, uint8_t* grad_weight1, uint8_t* grad_weight2,
    uint8_t* training_saved_state, uint8_t* dispatch_output, uint8_t* backward_workspace, const uint8_t* tiling_host,
    uint64_t ffts_addr, uint32_t split_experts, uint8_t* timer, uint8_t* physical_map, uint64_t balance_offset,
    uint32_t home_experts)
{
    (void)ffts_addr;
    auto tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    tiling.backwardSplitExperts = split_experts;
    if (tiling.topkWeightType == 1U) {
        mega_moe_bf16_backward<float><<<block_dim, nullptr, stream>>>(
            context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights, grad_weight1, grad_weight2,
            training_saved_state, dispatch_output, backward_workspace, timer, physical_map, balance_offset, home_experts, tiling);
    } else {
        mega_moe_bf16_backward<bfloat16_t><<<block_dim, nullptr, stream>>>(
            context, grad_y, topk_weights, weight1, weight2, grad_x, grad_topk_weights, grad_weight1, grad_weight2,
            training_saved_state, dispatch_output, backward_workspace, timer, physical_map, balance_offset, home_experts, tiling);
    }
}
