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
#include "mega_moe_wave_bf16.hpp"
#include "stage/mega_moe_shared_bf16.hpp"

__aicore__ inline void ClearBF16FusedForwardState(GM_ADDR context, GM_ADDR state,
                                                const MegaMoeBf16TilingData& tiling)
{
    using namespace AscendC;
    using namespace MegaMoeBF16Impl;
    if constexpr (g_coreType == AIV) {
        const uint32_t blocks = get_block_num();
        const uint32_t lanes = blocks * get_subblockdim();
        const uint32_t lane = get_block_idx() * get_subblockdim() + get_subblockid();
        constexpr uint32_t kZeroWords = 1024;
        constexpr uint32_t kWordsPerBlock = 32 / sizeof(int32_t);
        TPipe pipe;
        TBuf<> buffer;
        pipe.InitBuffer(buffer, kZeroWords * sizeof(int32_t));
        auto zero = buffer.Get<int32_t>();
        Duplicate(zero, int32_t{0}, kZeroWords);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        auto clear = [&](GM_ADDR ptr, uint64_t bytes) __aicore__ {
            const uint64_t words = bytes / sizeof(int32_t);
            const uint64_t perLane = MegaMoeBF16Impl::AlignUp((words + lanes - 1) / lanes, kWordsPerBlock);
            const uint64_t first = lane * perLane;
            const uint64_t end = first + perLane < words ? first + perLane : words;
            GlobalTensor<int32_t> gm;
            gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ptr));
            for (uint64_t at = first; at < end; at += kZeroWords) {
                const uint64_t left = end - at;
                DataCopy(gm[at], zero, static_cast<uint32_t>(left < kZeroWords ? left : kZeroWords));
            }
        };
        const TrainingSavedStateLayout saved(tiling.m, tiling.k, tiling.topK, tiling.epWorldSize,
                                             tiling.expertPerRank, tiling.maxOutputSize, tiling.n,
                                             false, false, false, false);
        clear(state + saved.cumsumOffset, saved.legacyBytes - saved.cumsumOffset);
        const CompactTokenCountExchangeLayout counts(tiling.epWorldSize, tiling.expertPerRank,
                                                      tiling.compactTokenCountExchange != 0);
        const auto* ctx = reinterpret_cast<__gm__ Mc2Aclnn::Bf16MoeContext*>(context);
        auto window = reinterpret_cast<GM_ADDR>(ctx->epHcclBuffer[ctx->epRankId]);
        clear(window + kPeerDataOffset, MegaMoeBF16Impl::AlignUp(counts.payloadOffset, kAlignment512) - kPeerDataOffset);
        const auto& shared = tiling.shared;
        const uint64_t flags = (2 + MegaMoeImpl::SharedActivationChunks(shared.m)) * blocks +
                               MegaMoeImpl::SharedDownRowGroups(shared.m);
        clear(reinterpret_cast<GM_ADDR>(shared.forwardFlags),
              flags * MegaMoeImpl::INT_CACHELINE * sizeof(int32_t));
        PipeBarrier<PIPE_ALL>();
        DataSyncBarrier<MemDsbT::DDR>();
        pipe.Destroy();
    }
    // AIC publishing shared Gate/Up and AIV publishing peer arrivals both
    // require every local clear to have completed.
    SyncAll<false>();
}
#endif

template <typename TopkWeightT>
__mix__(1, 2) __global__ __aicore__
    void mega_moe_bf16_forward(GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1,
                               GM_ADDR weight2, GM_ADDR yOut, GM_ADDR expertTokenNumsOut, GM_ADDR trainingSavedStateGM,
                               GM_ADDR dispatchOutputGM, GM_ADDR forwardTransientWorkspaceGM, GM_ADDR timerAddr,
                               GM_ADDR replicaDescriptorGM, MegaMoeBf16TilingData tilingData)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    MegaMoeTrainTimerDevice timer;
    timer.Init(timerAddr);
    timer.Start(MegaMoeTrainTimer::KERNEL_TIMING);
    if (tilingData.plannerStatus) {
        // The planner event is complete on this stream. All lanes and all peers
        // must reject before route indexing or the first peer-window barrier.
        auto* status = reinterpret_cast<__gm__ int32_t*>(tilingData.plannerStatus);
        bool hasReplicas = false;
        for (uint32_t i = 0; i < tilingData.epWorldSize; ++i) {
            const int word = AscendC::ReadGmByPassDCache(status + i);
            if (word < 0) return;
            hasReplicas |= word != 0;
        }
        if (!hasReplicas) replicaDescriptorGM = nullptr;
    }
    if (tilingData.plannerStatus && tilingData.shared.forwardFlags)
        ClearBF16FusedForwardState(context, trainingSavedStateGM, tilingData);
    if constexpr (g_coreType == AscendC::AIC) {
        if (tilingData.shared.w1) MegaMoeSharedBF16::ForwardGateUp(tilingData.shared, &timer);
    }
    MegaMoeImpl::MegaMoeBF16Forward<TopkWeightT> op;
    op.Init(context, x, topkIds, topkWeights, weight1, weight2, nullptr, nullptr, nullptr, nullptr, yOut,
            expertTokenNumsOut, nullptr, nullptr, nullptr, trainingSavedStateGM, &tilingData,
            forwardTransientWorkspaceGM, dispatchOutputGM);
    op.InitForwardWorkspace(forwardTransientWorkspaceGM);
    op.SetReplicaDescriptor(replicaDescriptorGM);
    op.SetTimer(timer.Enabled() ? &timer : nullptr);
    op.Process();
    if (timer.Enabled()) AscendC::PipeBarrier<PIPE_ALL>();
    timer.End(MegaMoeTrainTimer::KERNEL_TIMING);
    timer.FlushDynamicCounts();
#endif
}

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_forward_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* x, uint8_t* topk_ids, uint8_t* topk_weights,
    uint8_t* weight1, uint8_t* weight2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* training_saved_state,
    uint8_t* dispatch_output, uint8_t* forward_transient_workspace, const uint8_t* tiling_host, uint64_t ffts_addr,
    uint8_t* replica_descriptor)
{
    (void)ffts_addr;
    const auto& tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    if (tiling.topkWeightType == 1U) {
        mega_moe_bf16_forward<float><<<block_dim, nullptr, stream>>>(
            context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums, training_saved_state,
            dispatch_output, forward_transient_workspace, nullptr, replica_descriptor, tiling);
    } else {
        mega_moe_bf16_forward<bfloat16_t><<<block_dim, nullptr, stream>>>(
            context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums, training_saved_state,
            dispatch_output, forward_transient_workspace, nullptr, replica_descriptor, tiling);
    }
}

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_forward_timer_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* x, uint8_t* topk_ids, uint8_t* topk_weights,
    uint8_t* weight1, uint8_t* weight2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* training_saved_state,
    uint8_t* dispatch_output, uint8_t* forward_transient_workspace, const uint8_t* tiling_host, uint64_t ffts_addr,
    uint8_t* timer, uint8_t* replica_descriptor)
{
    (void)ffts_addr;
    const auto& tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    if (tiling.topkWeightType == 1U) {
        mega_moe_bf16_forward<float><<<block_dim, nullptr, stream>>>(
            context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums, training_saved_state,
            dispatch_output, forward_transient_workspace, timer, replica_descriptor, tiling);
    } else {
        mega_moe_bf16_forward<bfloat16_t><<<block_dim, nullptr, stream>>>(
            context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums, training_saved_state,
            dispatch_output, forward_transient_workspace, timer, replica_descriptor, tiling);
    }
}
