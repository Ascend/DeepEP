// Copyright (c) 2026, Lu Lu
// MegaMoE BF16 forward entry (primary fp32 + save=bf16 variant + host dispatcher).
// Modified by SimpleBright_Man 2026
// Modified by xixing 2026
// Modified by guofanfeng 2026

#include "mega_moe_bf16_forward_impl.hpp"
#include "common/mega_moe_balance_layout.hpp"
#if defined(__NPU_DEVICE__)
#include "balance/moonep_rank_barrier.hpp"
#endif

namespace {

inline void DispatchBf16Forward(uint32_t block_dim, void* stream, uint8_t* context, uint8_t* x, uint8_t* topk_ids,
                                uint8_t* topk_weights, uint8_t* weight1, uint8_t* weight2, uint8_t* y,
                                uint8_t* expert_token_nums, uint8_t* training_saved_state, uint8_t* dispatch_output,
                                uint8_t* forward_transient_workspace, const MegaMoeBf16TilingData& tiling,
                                uint8_t* timer, uint8_t* replica_descriptor)
{
    using namespace MegaMoeBF16Impl;
    if (tiling.topkWeightType == 1U) {
        switch (tiling.savedGateUpMode) {
            case kSaveNone:
                mega_moe_bf16_forward_fp32_none_do(block_dim, stream, context, x, topk_ids, topk_weights, weight1,
                                                   weight2, y, expert_token_nums, training_saved_state,
                                                   dispatch_output, forward_transient_workspace, &tiling, timer,
                                                   replica_descriptor);
                break;
            case kSaveBf16:
                mega_moe_bf16_forward<float, kSaveBf16><<<block_dim, nullptr, stream>>>(
                    context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums, training_saved_state,
                    dispatch_output, forward_transient_workspace, timer, replica_descriptor, tiling);
                break;
            default:
                mega_moe_bf16_forward_fp32_mxfp8_do(block_dim, stream, context, x, topk_ids, topk_weights, weight1,
                                                    weight2, y, expert_token_nums, training_saved_state,
                                                    dispatch_output, forward_transient_workspace, &tiling, timer,
                                                    replica_descriptor);
                break;
        }
    } else {
        switch (tiling.savedGateUpMode) {
            case kSaveNone:
                mega_moe_bf16_forward_bf16_none_do(block_dim, stream, context, x, topk_ids, topk_weights, weight1,
                                                   weight2, y, expert_token_nums, training_saved_state,
                                                   dispatch_output, forward_transient_workspace, &tiling, timer,
                                                   replica_descriptor);
                break;
            case kSaveBf16:
                mega_moe_bf16_forward_bf16_bf16_do(block_dim, stream, context, x, topk_ids, topk_weights, weight1,
                                                   weight2, y, expert_token_nums, training_saved_state,
                                                   dispatch_output, forward_transient_workspace, &tiling, timer,
                                                   replica_descriptor);
                break;
            default:
                mega_moe_bf16_forward_bf16_mxfp8_do(block_dim, stream, context, x, topk_ids, topk_weights, weight1,
                                                    weight2, y, expert_token_nums, training_saved_state,
                                                    dispatch_output, forward_transient_workspace, &tiling, timer,
                                                    replica_descriptor);
                break;
        }
    }
}

}  // namespace

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_forward_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* x, uint8_t* topk_ids, uint8_t* topk_weights,
    uint8_t* weight1, uint8_t* weight2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* training_saved_state,
    uint8_t* dispatch_output, uint8_t* forward_transient_workspace, const uint8_t* tiling_host, uint64_t ffts_addr,
    uint8_t* replica_descriptor)
{
    (void)ffts_addr;
    const auto& tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    DispatchBf16Forward(block_dim, stream, context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums,
                        training_saved_state, dispatch_output, forward_transient_workspace, tiling, nullptr,
                        replica_descriptor);
}

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_forward_timer_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* x, uint8_t* topk_ids, uint8_t* topk_weights,
    uint8_t* weight1, uint8_t* weight2, uint8_t* y, uint8_t* expert_token_nums, uint8_t* training_saved_state,
    uint8_t* dispatch_output, uint8_t* forward_transient_workspace, const uint8_t* tiling_host, uint64_t ffts_addr,
    uint8_t* timer, uint8_t* replica_descriptor)
{
    (void)ffts_addr;
    const auto& tiling = *reinterpret_cast<const MegaMoeBf16TilingData*>(tiling_host);
    DispatchBf16Forward(block_dim, stream, context, x, topk_ids, topk_weights, weight1, weight2, y, expert_token_nums,
                        training_saved_state, dispatch_output, forward_transient_workspace, tiling, timer,
                        replica_descriptor);
}

#if defined(__NPU_DEVICE__)
namespace {
constexpr uint32_t kReplicaRestorePingElements = 32768U;

__aicore__ inline void CopyBf16ReplicaWeights(AscendC::LocalTensor<bfloat16_t> scratch, GM_ADDR source,
                                              GM_ADDR destination, uint64_t elements, uint32_t lane, uint32_t workers,
                                              bool localSource = true)
{
    AscendC::GlobalTensor<bfloat16_t> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(source));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(destination));
    input.SetL2CacheHint(localSource ? AscendC::CacheMode::CACHE_MODE_NORMAL : AscendC::CacheMode::CACHE_MODE_DISABLE);
    output.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t slot = 0U;
    for (uint64_t begin = uint64_t(lane) * kReplicaRestorePingElements; begin < elements;
         begin += uint64_t(workers) * kReplicaRestorePingElements, slot ^= 1U) {
        const uint32_t count = elements - begin < kReplicaRestorePingElements
                                   ? static_cast<uint32_t>(elements - begin)
                                   : kReplicaRestorePingElements;
        const auto ev = slot ? EVENT_ID1 : EVENT_ID0;
        auto buf = scratch[slot * kReplicaRestorePingElements];
        AscendC::DataCopyExtParams cp{1U, count * uint32_t(sizeof(bfloat16_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<bfloat16_t> pad{false, 0U, 0U, 0U};
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
        AscendC::DataCopyPad(buf, input[begin], cp, pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(ev);
        AscendC::DataCopyPad(output[begin], buf, cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    AscendC::PipeBarrier<PIPE_ALL>();
}
}  // namespace
#endif

__mix__(1, 2) __global__ __aicore__ void mega_moe_bf16_restore_replica_weights(
    GM_ADDR context, GM_ADDR first, GM_ADDR second, GM_ADDR mapping, GM_ADDR output1, GM_ADDR output2,
    MegaMoeBalance::KernelConfig cfg)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    if constexpr (g_coreType == AscendC::AIV) {
        using namespace MegaMoeBalance;
        auto* ctx = reinterpret_cast<__gm__ Mc2Aclnn::Bf16MoeContext*>(context);
        GM_ADDR regions[kMaxWorld];
        for (uint32_t peer = 0; peer < cfg.world; ++peer) {
            regions[peer] = reinterpret_cast<GM_ADDR>(ctx->epHcclBuffer[peer]) + cfg.baseOffset;
        }
        const uint32_t lane = AscendC::GetBlockIdx();
        const uint32_t workers = AscendC::GetBlockNum() * 2;
        const WindowLayout layout(cfg.world, cfg.hidden, cfg.ffn, cfg.home, cfg.replicas, false, sizeof(float));
        const auto barrier = [&]() __aicore__ {
            CrossRankBarrier(regions, layout.counterOffset, cfg.rank, cfg.world, lane, workers);
        };
        barrier();
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> b;
        pipe.InitBuffer(b, 2U * kReplicaRestorePingElements * sizeof(bfloat16_t));
        auto scratch = b.Get<bfloat16_t>();
        uint32_t selected = 0;
        auto* map = reinterpret_cast<__gm__ int32_t*>(mapping);
        const uint32_t slots = cfg.home + cfg.replicas;
        for (uint32_t peer = 0; peer < cfg.world; ++peer) {
            for (uint32_t slot = cfg.home; slot < slots; ++slot) {
                const int32_t expert = ReadGmByPassDCache(map + peer * slots + slot);
                const int32_t local = expert - static_cast<int32_t>(cfg.rank * cfg.home);
                if (local >= 0 && local < static_cast<int32_t>(cfg.home)) selected |= 1U << local;
            }
        }
        for (uint32_t expert = 0; expert < cfg.home; ++expert) {
            if (!(selected & (1U << expert))) continue;
            const uint64_t w1 = expert * layout.weight1Elements * 2;
            const uint64_t w2 = expert * layout.weight2Elements * 2;
            CopyBf16ReplicaWeights(scratch, first + w1, regions[cfg.rank] + layout.weight1Offset + w1,
                                   layout.weight1Elements, lane, workers);
            CopyBf16ReplicaWeights(scratch, second + w2, regions[cfg.rank] + layout.weight2Offset + w2,
                                   layout.weight2Elements, lane, workers);
        }
        barrier();
        for (uint32_t slot = 0; slot < cfg.replicas; ++slot) {
            const int32_t logical = ReadGmByPassDCache(map + cfg.rank * slots + cfg.home + slot);
            if (logical < 0) continue;
            const uint32_t owner = static_cast<uint32_t>(logical) / cfg.home;
            const uint32_t expert = static_cast<uint32_t>(logical) % cfg.home;
            const uint64_t srcW1 = uint64_t(expert) * layout.weight1Elements * 2;
            const uint64_t srcW2 = uint64_t(expert) * layout.weight2Elements * 2;
            const uint64_t dstW1 = uint64_t(slot) * layout.weight1Elements * 2;
            const uint64_t dstW2 = uint64_t(slot) * layout.weight2Elements * 2;
            CopyBf16ReplicaWeights(scratch, regions[owner] + layout.weight1Offset + srcW1, output1 + dstW1,
                                   layout.weight1Elements, lane, workers, false);
            CopyBf16ReplicaWeights(scratch, regions[owner] + layout.weight2Offset + srcW2, output2 + dstW2,
                                   layout.weight2Elements, lane, workers, false);
        }
        barrier();
        AscendC::PipeBarrier<PIPE_ALL>();
        pipe.Destroy();
    }
#endif
}

extern "C" __attribute__((visibility("default"))) void mega_moe_bf16_restore_replica_weights_do(
    uint32_t block_dim, void* stream, uint8_t* context, uint8_t* first, uint8_t* second, uint8_t* mapping,
    uint8_t* output1, uint8_t* output2, const MegaMoeBalance::KernelConfig* config)
{
    mega_moe_bf16_restore_replica_weights<<<block_dim, nullptr, stream>>>(context, first, second, mapping, output1,
                                                                          output2, *config);
}
