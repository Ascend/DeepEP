// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "plan_optimized.hpp"
#include "plan.hpp"

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

#include <acl/acl.h>
#include "check.hpp"
#include "kernels/mega_moe/quantized/mega_moe_optimized_tiling.hpp"
#include "kernels/mega_moe/quantized/common/aiv1_async_events.hpp"
#include "kernels/mega_moe/quantized/common/ll_window_layout.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_aiv1_ub_layout.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_schedule_policy.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_workspace.hpp"
#include "plan_quantized_buffers.hpp"

namespace deepep::megamoe {
namespace {

namespace optimized = MegaMoeOptimizedImpl;

uint32_t DispatchCopyBytes(const MegaMoeOptimizedTilingData& t)
{
    const uint32_t packing = t.groupedMatmulMode == optimized::GROUPED_MATMUL_MODE_A4W4 ? 2U : 1U;
    return optimized::MakeMxDispatchRecord(t.h, packing, t.topkWeightsPrefetch != 0).quantTokenScaleAlignBytes;
}

void SetSendMaskConfigs(MegaMoeOptimizedTilingData& t, uint64_t flag_elements, uint32_t ub)
{
    const uint32_t reset_per_core = static_cast<uint32_t>(CeilDiv(flag_elements, t.blockAivNum));
    const uint32_t reset_count =
        std::min(reset_per_core, static_cast<uint32_t>(MegaMoeOptimized::DISPATCH_RESET_BATCH));
    const uint32_t reset_bytes = AlignUp(reset_count, uint32_t{optimized::INT32_PER_256B}) * 4U;
    const uint32_t quant_out = DispatchCopyBytes(t);
    const uint32_t quant_in = AlignUp(t.h, 128U) * 2U;
    const auto input_mode =
        optimized::SelectInputPreparationMode(t.groupedMatmulMode == optimized::GROUPED_MATMUL_MODE_A8W4,
                                              t.sharedExpertNum, t.bs, t.variableTokenCounts != 0U);
    const uint32_t route_cores =
        input_mode == optimized::InputPreparationMode::Aiv1RouteOverlap ? t.aicNum : t.blockAivNum;
    const uint32_t max_experts = optimized::CalcSendMaskExpertCapacity(&t, route_cores);
    const uint32_t accumulator = AlignUp(max_experts * 4U, 32U);
    const uint32_t fixed = reset_bytes + 2048U + 2U * quant_out + 2U * quant_in + accumulator;
    const uint32_t experts = t.epWorldSize * t.moeExpertPerRank;
    const uint32_t base = experts / route_cores;
    const bool rail = optimized::UseDecodeRailRouting(&t);
    t.sendMaskCoreCountWithExtraExpert = experts % route_cores;
    using Config = MegaMoeOptimized::MegaMoeSendMaskBufferConfig;
    t.sendMaskConfigForCoreWithExtraExpert =
        quantized_buffers::SendMaskConfig<Config>(t, fixed, rail ? max_experts : base + 1U, ub);
    t.sendMaskConfigForCoreWithoutExtraExpert =
        quantized_buffers::SendMaskConfig<Config>(t, fixed, rail ? max_experts : base, ub);
}

}  // namespace

OptimizedPlan MakeOptimizedPlan(uint32_t bs, uint32_t h, uint32_t hidden_dim, uint32_t topk, uint32_t local_experts,
                                uint32_t world, uint32_t max_tokens, uint32_t max_recv, bool is_a8w4,
                                uint32_t shared_experts, uint32_t ranks_per_node, const PlatformInfo& platform,
                                bool route_weight_before_quant, bool variable_token_counts, bool is_a4w4,
                                bool peer_put, bool early_reduce, const WaveOptions& options)
{
    static_assert(sizeof(MegaMoeOptimizedTilingData) == 248, "Optimized MegaMoE tiling ABI changed");
    auto tiling = std::make_shared<MegaMoeOptimizedTilingData>();
    auto& t = *tiling;
    t.moeExpertPerRank = local_experts;
    t.bs = bs;
    t.h = h;
    t.hiddenDim = hidden_dim;
    t.epWorldSize = world;
    t.blockNumPerEP = std::max(1U, platform.aic / world);
    t.maxOutputSize = max_recv;
    t.topK = topk;
    t.aicNum = platform.aic;
    t.blockAivNum = platform.aiv;
    t.combineQuantMode = optimized::COMBINE_NO_QUANT;
    t.clampLimit = std::numeric_limits<float>::max();
    t.groupedMatmulMode = is_a4w4 ? optimized::GROUPED_MATMUL_MODE_A4W4 :
                          is_a8w4 ? optimized::GROUPED_MATMUL_MODE_A8W4 : optimized::GROUPED_MATMUL_MODE_GENERAL;
    t.topoType = optimized::TOPO_TYPE_MTE;
    t.sharedExpertNum = shared_experts;
    t.earlyReduce = early_reduce ? 1U : 0U;
    t.peerPutMode = peer_put ? 1U : 0U;
    t.topkWeightsPrefetch = route_weight_before_quant ? 1 : 0;
    t.actMode = static_cast<uint8_t>(optimized::MegaMoeActMode::SWIGLU);
    t.actSubMode = static_cast<uint8_t>(optimized::MegaMoeActSubMode::DEFAULT);
    t.activationAlpha = 1.0F;
    t.activationBeta = 1.0F;
    auto value = [&](const char* key, int64_t fallback = 0) {
        auto it = options.find(key);
        return it == options.end() ? fallback : it->second;
    };
    t.llChannels = static_cast<uint64_t>(value("ll_channels"));
    t.nativeLl = t.llChannels != 0;
    const auto groups = value("wave_groups");
    const auto slots = value("dispatch_slots");
    const auto mask = value("hybrid_schedule");
    const auto a4 = value("a4_mte_schedule");
    TORCH_CHECK(groups >= 0 && groups <= 32 && slots >= 0 && slots <= 16 &&
                mask >= 0 && mask < (1 << 14) && a4 >= 0 && a4 <= 15, "Invalid Wave schedule");
    TORCH_CHECK(!t.nativeLl || (peer_put && !groups && !slots && !mask && !a4 && early_reduce),
                "LL is independent of experimental Wave settings");
    t.dispatchRanksPerNode = ranks_per_node;
    t.variableTokenCounts = variable_token_counts ? 1U : 0U;
    if (t.nativeLl) {
        // Native projections read registered rows directly, with separate
        // scale and route-weight streams. Do not budget legacy metadata or
        // apply the ordinary Wave's packed-prefix and UB constraints here.
        using NativeWave::Window;
        TORCH_CHECK(platform.aic == 32 && platform.aiv == 64 && platform.block_dim == 32,
                    "EP64 LL requires 32 AIC and 64 AIV");
        const uint32_t inner = hidden_dim / 2U;
        const uint32_t pack = is_a4w4 ? 2U : 1U;
        const bool fixed = Window::specialized(h, inner, topk, local_experts, shared_experts);
        t.maxOutputSize = std::min(max_recv, InferenceMaxRecvTokens(bs, world, topk, local_experts));
        t.numMaxTokensPerRank = Window::Rows;
        t.mGroupsPerWave = 2U;
        t.a4Schedule = is_a4w4 ? 15U : 0U;
        t.dispatchBufferConfig.bufferCount = fixed ? 4 : 2;
        t.dispatchBufferConfig.copyBufferBytes = h / pack + h / 32U;
        // A final partial panel for each expert occupies its own M256 slot.
        const int64_t panels = CeilDiv(static_cast<int64_t>(t.maxOutputSize), int64_t{256}) + local_experts;
        const int64_t row = (h + inner) / pack + h / 32U + inner / 32U + 2U * h + 8U;
        const int64_t routed_base = fixed ? (16LL << 20) : (32LL << 20);
        return {std::move(tiling), routed_base + panels * 256 * row};
    }
    t.mGroupsPerWave = groups ? static_cast<uint32_t>(groups)
                              : optimized::CalcWaveMGroupsPerWave(is_a8w4 && !is_a4w4, bs, hidden_dim, h, platform.aic);
    const bool ht = !peer_put && is_a4w4 && world == 8 && !groups && !slots && !a4;
    t.a4Schedule = ht ? 15U : static_cast<uint32_t>(a4);
    t.numMaxTokensPerRank = max_tokens;
    TORCH_CHECK(!peer_put || optimized::UseFlashA8W4Wave(t), "Invalid EP64 peer wave or AIC/AIV topology");
    optimized::ConfigurePeerWave(t, is_a4w4, static_cast<uint16_t>(mask));
    t.dispatchBufferConfig = quantized_buffers::DispatchConfig<MegaMoeOptimized::MegaMoeDispatchBufferConfig>(
        t, DispatchCopyBytes(t), platform.ub);
    if (is_a8w4 && !is_a4w4) {
        optimized::FitAiv1Dispatch(t, platform.ub, MegaMoeOptimized::MIN_DISPATCH_BUFFER_COUNT,
                                   optimized::Aiv1AsyncEvents::CombineSlots, 1U, route_weight_before_quant);
    }
    if (slots) {
        TORCH_CHECK(slots >= MegaMoeOptimized::MIN_DISPATCH_BUFFER_COUNT &&
                    slots <= t.dispatchBufferConfig.bufferCount, "Dispatch slots do not fit the resident UB");
        t.dispatchBufferConfig.bufferCount = static_cast<int32_t>(slots);
    }
    const optimized::WorkspaceInfo layout(nullptr, &t);
    SetSendMaskConfigs(t, layout.flagResetElementCount, platform.ub);
    quantized_buffers::SetUnpermuteConfigs<MegaMoeOptimized::MegaMoeUnpermuteBufferConfig>(t, platform.ub);
    return {std::move(tiling), static_cast<int64_t>(layout.workspaceSize)};
}

int64_t OptimizedBufferSize(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                            bool is_a4w4, bool early_reduce, bool ll)
{
    if (ll) return NativeWave::Window::bytes(hidden, topk);
    const optimized::PeermemSizeParams params{tokens, topk, hidden, experts, world, 2, is_a4w4 ? 2U : 1U};
    const int64_t extra = early_reduce ? tokens * topk * hidden * 2 : 0;
    return AlignUp<int64_t>(optimized::EXCEPTION_DUMP_REGION_SIZE + optimized::CalcPeermemLeastSize(params) + extra,
                            2LL << 20);
}

std::map<std::string, int64_t> Plan::flash_schedule() const
{
    if (!optimized_tiling_) return {};
    const auto& t = *optimized_tiling_;
    const auto& c = t.dispatchBufferConfig;
    const auto metadata = AlignUp(t.epWorldSize * t.moeExpertPerRank * 4U, 32U) +
                          AlignUp(t.moeExpertPerRank * 4U, 32U);
    // Native LL reserves [132,164) KiB for the payload ring, peer
    // addresses, count prefix and panel directory on each pulling AIV.
    const auto dispatch = t.nativeLl ? (32U << 10)
                                     : metadata + c.routeItemsPerBatch * 4U + c.bufferCount * (c.copyBufferBytes + 32U);
    return {{"hybrid_ll", t.nativeLl}, {"ctp_planes", t.nativeLl ? 2 : 0}, {"ctp_owners", t.nativeLl ? 32 : 0},
            {"native_specialized", t.nativeLl && NativeWave::Window::specialized(
                t.h, t.hiddenDim / 2U, t.topK, t.moeExpertPerRank, t.sharedExpertNum)},
            {"a4_mte_schedule", t.a4Schedule}, {"wave_groups", t.mGroupsPerWave}, {"dispatch_slots", c.bufferCount},
            {"row_bytes", c.copyBufferBytes}, {"dispatch_ub_bytes", dispatch},
            {"ub_capacity_bytes", platform_.ub}, {"peer_put", t.peerPutMode},
            {"hybrid_effective", t.nativeLl ? 0 : t.hybridFeatures | (optimized::HybridLeading(t) ? optimized::HYBRID_LEADING : 0U) |
                                 (optimized::HybridProgress(t) ? optimized::HYBRID_PROGRESS : 0U)},
            {"hybrid_leading", optimized::HybridLeading(t)},
            {"hybrid_progress", optimized::HybridProgress(t)},
            {"combine_banks", 1 + t.earlyReduce},
            {"combine_bank_bytes", int64_t(t.numMaxTokensPerRank) * t.topK * t.h * 2},
            {"routed_bits", is_a4w4_ ? 4 : 8}};
}

void Plan::enable_compute_replay()
{
    TORCH_CHECK(!urma_plan_, "Compute replay is not supported on URMA plans");
    TORCH_CHECK(!optimized_tiling_ || !optimized_tiling_->earlyReduce, "Early reduction requires live dispatch");
    TORCH_CHECK(optimized_available() && tiling_.groupedMatmulMode == optimized::GROUPED_MATMUL_MODE_A8W4 &&
                    tiling_.sharedExpertNum == 0,
                "Compute replay requires the optimized W4A8 kernel with no shared experts");
    TORCH_CHECK(replay_counts_.defined(), "Compute replay requires a complete priming forward first");
    ASCEND_DEEPEP_CHECK_ACL(aclrtSynchronizeDevice());
    compute_replay_ = true;
}

void Plan::disable_compute_replay()
{
    compute_replay_ = false;
    replay_counts_ = torch::Tensor();
}

void Plan::prepare_local_compute(torch::Tensor data, torch::Tensor scales, torch::Tensor counts)
{
    TORCH_CHECK(local_buffer_.defined(), "prepare_local_compute requires a local-only Plan");
    CheckTensor(data, 2, "local dispatched data");
    CheckTensor(scales, 2, "local dispatched scales");
    TORCH_CHECK(data.device() == workspace_.device() && scales.device() == workspace_.device(),
                "Local input must be on the Plan device");
    TORCH_CHECK(data.element_size() == 1 && scales.element_size() == 1 && data.size(1) == tiling_.h &&
                    scales.size(0) == data.size(0) && scales.size(1) == tiling_.h / 32 &&
                    data.size(0) <= tiling_.maxOutputSize,
                "Local input must be packed E4M3 [rows,H] and E8M0 [rows,H/32] within workspace capacity");
    TORCH_CHECK(counts.defined() && counts.device().is_cpu() && counts.scalar_type() == torch::kInt32 &&
                    counts.dim() == 1 && counts.is_contiguous() && counts.numel() == tiling_.moeExpertPerRank,
                "Local counts must be contiguous CPU int32 [local_experts]");
    int64_t rows = 0;
    const auto* count_data = counts.data_ptr<int32_t>();
    for (int64_t expert = 0; expert < counts.numel(); ++expert) {
        TORCH_CHECK(count_data[expert] >= 0, "Negative local expert count: expert=", expert);
        rows += count_data[expert];
    }
    TORCH_CHECK(rows > 0 && rows == data.size(0), "Local counts sum must match nonempty dispatched rows");
    ASCEND_DEEPEP_CHECK_ACL(aclrtSynchronizeDevice());
    compute_replay_ = false;
    replay_counts_ = torch::Tensor();
    local_rows_ = 0;

    const optimized::WorkspaceInfo info(static_cast<uint8_t*>(workspace_.data_ptr()), optimized_tiling_.get());
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemcpy(info.dispatchRevDataPtr, data.nbytes(), data.data_ptr(), data.nbytes(),
                                        ACL_MEMCPY_DEVICE_TO_DEVICE));
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemcpy(info.dispatchRevScalePtr, scales.nbytes(), scales.data_ptr(), scales.nbytes(),
                                        ACL_MEMCPY_DEVICE_TO_DEVICE));

    // The MTE count table gives each AIC a copy of all local expert counts.
    const int64_t stride = AlignUp<int64_t>(counts.numel(), optimized::INT_CACHELINE);
    std::vector<int32_t> block_counts(platform_.aic * stride, 0);
    for (uint32_t block = 0; block < platform_.aic; ++block) {
        std::copy_n(count_data, counts.numel(), block_counts.data() + block * stride);
    }
    const size_t bytes = block_counts.size() * sizeof(int32_t);
    ASCEND_DEEPEP_CHECK_ACL(
        aclrtMemcpy(info.expertRevTokenNumsPtr, bytes, block_counts.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    // BF16 0xffff is NaN, so incomplete GMM2 output cannot look like a successful replay.
    const size_t output_bytes = rows * static_cast<int64_t>(tiling_.h) * sizeof(uint16_t);
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(info.gmm2MmadResPtr, output_bytes, 0xff, output_bytes));
    replay_counts_ = counts.to(workspace_.device());
    local_rows_ = rows;
    compute_replay_ = true;
}

torch::Tensor Plan::local_compute_output()
{
    TORCH_CHECK(local_buffer_.defined() && compute_replay_, "Local compute not prepared");
    auto result =
        torch::empty({local_rows_, static_cast<int64_t>(tiling_.h)}, workspace_.options().dtype(torch::kBFloat16));
    ASCEND_DEEPEP_CHECK_ACL(aclrtSynchronizeDevice());
    const optimized::WorkspaceInfo info(static_cast<uint8_t*>(workspace_.data_ptr()), optimized_tiling_.get());
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemcpy(result.data_ptr(), result.nbytes(), info.gmm2MmadResPtr, result.nbytes(),
                                        ACL_MEMCPY_DEVICE_TO_DEVICE));
    return result;
}

}  // namespace deepep::megamoe
