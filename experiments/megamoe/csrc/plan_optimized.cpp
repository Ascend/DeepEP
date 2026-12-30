// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "plan_optimized.hpp"
#include "plan.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include <acl/acl.h>
#include "check.hpp"
#include "mega_moe_optimized_tiling.hpp"
#include "kernels/mega_moe/common/aiv1_async_events.hpp"
#include "kernels/mega_moe/common/mega_moe_panel_buffers.hpp"
#include "kernels/mega_moe/common/mega_moe_aiv1_ub_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_constants_quant.hpp"
#include "kernels/mega_moe/common/mega_moe_schedule_policy.hpp"
#include "kernels/mega_moe/common/mega_moe_workspace_quant.hpp"
#include "plan_quantized_buffers.hpp"

namespace deepep::megamoe {
namespace {

namespace optimized = MegaMoeOptimizedImpl;

uint32_t DispatchCopyBytes(const MegaMoeOptimizedTilingData& t)
{
    const uint32_t packing = t.groupedMatmulMode == optimized::GROUPED_MATMUL_MODE_A4W4 ? 2U : 1U;
    return optimized::MakeMxDispatchRecord(t.h, packing, optimized::RouteWeightCount(t)).quantTokenScaleAlignBytes;
}

uint32_t DispatchFixedBytes(const MegaMoeOptimizedTilingData& t)
{
    const auto& c = t.dispatchBufferConfig;
    return AlignUp(t.epWorldSize * t.moeExpertPerRank * 4U, 32U) + AlignUp(t.moeExpertPerRank * 4U, 32U) +
           c.bufferCount * (c.copyBufferBytes + 32U);
}

void SetSendMaskConfigs(MegaMoeOptimizedTilingData& t, uint64_t flag_elements, uint32_t ub)
{
    const uint32_t reset_per_core = static_cast<uint32_t>(CeilDiv(flag_elements, t.blockAivNum));
    const uint32_t reset_count =
        std::min(reset_per_core, static_cast<uint32_t>(MegaMoeOptimized::DISPATCH_RESET_BATCH));
    const uint32_t reset_bytes = AlignUp(reset_count, uint32_t{optimized::INT32_PER_256B}) * 4U;
    const uint32_t quant_out = DispatchCopyBytes(t);
    const uint32_t quant_in = AlignUp(t.h, 128U) * 2U;
    const auto input_mode = optimized::SelectInputPreparationMode(
        t.groupedMatmulMode == optimized::GROUPED_MATMUL_MODE_A8W4, t.sharedExpertNum, t.protocolBs);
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

void ConfigureWave(MegaMoeOptimized::MegaMoeOptimizedTilingData& t, uint32_t bs, const PlatformInfo& platform,
                   bool is_a8w4, bool is_a4w4)
{
    const auto h = t.h;
    const auto topk = t.topK;
    const auto hidden_dim = t.hiddenDim;
    const auto local_experts = t.moeExpertPerRank;
    t.mGroupsPerWave = optimized::CalcWaveMGroupsPerWave(is_a8w4 && !is_a4w4, bs, hidden_dim, h, platform.aic);
    if (!t.compactWave) {
        // The original Wave may split GMM1 across both vector lanes.
        const bool paired = platform.block_dim == t.aicNum && t.blockAivNum == 2U * t.aicNum;
        t.a4Schedule = is_a4w4 && paired ? 15U : 0U;
        return;
    }
    // AIV0 consumes the full FP4 gate/up tile. AIV1 owns Dispatch and row Combine.
    t.a4Schedule = is_a4w4 ? 7U : 0U;
    if (is_a4w4 && local_experts > 0) {
        // Align the wave boundary with the expected rows per expert when this
        // takes only one extra M group. Actual routing counts still define each slice.
        const uint64_t rows = static_cast<uint64_t>(bs) * topk;
        const uint64_t per_group = static_cast<uint64_t>(local_experts) * optimized::L1_TILE_M_256;
        const uint64_t groups = rows / per_group;
        const uint32_t wave = t.mGroupsPerWave;
        if (rows % per_group == 0 && groups && wave && wave % groups && groups % wave &&
            ((wave + 1U) % groups == 0 || groups % (wave + 1U) == 0)) {
            ++t.mGroupsPerWave;
        }
        // For short whole experts, an extra pair of GMM1 rounds can fill the tail of
        // the wave. Only extend it by complete experts. Slice lengths stay dynamic.
        if (bs > optimized::W4A8_WAVE_MAX_TOKENS && groups && rows % per_group == 0) {
            const uint64_t columns = (hidden_dim + optimized::L1_TILE_N - 1U) / optimized::L1_TILE_N;
            const uint64_t budget = (uint64_t{platform.aic} * 6U + columns - 1U) / columns;
            const uint64_t aligned = budget / groups * groups;
            if (aligned > t.mGroupsPerWave && aligned <= t.mGroupsPerWave * 2U) {
                t.mGroupsPerWave = static_cast<uint32_t>(aligned);
            }
        }
    }
}

int64_t WaveWorkspaceBound(MegaMoeOptimized::MegaMoeOptimizedTilingData t, const PlatformInfo& platform, bool is_a4w4,
                           int64_t bytes)
{
    // Reserve every attainable grouping at the largest input capacity. A
    // shorter batch may fit more whole Waves into the same ring than BS=max.
    auto include = [&](uint32_t rows) {
        const auto previous = t.mGroupsPerWave;
        ConfigureWave(t, rows, platform, true, is_a4w4);
        if (previous != t.mGroupsPerWave) {
            bytes = std::max(bytes, optimized::WorkspaceInfo(nullptr, &t).workspaceSize);
        }
    };
    include(1U);
    if (is_a4w4) {
        // Only full expert groups can change the FP4 schedule. The first
        // non-multiple uses the default grouping, covered by include(1).
        const uint32_t group = t.moeExpertPerRank * optimized::L1_TILE_M_256;
        const uint32_t step = group / std::gcd<uint32_t, uint32_t>(group, t.topK);
        for (uint32_t rows = step; rows <= t.numMaxTokensPerRank; rows += step) include(rows);
    }
    return bytes;
}

}  // namespace

OptimizedPlan MakeOptimizedPlan(uint32_t bs, uint32_t h, uint32_t hidden_dim, uint32_t topk, uint32_t local_experts,
                                uint32_t world, uint32_t max_tokens, uint32_t max_recv, bool is_a8w4,
                                uint32_t shared_experts, uint32_t ranks_per_node, const PlatformInfo& platform,
                                bool route_weight_before_quant, bool variable_token_counts, bool is_a4w4,
                                uint64_t ll_channels, uint32_t protocol_bs, bool all_equal, bool reserve_capacity,
                                uint32_t prefix, bool banked)
{
    static_assert(sizeof(MegaMoeOptimizedTilingData) == 256, "Optimized MegaMoE tiling ABI changed");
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
    t.groupedMatmulMode = is_a4w4   ? optimized::GROUPED_MATMUL_MODE_A4W4
                          : is_a8w4 ? optimized::GROUPED_MATMUL_MODE_A8W4
                                    : optimized::GROUPED_MATMUL_MODE_GENERAL;
    t.topoType = optimized::TOPO_TYPE_MTE;
    t.sharedExpertNum = shared_experts;
    t.peerChannels = ll_channels;
    t.panelPipeline = ll_channels != 0;
    t.topkWeightsPrefetch = route_weight_before_quant ? 1 : 0;
    t.actMode = static_cast<uint8_t>(optimized::MegaMoeActMode::SWIGLU);
    t.actSubMode = static_cast<uint8_t>(optimized::MegaMoeActSubMode::DEFAULT);
    t.activationAlpha = 1.0F;
    t.activationBeta = 1.0F;
    t.dispatchRanksPerNode = ranks_per_node;
    t.variableTokenCounts = variable_token_counts ? 1U : 0U;
    // One protocol bound for every rank. prepare() negotiates it from the actual
    // local BS values; without a negotiation this falls back to the shared
    // capacity (variable) or the local BS (fixed-count), exactly as before.
    t.protocolBs = protocol_bs ? protocol_bs : (variable_token_counts ? max_tokens : bs);
    t.allEqual = (!variable_token_counts || all_equal) ? 1U : 0U;
    TORCH_CHECK(t.protocolBs >= bs && t.protocolBs <= max_tokens && (!t.allEqual || t.protocolBs == bs),
                "Protocol BS must cover local BS, match equal batches and fit the shared capacity");
    if (t.panelPipeline) {
        // Native projections read registered rows directly, with separate
        // scale and route-weight streams. Do not budget legacy metadata or
        // apply the ordinary Wave's packed-prefix and UB constraints here.
        using MegaMoePanel::Window;
        TORCH_CHECK(Is28Core(platform) || (platform.aic == 32 && platform.aiv == 64 && platform.block_dim == 32),
                    "LL build and device core counts differ");
        TORCH_CHECK(platform.ub >= MegaMoePanel::PanelUbBytes, "Panel pipeline requires ", MegaMoePanel::PanelUbBytes,
                    " bytes of UB per AIV");
        const uint32_t inner = hidden_dim / 2U;
        const uint32_t pack = is_a4w4 ? 2U : 1U;
        // A short receiver can own hot experts selected by every other rank.
        // Size the receive bound by the negotiated protocol BS: equal calls keep
        // the local-BS bound, ragged calls use the largest local BS on any rank.
        t.maxOutputSize = std::min(max_recv, InferenceMaxRecvTokens(t.protocolBs, world, topk, local_experts));
        // The window retains its physical layout. The shared capacity bounds
        // protocolBs, while t.bs remains the actual number of local rows.
        t.numMaxTokensPerRank = max_tokens;
        t.mGroupsPerWave = 2U;
        t.dispatchBufferConfig.bufferCount = MegaMoePanel::PullLayout::slots(h, is_a4w4);
        t.dispatchBufferConfig.copyBufferBytes = h / pack + h / 32U;
        // A final partial panel for each expert occupies its own M256 slot.
        const int64_t panels = CeilDiv(static_cast<int64_t>(t.maxOutputSize), int64_t{256}) + local_experts;
        const int64_t row = (h + inner) / pack + h / 32U + inner / 32U + 2U * h + 8U;
        const int64_t routed_base = 32LL << 20;
        return {std::move(tiling), routed_base + panels * 256 * row};
    }
    // A partitioned MTE window needs the compact two-bank implementation, even
    // for a short batch that fits in one pass. LL returned above.
    t.compactWave = Is28Core(platform) || banked;
    ConfigureWave(t, bs, platform, is_a8w4, is_a4w4);
    t.numMaxTokensPerRank = max_tokens;
    // Use the agreed upper bound, never a rank-local BS, to move the return
    // base and select the extra handshake. Short calls keep the old offsets.
    if (t.compactWave) {
        t.combineBanks = banked ? 2 : 1;
        if (prefix && t.protocolBs > max_tokens - prefix) t.combinePrefixTokens = t.protocolBs - (max_tokens - prefix);
    }
    t.dispatchBufferConfig = quantized_buffers::DispatchConfig<MegaMoeOptimized::MegaMoeDispatchBufferConfig>(
        t, DispatchCopyBytes(t), platform.ub);
    if (is_a4w4) {
        // Wave reuses Dispatch scratch after draining the previous Combine.
        // Only the count prefix survives below the 64 KiB Combine tile.
        // Its metadata lives at META_INFO_TENSOR_ADDR in mega_moe_gmm2_combine.hpp.
        using Layout = optimized::Aiv1ResidentUbLayout;
        constexpr auto meta_end = (200U << 10) + Layout::CombineMetaRows * Layout::MetaWords * sizeof(int32_t);
        TORCH_CHECK(platform.ub >= meta_end && uint64_t(world) * local_experts * sizeof(int32_t) <= (64U << 10),
                    "A4W4 Wave requires 208 KiB UB and a count prefix within 64 KiB");
        // DispatchNextWave drains the previous Combine ring, but the AIC can
        // already be writing GMM1 rows at A4DispatchLimit. Split only the
        // index batch, keeping the global receive capacity and copy slots.
        constexpr uint32_t step = Layout::RouteStep;
        const uint32_t fixed = DispatchFixedBytes(t);
        TORCH_CHECK(fixed + step * sizeof(int32_t) <= Layout::A4DispatchLimit,
                    "A4W4 dispatch cannot fit an aligned route batch below the GMM1 tile");
        optimized::LimitRouteBatch(t.dispatchBufferConfig,
                                   optimized::RouteBatchCapacity(Layout::A4DispatchLimit - fixed), max_tokens);
    } else if (is_a8w4) {
        optimized::FitAiv1Dispatch(t, platform.ub, MegaMoeOptimized::MIN_DISPATCH_BUFFER_COUNT,
                                   optimized::Aiv1AsyncEvents::CombineSlots);
    }
    const optimized::WorkspaceInfo layout(nullptr, &t);
    SetSendMaskConfigs(t, layout.flagResetElementCount, platform.ub);
    quantized_buffers::SetUnpermuteConfigs<MegaMoeOptimized::MegaMoeUnpermuteBufferConfig>(t, platform.ub,
                                                                                           t.compactWave);
    const auto bytes = t.compactWave && reserve_capacity && is_a8w4
                           ? WaveWorkspaceBound(t, platform, is_a4w4, layout.workspaceSize)
                           : layout.workspaceSize;
    return {std::move(tiling), static_cast<int64_t>(bytes)};
}

int64_t OptimizedBufferSize(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden, bool is_a4w4,
                            bool ll, bool preweighted, uint32_t banks)
{
    if (ll) return MegaMoePanel::Window::bytes(hidden, topk);
    const uint32_t weight_count = preweighted ? static_cast<uint32_t>(topk) : 0U;
    const optimized::PeermemSizeParams params{tokens, topk, hidden, experts, world, 2, is_a4w4 ? 2U : 1U, weight_count};
    return AlignUp<int64_t>(optimized::EXCEPTION_DUMP_REGION_SIZE + optimized::CalcPeermemLeastSize(params, banks),
                            2LL << 20);
}

// The single-bank Wave may overlap only the packed Dispatch tail. Bound
// staging for arbitrary routing before selecting it over the two-bank plan.
CombinePrefix GetCombinePrefix(uint32_t world, uint32_t experts, uint32_t tokens, uint32_t topk, uint32_t hidden,
                               uint32_t intermediate, uint32_t bank_rows, bool is_a4w4, bool preweighted,
                               const PlatformInfo& platform, int64_t limit)
{
    if (!Is28Core(platform) || !bank_rows || bank_rows >= tokens || tokens > 65536 || world < 2 || world > 128 ||
        !experts || experts > 128 || !topk || topk > 32 || topk > world * experts || hidden < 1024 || hidden > 8192 ||
        hidden % 256 || intermediate < 256 || intermediate > 4096 || intermediate % 128)
        return {};
    const uint32_t packing = is_a4w4 ? 2U : 1U;
    const uint32_t weights = preweighted ? topk : 0U;
    const optimized::PeermemSizeParams p{tokens, topk, hidden, experts, world, 2, packing, weights};
    const int64_t bytes = optimized::EXCEPTION_DUMP_REGION_SIZE + optimized::CalcPeermemLeastSize(p);
    if (bytes <= limit) return {};
    const int64_t row = int64_t(topk) * hidden * 2;
    const auto prefix = CeilDiv(bytes - limit, row);
    const auto input = AlignUp(tokens * optimized::CalcQuantTokenScaleBytes(hidden, packing, weights), 512LL);
    if (prefix >= tokens || prefix * row > input) return {};

    // Include every grouping selectable by a smaller local batch. Compare
    // against the unbounded routed tensors at the smaller bank capacity.
    const auto received = InferenceMaxRecvTokens(tokens, world, topk, experts);
    const auto plan =
        MakeOptimizedPlan(tokens, hidden, 2U * intermediate, topk, experts, world, tokens, received, true, 1U, 0U,
                          platform, preweighted, false, is_a4w4, 0, 0, false, true, static_cast<uint32_t>(prefix));
    auto reference = *plan.tiling;
    const optimized::WorkspaceInfo layout(nullptr, &reference);
    if (!layout.slotRows || layout.flagResetElementCount > std::numeric_limits<int32_t>::max()) return {};
    reference.combinePrefixTokens = reference.mGroupsPerWave = 0U;
    reference.bs = reference.numMaxTokensPerRank = bank_rows;
    reference.maxOutputSize = InferenceMaxRecvTokens(bank_rows, world, topk, experts);
    const optimized::WorkspaceInfo baseline(nullptr, &reference);
    // Adding validity words cannot enlarge the reset UB tensor.
    if (baseline.flagResetElementCount < int64_t(platform.aiv) * MegaMoeOptimized::DISPATCH_RESET_BATCH ||
        plan.workspace_bytes > baseline.workspaceSize)
        return {};
    return {static_cast<uint32_t>(prefix), plan.workspace_bytes};
}

std::map<std::string, int64_t> Plan::flash_schedule() const
{
    if (!optimized_tiling_) return {};
    const auto& t = *optimized_tiling_;
    const auto& c = t.dispatchBufferConfig;
    using MegaMoePanel::PullLayout;
    const auto dispatch = t.panelPipeline ? PullLayout::endOffset(is_a4w4_) - PullLayout::Bases + 32U
                                          : DispatchFixedBytes(t) + c.routeItemsPerBatch * 4U;
    const auto remote = t.panelPipeline && t.peerChannels != 1U && t.epWorldSize > 8U ? t.epWorldSize - 8U : 0U;
    const uint32_t narrow = t.aicNum / 4U;
    return {
        {"uses_ll", t.panelPipeline},
        {"aic_num", t.aicNum},
        {"ctp_planes", remote ? 2 : 0},
        {"variable_token_counts", t.variableTokenCounts},
        {"all_equal", t.allEqual},
        {"protocol_bs", t.protocolBs},
        {"wave_rows", t.numMaxTokensPerRank},
        {"ll_short", t.panelPipeline && t.protocolBs <= 2U * t.aicNum},
        {"ctp_owners", std::min(remote, t.aicNum - narrow) + std::min(remote, narrow)},
        {"a4_mte_schedule", t.a4Schedule},
        {"wave_groups", t.mGroupsPerWave},
        {"payload_slots",
         t.compactWave && optimized::WorkspaceInfo(nullptr, &t).slotRows ? optimized::WorkspaceInfo::WaveSlots : 0U},
        {"dispatch_slots", c.bufferCount},
        {"row_bytes", c.copyBufferBytes},
        {"dispatch_ub_bytes", dispatch},
        {"ub_capacity_bytes", platform_.ub},
        {"combine_banks", t.panelPipeline ? 2 : (t.compactWave ? t.combineBanks : 1)},
        {"combine_prefix_tokens", t.combinePrefixTokens},
        {"combine_bank_bytes", int64_t(t.numMaxTokensPerRank) * t.topK * t.h * 2},
        {"routed_bits", is_a4w4_ ? 4 : 8}};
}

void Plan::enable_compute_replay()
{
    TORCH_CHECK(!urma_plan_, "Compute replay is not supported on URMA plans");
    TORCH_CHECK(!optimized_tiling_ || !optimized_tiling_->panelPipeline, "Early reduction requires live dispatch");
    TORCH_CHECK(optimized_available() && tiling_.groupedMatmulMode == optimized::GROUPED_MATMUL_MODE_A8W4 &&
                    tiling_.sharedExpertNum == 0,
                "Compute replay requires the optimized W4A8 kernel with no shared experts");
    TORCH_CHECK(optimized_tiling_->combineBanks <= 1, "Compute replay requires retaining all dispatched rows");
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
