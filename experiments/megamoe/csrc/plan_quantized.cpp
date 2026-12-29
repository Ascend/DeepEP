// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "plan.hpp"
#include "plan_optimized.hpp"
#include "kernels/mega_moe/quantized/mega_moe_optimized_tiling.hpp"
#include "plan_quantized_policy.hpp"
#include "plan_urma.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <utility>

#include <acl/acl.h>
#include "check.hpp"
#include "shmem.h"
#include "csrc/runtime/session.hpp"
#include "csrc/kernels/common/mega_moe_wave_math.hpp"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_workspace.hpp"
#include "kernels/mega_moe/mc2_common/mc2_moe_context.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_window_layout.hpp"
#include "plan_quantized_buffers.hpp"

namespace deepep::megamoe {
namespace {

// Raw launches allocate the kernel-visible WorkspaceInfo regions,
// the AscendC system workspace, and a 50 MiB reserve.
constexpr int64_t kReservedWorkspaceBytes = 50LL * 1024LL * 1024LL;

bool ReadDedupEnabled()
{
    const char* value = std::getenv("DEEPEP_MEGAMOE_DEDUP");
    const std::string_view mode = value == nullptr ? "auto" : value;
    const int enabled = ResolveDedupSetting(mode);
    TORCH_CHECK(enabled >= 0, "DEEPEP_MEGAMOE_DEDUP must be auto, off or both");
    return enabled != 0;
}

bool ReadToggle(const char* name, bool defaultOn)
{
    const char* value = std::getenv(name);
    if (value == nullptr) return defaultOn;
    const int bit = ResolveBinaryToggle(value);
    TORCH_CHECK(bit >= 0, name, " must be 0 or 1");
    return bit != 0;
}

int64_t PeerBytes(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                  bool weights, bool quantCombine = false)
{
    const MegaMoeImpl::PeermemSizeParams params{
        tokens, topk, hidden, experts, world, 2, 1, weights, quantCombine, MegaMoeImpl::TOPO_TYPE_MTE, true};
    return MegaMoeImpl::EXCEPTION_DUMP_REGION_SIZE + MegaMoeImpl::CalcPeermemLeastSize(params);
}

void CheckLlWindow(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden, int64_t shared)
{
    using MegaMoePanel::Window;
    TORCH_CHECK(Window::validGroup(world, experts) && topk <= world * experts && tokens >= 1 &&
                    tokens <= Window::Rows && Window::fits(hidden, topk, shared),
                "LL requires 2..8 ranks or up to 8 full nodes, <=128 local and <=1024 total experts, capacity 1..1024, "
                "top-k 1..16, S0/S1, "
                "H=1024..8192 aligned to 512 and (top-k + S) * H * 2 <= 208 KiB");
}

void CheckLlPlan(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden, int64_t shared,
                 int64_t intermediate, int64_t ranks_per_node, bool w4, bool preweighted, bool variable)
{
    CheckLlWindow(world, experts, tokens, topk, hidden, shared);
    (void)preweighted;
    (void)variable;
    TORCH_CHECK(ranks_per_node == std::min<int64_t>(world, 8) && w4 && intermediate >= 256 && intermediate <= 4096 &&
                    intermediate % 128 == 0,
                "LL requires one local group or eight ranks per node, W4 and fixed window geometry with "
                "intermediate_hidden=256..4096 aligned to 128");
}

void CheckA4MteWindow(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden)
{
    TORCH_CHECK(world >= 2 && world <= 128 && experts >= 1 && experts <= 128 && tokens >= 1 && tokens <= 65536 &&
                    topk >= 1 && topk <= 32 && topk <= world * experts && hidden >= 1024 && hidden <= 8192 &&
                    hidden % 256 == 0,
                "A4W4 MTE requires EP=2..128, 1..128 local experts, capacity 1..65536, "
                "top-k 1..min(32,E) and H=1024..8192 aligned to 256");
}

void CheckA4MtePlan(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden, int64_t shared,
                    int64_t intermediate, bool w4, bool variable)
{
    CheckA4MteWindow(world, experts, tokens, topk, hidden);
    TORCH_CHECK(
        w4 && shared >= 0 && shared <= 1 && intermediate >= 256 && intermediate <= 4096 && intermediate % 128 == 0,
        "A4W4 MTE requires W4, S0/S1 and I=256..4096 aligned to 128");
}

int64_t LegacyBufferSize(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden)
{
    TORCH_CHECK(world >= 2 && world <= 128 && experts >= 1 && experts <= 128 && tokens >= 1 && tokens <= 65536 &&
                    topk >= 1 && topk <= 32 && topk <= world * experts && hidden >= 1024 && hidden <= 8192 &&
                    hidden % 64 == 0,
                "Invalid buffer shape");
    int64_t bytes = PeerBytes(world, experts, tokens, topk, hidden, false);
    if (Ep4RouteShape(world, experts, topk, hidden) && tokens >= kDedupAutoMinBatch &&
        tokens <= kEp4PrefillMaxTokens && ReadDedupEnabled()) {
        bytes = std::max(bytes, PeerBytes(world, experts, tokens, topk, hidden, true));
    }
    return AlignUp<int64_t>(bytes, 2LL << 20);
}

uint32_t DispatchCopyBytes(uint32_t h, uint32_t topK, bool dedupCombine)
{
    const uint32_t token = AlignUp(h, uint32_t{256});
    const uint32_t scale = AlignUp(CeilDiv(h, uint32_t{32}), uint32_t{32});
    return token + scale + (dedupCombine ? MegaMoeImpl::DedupWeightBytes(topK) : 0U);
}

uint32_t DispatchCopyBytes(const MegaMoeTilingData& t)
{
    return DispatchCopyBytes(t.h, t.topK, (t.dedupMode & MegaMoeImpl::DEDUP_COMBINE) != 0U);
}

void SetSendMaskConfigs(MegaMoeTilingData& t, uint32_t ub)
{
    const MegaMoeImpl::WorkspaceInfo ws(nullptr, &t, 1U, t.dedupMode != 0U);
    const uint32_t reset_per_core =
        static_cast<uint32_t>(CeilDiv(static_cast<uint64_t>(ws.flagResetElementCount),
                                      static_cast<uint64_t>(t.blockAivNum)));
    const uint32_t reset_count = std::min(reset_per_core, static_cast<uint32_t>(DISPATCH_RESET_BATCH));
    const uint32_t reset_bytes = AlignUp(reset_count, uint32_t{MegaMoeImpl::INT32_PER_256B}) * 4U;
    const uint32_t quant_out = DispatchCopyBytes(t);
    const uint32_t quant_in = AlignUp(t.h, 128U) * 2U;
    const auto sharedPolicy = MegaMoeImpl::SelectSharedExpertPolicy(
        t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4, t.sharedExpertNum, t.bs);
    const uint32_t route_cores = sharedPolicy.routeAiv1Only ? t.aicNum : t.blockAivNum;
    const uint32_t max_experts = MegaMoeImpl::CalcSendMaskExpertCapacity(&t, route_cores);
    const uint32_t accumulator = AlignUp(max_experts * 4U, 32U);
    const uint32_t fixed = reset_bytes + 2048U + 2U * quant_out + 2U * quant_in + accumulator;
    const uint32_t experts = t.epWorldSize * t.moeExpertPerRank;
    const uint32_t base = experts / route_cores;
    t.sendMaskCoreCountWithExtraExpert = experts % route_cores;
    const bool rail = MegaMoeImpl::UseDecodeRailRouting(&t);
    const uint64_t capacity = t.dedupMode != 0U ? static_cast<uint64_t>(MegaMoeImpl::DedupTokenCapacity(&t)) : 0ULL;
    t.sendMaskConfigForCoreWithExtraExpert =
        quantized_buffers::SendMaskConfig<MegaMoeSendMaskBufferConfig>(t, fixed, rail ? max_experts : base + 1U, ub,
                                                                        capacity);
    t.sendMaskConfigForCoreWithoutExtraExpert =
        quantized_buffers::SendMaskConfig<MegaMoeSendMaskBufferConfig>(t, fixed, rail ? max_experts : base, ub,
                                                                        capacity);
}

void DedupSetUnpermuteConfigs(MegaMoeTilingData& t, uint32_t ub)
{
    const bool quant = t.combineQuantMode == MegaMoeImpl::MXFP8_E4M3_COMM_QUANT;
    if (quant) {
        const uint32_t scales = CeilDiv(t.h, 32U);
        const uint32_t scaleBytes = AlignUp(scales * 2U * DEQUANT_BF16_SCALE_EXPANSION, 32U) +
                                    AlignUp(scales * 4U * DEQUANT_FP32_SCALE_EXPANSION, 32U);
        TORCH_CHECK(ub >= scaleBytes, "MegaMoE MXFP8 Combine needs UB for Unpermute scales");
        ub -= scaleBytes;
    }
    quantized_buffers::SetUnpermuteConfigs<MegaMoeUnpermuteBufferConfig>(t, ub, false,
                                                                         MegaMoeImpl::DEDUP_ID_BATCH_TOKENS);
    if (quant) {
        const uint32_t slot_bytes = AlignUp(t.h * 2U, 32U) + AlignUp(t.h * 4U, 32U);
        for (const auto& c : {t.unpermuteConfigForFullTokenChunk, t.unpermuteConfigForTailTokenChunk}) {
            if (c.tokensPerBatch == 0) continue;
            TORCH_CHECK((uint64_t(c.inputBufferCount) + 1U) * slot_bytes + c.topKWeightsBufferBytes <= ub,
                        "MegaMoE MXFP8 Combine exceeds the Unpermute UB budget");
        }
    }
}

void ValidateProbe8k(const MegaMoeTilingData& t, uint32_t ub)
{
    using namespace MegaMoeImpl;
    const uint64_t fixed = AlignUp(t.moeExpertPerRank * 3U, 8U) +
        AlignUp(t.moeExpertPerRank * t.epWorldSize, 8U) + 2U * AlignUp(DedupTokenCapacity(&t), 8U) +
        AlignUp(EP4_ORDER_WORDS, 8U);
    TORCH_CHECK((fixed + 32U * EP4_PREPASS_WORDS) * sizeof(int32_t) <= DEDUP_MIN_UB_BYTES &&
                DedupCombineUbBytes(t.h, t.topK) <= ub &&
                DedupDeepDispatchUbBytes(DispatchCopyBytes(t), t.topK, t.maxOutputSize,
                                         t.moeExpertPerRank, 64U) <= ub,
                "8K probe exceeds Dedup UB budget");
    TORCH_CHECK(uint64_t(t.maxOutputSize) * t.h * sizeof(uint16_t) <= UINT32_MAX,
                "8K probe output byte offsets exceed uint32");
}

struct Ep4DedupResult {
    MegaMoeTilingData tiling{};
    int64_t workspace_bytes = 0;
};

Ep4DedupResult TryBuildEp4DedupTiling(const MegaMoeTilingData& base, int64_t intermediate, int64_t ranks_per_node,
                                      int64_t symmetric_bytes, const PlatformInfo& platform, bool same_batch)
{
    using namespace MegaMoeImpl;
    Ep4DedupResult res{};
    if (base.groupedMatmulMode != GROUPED_MATMUL_MODE_A8W4 || base.topoType != TOPO_TYPE_MTE ||
        base.combineQuantMode != COMBINE_NO_QUANT || base.topkWeightsPrefetch != 0 || base.sharedExpertNum != 0U ||
        base.topK <= 1U || platform.block_dim != base.aicNum) {
        return res;
    }
    if (!ReadDedupEnabled()) return res;

    const int64_t world = base.epWorldSize;
    const int64_t experts = base.moeExpertPerRank;
    const int64_t max_tokens = base.numMaxTokensPerRank;
    const int64_t topk = base.topK;
    const int64_t hidden = base.h;
    if (!Ep4RouteShape(world, experts, topk, hidden) || ranks_per_node != world || intermediate != 640 ||
        base.bs < kDedupAutoMinBatch || base.bs > max_tokens ||
        (same_batch ? base.bs : max_tokens) > kEp4PrefillMaxTokens) {
        return res;
    }

    const int64_t peerBytes = PeerBytes(world, experts, max_tokens, topk, hidden, true);
    if ((symmetric_bytes >= 0 && symmetric_bytes < peerBytes) || platform.ub < DEDUP_MIN_UB_BYTES) {
        return res;
    }

    MegaMoeTilingData dt = base;
    const bool compact = same_batch && dt.bs < dt.numMaxTokensPerRank;
    if (compact) {
        dt.maxOutputSize = InferenceMaxRecvTokens(dt.bs, world, topk, experts);
    }
    const bool ep4Extended = dt.bs > DEDUP_MAX_TOKENS;
    if (ep4Extended && platform.ub < EP4_8K_UB_BYTES) return res;

    // Automatically bound SwiGLU copies to 208 KiB on 950PR (< 248 KiB UB) or with EP4_UB216=1.
    const bool limitUb = ReadToggle("DEEPEP_MEGAMOE_EP4_UB216", false) || platform.ub < 248U * 1024U;
    const uint32_t dedupUb = ep4Extended && limitUb ? EP4_8K_UB_BYTES :
                             limitUb ? std::min(platform.ub, EP4_PR_UB_BYTES) : platform.ub;
    const uint32_t copyBytes = DispatchCopyBytes(dt.h, dt.topK, true);
    const bool pipelineFits = dt.h % 128U == 0U && DedupCombineUbBytes(dt.h, dt.topK) <= dedupUb;
    if (!pipelineFits) return res;

    dt.dedupMode = DEDUP_DISPATCH | DEDUP_COMBINE | DEDUP_COMBINE_PIPELINE | DEDUP_CACHED_PREPASS |
                   DEDUP_ROUTE_BATCHED | (compact ? DEDUP_COMPACT_ROWS : 0U);
    dt.decodeEarlyShared |= HEADTAIL_PREPASS | HEADTAIL_UNPERMUTE;
    dt.scratchWaveSlots = 0;
    dt.dispatchBufferConfig = quantized_buffers::DispatchConfig<MegaMoeDispatchBufferConfig>(
        dt, copyBytes, dedupUb, static_cast<uint64_t>(DedupTokenCapacity(&dt)));

    const auto deepBytes = DedupDeepDispatchUbBytes(copyBytes, topk, dt.maxOutputSize, experts, 64U);
    if (deepBytes > dedupUb) return res;
    dt.dedupPipelineOpt = DEDUP_DISPATCH_DEEP;

    const Ep4PrefillOptions opts{
        Ep4DefaultWsCombine(dt.bs),
        true,
        Ep4DefaultSlices8(dt.bs),
        dt.bs <= 3276U};
    const bool scheduled = SelectEp4S0Prefill(dt, copyBytes, opts);
    if (!scheduled) return res;

    const bool mxfp8DedupCombine = ReadToggle("DEEPEP_MEGAMOE_EP4_MXFP8_DEDUP_COMBINE", false);
    const char* orderEnv = std::getenv("DEEPEP_MEGAMOE_EP4_EXPERT_ORDER");
    const int expertOrder =
        orderEnv ? ResolveEp4ExpertOrder(orderEnv) : Ep4DefaultExpertOrder(mxfp8DedupCombine, dt.bs);
    TORCH_CHECK(expertOrder >= 0, "DEEPEP_MEGAMOE_EP4_EXPERT_ORDER must be 0, 1 or 2");
    // Reordered totals must be exact (never capacity-clipped) and EP4 S0 (128 experts/rank).
    const bool orderActive = expertOrder > 0 && dt.scratchWaveSlots == 0U && dt.epWorldSize == 4U &&
                             dt.moeExpertPerRank == 128U && dt.maxOutputSize >= dt.bs * dt.epWorldSize * dt.topK;
    if (dt.h % 512U == 0U && dt.hiddenDim / 2U <= 1024U) {
        dt.ep4S0ExpOpt |= EP4_EXP_GMM2_N512;
    }
    if (Ep4DefaultW0Groups(dt.bs, orderActive ? expertOrder : 0) == 8U && dt.mGroupsPerWave == EP4_S0_WAVE_GROUPS) {
        dt.ep4S0ExpOpt |= EP4_EXP_W0_8;
    }
    if (orderActive) {
        dt.prefillAiv1RowSlots = static_cast<uint8_t>(
            (dt.prefillAiv1RowSlots & ~EP4_EXPERT_ORDER_MASK) |
            EncodeEp4ExpertOrder(static_cast<uint8_t>(expertOrder)));
    }
    if (mxfp8DedupCombine && dt.h % 256U == 0U) {
        TORCH_CHECK(DedupCombineUbBytes(dt.h, dt.topK, EP4_DECOUPLED_COMBINE_OUT_SLOTS,
                                        EP4_MXFP8_COMBINE_MAX_STRIDE, EP4_MXFP8_COMBINE_TEMP_BYTES) <= dedupUb,
                    "MXFP8 Dedup Combine exceeds UB budget");
        dt.ep4S0ExpOpt |= EP4_EXP_MXFP8_DEDUP_COMBINE;
        dt.combineQuantMode = MXFP8_E4M3_COMM_QUANT;
    }

    const uint32_t tail = Ep4DefaultTailHalfWaves(dt.bs);
    dt.decodeEarlyShared |= EncodeAiv0TailWaves(tail / 2U);
    if (tail & 1U) dt.dedupMode |= DEDUP_TAIL_HALF_WAVE;
    if (dt.mGroupsPerWave == EP4_S0_WAVE_GROUPS && DecodeAiv0TailHalfWaves(dt) == 3U) {
        dt.ep4S0Prefill |= EP4_S0_ADAPTIVE_TAIL;
    }
    if (limitUb) dt.ep4S0Prefill |= EP4_S0_UB216;
    if (max_tokens > DEDUP_MAX_TOKENS) ValidateProbe8k(dt, ep4Extended ? EP4_8K_UB_BYTES : dedupUb);
    SetSendMaskConfigs(dt, dedupUb);
    DedupSetUnpermuteConfigs(dt, dedupUb - DedupUnpermuteIdBytes(topk));
    const WorkspaceInfo dedupInfo(nullptr, &dt, 1U, true);
    res.tiling = dt;
    res.workspace_bytes = dedupInfo.workspaceSize;
    return res;
}

MegaMoeTilingData MakeTiling(int64_t bs, int64_t h, int64_t hidden_dim, int64_t topk, int64_t local_experts,
                             int64_t world, int64_t max_tokens, bool is_a8w4, int64_t shared_experts,
                             const PlatformInfo& p, bool native_ll)
{
    MegaMoeTilingData t{};
    t.moeExpertPerRank = static_cast<uint32_t>(local_experts);
    t.bs = static_cast<uint32_t>(bs);
    t.h = static_cast<uint32_t>(h);
    t.hiddenDim = static_cast<uint32_t>(hidden_dim);
    t.epWorldSize = static_cast<uint32_t>(world);
    t.blockNumPerEP = std::max(1U, p.aic / t.epWorldSize);
    t.numMaxTokensPerRank = static_cast<uint32_t>(max_tokens == 0 ? bs : max_tokens);
    t.maxOutputSize = InferenceMaxRecvTokens(t.numMaxTokensPerRank, t.epWorldSize, topk, local_experts);
    t.topK = static_cast<uint32_t>(topk);
    t.aicNum = p.aic;
    t.blockAivNum = p.aiv;
    t.combineQuantMode = MegaMoeImpl::COMBINE_NO_QUANT;
    t.clampLimit = std::numeric_limits<float>::max();
    t.groupedMatmulMode = is_a8w4 ? MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4 : MegaMoeImpl::GROUPED_MATMUL_MODE_GENERAL;
    t.topoType = MegaMoeImpl::TOPO_TYPE_MTE;
    t.sharedExpertNum = static_cast<uint32_t>(shared_experts);
    t.combineSyncSlotCountPerExpert = 0;
    t.topkWeightsPrefetch = 0;
    t.maxTilesPerExpert = 0;
    t.actMode = static_cast<uint8_t>(MegaMoeImpl::MegaMoeActMode::SWIGLU);
    t.actSubMode = static_cast<uint8_t>(MegaMoeImpl::MegaMoeActSubMode::DEFAULT);
    t.activationAlpha = 1.0F;
    t.activationBeta = 1.0F;
    // The registered plan needs these common fields for validation only.
    // Its direct inputs and return banks do not use legacy UB tiling.
    if (native_ll) {
        // LL streams pad I to a complete K256 strip. Both workspace sizing
        // and the actual launch must use the same physical gate/up width.
        t.hiddenDim = CeilDiv(t.hiddenDim, 512U) * 512U;
        return t;
    }
    // 按本次每卡 BS 选择，不用预分配容量；小 batch 缩短 wave，较早释放 GMM2。
    if (is_a8w4 && t.bs <= MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS) {
        const uint64_t gmm1_tasks_per_m_group =
            CeilDiv<uint64_t>(t.hiddenDim / MegaMoeImpl::ACTIVATION_N_HALF, MegaMoeImpl::GMM1_FUSED_TILE_N);
        t.mGroupsPerWave = MegaMoeImpl::WaveGroups(p.aic, gmm1_tasks_per_m_group, 1U, 2U, false);
    } else {
        // 大 batch 和 A8W8 的预算包括 GMM2 的最低任务量约束。
        const uint64_t gmm1_tiles = CeilDiv<uint64_t>(t.hiddenDim, 256U);
        const uint64_t gmm2_tiles = CeilDiv<uint64_t>(t.h, 256U);
        t.mGroupsPerWave = MegaMoeImpl::WaveGroups(p.aic, gmm1_tiles, gmm2_tiles, 4U);
    }
    // Routed MTE Combine returns the slot after all send lanes finish the Wave.
    if (is_a8w4 && shared_experts == 0 &&
        MegaMoeImpl::WaveScratchRows(t.maxOutputSize, t.mGroupsPerWave * MegaMoeImpl::L1_TILE_M_256) <
            t.maxOutputSize) {
        t.scratchWaveSlots = MegaMoeImpl::kWaveScratchSlots;
    }
    t.isPerExpertWeightTensor = false;
    t.dispatchBufferConfig =
        quantized_buffers::DispatchConfig<MegaMoeDispatchBufferConfig>(t, DispatchCopyBytes(t), p.ub);
    SetSendMaskConfigs(t, p.ub);
    quantized_buffers::SetUnpermuteConfigs<MegaMoeUnpermuteBufferConfig>(t, p.ub, Is28Core(p));
    return t;
}

}  // namespace

uint32_t InferenceMaxRecvTokens(uint32_t max_tokens, uint32_t world, uint32_t topk, uint32_t local_experts)
{
    // Each source token can select each local expert at most once.
    const uint64_t rows = uint64_t(max_tokens) * world * std::min(topk, local_experts);
    TORCH_CHECK(rows <= UINT32_MAX, "Inference receive capacity exceeds 32-bit tiling");
    return static_cast<uint32_t>(rows);
}

void FillPeerAddresses(uint64_t* addresses, void* window, int64_t world)
{
    for (int64_t peer = 0; peer < world; ++peer) {
        void* address = aclshmem_ptr(window, static_cast<int32_t>(peer));
        TORCH_CHECK(address != nullptr, "MegaMoE cannot resolve SHMEM peer ", peer);
        addresses[peer] = reinterpret_cast<uint64_t>(address);
    }
}

std::string Plan::options()
{
    static constexpr const char* names[] = {
        "DEEPEP_MEGAMOE_DEDUP",
        "DEEPEP_MEGAMOE_EP4_EXPERT_ORDER",
        "DEEPEP_MEGAMOE_EP4_MXFP8_DEDUP_COMBINE",
        "DEEPEP_MEGAMOE_EP4_UB216",
    };
    std::string result;
    for (size_t i = 0; i < sizeof(names) / sizeof(*names); ++i) {
        if (const char* value = std::getenv(names[i])) {
            result.push_back(static_cast<char>(i));
            result.append(value);
            result.push_back('\0');
        }
    }
    return result;
}

Plan::~Plan() = default;

void Plan::warmup_jit(uint32_t shared_mode)
{
    if (urma_plan_) {
        urma_plan_->warmup_jit(shared_mode);
    }
}

void Plan::release_urma_channels() noexcept
{
    if (urma_plan_) {
        urma_plan_->release_direct_channels();
    }
}

Plan::Plan(torch::Tensor example, int64_t intermediate, int64_t topk, int64_t experts, int64_t world,
           int64_t max_tokens, bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node, uint64_t ffts,
           uint64_t symmetric_address, int64_t symmetric_bytes, int64_t local_rank, bool route_weight_before_quant,
           bool variable_token_counts, c10::optional<torch::Tensor> workspace_hint, const std::string& backend,
           c10::optional<torch::Tensor> context_hint, int64_t shared_intermediate, bool is_a4w4, uint64_t ll_channels,
           uint32_t protocol_bs, bool all_equal, uint32_t wave_rows, bool prefix_capable)
    : backend_name_(backend), ffts_(ffts)
{
    TORCH_CHECK(backend == "mte" || backend == "urma", "Unknown MegaMoE backend: ", backend);
    CheckTensor(example, 2, "plan input");
    const bool ll = ll_channels != 0;
    if (ll) {
        TORCH_CHECK(backend == "mte" && local_rank == -1,
                    "LL requires registered channels and banked outputs without local replay");
        CheckLlPlan(world, experts, max_tokens, topk, example.size(1), shared_experts, intermediate, ranks_per_node,
                    is_a8w4, route_weight_before_quant, variable_token_counts);
    } else if (is_a4w4) {
        TORCH_CHECK(backend == "mte" && local_rank == -1, "A4W4 requires MTE without local replay");
        CheckA4MtePlan(world, experts, max_tokens, topk, example.size(1), shared_experts, intermediate, is_a8w4,
                       variable_token_counts);
    }
    is_a4w4_ = is_a4w4;
    if (backend == "urma") {
        TORCH_CHECK(local_rank == -1, "URMA does not support local compute replay");
        urma_plan_ =
            std::make_unique<UrmaPlan>(example, example.size(0), intermediate, topk, experts, world, max_tokens,
                                       shared_experts, shared_intermediate, ffts, symmetric_address, symmetric_bytes,
                                       route_weight_before_quant, variable_token_counts, workspace_hint);
        workspace_ = urma_plan_->workspace_tensor();
        return;
    }
    TORCH_CHECK(example.size(0) > 0 && example.size(0) <= max_tokens && max_tokens <= 65536,
                "Plan BS must be in [1, max_tokens], max_tokens <= 65536");
    TORCH_CHECK(intermediate >= 256 && intermediate <= 4096 && intermediate % 128 == 0,
                "Plan intermediate_hidden must be divisible by 128, in [256,4096]");
    TORCH_CHECK(shared_experts >= 0 && shared_experts <= 8 && (is_a8w4 || shared_experts == 0),
                "Plan shared experts require W4A8, with count in [0,8]");
    TORCH_CHECK(ranks_per_node == 0 || (ranks_per_node > 0 && ranks_per_node <= world && world % ranks_per_node == 0),
                "Plan ranks_per_node must divide EP");
    const int64_t rows = example.size(0);
    const uint32_t bound = protocol_bs ? protocol_bs : (variable_token_counts ? max_tokens : rows);
    platform_ = GetPlatformInfo();
    uint32_t prefix = 0;
    if (prefix_capable) {
        TORCH_CHECK(wave_rows && !ll && is_a8w4 && shared_experts == 1 && local_rank == -1 &&
                        symmetric_bytes == Session::kMegaMoeCapacityLimit,
                    "Combine prefix requires a single optimized MTE Wave with row delivery");
        prefix = GetCombinePrefix(world, experts, max_tokens, topk, example.size(1), intermediate, wave_rows, is_a4w4,
                                  route_weight_before_quant, platform_, symmetric_bytes)
                     .tokens;
        TORCH_CHECK(prefix, "Combine prefix exceeds the registered MTE window or workspace budget");
        wave_rows = 0;
    }
    if (wave_rows) {
        TORCH_CHECK(Is28Core(platform_) && !ll && is_a8w4 && local_rank < 0 && example.size(1) % 256 == 0 &&
                        wave_rows <= max_tokens,
                    "Segmented execution requires an optimized W4 Wave plan");
        TORCH_CHECK(rows <= bound && bound <= max_tokens && (!(all_equal || !variable_token_counts) || rows == bound),
                    "Invalid MegaMoE protocol BS");
        TORCH_CHECK(
            wave_rows * static_cast<int64_t>(topk) * example.size(1) * 2 <= (Session::kMegaMoeCapacityLimit / 2),
            "Combine bank exceeds half the symmetric window");
        max_tokens = wave_rows;
    }
    const uint32_t chunks = wave_rows ? CeilDiv(bound, static_cast<uint32_t>(max_tokens)) : 1U;
    const uint32_t chunk_rows = CeilDiv(static_cast<uint32_t>(rows), chunks);
    const auto optimized_required =
        prefix ? Session::kMegaMoeCapacityLimit
               : OptimizedBufferSize(world, experts, max_tokens, topk, example.size(1), is_a4w4, ll,
                                     route_weight_before_quant, wave_rows ? 2U : 1U);
    TORCH_CHECK(!wave_rows || optimized_required <= Session::kMegaMoeCapacityLimit,
                "Segmented Wave requires a complete MTE window within the symmetric heap limit");
    const auto required = (ll || is_a4w4 || prefix)
                              ? optimized_required
                              : LegacyBufferSize(world, experts, max_tokens, topk, example.size(1));
    TORCH_CHECK(local_rank >= -1 && local_rank < world, "Local rank must be -1 or a valid virtual EP rank");
    TORCH_CHECK(local_rank == -1 || (is_a8w4 && shared_experts == 0),
                "Local compute requires W4A8 and no shared experts");
    TORCH_CHECK(local_rank < 0 || !route_weight_before_quant, "Local compute does not support pre-quant routing");
    TORCH_CHECK(!route_weight_before_quant || is_a8w4, "Pre-quant routing requires W4");
    TORCH_CHECK(!variable_token_counts || is_a8w4 || is_a4w4, "variable_token_counts requires A8W4 or A4W4");
    // A small aligned shape prefers Wave but still accepts legacy layouts
    // (including FP4 shared experts) on fixed, post-weighted MTE plans.
    requires_optimized_ =
        wave_rows || prefix || local_rank >= 0 || ll || is_a4w4 || route_weight_before_quant || variable_token_counts;
    const bool optimized_shape = !is_a8w4 || example.size(1) % 256 == 0;
    TORCH_CHECK(!requires_optimized_ || optimized_shape, "This MegaMoE mode requires a supported optimized shape");
    if (local_rank >= 0) {
        symmetric_bytes = std::max(required, optimized_required);
        local_buffer_ = torch::zeros({symmetric_bytes}, example.options().dtype(torch::kUInt8));
        symmetric_address = reinterpret_cast<uint64_t>(local_buffer_.data_ptr());
    }
    TORCH_CHECK(symmetric_address != 0 && symmetric_bytes >= required, "MegaMoE symmetric buffer needs ", required,
                " bytes, got ", symmetric_bytes);
    tiling_ = MakeTiling(chunk_rows, example.size(1), intermediate * 2, topk, experts, world, max_tokens, is_a8w4,
                         shared_experts, platform_, ll);
    tiling_.dispatchRanksPerNode = static_cast<uint32_t>(ranks_per_node);
    static_assert(sizeof(MegaMoeTilingData) == 224, "MegaMoE tiling ABI changed");
    static_assert(offsetof(MegaMoeTilingData, groupedMatmulMode) == 52 &&
                  offsetof(MegaMoeTilingData, dedupMode) == 53 &&
                  offsetof(MegaMoeTilingData, decodeOpt) == 54 &&
                  offsetof(MegaMoeTilingData, decodeEarlyShared) == 55 &&
                  offsetof(MegaMoeTilingData, topoType) == 56 &&
                  offsetof(MegaMoeTilingData, dedupPipelineOpt) == 68 &&
                  offsetof(MegaMoeTilingData, ep4S0Prefill) == 69 &&
                  offsetof(MegaMoeTilingData, ep4S0ExpOpt) == 70 &&
                  offsetof(MegaMoeTilingData, dispatchBatchSlices) == 71 &&
                  offsetof(MegaMoeTilingData, combineSyncSlotCountPerExpert) == 72 &&
                  offsetof(MegaMoeTilingData, isPerExpertWeightTensor) == 208 &&
                  offsetof(MegaMoeTilingData, sharedWeightList) == 209 &&
                  offsetof(MegaMoeTilingData, numMaxTokensPerRank) == 212 &&
                  offsetof(MegaMoeTilingData, dispatchRanksPerNode) == 216,
                  "MegaMoE tiling field offsets changed");
    int64_t workspace_bytes = ll ? 0 : MegaMoeImpl::WorkspaceInfo(nullptr, &tiling_).workspaceSize;
    if (!ll && !requires_optimized_) {
        auto dedup = TryBuildEp4DedupTiling(tiling_, intermediate, ranks_per_node, symmetric_bytes, platform_, true);
        if (dedup.tiling.dedupMode != 0U) {
            dedup_tiling_ = dedup.tiling;
            workspace_bytes = std::max(workspace_bytes, dedup.workspace_bytes);
        }
    }
    if (optimized_shape && symmetric_bytes >= optimized_required) {
        auto optimized = MakeOptimizedPlan(
            tiling_.bs, tiling_.h, tiling_.hiddenDim, tiling_.topK, tiling_.moeExpertPerRank, tiling_.epWorldSize,
            tiling_.numMaxTokensPerRank, tiling_.maxOutputSize, is_a8w4, tiling_.sharedExpertNum,
            tiling_.dispatchRanksPerNode, platform_, route_weight_before_quant, variable_token_counts, is_a4w4,
            ll_channels, CeilDiv(bound, chunks), all_equal, false, prefix, wave_rows != 0);
        const bool wave_only = ll || is_a4w4 || (optimized.tiling->compactWave && requires_optimized_);
        workspace_bytes = wave_only ? optimized.workspace_bytes : std::max(workspace_bytes, optimized.workspace_bytes);
        if (chunks > 1) {
            auto& t = *optimized.tiling;
            // Size both unpermute slots for the longer chunk. Its batches also cover shorter tails.
            t.unpermuteConfigForTailTokenChunk = t.unpermuteConfigForFullTokenChunk;
            t.bs = tiling_.bs = static_cast<uint32_t>(rows);
            t.protocolBs = bound;
        }
        optimized_tiling_ = std::move(optimized.tiling);
    }
    TORCH_CHECK(!requires_optimized_ || optimized_available(),
                "This MegaMoE mode requires a symmetric buffer sized for the optimized kernel");
    const int64_t reserve = static_cast<int64_t>(platform_.system_workspace) + kReservedWorkspaceBytes;
    TORCH_CHECK(workspace_bytes >= 0 && workspace_bytes <= std::numeric_limits<int64_t>::max() - reserve,
                "MegaMoE workspace size overflow");
    const int64_t bytes = workspace_bytes + reserve;
    if (workspace_hint.has_value()) {
        CheckTensor(*workspace_hint, 1, "workspace_hint");
        TORCH_CHECK(workspace_hint->device() == example.device() && workspace_hint->scalar_type() == torch::kUInt8,
                    "workspace_hint must be uint8 on the plan device");
    }
    workspace_ = workspace_hint.has_value() && workspace_hint->numel() >= bytes
                     ? *workspace_hint
                     : torch::empty({bytes}, example.options().dtype(torch::kUInt8));
    if (context_hint.has_value() && context_hint->defined() && local_rank < 0) {
        CheckTensor(*context_hint, 1, "context_hint");
        TORCH_CHECK(context_hint->device() == example.device() && context_hint->scalar_type() == torch::kUInt8 &&
                        context_hint->numel() == static_cast<int64_t>(sizeof(Mc2Aclnn::Mc2MoeContext)),
                    "context_hint must be a valid Mc2MoeContext tensor on the plan device");
        context_ = *context_hint;
        return;
    }
    context_ = torch::empty({static_cast<int64_t>(sizeof(Mc2Aclnn::Mc2MoeContext))}, workspace_.options());

    // peer 地址和 context 只在准备阶段解析，不在每次 forward 中重新分配、同步拷贝。
    Mc2Aclnn::Mc2MoeContext context{};
    const int rank = local_rank >= 0 ? static_cast<int>(local_rank) : aclshmem_my_pe();
    TORCH_CHECK(rank >= 0 && rank < world && world <= Mc2Aclnn::HCCL_MAX_RANK_SIZE, "Invalid SHMEM rank/world: ", rank,
                "/", world);
    context.epRankId = static_cast<uint32_t>(rank);
    context.rankSizePerServer = static_cast<uint32_t>(world);
    if (local_rank >= 0) {
        std::fill_n(context.epHcclBuffer_, world, symmetric_address);
    } else {
        FillPeerAddresses(context.epHcclBuffer_, reinterpret_cast<void*>(symmetric_address), world);
    }
    auto host_tensor = torch::from_blob(&context, {static_cast<int64_t>(sizeof(context))},
                                        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    context_.copy_(host_tensor, /*non_blocking=*/false);
}

int64_t buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                    bool require_optimized, const std::string& backend, bool route_weight_before_quant, bool is_a4w4,
                    bool native_ll, bool double_combine)
{
    const uint32_t banks = double_combine ? 2U : 1U;
    TORCH_CHECK(!double_combine || (!native_ll && backend == "mte" && tokens > 0 && tokens <= 65536 && topk > 0 &&
                                    topk <= 32 && hidden >= 1024 && hidden <= 8192 &&
                                    tokens * topk * hidden * 2 <= (Session::kMegaMoeCapacityLimit / 2)),
                "Invalid banked Wave geometry");
    TORCH_CHECK(backend == "mte" || backend == "urma", "Unknown MegaMoE backend: ", backend);
    if (native_ll) {
        TORCH_CHECK(backend == "mte", "LL requires the registered, banked peer window");
        // This query precedes plan construction and has no shared count.
        // Only routed rows occupy the two registered receive banks.
        CheckLlWindow(world, experts, tokens, topk, hidden, 0);
        const auto bytes = OptimizedBufferSize(world, experts, tokens, topk, hidden, is_a4w4, true);
        TORCH_CHECK(bytes <= Session::kMegaMoeCapacityLimit, "LL window exceeds symmetric heap capacity");
        return bytes;
    }
    if (is_a4w4) {
        TORCH_CHECK(backend == "mte", "A4W4 requires MTE");
        CheckA4MteWindow(world, experts, tokens, topk, hidden);
        const auto bytes =
            OptimizedBufferSize(world, experts, tokens, topk, hidden, true, false, route_weight_before_quant, banks);
        TORCH_CHECK(bytes <= Session::kMegaMoeCapacityLimit, "Wave window exceeds symmetric heap capacity");
        return bytes;
    }
    if (backend == "urma") {
        return urma_buffer_size(world, experts, tokens, topk, hidden, route_weight_before_quant);
    }
    const auto legacy_bytes = LegacyBufferSize(world, experts, tokens, topk, hidden);
    const auto limit = Session::kMegaMoeCapacityLimit;
    TORCH_CHECK(legacy_bytes <= limit, "MegaMoE legacy SHMEM needs ", legacy_bytes, " bytes, limit is ", limit);
    const auto optimized_bytes = OptimizedBufferSize(world, experts, tokens, topk, hidden, false, false,
                                                     require_optimized || route_weight_before_quant, banks);
    if (optimized_bytes <= limit) {
        return std::max(legacy_bytes, optimized_bytes);
    }
    TORCH_CHECK(!require_optimized && !double_combine, "MegaMoE optimized SHMEM needs ", optimized_bytes,
                " bytes, limit is ", limit);
    return legacy_bytes;
}

std::tuple<int64_t, int64_t> prefix_capacity(uint32_t world, uint32_t experts, uint32_t tokens, uint32_t topk,
                                             uint32_t hidden, uint32_t intermediate, uint32_t bank_rows, bool is_a4w4,
                                             bool preweighted)
{
    const auto platform = GetPlatformInfo();
    const auto prefix = GetCombinePrefix(world, experts, tokens, topk, hidden, intermediate, bank_rows, is_a4w4,
                                         preweighted, platform, Session::kMegaMoeCapacityLimit);
    if (!prefix.tokens) return {0, 0};
    return {Session::kMegaMoeCapacityLimit, prefix.workspace + platform.system_workspace + kReservedWorkspaceBytes};
}

int64_t max_workspace_bytes(int64_t hidden, int64_t intermediate, int64_t topk, int64_t experts, int64_t world,
                            int64_t max_tokens, bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node,
                            bool route_weight_before_quant, bool variable_token_counts, bool include_urma,
                            int64_t shared_intermediate, bool include_mte, bool is_a4w4, bool native_ll, bool banked)
{
    PlatformInfo platform = GetPlatformInfo();
    TORCH_CHECK(!banked || (Is28Core(platform) && include_mte && is_a8w4 && !native_ll),
                "Banked workspace requires a 28-core W4 Wave plan");
    const bool req_opt = route_weight_before_quant || variable_token_counts;
    int64_t max_bytes = 0;
    if (native_ll) {
        TORCH_CHECK(include_mte && !include_urma, "LL needs an independent workspace");
        CheckLlPlan(world, experts, max_tokens, topk, hidden, shared_experts, intermediate, ranks_per_node, is_a8w4,
                    route_weight_before_quant, variable_token_counts);
    } else if (is_a4w4) {
        TORCH_CHECK(include_mte && !include_urma, "A4W4 requires an MTE workspace");
        CheckA4MtePlan(world, experts, max_tokens, topk, hidden, shared_experts, intermediate, is_a8w4,
                       variable_token_counts);
    }
    const bool mte_supported = hidden >= 1024 && hidden <= 8192 && hidden % 64 == 0 && intermediate >= 256 &&
                               intermediate <= 4096 && intermediate % 128 == 0 && shared_experts >= 0 &&
                               shared_experts <= 8 && max_tokens <= 65536;
    if (include_mte && mte_supported) {
        MegaMoeTilingData tiling = MakeTiling(max_tokens, hidden, intermediate * 2, topk, experts, world, max_tokens,
                                              is_a8w4, shared_experts, platform, native_ll);
        tiling.dispatchRanksPerNode = static_cast<uint32_t>(ranks_per_node);
        int64_t mte_ws = native_ll ? 0 : MegaMoeImpl::WorkspaceInfo(nullptr, &tiling).workspaceSize;
        if (!native_ll && !req_opt) {
            MegaMoeTilingData dedup_probe = tiling;
            if (max_tokens > kEp4PrefillMaxTokens) {
                dedup_probe.bs = static_cast<uint32_t>(kEp4PrefillMaxTokens);
            }
            auto dedup = TryBuildEp4DedupTiling(dedup_probe, intermediate, ranks_per_node, -1, platform, true);
            if (dedup.tiling.dedupMode != 0U) {
                mte_ws = std::max(mte_ws, dedup.workspace_bytes);
            }
        }
        if (!is_a8w4 || hidden % 256 == 0) {
            auto optimized = MakeOptimizedPlan(tiling.bs, tiling.h, tiling.hiddenDim, tiling.topK,
                                               tiling.moeExpertPerRank, tiling.epWorldSize, tiling.numMaxTokensPerRank,
                                               tiling.maxOutputSize, is_a8w4, tiling.sharedExpertNum,
                                               tiling.dispatchRanksPerNode, platform, route_weight_before_quant,
                                               variable_token_counts, is_a4w4, native_ll, 0, false, true, 0, banked);
            mte_ws = (banked || native_ll || is_a4w4) ? optimized.workspace_bytes
                                                      : std::max(mte_ws, optimized.workspace_bytes);
        }
        const int64_t reserve = static_cast<int64_t>(platform.system_workspace) + kReservedWorkspaceBytes;
        max_bytes = std::max(max_bytes, mte_ws + reserve);
    }
    if (include_urma &&
        urma_shape_supported(world, experts, max_tokens, topk, hidden, intermediate, is_a8w4, shared_experts)) {
        max_bytes =
            std::max(max_bytes, urma_workspace_bytes(world, intermediate, topk, max_tokens, hidden, shared_experts,
                                                     shared_intermediate, experts, route_weight_before_quant, platform,
                                                     is_pod_direct_urma_machine(world, ranks_per_node)));
    }
    return max_bytes;
}

torch::Tensor allocate_timer(torch::Tensor example, const std::string& backend)
{
#ifndef DEEPEP_MEGAMOE_TIMER
    TORCH_CHECK(false, "Rebuild with DEEPEP_MEGAMOE_TIMER=ON before allocating timer");
#endif
    CheckTensor(example, 2, "timer example");
    TORCH_CHECK(backend == "mte" || backend == "urma", "Unknown MegaMoE timer backend: ", backend);
    if (backend == "urma") {
        return allocate_urma_timer(example);
    }
    return torch::zeros({AscendTimer::TOTAL_BUFFER_SIZE}, example.options().dtype(torch::kInt64));
}

}  // namespace deepep::megamoe
