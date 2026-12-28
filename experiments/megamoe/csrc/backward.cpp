// Copyright (c) 2026, Lu Lu
// Modified by guofanfeng 2026

#include "plan.hpp"
#include "kernels/mega_moe/common/mega_moe_balance_layout.hpp"
#include "bench_launch_barrier.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "shared_bf16.hpp"
#include "check.hpp"
#include "shmem.h"
#include "kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp"
#include "w8a8_dispatch_qp_plan.hpp"
#include "w8a8_udma_policy.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_saved_layout.hpp"
#include "host_utils.hpp"
#include "kernel_launch.hpp"

#include <ATen/MemoryOverlap.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>

#include "kernels/mega_moe/common/mega_moe_bf16_layout.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "kernels/mega_moe/common/mega_moe_workspace_backward.hpp"

#if DEEPEP_MEGAMOE_BUILD_BF16_TRAIN
namespace {

constexpr std::size_t kBackwardTopkPartialUbBytes = 128ULL * 1024ULL;
constexpr std::size_t kA5Fp32PerVectorRegister = 64ULL;

using MegaMoeBF16BackwardWorkspaceLayout = MegaMoeBF16Impl::BackwardWorkspaceLayout;

torch::Tensor AllocateBackwardWorkspace(const MegaMoeBF16BackwardWorkspaceLayout& layout, const torch::Tensor& like)
{
    // dO, recomputed gate/up, dZ, Hp and dP partials are payload regions.
    // Their valid packed rows are fully overwritten before any consumer runs.
    // Atomic dispatch/ready/done counters and the per-producer progress suffix require zero.
    TORCH_CHECK(layout.controlOffset <= layout.totalBytes &&
                    layout.totalBytes <= static_cast<std::size_t>(std::numeric_limits<int64_t>::max()),
                "invalid MegaMoe BF16 backward workspace initialization range");
    auto workspace = torch::empty({static_cast<int64_t>(layout.totalBytes)}, like.options().dtype(torch::kUInt8));
    workspace
        .narrow(0, static_cast<int64_t>(layout.controlOffset),
                static_cast<int64_t>(layout.totalBytes - layout.controlOffset))
        .zero_();
    return workspace;
}

}  // namespace

namespace deepep::megamoe::bf16 {

BackwardResult BF16Plan::backward(torch::Tensor gradY, torch::Tensor topkWeights, torch::Tensor weight1,
                                  torch::Tensor weight2, torch::Tensor expertTokenNums,
                                  torch::Tensor trainingSavedState, torch::Tensor dispatchOutput, int64_t maxRecvTokens,
                                  double activationBeta1, const std::string& save_gmm1_output, bool captureTimer,
                                  const std::string& activation, double activationBeta2)
{
    TORCH_CHECK(address_ != 0, "training operator has been closed");
    TORCH_CHECK(weight_before_gmm2_, "BF16 backward requires a need_grad=True Plan");
    const torch::Tensor timer =
        captureTimer ? AllocateTimer(gradY, topkWeights, weight1, weight2, maxRecvTokens, 1, save_gmm1_output)
                     : torch::Tensor();
    auto context = Context(gradY);
    const int worldSize = world_size_;
    CheckTensor(gradY, 2, "grad_y");
    CheckTensor(topkWeights, 2, "topk_weights");
    CheckTensor(weight1, 3, "weight1");
    CheckTensor(weight2, 3, "weight2");
    CheckTensor(expertTokenNums, 1, "expert_token_nums");
    CheckTensor(trainingSavedState, 1, "training_saved_state");
    CheckTensor(dispatchOutput, 1, "dispatch_output");
    const int64_t m = gradY.size(0);
    const int64_t k = gradY.size(1);
    const int64_t expertPerRank = weight1.size(0);
    const auto weightLayout = ResolveWeightLayout(weight1, weight2, k);
    const int64_t n = weightLayout.n;
    TORCH_CHECK(topkWeights.size(0) == m, "topk_weights must have shape [m, topk]");
    const int64_t topk = topkWeights.size(1);
    TORCH_CHECK(expertTokenNums.numel() == expertPerRank, "expert_token_nums must have one entry per local expert");
    // Only persistent saved-state is consumed by backward; NPU/contiguous/dims via CheckTensor.
    TORCH_CHECK(trainingSavedState.scalar_type() == torch::kUInt8, "training_saved_state must be UInt8");
    TORCH_CHECK(gradY.scalar_type() == torch::kBFloat16, "grad_y must be bfloat16");
    const auto topkWeightType = TopkWeightType(topkWeights.scalar_type());
    const auto topkWeightBytes = MegaMoeBF16Impl::TopkWeightBytes(topkWeightType);
    TORCH_CHECK(weight1.scalar_type() == torch::kBFloat16, "weight1 must be bfloat16");
    TORCH_CHECK(weight2.scalar_type() == torch::kBFloat16, "weight2 must be bfloat16");
    TORCH_CHECK(expertTokenNums.scalar_type() == torch::kInt32, "expert_token_nums must be int32");
    const auto tiling = TilingForCall(m, k, n, topk, expertPerRank, maxRecvTokens, activationBeta1, save_gmm1_output,
                                      topkWeightType, weightLayout.transW, activation, activationBeta2);
    const MegaMoeBF16Impl::DispatchOutputLayout dispatchOutputLayout(k, maxRecvTokens, topkWeightBytes);
    TORCH_CHECK(dispatchOutput.scalar_type() == torch::kUInt8 &&
                    static_cast<uint64_t>(dispatchOutput.numel()) >= dispatchOutputLayout.totalBytes,
                "dispatch_output must be UInt8 with at least ", dispatchOutputLayout.totalBytes, " bytes");

    using SwigluUb = MegaMoeBF16Impl::BackwardSwigluUbLayout;
    const std::size_t ubRestoreBytes = AlignUp(static_cast<std::size_t>(worldSize) * expertPerRank, 128ULL) * 4ULL;
    const std::size_t dispatchElements =
        AlignUp(static_cast<std::size_t>(tiling.dispatchRows) * static_cast<std::size_t>(k), 32ULL);
    const std::size_t ubP0ScratchBytes = 4ULL * dispatchElements +
                                         AlignUp(2ULL * static_cast<std::size_t>(k) * sizeof(uint16_t), 32ULL) +
                                         ubRestoreBytes;
    const std::size_t ubUnpermuteBytes = 3ULL * AlignUp(6ULL * static_cast<std::size_t>(k), 32ULL);
    const std::size_t dpPartialTiles = MegaMoeBF16Impl::BackwardTopkPartialCount(tiling.savedGateUpMode, n / 2);
    const std::size_t alignedDpPartialTiles = AlignUp(dpPartialTiles * sizeof(float), 32ULL) / sizeof(float);
    TORCH_CHECK((alignedDpPartialTiles + kA5Fp32PerVectorRegister - 1) * sizeof(float) <= kBackwardTopkPartialUbBytes,
                "MegaMoe BF16 backward n=", n, " exceeds the P6 partial-reduction UB capacity");
    const std::size_t ubTopkBytes =
        kBackwardTopkPartialUbBytes + AlignUp(1024ULL * topkWeightBytes, 32ULL) +
        AlignUp(static_cast<std::size_t>(worldSize) * expertPerRank * sizeof(int32_t), 32ULL);
    const std::size_t ubResetBytes = MegaMoeBF16Impl::ForwardDispatchUbLayout::kCountResetChunkBytes;
    // These phases own UB at different times. Include the post-P6 count
    // reset and the P6 route and prefix buffers in the UB budget.
    const uint32_t savedMode = tiling.savedGateUpMode;
    const std::size_t p1UbBytes =
        savedMode == MegaMoeBF16Impl::kSaveMxFp8 ? SwigluUb::kMxScratchEnd : SwigluUb::kWorkTileBytes;
    const std::size_t ubFootprint =
        std::max({p1UbBytes, ubP0ScratchBytes, ubUnpermuteBytes, ubTopkBytes, ubResetBytes});
    const uint64_t ubBudget = std::min<uint64_t>(platform_.ub, 248ULL * 1024ULL);
    TORCH_CHECK(ubFootprint <= ubBudget, "MegaMoe BF16 backward k=", k, " exceeds the UB budget (kernel needs ",
                ubFootprint, " bytes, have ", ubBudget, ")");

    const auto savedStateLayout = MakeSavedStateLayout(tiling, k, n, maxRecvTokens);
    TORCH_CHECK(static_cast<std::size_t>(trainingSavedState.numel()) * trainingSavedState.element_size() >=
                    savedStateLayout.totalBytes,
                "MegaMoe BF16 training_saved_state is too small: need ", savedStateLayout.totalBytes, " bytes");
    const uint32_t splitExperts = MegaMoeBF16Impl::BackwardDispatchSplitExperts(tiling.savedGateUpMode, tiling.n / 2,
                                                                                static_cast<uint32_t>(expertPerRank));
    const MegaMoeBF16BackwardWorkspaceLayout backwardLayout(tiling, splitExperts, platform_.aic * 2);
    auto backwardWorkspace = AllocateBackwardWorkspace(backwardLayout, gradY);

    // P5 unpermutes and sums packed dX into every gradX token row; P6 writes
    // every TopK route once. The kernel overwrites every non-empty expert's
    // weight-gradient plane and clears only the experts whose effective row
    // count is zero, so none of these outputs needs a full pre-clear here.
    auto gradX = torch::empty({m, k}, gradY.options());
    auto gradTopkWeights = torch::empty_like(topkWeights);
    auto gradWeight1 = torch::empty_like(weight1);
    auto gradWeight2 = torch::empty_like(weight2);
    ClearWindowControl();

    const auto stream = c10_npu::getCurrentNPUStream();
    auto ptr = [](const torch::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    const uint32_t block_dim = platform_.aic;
    if (timer.defined()) {
        mega_moe_bf16_backward_timer_kernel_do(
            block_dim, stream.stream(), ptr(context), ptr(gradY), ptr(topkWeights), ptr(weight1), ptr(weight2),
            ptr(gradX), ptr(gradTopkWeights), ptr(gradWeight1), ptr(gradWeight2), ptr(trainingSavedState),
            ptr(dispatchOutput), ptr(backwardWorkspace), reinterpret_cast<const uint8_t*>(&tiling), ffts_addr_,
            splitExperts, ptr(timer));
    } else {
        mega_moe_bf16_backward_kernel_do(block_dim, stream.stream(), ptr(context), ptr(gradY), ptr(topkWeights),
                                         ptr(weight1), ptr(weight2), ptr(gradX), ptr(gradTopkWeights), ptr(gradWeight1),
                                         ptr(gradWeight2), ptr(trainingSavedState), ptr(dispatchOutput),
                                         ptr(backwardWorkspace), reinterpret_cast<const uint8_t*>(&tiling), ffts_addr_,
                                         splitExperts);
    }
    for (const auto* tensor : {&gradY, &topkWeights, &weight1, &weight2}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    if (stream.unwrap() != context_stream_) {
        c10_npu::NPUCachingAllocator::recordStream(context.storage().data_ptr(), stream);
    }
    // Rebuilt dispatch and hook-restored storage can belong to a different stream.
    RecordIfForeign(trainingSavedState);
    RecordIfForeign(dispatchOutput);
    return {gradX, gradTopkWeights, gradWeight1, gradWeight2, timer};
}

}  // namespace deepep::megamoe::bf16
#endif

#if DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN
namespace deepep::megamoe {

int64_t w8a8_backward_buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                                  bool replay)
{
    // Reuse the forward dimension validation and reserve space for FP32 dP.
    (void)w8a8_training_buffer_size(world, experts, tokens, topk, hidden, false);
    return MegaMoeTrainW8A8::PeerLayout(world, tokens, hidden, topk, experts, 1, replay).total;
}

W8A8BackwardPlan::W8A8BackwardPlan(uintptr_t address, int64_t bytes, int64_t max_tokens, int64_t hidden, int64_t ffn,
                                   int64_t topk, int64_t experts, int64_t world, const torch::Tensor& like,
                                   uint64_t ffts, int64_t ranks_per_node,
                                   const std::vector<int64_t>& dispatch_qp_weights)
    : platform_(GetPlatformInfo()),
      rank_(aclshmem_my_pe()),
      world_(world),
      ranks_per_node_(ranks_per_node),
      max_tokens_(max_tokens),
      hidden_(hidden),
      ffn_(ffn),
      topk_(topk),
      experts_(experts),
      window_bytes_(bytes),
      ffts_(ffts)
{
    const int64_t required = w8a8_backward_buffer_size(world, experts, max_tokens, topk, hidden);
    TORCH_CHECK(ranks_per_node == 0 || (ranks_per_node > 0 && ranks_per_node <= world && world % ranks_per_node == 0),
                "W8A8BackwardPlan ranks_per_node must divide EP");
    TORCH_CHECK(rank_ < world_ && address && bytes >= required && ffn >= 256 && ffn <= 4096 && ffn % 128 == 0,
                "Invalid W8A8 backward plan");
    CheckTensor(like, 2, "W8A8 input");
    if (!dispatch_qp_weights.empty()) {
#ifdef DEEPEP_MEGAMOE_UDMA
        const uint32_t workers = platform_.aic;
        TORCH_CHECK(ranks_per_node_ > 0 && ranks_per_node_ < world_ && world_ > workers &&
                        dispatch_qp_weights.size() == workers,
                    "dY Dispatch QP weights require multi-node Wave dispatch and one weight per QP");
        for (auto weight : dispatch_qp_weights)
            TORCH_CHECK(weight >= 1 && weight <= 255, "dY Dispatch QP weights must be in [1, 255]");
        auto qp_plan = BuildDispatchQpPlan(dispatch_qp_weights);
        if (!qp_plan.empty()) {
            dispatch_qp_plan_ = torch::from_blob(qp_plan.data(),
                                                {static_cast<int64_t>(qp_plan.size())}, torch::kInt32)
                                    .to(like.device(), torch::kInt32);
        }
#else
        TORCH_CHECK(false, "dY Dispatch QP weights require UDMA support");
#endif
    }
    auto* window = reinterpret_cast<void*>(address);
    const auto control = MegaMoeTrainW8A8::PeerLayout(world_, max_tokens_, hidden_, topk_, experts_, 1).xq;
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(window, required, 0, control));
    std::vector<uint64_t> addresses(world_);
    FillPeerAddresses(addresses.data(), window, world_);
    // Order initialization after prior uses of a recycled allocation on the plan's stream.
    peers_ = torch::from_blob(addresses.data(), {world}, torch::kInt64).to(like.device(), torch::kInt64);
    peers_stream_ = c10_npu::getCurrentNPUStream(like.get_device()).unwrap();
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> W8A8BackwardPlan::backward(
    torch::Tensor dy, torch::Tensor packed_p, torch::Tensor dispatch, c10::optional<torch::Tensor> scales,
    torch::Tensor maps, torch::Tensor offsets, const std::vector<torch::Tensor>& compressed,
    const std::vector<torch::Tensor>& weight_pairs, double limit, bool capture_timer, const StreamAllocations& inputs,
    const std::vector<torch::Tensor>& shared, bool recompute_shared, bool source_replay,
    const std::vector<torch::Tensor>& token_pair, bool dispatch_bf16, uint32_t udma_stages, bool transpose_weight_grad,
    bool fp32_weight_grad, const std::vector<torch::Tensor>& weight_grad_out, c10::optional<torch::Tensor> balance_map,
    int64_t balance_offset, int64_t balance_epoch, c10::optional<MegaMoeBalance::ReplicaDescriptor> replica,
    const std::vector<torch::Tensor>& home_weights, bool flexbal_fast_path, bool route_weights_from_maps, int64_t token_pitch_rows)
{
    using namespace MegaMoeTrainW8A8;
    const int64_t e = balance_map ? 2 * experts_ : experts_, h = hidden_, f = ffn_, k = topk_;
    const int64_t n = dy.size(0), r = maps.size(0);
    const bool raw = dispatch.scalar_type() == torch::kBFloat16;
    // The two raw BF16 planes have neither scale nor mask tensors.
    const uint32_t save_mode = compressed.empty() ? kSaveNone : (compressed.size() == 2 ? kSaveBf16 : kSaveMxFp8);
    const bool recompute = !HasSavedGateUp(save_mode);
    const bool packed_gate_up = compressed.size() == 1;
    TORCH_CHECK(n > 0 && n <= max_tokens_ && r <= std::numeric_limits<int32_t>::max() &&
                    (source_replay || r <= int64_t(world_) * max_tokens_ * std::min<int64_t>(e, topk_)) &&
                    std::isfinite(limit) && limit >= 0 && limit <= std::numeric_limits<float>::max(),
                "Invalid W8A8 backward shape or activation limit");
    TORCH_CHECK(generation_ < (1U << 31) - 1U, "W8A8 backward generation exhausted");
    const auto p_type = packed_p.scalar_type();
    TORCH_CHECK(p_type == torch::kFloat32 || p_type == torch::kBFloat16, "Invalid W8A8 route weight dtype");
    auto check = [&](const torch::Tensor& t, torch::IntArrayRef dimensions, torch::ScalarType dtype, const char* name) {
        CheckTensor(t, dimensions.size(), name);
        TORCH_CHECK(t.device() == peers_.device() && t.sizes() == dimensions && t.scalar_type() == dtype, name,
                    " must match the W8A8 backward shape");
    };
    constexpr auto fp8 = c10::ScalarType::Float8_e4m3fn;
    constexpr auto e8m0 = c10::ScalarType::Float8_e8m0fnu;
    check(dy, {n, h}, torch::kBFloat16, "dY");
    check(packed_p, {route_weights_from_maps ? 0 : r}, p_type, "packed route weights");
    TORCH_CHECK(token_pair.empty() || token_pair.size() == 2, "W8A8 token-axis X needs data and scales");
    TORCH_CHECK(!source_replay || (raw && token_pair.empty()), "Native redispatch requires source BF16 X");
    if (!token_pair.empty()) {
        const int64_t len = token_pair[0].numel();
        TORCH_CHECK(len % (64 * h) == 0 && len >= r * h && len <= AlignUp(r + 63 * e, int64_t{64}) * h,
                    "Invalid expert-padded token-axis X length");
        check(token_pair[0], {len}, fp8, "token-axis X");
        check(token_pair[1], {len / 32}, e8m0, "token-axis X scales");
    }
    if (source_replay) {
        check(dispatch, {n, h}, torch::kBFloat16, "source X");
        TORCH_CHECK(PeerLayout(world_, max_tokens_, h, k, e, 1, true).total <= uint64_t(window_bytes_),
                    "W8A8 backward window is too small for native redispatch");
    } else if (raw) {
        TORCH_CHECK(!scales && token_pair.empty(), "Canonical BF16 X supplies both quantization directions");
        check(dispatch, {r, h}, torch::kBFloat16, "canonical BF16 X");
    } else if (scales) {
        check(dispatch, {r, h}, fp8, "dispatched X");
        check(*scales, {r, h / 32}, e8m0, "dispatched X scales");
    } else {
        TORCH_CHECK(!recompute && !token_pair.empty(), "H-axis X and scales are required for GMM1 recompute");
    }
    const auto mapStride = maps.size(1);
    const bool replicaPipeline = udma_stages == MegaMoeTransport::kW8A8Default && balance_map &&
                                 source_replay && !dispatch_bf16 && !recompute && !recompute_shared &&
                                 home_weights.size() == 4 && !shared.empty() &&
                                 n % 64 == 0 && h % 256 == 0 && f % 256 == 0;
    TORCH_CHECK(mapStride == 3 || mapStride == MegaMoeImpl::META_INFO_SIZE, "Invalid W8A8 route record width");
    TORCH_CHECK(!route_weights_from_maps ||
                    (balance_map && source_replay && mapStride == MegaMoeImpl::META_INFO_SIZE),
                "Reading route weights from metadata requires native FlexBal replay");
    check(maps, {r, mapStride}, torch::kInt32, "route metadata");
    check(offsets, {e + 1}, torch::kInt32, "expert offsets");

    TORCH_CHECK(weight_pairs.size() == (recompute ? 6 : 4), "Wrong weight directions for W8A8 backward");
    const int64_t home = balance_map ? e / 2 : e;
    const int64_t dgradSlots = weight_pairs[0].size(0);
    TORCH_CHECK(dgradSlots == e || (balance_map && !recompute && home_weights.size() == 4 && dgradSlots == e - home),
                "Compact replica dgrad planes require saved activations and direct home weights");
    check(weight_pairs[0], {dgradSlots, h, 2 * f}, fp8, "W1 dgrad");
    check(weight_pairs[1], {dgradSlots, h, f / 32, 2}, e8m0, "W1 dgrad scales");
    check(weight_pairs[2], {dgradSlots, f, h}, fp8, "W2 dgrad");
    check(weight_pairs[3], {dgradSlots, f, h / 64, 2}, e8m0, "W2 dgrad scales");
    const bool rowMajorRecompute = recompute && CheckW8A8ForwardWeight(
        weight_pairs[4], weight_pairs[5], peers_.device(), e, h, 2 * f, "W1 recompute");
    if (packed_gate_up) {
        const auto& saved = compressed.front();
        CheckTensor(saved, 2, "packed saved Gate/Up");
        TORCH_CHECK(saved.size(0) >= r && saved.size(0) % 32 == 0, "Invalid packed Gate/Up capacity");
        const int64_t bytes_per_row = 2 * (f + f / 32) + (limit > 0 ? 3 * (f / 8) : 0);
        check(saved, {saved.size(0), bytes_per_row}, torch::kUInt8, "packed saved Gate/Up");
    } else if (save_mode == kSaveBf16) {
        check(compressed[0], {r, f}, torch::kBFloat16, "saved Gate");
        check(compressed[1], {r, f}, torch::kBFloat16, "saved Up");
    } else if (!recompute) {
        TORCH_CHECK(compressed.size() == (limit > 0 ? 7 : 4), "Incomplete saved W8A8 Gate/Up");
        for (size_t i = 0; i < 4; ++i) {
            check(compressed[i], {r, i % 2 == 0 ? f : f / 32}, i % 2 == 0 ? fp8 : e8m0, "saved Gate/Up");
        }
        for (size_t i = 4; i < compressed.size(); ++i) {
            check(compressed[i], {r, f / 8}, torch::kUInt8, "saved clipping mask");
        }
    }

    const auto stream = c10_npu::getCurrentNPUStream();
    auto address = [](const torch::Tensor& tensor) { return reinterpret_cast<uint64_t>(tensor.data_ptr()); };
    auto inputAddress = [&](const torch::Tensor& tensor) {
        inputs.RecordIfForeign(tensor);
        return address(tensor);
    };
    // Record aligned offsets first, then bind all scratch pointers to one arena.
    int64_t scratchBytes = 0;
    std::array<uint64_t*, 25> scratchFields{};
    size_t scratchCount = 0;
    auto reserveScratch = [&](uint64_t& field, int64_t bytes) {
        field = scratchBytes;
        scratchFields[scratchCount++] = &field;
        scratchBytes += AlignUp(bytes, int64_t{512});
    };

    auto dx = torch::empty_like(dy);
    auto dp = torch::empty({n, k}, dy.options().dtype(p_type));
    const auto dw_dtype = fp32_weight_grad ? torch::kFloat32 : torch::kBFloat16;
    const std::array<int64_t, 3> dw1_shape{home, transpose_weight_grad ? h : 2 * f, transpose_weight_grad ? 2 * f : h};
    const std::array<int64_t, 3> dw2_shape{home, transpose_weight_grad ? f : h, transpose_weight_grad ? h : f};
    TORCH_CHECK(weight_grad_out.empty() || weight_grad_out.size() == 2,
                "W8A8 weight_grad_out must contain both routed gradients");
    const bool has_grad_out = !weight_grad_out.empty();
    auto dw1 = has_grad_out ? weight_grad_out[0] : torch::empty(dw1_shape, dy.options().dtype(dw_dtype));
    auto dw2 = has_grad_out ? weight_grad_out[1] : torch::empty(dw2_shape, dy.options().dtype(dw_dtype));
    if (has_grad_out) {
        check(dw1, dw1_shape, dw_dtype, "routed dW1 output");
        check(dw2, dw2_shape, dw_dtype, "routed dW2 output");
    }
    TrainParams a{};
    TORCH_CHECK(!balance_map || !transpose_weight_grad || (fp32_weight_grad && h % 256 == 0 && f % 256 == 0),
                "Transposed FlexBal gradients require FP32 and complete 256x256 output tiles");
    a.transposeWeightGrad = transpose_weight_grad;
    a.flexbalFastPath = flexbal_fast_path;
    a.dgradSlotBase = e - dgradSlots;
    if (balance_map) {
        check(*balance_map, {world_, e}, torch::kInt32, "FlexBal placement");
        TORCH_CHECK(MegaMoeBalance::SupportsWorldSize(world_) && e == 2 * home && home > 0 &&
                    MegaMoeBalance::FitsBalanceSlots(world_, home, home) && h % 256 == 0 && f % 256 == 0,
                    "Invalid FlexBal tile dimensions");
        const MegaMoeBalance::WindowLayout layout(world_, h, f, home, home);
        const auto minimum = PeerLayout(world_, max_tokens_, h, k, e, 1, source_replay).total;
        TORCH_CHECK(balance_epoch > 0 && balance_offset >= 0 && uint64_t(balance_offset) >= minimum &&
                    balance_offset <= window_bytes_ && layout.totalBytes <= uint64_t(window_bytes_ - balance_offset),
                    "Invalid FlexBal gradient window");
        TORCH_CHECK(replica.has_value(), "FlexBal requires MX replica state");
        a.replica = *replica;
        // Backward peers start after the forward window, including for ordinary published weights.
        a.replica.words[MegaMoeBalance::kBaseOffset] = balance_offset;
        a.balanceMap = inputAddress(*balance_map);
        a.balanceOffset = balance_offset;
        a.balanceEpoch = balance_epoch;
    }
    if (!home_weights.empty()) {
        TORCH_CHECK(balance_map && home_weights.size() == 4, "Home planes require four FlexBal dgrad tensors");
        check(home_weights[0], {home, h, 2 * f}, fp8, "home W1 dgrad");
        check(home_weights[1], {home, h, f / 32, 2}, e8m0, "home W1 dgrad scales");
        check(home_weights[2], {home, f, h}, fp8, "home W2 dgrad");
        check(home_weights[3], {home, f, h / 64, 2}, e8m0, "home W2 dgrad scales");
        for (size_t i = 0; i < home_weights.size(); ++i) a.homeWeights[i] = inputAddress(home_weights[i]);
    }
    const bool reuseSharedFeatures = !dispatch_bf16 &&
        h % MegaMoeTrainW8A8::SavedGateUpQuantUbLayout::kColumns == 0;
    const uint64_t sharedReplay = recompute_shared && source_replay && reuseSharedFeatures
                                      ? reinterpret_cast<uint64_t>(dispatch.data_ptr()) : 0;
    a.fp32WeightGrad = fp32_weight_grad;
    a.rowMajorRecomputeWeight = rowMajorRecompute;
    // FlexBal clears its shared counters with the routed pipeline below.
    SharedBF16Launch local(shared, dy, limit, inputs, true, recompute_shared, balance_map ? 0 : platform_.aic,
                           fp32_weight_grad, true, reuseSharedFeatures, sharedReplay);
    a.shared = local.args;
    if (has_grad_out || !shared.empty()) {
        std::vector<const torch::Tensor*> outputs{&dw1, &dw2};
        if (!shared.empty()) {
            outputs.push_back(&shared[4]);
            outputs.push_back(&shared[5]);
        }
        auto no_overlap = [](const torch::Tensor& out, const torch::Tensor& in) {
            const auto disjoint = in.is_contiguous() ? DisjointContiguous(out, in)
                                                     : at::get_overlap_status(out, in) == at::MemOverlapStatus::No;
            TORCH_CHECK(disjoint, "W8A8 gradient output buffers must not overlap inputs or one another");
        };
        for (size_t i = has_grad_out ? 0 : 2; i < outputs.size(); ++i) {
            const auto& out = *outputs[i];
            TORCH_CHECK(!out.requires_grad() && address(out) % 32 == 0,
                        "W8A8 gradient output buffers must be 32-byte aligned and not require gradients");
            for (size_t j = 0; j < i; ++j) no_overlap(out, *outputs[j]);
            for (const auto* in : {&dy, &packed_p, &dispatch, &maps, &offsets}) no_overlap(out, *in);
            if (scales) no_overlap(out, *scales);
            for (const auto* group : {&weight_pairs, &compressed, &token_pair}) {
                for (const auto& in : *group) no_overlap(out, in);
            }
            for (size_t j = 0; j < shared.size(); ++j) {
                const bool metadata = (a.shared.mxDy.data || a.shared.useRoutedQuantizedInput) &&
                                      (j == 1 || j == 2);
                if (j != 4 && j != 5 && !metadata) no_overlap(out, shared[j]);
            }
        }
    }
    a.rank = rank_;
    a.world = world_;
    a.ranksPerNode = ranks_per_node_;
    a.tokens = n;
    a.maxTokens = max_tokens_;
    a.hidden = h;
    a.ffn = f;
    a.topk = k;
    a.experts = e;
    a.capacity = r;
    a.mapStride = mapStride;
    a.saveMode = save_mode;
    a.generation = ++generation_;
    a.limit = static_cast<float>(limit);
    a.topkWeightType = p_type == torch::kFloat32;
    if (stream.unwrap() != peers_stream_) {
        c10_npu::NPUCachingAllocator::recordStream(peers_.storage().data_ptr(), stream);
    }
    a.peers = address(peers_);
    const bool dedicatedSources = replicaPipeline && flexbal_fast_path && ranks_per_node_ > 0 &&
        world_ > ranks_per_node_ && world_ <= platform_.aic && platform_.aic % world_ == 0;
    // Slot layout, replay and tile alignment were validated above. The
    // page and QP protocols use one sender per Cube, independent of EP.
    const bool externalShared = MegaMoeTrainW8A8::HasExternalSharedBackwardOperands(a.shared);
    const bool flexPipeline = replicaPipeline && flexbal_fast_path &&
                              (a.shared.quantizeBackwardTokens || externalShared) &&
                              platform_.aic == MegaMoeTrainW8A8::kFlexWorkers;
#ifdef DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
    TORCH_CHECK(flexbal::FitsTrainingShape(world_, e, n, k, h, f) && n == max_tokens_ && flexPipeline &&
                    (save_mode == kSaveBf16 || save_mode == kSaveMxFp8) &&
                    a.shared.m == n && a.shared.f == f && !a.shared.recompute &&
                    a.shared.gateUp && !a.shared.savedGateUp && (a.shared.mxDy.data || a.shared.useRoutedQuantizedInput),
                "flexbal_dev requires fused source replay, saved routed Gate/Up and BF16 shared Gate/Up");
#endif
    a.udmaStages = FlexLaunch(udma_stages, true, flexPipeline, balance_map.has_value(), dedicatedSources);
    a.backwardTransportFlags = FlexBackwardTransport(a);
#ifdef DEEPEP_MEGAMOE_UDMA
    if (dispatch_qp_plan_.defined() && !recompute && !dispatch_bf16 &&
        (udma_stages & MegaMoeTransport::BackwardDispatch)) {
        if (stream.unwrap() != peers_stream_)
            c10_npu::NPUCachingAllocator::recordStream(dispatch_qp_plan_.storage().data_ptr(), stream);
        a.dispatchQpPlan = address(dispatch_qp_plan_);
    }
#endif
    a.dispatchBf16 = dispatch_bf16;
    a.dyRowBytes = W8A8MxRowBytes(a.udmaStages, MegaMoeTransport::BackwardDispatch, a.hidden, dispatch_bf16);
    if (source_replay)
        a.replayRowBytes = W8A8MxRowBytes(a.udmaStages, MegaMoeTransport::BackwardRedispatch, a.hidden, dispatch_bf16);
    a.x = inputAddress(dy);
    if (route_weights_from_maps) reserveScratch(a.packedP, r * packed_p.element_size());
    else a.packedP = inputAddress(packed_p);
    a.routeWeightsFromMaps = route_weights_from_maps;
    if (raw) {
        if (source_replay) a.replaySourceX = inputAddress(dispatch);
        if (dispatch_bf16) {
            if (source_replay) reserveScratch(a.replayRows, 2 * r * h);
            else a.replayRows = inputAddress(dispatch);
        } else if (!source_replay) {
            a.replayRows = inputAddress(dispatch);
        }
        if (a.replayRowBytes) {
            reserveScratch(a.xq, r * a.replayRowBytes);
        } else if (recompute || !dispatch_bf16) {
            reserveScratch(a.xq, r * h);
            reserveScratch(a.sx, r * h / 32);
        }
    } else if (scales) {
        a.xq = inputAddress(dispatch);
        a.sx = inputAddress(*scales);
    }
    a.maps = inputAddress(maps);
    a.offsets = inputAddress(offsets);
    a.w1b = inputAddress(weight_pairs[0]);
    a.s1b = inputAddress(weight_pairs[1]);
    a.w2b = inputAddress(weight_pairs[2]);
    a.s2b = inputAddress(weight_pairs[3]);
    if (recompute) {
        a.w1 = inputAddress(weight_pairs[4]);
        a.s1 = inputAddress(weight_pairs[5]);
        reserveScratch(a.gate, 2 * r * f);
        reserveScratch(a.up, 2 * r * f);
    } else if (packed_gate_up) {
        // Forward stores these planes at capacity strides. Only the live rows
        // are consumed, so no per-plane tensor views are needed for launch.
        const auto& saved = compressed.front();
        const uint64_t capacity = saved.size(0);
        const uint64_t value_bytes = capacity * f;
        const uint64_t scale_bytes = capacity * (f / 32);
        a.gateq = inputAddress(saved);
        a.upq = a.gateq + value_bytes;
        a.sqg = a.upq + value_bytes;
        a.squ = a.sqg + scale_bytes;
        if (limit > 0) {
            const uint64_t mask_bytes = capacity * (f / 8);
            a.gateHigh = a.squ + scale_bytes;
            a.upLow = a.gateHigh + mask_bytes;
            a.upHigh = a.upLow + mask_bytes;
        }
    } else if (save_mode == kSaveBf16) {
        a.gate = inputAddress(compressed[0]);
        a.up = inputAddress(compressed[1]);
    } else {
        a.gateq = inputAddress(compressed[0]);
        a.sqg = inputAddress(compressed[1]);
        a.upq = inputAddress(compressed[2]);
        a.squ = inputAddress(compressed[3]);
        if (limit > 0) {
            a.gateHigh = inputAddress(compressed[4]);
            a.upLow = inputAddress(compressed[5]);
            a.upHigh = inputAddress(compressed[6]);
        }
    }
    a.output = address(dx);
    a.dpOutput = address(dp);
    a.dw1 = has_grad_out ? inputAddress(dw1) : address(dw1);
    a.dw2 = has_grad_out ? inputAddress(dw2) : address(dw2);
    // Receive BF16 dY for token-direction quantization independently of dHp.
    if (dispatch_bf16) reserveScratch(a.deff, 2 * r * h);
    // Saved Gate/Up modes reuse each consumed dHp tile for half of its FP32 dP products.
    // Recompute mode retains dHp and forms the products during row reduction.
    reserveScratch(a.db, 2 * r * f);
    if (!recompute) reserveScratch(a.hp, 2 * r * f);
    // Expert-local feature-format dY is overwritten by dX after dW2 drains.
    reserveScratch(a.packedY, 2 * r * h);
    reserveScratch(a.dzq, r * 2 * f);
    reserveScratch(a.sz, r * 2 * f / 32);
    // The caller already has per-expert counts. A missing or smaller hint
    // cannot reduce the storage needed by the original 64-row K layout.
    const int64_t base_rows = AlignUp(r + e * 63, int64_t{64});
    const bool internal_pitch = token_pair.empty() && e <= kMaxCachedExperts;
    TORCH_CHECK(token_pitch_rows >= 0 && token_pitch_rows % 128 == 0 && token_pitch_rows <= r + 255 * e,
                "Invalid W8A8 token-axis scratch row count");
    const int64_t padded = internal_pitch ? std::max(base_rows, token_pitch_rows) : base_rows;
    TORCH_CHECK(padded <= std::numeric_limits<uint32_t>::max(), "W8A8 token-axis row offsets overflow");
    a.tokenCapacity = padded;
    a.tokenXProvided = !token_pair.empty();
    if (a.tokenXProvided) {
        a.xt = inputAddress(token_pair[0]);
        a.sxt = inputAddress(token_pair[1]);
    } else {
        reserveScratch(a.xt, padded * h);
        reserveScratch(a.sxt, padded * h / 32);
    }
    reserveScratch(a.dt, padded * h);
    reserveScratch(a.sdt, padded * h / 32);
    reserveScratch(a.zt, padded * 2 * f);
    reserveScratch(a.szt, padded * 2 * f / 32);
    reserveScratch(a.bt, padded * f);
    reserveScratch(a.sbt, padded * f / 32);
    const int64_t dz_stripes = !recompute && f % 256 == 0 ? f / 256 : 0;
    const bool has_replay_flags = a.shared.f || (recompute && source_replay);
    const int64_t flags =
        e * (CeilDiv(r, int64_t{256}) + 11 * 2 * platform_.aic + dz_stripes) + (has_replay_flags ? 3 * platform_.aic : 0);
    const int64_t sharedCounters = balance_map ? MegaMoeImpl::SharedBackwardWaveCounters(a.shared) : 0;
    reserveScratch(a.pipeline, (flags + sharedCounters) * MegaMoeImpl::INT_CACHELINE * sizeof(int32_t));
    if (a.backwardTransportFlags & MegaMoeTrainW8A8::kOwnerGetMask) {
        reserveScratch(a.ownerDwScratch, int64_t{MegaMoeTrainW8A8::kOwnerGetLanes} * 2 *
                                         MegaMoeTrainW8A8::kOwnerGetTileBytes);
    }
    // Only FlexBal serializes access on the caller stream across contexts.
    torch::Tensor transient;
    auto& arena = balance_map ? flexbal_scratch_ : transient;
    if (!arena.defined() || arena.numel() < scratchBytes) {
        arena = torch::empty({scratchBytes}, dy.options().dtype(torch::kUInt8));
    }
    if (balance_map) {
        c10_npu::NPUCachingAllocator::recordStream(arena.storage().data_ptr(), stream);
    }
    const auto base = address(arena);
    for (size_t i = 0; i < scratchCount; ++i) *scratchFields[i] += base;
    // Only xq owns the interleaved allocation. Derive its scale address after rebasing the arena.
    if (a.replayRowBytes) a.sx = a.xq + h;
    if (recompute) a.hp = a.db;
    if (sharedCounters) a.shared.waveFlags = a.pipeline + flags * MegaMoeImpl::INT_CACHELINE * sizeof(int32_t);
    auto timer = capture_timer
                     ? AllocateW8A8Timer(dy, platform_.aic, r, f, e, k, p_type == torch::kFloat32, true, recompute,
                                         int64_t{a.shared.m} * a.shared.f, balance_map.has_value())
                     : torch::Tensor{};
    auto* timer_addr = timer.defined() ? reinterpret_cast<uint8_t*>(address(timer)) : nullptr;
    deepep::megamoe::bench::AlignLaunch(stream.stream());
    mega_moe_w8a8_backward_do(platform_.block_dim, platform_.ub, stream.stream(), &a, ffts_, timer_addr);
    flexBackwardTransportFlags.store(a.backwardTransportFlags, std::memory_order_relaxed);
    return {dx, dp, dw1, dw2, timer};
}

}  // namespace deepep::megamoe
#endif
