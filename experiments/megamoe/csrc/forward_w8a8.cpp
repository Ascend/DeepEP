// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "balance.hpp"
#include <ATen/core/dispatch/Dispatcher.h>
#include "w8a8_forward_setup.hpp"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"

namespace deepep::megamoe {

#if DEEPEP_MEGAMOE_BUILD_INFERENCE
std::tuple<torch::Tensor, torch::Tensor> Plan::ForwardW8A8Inference(
    torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor weight1, torch::Tensor weight2, torch::Tensor weight_scales1, torch::Tensor weight_scales2,
    c10::optional<torch::Tensor> timer, c10::optional<torch::Tensor> shared_weight1,
    c10::optional<torch::Tensor> shared_weight2, c10::optional<torch::Tensor> shared_weight_scales1,
    c10::optional<torch::Tensor> shared_weight_scales2, c10::optional<torch::Tensor> out,
    c10::optional<double> activation_clamp, const std::vector<torch::Tensor>& shared_mx, uint32_t udma_stages,
    c10::optional<torch::Tensor> shared_x, c10::optional<torch::Tensor> shared_out)
{
    TORCH_CHECK(!w8a8_training_, "Use training_forward on the W8A8 training plan");
    CheckTensor(x, 2, "x");
    CheckTensor(topk_ids, 2, "topk_ids");
    CheckTensor(topk_weights, 2, "topk_weights");
    CheckTensor(weight1, 3, "weight1");
    CheckTensor(weight2, 3, "weight2");
    CheckTensor(weight_scales1, 4, "weight_scales1");
    CheckTensor(weight_scales2, 4, "weight_scales2");
    const bool prequantized = x_scales.has_value();
    TORCH_CHECK(x.scalar_type() == (prequantized ? c10::ScalarType::Float8_e4m3fn : torch::kBFloat16),
                "x must be BF16, or FP8 E4M3 with E8M0 scales");
    if (prequantized) {
        CheckTensor(*x_scales, 2, "x_scales");
        TORCH_CHECK(x_scales->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                        x_scales->sizes() == torch::IntArrayRef({x.size(0), CeilDiv(x.size(1), int64_t{32})}),
                    "x_scales must be E8M0 [BS, H/32]");
    }
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32, "topk_ids must be int32");
    TORCH_CHECK(topk_weights.scalar_type() == torch::kFloat32, "topk_weights must be float32");
    const bool is_a8w4 = weight1.scalar_type() == torch::kUInt8;
    TORCH_CHECK(weight2.scalar_type() == weight1.scalar_type(), "weight1 and weight2 must use the same dtype");
    TORCH_CHECK(is_a8w4 || weight1.scalar_type() == c10::ScalarType::Float8_e4m3fn,
                "weight1/weight2 must be packed E2M1 uint8 (A8W4) or FP8 E4M3 (A8W8)");
    TORCH_CHECK(weight_scales1.scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                    weight_scales2.scalar_type() == c10::ScalarType::Float8_e8m0fnu,
                "weight scales must be FP8 E8M0 tensors");
    for (const auto* tensor : {&topk_ids, &topk_weights, &weight1, &weight2, &weight_scales1, &weight_scales2}) {
        TORCH_CHECK(tensor->device() == x.device(), "MegaMoE tensors must be on the same NPU");
    }
    for (const auto* tensor : {&x_scales, &timer, &out}) {
        TORCH_CHECK(!tensor->has_value() || tensor->value().device() == x.device(),
                    "optional MegaMoE tensors must be on the same NPU");
    }
    const int64_t bs = x.size(0), h = x.size(1), topk = topk_ids.size(1);
    const int64_t experts = weight1.size(0), hidden = tiling_.hiddenDim;
    TORCH_CHECK(bs > 0 && h >= 1024 && h <= 8192 && h % 32 == 0, "invalid x shape for A5 MegaMoE");
    TORCH_CHECK(topk >= 1 && topk <= 32 && topk_ids.sizes() == topk_weights.sizes() && topk_ids.size(0) == bs,
                "top-k tensors must have matching [bs, topk] shapes");
    TORCH_CHECK(hidden >= 512 && hidden <= 8192 && hidden % 256 == 0, "invalid weight1 hiddenDim");
    TORCH_CHECK(x.device() == workspace_.device() && bs == tiling_.bs && h == tiling_.h &&
                    hidden == tiling_.hiddenDim && topk == tiling_.topK && experts == tiling_.moeExpertPerRank &&
                    is_a8w4 == (tiling_.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4),
                "Input/device/weights differ from the prepared plan");

    const auto stream = c10_npu::getCurrentNPUStream();
    auto ptr = [](const torch::Tensor& tensor) { return static_cast<uint8_t*>(tensor.data_ptr()); };
    auto opt = [&](const c10::optional<torch::Tensor>& tensor) { return tensor ? ptr(*tensor) : nullptr; };

    if (is_a8w4) {
        if (timer.has_value()) {
#ifndef DEEPEP_MEGAMOE_TIMER
            TORCH_CHECK(false, "Rebuild with DEEPEP_MEGAMOE_TIMER=ON before passing timer");
#endif
            CheckTensor(*timer, 1, "timer");
            TORCH_CHECK(timer->scalar_type() == torch::kInt64, "timer must be int64");
            TORCH_CHECK(timer->numel() == AscendTimer::TOTAL_BUFFER_SIZE, "timer must contain exactly ",
                        AscendTimer::TOTAL_BUFFER_SIZE, " int64 values");
        }
        TORCH_CHECK(weight1.sizes() == torch::IntArrayRef({experts, hidden, h / 2}),
                    "packed A8W4 weight1 shape must be [local_experts, hiddenDim, h/2]");
        TORCH_CHECK(weight2.sizes() == torch::IntArrayRef({experts, h, hidden / 4}),
                    "packed A8W4 weight2 shape must be [local_experts, h, hiddenDim/4]");
        TORCH_CHECK(weight_scales1.sizes() == torch::IntArrayRef({experts, hidden, CeilDiv(h, int64_t{64}), 2}),
                    "weight_scales1 shape must be [local_experts, hiddenDim, ceil(h/64), 2]");
        TORCH_CHECK(weight_scales2.sizes() == torch::IntArrayRef({experts, h, CeilDiv(hidden / 2, int64_t{64}), 2}),
                    "weight_scales2 shape must be [local_experts, h, ceil(hiddenDim/2/64), 2]");
        const bool has_shared = shared_weight1.has_value();
        TORCH_CHECK(shared_weight2.has_value() == has_shared && shared_weight_scales1.has_value() == has_shared &&
                        shared_weight_scales2.has_value() == has_shared,
                    "all four shared weight and scale tensors must be supplied together");
        int64_t shared_experts = 0;
        if (has_shared) {
            CheckTensor(*shared_weight1, 3, "shared_weight1");
            CheckTensor(*shared_weight2, 3, "shared_weight2");
            CheckTensor(*shared_weight_scales1, 4, "shared_weight_scales1");
            CheckTensor(*shared_weight_scales2, 4, "shared_weight_scales2");
            shared_experts = shared_weight1->size(0);
            TORCH_CHECK(shared_experts > 0 && shared_experts <= std::numeric_limits<uint32_t>::max(),
                        "shared expert count must be positive and fit uint32");
            for (const auto* tensor :
                 {&*shared_weight1, &*shared_weight2, &*shared_weight_scales1, &*shared_weight_scales2}) {
                TORCH_CHECK(tensor->device() == x.device(), "shared tensors must be on the same device as x");
            }
            TORCH_CHECK(shared_weight1->scalar_type() == torch::kUInt8 && shared_weight2->scalar_type() == torch::kUInt8,
                        "shared weights must use packed E2M1 uint8 NZ storage");
            TORCH_CHECK(shared_weight_scales1->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                            shared_weight_scales2->scalar_type() == c10::ScalarType::Float8_e8m0fnu,
                        "shared weight scales must be FP8 E8M0");
            TORCH_CHECK(shared_weight1->sizes() == torch::IntArrayRef({shared_experts, hidden, h / 2}) &&
                            shared_weight2->sizes() == torch::IntArrayRef({shared_experts, h, hidden / 4}),
                        "shared weights must match routed H and hiddenDim: [S, hiddenDim, H/2], [S, H, hiddenDim/4]");
            TORCH_CHECK(shared_weight_scales1->sizes() ==
                                torch::IntArrayRef({shared_experts, hidden, CeilDiv(h, int64_t{64}), 2}) &&
                            shared_weight_scales2->sizes() ==
                                torch::IntArrayRef({shared_experts, h, CeilDiv(hidden / 2, int64_t{64}), 2}),
                        "shared scales must match [S, N, ceil(K/64), 2] for each shared weight");
        }
        TORCH_CHECK(shared_experts == tiling_.sharedExpertNum, "Shared experts differ from the prepared plan");
        torch::Tensor y = out.has_value() ? *out : torch::empty(x.sizes(), x.options().dtype(torch::kBFloat16));
        CheckTensor(y, 2, "out");
        TORCH_CHECK(y.scalar_type() == torch::kBFloat16 && y.sizes() == x.sizes(), "out must be BF16 [BS, H]");
        torch::Tensor expert_tokens = torch::empty({experts}, x.options().dtype(torch::kInt32));
        mega_moe_kernel_do(platform_.block_dim, platform_.ub, stream.stream(), true, ptr(context_), ptr(x),
                           opt(x_scales), ptr(topk_ids), ptr(topk_weights), ptr(weight1), ptr(weight2),
                           ptr(weight_scales1), ptr(weight_scales2), opt(shared_weight1), opt(shared_weight2),
                           opt(shared_weight_scales1), opt(shared_weight_scales2), ptr(y), ptr(expert_tokens),
                           ptr(workspace_), opt(timer), reinterpret_cast<const uint8_t*>(&tiling_), ffts_);
        for (const auto* tensor : {&x, &topk_ids, &topk_weights, &weight1, &weight2, &weight_scales1, &weight_scales2,
                                   &workspace_, &context_, &y, &expert_tokens}) {
            c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
        }
        if (timer.has_value()) c10_npu::NPUCachingAllocator::recordStream(timer->storage().data_ptr(), stream);
        if (has_shared) {
            for (const auto* tensor :
                 {&*shared_weight1, &*shared_weight2, &*shared_weight_scales1, &*shared_weight_scales2}) {
                c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
            }
        }
        if (x_scales) c10_npu::NPUCachingAllocator::recordStream(x_scales->storage().data_ptr(), stream);
        return {y, expert_tokens};
    }

    TORCH_CHECK(!activation_clamp.has_value() || (std::isfinite(*activation_clamp) && *activation_clamp > 0.0 &&
                                                  *activation_clamp <= std::numeric_limits<float>::max()),
                "activation_clamp must be None or finite positive FP32");
    TORCH_CHECK(!timer && !shared_weight_scales1 && !shared_weight_scales2,
                "W4A8 options are not supported by W8A8 inference");
    const bool canonical = weight1.sizes() == torch::IntArrayRef({experts, hidden, h}) &&
                           weight2.sizes() == torch::IntArrayRef({experts, h, hidden / 2});
    const bool row_major_weight = weight1.sizes() == torch::IntArrayRef({experts, h, hidden}) &&
                                  weight2.sizes() == torch::IntArrayRef({experts, hidden / 2, h});
    TORCH_CHECK(canonical || row_major_weight, "W8A8 weights must use [E,2F,H]/[E,H,F] or [E,H,2F]/[E,F,H]");
    const bool row_major_scale1 =
        row_major_weight && weight_scales1.sizes() == torch::IntArrayRef({experts, CeilDiv(h, int64_t{64}), hidden, 2});
    const bool row_major_scale2 =
        row_major_weight && weight_scales2.sizes() == torch::IntArrayRef({experts, CeilDiv(hidden / 2, int64_t{64}), h, 2});
    TORCH_CHECK(row_major_scale1 == row_major_scale2, "weight_scales1 and weight_scales2 must use the same layout");
    if (!row_major_scale1) {
        TORCH_CHECK(weight_scales1.sizes() == torch::IntArrayRef({experts, hidden, CeilDiv(h, int64_t{64}), 2}),
                    "weight_scales1 shape must be [local_experts, hiddenDim, ceil(h/64), 2]");
        TORCH_CHECK(weight_scales2.sizes() == torch::IntArrayRef({experts, h, CeilDiv(hidden / 2, int64_t{64}), 2}),
                    "weight_scales2 shape must be [local_experts, h, ceil(hiddenDim/2/64), 2]");
    }

    const bool has_shared = shared_weight1.has_value();
    TORCH_CHECK(shared_weight2.has_value() == has_shared, "Supply both shared weights or neither");
    TORCH_CHECK(shared_x.has_value() == shared_out.has_value() && (!shared_x || has_shared),
                "Separate output requires shared X, Y and weights");
    TORCH_CHECK(shared_mx.empty() || (has_shared && (shared_mx.size() == 4 || shared_mx.size() == 6)),
                "Expected MXFP8 shared weights and optional quantized shared X");
    torch::Tensor y = out.has_value() ? *out : torch::empty(x.sizes(), x.options().dtype(torch::kBFloat16));
    CheckTensor(y, 2, "out");
    TORCH_CHECK(y.scalar_type() == torch::kBFloat16 && y.sizes() == x.sizes(), "out must be BF16 [BS, H]");
    torch::Tensor expert_tokens = torch::empty({experts}, x.options().dtype(torch::kInt32));

    std::vector<torch::Tensor> shared;
    if (has_shared) {
        const auto& sx = shared_x ? *shared_x : x;
        CheckTensor(*shared_weight2, 3, "shared_l2_weights");
        shared = {sx, *shared_weight1, *shared_weight2, torch::empty({2, bs, shared_weight2->size(2)}, y.options())};
        shared.insert(shared.end(), shared_mx.begin(), shared_mx.end());
        if (shared_out) shared.push_back(*shared_out);
    }
    const double limit = activation_clamp.value_or(0.0);
    // All shared scratch and outputs are BF16 even for prequantized routed input.
    SharedW8A8Launch local(shared, y, limit, StreamAllocations{}, false, false, platform_.block_dim);
    auto launch_tiling = tiling_;
    launch_tiling.udmaStages = udma_stages ? W8A8TrainingTransport(udma_stages) : 0U;
    launch_tiling.udmaSparseLanes = MegaMoeTransport::SparseQpLanes(launch_tiling.udmaStages);
    launch_tiling.w8a8RowMajorWeight = row_major_weight;
    launch_tiling.w8a8RowMajorWeightScale = row_major_scale1;
    if (activation_clamp) launch_tiling.clampLimit = static_cast<float>(*activation_clamp);
    if (local.args.f) ConfigureSharedWaveRouting(launch_tiling, platform_.ub);
    if (launch_tiling.topkWeightsPrefetch) {
        ConfigureW8A8Dispatch(launch_tiling);
    }
    const auto staging_bytes = W8ForwardStagingBytes(launch_tiling);
    if (!forward_staging_.defined() || forward_staging_.numel() < staging_bytes) {
        forward_staging_ = torch::empty({staging_bytes}, x.options().dtype(torch::kUInt8));
    }
    c10_npu::NPUCachingAllocator::recordStream(forward_staging_.storage().data_ptr(), stream);
    torch::Tensor s1_exec = weight_scales1;
    torch::Tensor s2_exec = weight_scales2;
    if (row_major_weight && !row_major_scale1) {
        s1_exec = weight_scales1.transpose(1, 2).contiguous();
        s2_exec = weight_scales2.transpose(1, 2).contiguous();
        launch_tiling.w8a8RowMajorWeightScale = 1;
    }
    if (launch_tiling.topkWeightsPrefetch) {
        // Pre-GMM2 inference shares the exact W8A8 training forward binary for
        // bit-exact train-infer unity. Canonical/row-major scales match training.
        mega_moe_w8a8_training_forward_do(
            platform_.block_dim, platform_.ub, stream.stream(), ptr(context_), ptr(x),
            x_scales ? ptr(*x_scales) : nullptr, ptr(topk_ids), ptr(topk_weights), ptr(weight1), ptr(weight2),
            ptr(s1_exec), ptr(s2_exec), ptr(y), ptr(expert_tokens), ptr(workspace_), nullptr, nullptr, nullptr,
            nullptr, ptr(forward_staging_), reinterpret_cast<const uint8_t*>(&launch_tiling), ffts_, nullptr,
            &local.args, MegaMoeBalance::ReplicaDescriptor{});
    } else {
        mega_moe_w8a8_inference_do(platform_.block_dim, platform_.ub, stream.stream(), ptr(context_), ptr(x),
                                   x_scales ? ptr(*x_scales) : nullptr, ptr(topk_ids), ptr(topk_weights), ptr(weight1),
                                   ptr(weight2), ptr(s1_exec), ptr(s2_exec), ptr(y), ptr(expert_tokens),
                                   ptr(workspace_), ptr(forward_staging_),
                                   reinterpret_cast<const uint8_t*>(&launch_tiling), ffts_, &local.args);
    }
    for (const auto* tensor : {&x, &topk_ids, &topk_weights, &weight1, &weight2, &s1_exec, &s2_exec,
                               &workspace_, &context_, &y, &expert_tokens}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    for (const auto& tensor : shared) {
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    }
    if (x_scales) {
        c10_npu::NPUCachingAllocator::recordStream(x_scales->storage().data_ptr(), stream);
    }
    return {y, expert_tokens};
}
#endif

#if DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN
std::tuple<std::vector<torch::Tensor>, std::vector<torch::Tensor>, std::vector<torch::Tensor>>
QuantizeSharedW8A8(const torch::Tensor& gateUp, const torch::Tensor& down)
{
    // The dispatcher schema defaults to packed FP4. Match the explicit E4M3
    // dtype of the Python reference for both forward and dgrad scales.
    static const auto op = c10::Dispatcher::singleton().findSchemaOrThrow("npu::npu_dynamic_block_mx_quant", "");
    auto quantize = [&](const torch::Tensor& weight) {
        CheckTensor(weight, 3, "shared weight");
        TORCH_CHECK(weight.size(0) == 1 && weight.scalar_type() == torch::kBFloat16,
                    "expected a single BF16 shared expert");
        c10::Stack stack{weight[0], std::string("rint"), static_cast<int64_t>(at::kFloat8_e4m3fn),
                         int64_t{0}, 0.0};
        op.callBoxed(&stack);
        TORCH_CHECK(stack.size() == 3, "invalid shared quantization result");
        return std::vector<torch::Tensor>{stack[0].toTensor(), stack[1].toTensor(), stack[2].toTensor()};
    };
    auto first = quantize(gateUp);
    auto second = quantize(down);
    std::vector<torch::Tensor> forward{first[0], first[1].view(torch::kUInt8).flatten(1),
                                       second[0], second[1].view(torch::kUInt8).flatten(1)};
    return {std::move(forward), std::move(first), std::move(second)};
}

W8A8ForwardState Plan::training_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor p, torch::Tensor w1,
                                        torch::Tensor w2, torch::Tensor s1, torch::Tensor s2, torch::Tensor out,
                                        double limit, const std::string& save_gate_up, bool save_dispatched_x,
                                        bool capture_timer, bool fp32_topk, const StreamAllocations& inputs,
                                        const std::vector<torch::Tensor>& shared, bool dispatch_bf16,
                                        uint32_t udma_stages, c10::optional<MegaMoeBalance::ReplicaDescriptor> replica,
                                        const std::vector<torch::Tensor>& home, bf16::BalancePlan* planner,
                                        const std::vector<torch::Tensor>& plannerInputs, bool proportional,
                                        bool fixedOwner)
{
    TORCH_CHECK(planner ? plannerInputs.size() == 3 && replica && !home.empty() : plannerInputs.empty(),
                "A fused rank launch requires logical IDs, mapping, workspace and direct home operands");
    const int64_t m = tiling_.bs, h = tiling_.h, n = tiling_.hiddenDim;
    const int64_t e = tiling_.moeExpertPerRank, k = tiling_.topK, capacity = tiling_.maxOutputSize;
    const auto slots = w1.defined() && w1.dim() == 3 ? w1.size(0) : 0;
    TORCH_CHECK(slots == e || (replica && !home.empty() && slots == e / 2 && e % 2 == 0),
                "Compact replica weights require direct home weights");
    auto tiling = tiling_;
    const auto stream = c10_npu::getCurrentNPUStream();
    auto saved = PrepareW8A8Forward(tiling, workspace_.device(), x, ids, p, w1, w2, s1, s2, out, slots, limit,
                                    save_gate_up, save_dispatched_x, fp32_topk, dispatch_bf16, inputs, stream,
                                    replica.has_value());
    auto ptr = [](const torch::Tensor& t) { return t.defined() ? static_cast<uint8_t*>(t.data_ptr()) : nullptr; };
    if (stream.unwrap() != training_plan_stream_) {
        c10_npu::NPUCachingAllocator::recordStream(context_.storage().data_ptr(), stream);
        c10_npu::NPUCachingAllocator::recordStream(workspace_.storage().data_ptr(), stream);
    }
    SharedW8A8Launch local(shared, x, limit, inputs, false, false, platform_.block_dim);
    const bool hasShared = local.args.f != 0;
    // Recompute retains a private full W1 for backward. Do not select the
    // compact direct-home protocol merely because no activation is written.
    const bool direct = replica.has_value() && home.size() == 4 && (!hasShared || local.args.mxW2.data) &&
                        !dispatch_bf16 && !save_dispatched_x && saved.gate_up.defined() &&
                        !tiling.scratchWaveSlots && tiling.numMaxTokensPerRank == m;
    uint32_t capabilities = direct ? MegaMoeTransport::FlexForwardCapabilities(
        tiling.epWorldSize, e, m, k, h, n / 2, platform_.aic, tiling.mGroupsPerWave, save_gate_up == "mxfp8") : 0U;
    if (!hasShared) {
        capabilities &= ~(MegaMoeTransport::kFlexShared | MegaMoeTransport::kFlexFold |
                          MegaMoeTransport::kFlexFoldCutoff | MegaMoeTransport::kFlexFinalPacked |
                          MegaMoeTransport::kFlexSharedEarly | MegaMoeTransport::kFlexRouteSplit);
    }
    // The launch policy controls transfers and tile ordering. Gate/Up storage,
    // clipping and probability loads are selected independently by the kernel.
    const bool directPolicy = flexbal::FitsTrainingShape(tiling.epWorldSize, e, m, k, h, n / 2) &&
                    direct && replica->words[MegaMoeBalance::kReady] &&
                    replica->words[MegaMoeBalance::kStagedUdmaPull] &&
                    (!hasShared || (local.args.f == n / 2 && local.args.m == m &&
                                    local.args.gateUp && !local.args.savedGateUp &&
                                    local.args.mxX.data && local.args.mxActivation.data));
    const bool fusedForward = directPolicy && hasShared;
    tiling.udmaStages = FlexLaunch(udma_stages, false, capabilities != 0U, replica.has_value(), false, capabilities, fusedForward);
    tiling.udmaSparseLanes = MegaMoeTransport::SparseQpLanes(tiling.udmaStages);
    if (save_dispatched_x && dispatch_bf16) {
        TORCH_CHECK(fits_bf16_dispatch_, "Insufficient symmetric window for saved BF16 Dispatch");
        ConfigureSavedBf16Dispatch(tiling, platform_.ub);
    }
    if (!home.empty()) {
        TORCH_CHECK(replica && home.size() == 4 && e % 2 == 0, "Direct home weights require physical slots");
        TORCH_CHECK(CheckW8A8ForwardWeight(home[0], home[1], x.device(), e / 2, h, n, "home W1") == tiling.w8a8RowMajorWeight &&
                        CheckW8A8ForwardWeight(home[2], home[3], x.device(), e / 2, n / 2, h, "home W2") == tiling.w8a8RowMajorWeight,
                    "Home and guest experts must use the same W8A8 forward layout");
        for (size_t i = 0; i < home.size(); ++i) {
            TORCH_CHECK(DisjointContiguous(out, home[i]), "W8A8 output must not overlap home weights");
            inputs.RecordIfForeign(home[i]);
            tiling.homeMX[i] = reinterpret_cast<uint64_t>(home[i].data_ptr());
        }
    }
    if (local.args.f) ConfigureSharedWaveRouting(tiling, platform_.ub);
    ConfigureW8A8Dispatch(tiling);
    tiling.multiPeerDirect = directPolicy && (tiling.udmaStages & MegaMoeTransport::kFlexDirectRows);
    if (capture_timer) {
        const int64_t sharedElements = local.args.f ? m * local.args.f : 0;
        saved.timer =
            AllocateW8A8Timer(x, platform_.aic, capacity, n / 2, e, k, fp32_topk, false, !saved.gate_up.defined(),
                              sharedElements, replica.has_value());
    }
    const bool flexbal = replica.has_value();
    // FlexBal's MTE wave overlaps column-ready returns with the next wave.
    constexpr uint32_t forwardUdma = MegaMoeTransport::ForwardDispatch | MegaMoeTransport::ForwardCombine;
    uint8_t* staging = nullptr;
    if (!flexbal || (tiling.udmaStages & forwardUdma)) {
        const auto bytes = W8ForwardStagingBytes(tiling);
        if (!forward_staging_.defined() || forward_staging_.numel() < bytes)
            forward_staging_ = torch::empty({bytes}, x.options().dtype(torch::kUInt8));
        c10_npu::NPUCachingAllocator::recordStream(forward_staging_.storage().data_ptr(), stream);
        staging = ptr(forward_staging_);
    }
    auto replicaLaunch = replica.value_or(MegaMoeBalance::ReplicaDescriptor{});
    replicaLaunch.words[MegaMoeBalance::kForwardWeightSlotBase] = e - slots;
    deepep::megamoe::bench::AlignLaunch(stream.stream());
    if (planner)
        planner->rank_plan(plannerInputs[0], ids, plannerInputs[1], plannerInputs[2], capacity,
                           proportional, fixedOwner);
    mega_moe_w8a8_training_forward_do(
        platform_.block_dim, platform_.ub, stream.stream(), ptr(context_), ptr(x), nullptr, ptr(ids), ptr(p), ptr(w1),
        ptr(w2), ptr(s1), ptr(s2), ptr(out), ptr(saved.counts), ptr(workspace_), ptr(saved.dispatch),
        ptr(saved.scales), ptr(saved.routes), ptr(saved.gate_up), staging, reinterpret_cast<const uint8_t*>(&tiling),
        ffts_, ptr(saved.timer), &local.args, replicaLaunch);
    return saved;
}
#endif

}  // namespace deepep::megamoe
