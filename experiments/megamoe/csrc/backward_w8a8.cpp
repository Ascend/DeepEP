// Copyright (c) 2026, Lu Lu
// Modified by guofanfeng 2026

#include "w8a8_backward_setup.hpp"

namespace deepep::megamoe {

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
    const auto device = peers_.device();
    constexpr auto fp8 = c10::ScalarType::Float8_e4m3fn;
    constexpr auto e8m0 = c10::ScalarType::Float8_e8m0fnu;
    const W8A8BackwardInputs operands{dy, packed_p, dispatch, scales, maps, offsets, compressed, weight_pairs,
                                       token_pair, shared};
    operands.CheckDispatch(device, e, h, k, world_, max_tokens_, window_bytes_, source_replay, recompute,
                           route_weights_from_maps ? 0 : r);
    const auto mapStride = maps.size(1);
    const bool compactRecompute = balance_map && recompute && home_weights.size() == 6;
    const bool replicaPipeline = MegaMoeTransport::W8A8StageMask(udma_stages) == MegaMoeTransport::kW8A8Default &&
                                 balance_map && source_replay && !dispatch_bf16 &&
                                 (home_weights.size() == 4 || compactRecompute) &&
                                 n % 64 == 0 && h % 256 == 0 && f % 256 == 0;
    TORCH_CHECK(!route_weights_from_maps ||
                    (balance_map && source_replay && mapStride == MegaMoeImpl::META_INFO_SIZE),
                "Reading route weights from metadata requires native FlexBal replay");
    TORCH_CHECK(weight_pairs.size() == (recompute ? 6 : 4), "Wrong weight directions for W8A8 backward");
    const int64_t home = balance_map ? e / 2 : e;
    const int64_t dgradSlots = weight_pairs[0].size(0);
    const int64_t fwdSlots = recompute ? weight_pairs[4].size(0) : e;
    TORCH_CHECK(dgradSlots == e || (balance_map && (home_weights.size() == 4 || compactRecompute) && dgradSlots == e - home),
                "Compact replica dgrad planes require direct home weights");
    TORCH_CHECK(!recompute || fwdSlots == e || (compactRecompute && fwdSlots == e - home),
                "Compact recompute W1 planes require direct home forward W1");
    const bool rowMajorRecompute = operands.CheckWeights(device, e, h, f, dgradSlots, fwdSlots, save_mode, limit);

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
    const bool has_grad_out = !weight_grad_out.empty();
    auto [dw1, dw2] = PrepareWeightGradients(dy, home, h, f, transpose_weight_grad, fp32_weight_grad, weight_grad_out);
    TrainParams a{};
    TORCH_CHECK(!balance_map || !transpose_weight_grad || (fp32_weight_grad && h % 256 == 0 && f % 256 == 0),
                "Transposed FlexBal gradients require FP32 and complete 256x256 output tiles");
    a.transposeWeightGrad = transpose_weight_grad;
    a.flexbalFastPath = flexbal_fast_path;
    a.dgradSlotBase = e - dgradSlots;
    a.fwdW1SlotBase = recompute ? (e - fwdSlots) : 0;
    if (balance_map) {
        CheckTensor(device, *balance_map, {world_, e}, torch::kInt32, "FlexBal placement");
        TORCH_CHECK(MegaMoeBalance::SupportsWorldSize(world_) && e == 2 * home && home > 0 &&
                    MegaMoeBalance::FitsBalanceSlots(world_, home, home) && h % 256 == 0 && f % 256 == 0,
                    "Invalid FlexBal tile dimensions");
        const MegaMoeBalance::WindowLayout layout = MegaMoeBalance::WindowLayout::W8A8(world_, h, f, home, home);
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
        TORCH_CHECK(balance_map && (home_weights.size() == 4 || (recompute && home_weights.size() == 6)),
                    "Home planes require four FlexBal dgrad tensors (plus optional home W1/S1 for recompute)");
        CheckTensor(device, home_weights[0], {home, h, 2 * f}, fp8, "home W1 dgrad");
        CheckTensor(device, home_weights[1], {home, h, f / 32, 2}, e8m0, "home W1 dgrad scales");
        CheckTensor(device, home_weights[2], {home, f, h}, fp8, "home W2 dgrad");
        CheckTensor(device, home_weights[3], {home, f, h / 64, 2}, e8m0, "home W2 dgrad scales");
        for (size_t i = 0; i < 4; ++i) a.homeWeights[i] = inputAddress(home_weights[i]);
        if (home_weights.size() == 6) {
            TORCH_CHECK(CheckW8A8ForwardWeight(home_weights[4], home_weights[5], device, home, h, 2 * f,
                                               "home W1 recompute") == rowMajorRecompute,
                        "Home and guest experts must use the same W8A8 forward recompute layout");
            a.homeW1Fwd = inputAddress(home_weights[4]);
            a.homeS1Fwd = inputAddress(home_weights[5]);
        }
    }
    const bool reuseSharedFeatures = !dispatch_bf16 &&
        h % MegaMoeTrainW8A8::SavedGateUpQuantUbLayout::kColumns == 0;
    const uint64_t sharedReplay = recompute_shared && source_replay && reuseSharedFeatures
                                      ? reinterpret_cast<uint64_t>(dispatch.data_ptr()) : 0;
    a.fp32WeightGrad = fp32_weight_grad;
    a.rowMajorRecomputeWeight = rowMajorRecompute;
    // FlexBal clears its shared counters with the routed pipeline below.
    SharedW8A8Launch local(shared, dy, limit, inputs, true, recompute_shared, balance_map ? 0 : platform_.aic,
                           fp32_weight_grad, true, reuseSharedFeatures, sharedReplay);
    a.shared = local.args;
    operands.CheckAliases(dw1, dw2, has_grad_out, a.shared.mxDy.data || a.shared.useRoutedQuantizedInput);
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
                              (shared.empty() || a.shared.quantizeBackwardTokens || externalShared) &&
                              platform_.aic == MegaMoeTrainW8A8::kFlexWorkers;
    a.udmaStages = FlexLaunch(udma_stages, true, flexPipeline, balance_map.has_value(), dedicatedSources);
    a.backwardTransportFlags = FlexBackwardTransport(a);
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
    const bool flexRecompute = recompute && balance_map && flexbal_fast_path && source_replay && !dispatch_bf16;
    const int64_t dz_stripes = (!recompute || flexRecompute) && f % 256 == 0 ? f / 256 : 0;
    const bool has_replay_flags = a.shared.f || source_replay;
    const int64_t flags =
        e * (CeilDiv(r, int64_t{256}) + 11 * 2 * platform_.aic + dz_stripes) + (has_replay_flags ? 3 * platform_.aic : 0);
    const int64_t sharedCounters = balance_map ? MegaMoeImpl::SharedBackwardWaveCounters(a.shared) : 0;
    reserveScratch(a.pipeline, (flags + sharedCounters) * MegaMoeImpl::INT_CACHELINE * sizeof(int32_t));
    if (a.backwardTransportFlags & MegaMoeTrainW8A8::kOwnerGetMask) {
        reserveScratch(a.ownerDwScratch, int64_t{MegaMoeTrainW8A8::kOwnerGetScratchLanes} *
                                         MegaMoeTrainW8A8::kOwnerGetScratchTiles *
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
    a.generation = ++generation_;
    deepep::megamoe::bench::AlignLaunch(stream.stream());
    mega_moe_w8a8_backward_do(platform_.block_dim, platform_.ub, stream.stream(), &a, ffts_, timer_addr);
    flexBackwardTransportFlags.store(a.backwardTransportFlags, std::memory_order_relaxed);
    return {dx, dp, dw1, dw2, timer};
}

}  // namespace deepep::megamoe
