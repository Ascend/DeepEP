// Copyright (c) 2026, Lu Lu
// Modified by guofanfeng 2026

#pragma once

#include "plan.hpp"
#include "bench_launch_barrier.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "shared_w8a8.hpp"
#include "check.hpp"
#include "shmem.h"
#include "kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp"
#include "w8a8_udma_policy.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_saved_layout.hpp"
#include "host_utils.hpp"
#include "kernel_launch.hpp"

#include <ATen/MemoryOverlap.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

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
                                   uint64_t ffts, int64_t ranks_per_node)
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
    auto* window = reinterpret_cast<void*>(address);
    const auto control = MegaMoeTrainW8A8::PeerLayout(world_, max_tokens_, hidden_, topk_, experts_, 1).xq;
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(window, required, 0, control));
    std::vector<uint64_t> addresses(world_);
    FillPeerAddresses(addresses.data(), window, world_);
    // Order initialization after prior uses of a recycled allocation on the plan's stream.
    peers_ = torch::from_blob(addresses.data(), {world}, torch::kInt64).to(like.device(), torch::kInt64);
    peers_stream_ = c10_npu::getCurrentNPUStream(like.get_device()).unwrap();
}

// A non-owning view of one launch. Validation and alias checks must see
// the same tensors, including both optional directions of saved X.
struct W8A8BackwardInputs {
    const torch::Tensor& dy;
    const torch::Tensor& packed_p;
    const torch::Tensor& dispatch;
    const c10::optional<torch::Tensor>& scales;
    const torch::Tensor& maps;
    const torch::Tensor& offsets;
    const std::vector<torch::Tensor>& compressed;
    const std::vector<torch::Tensor>& weight_pairs;
    const std::vector<torch::Tensor>& token_pair;
    const std::vector<torch::Tensor>& shared;

    void CheckDispatch(c10::Device device, int64_t e, int64_t h, int64_t k, int64_t world, int64_t max_tokens,
                       int64_t window_bytes, bool source_replay, bool recompute, int64_t packed_rows) const
    {
        using namespace MegaMoeTrainW8A8;
        const int64_t n = dy.size(0), r = maps.size(0);
        const bool raw = dispatch.scalar_type() == torch::kBFloat16;
        const auto p_type = packed_p.scalar_type();
        TORCH_CHECK(p_type == torch::kFloat32 || p_type == torch::kBFloat16, "Invalid W8A8 route weight dtype");
        constexpr auto fp8 = c10::ScalarType::Float8_e4m3fn;
        constexpr auto e8m0 = c10::ScalarType::Float8_e8m0fnu;
        CheckTensor(device, dy, {n, h}, torch::kBFloat16, "dY");
        CheckTensor(device, packed_p, {packed_rows}, p_type, "packed route weights");
        TORCH_CHECK(token_pair.empty() || token_pair.size() == 2, "W8A8 token-axis X needs data and scales");
        TORCH_CHECK(!source_replay || (raw && token_pair.empty()), "Native redispatch requires source BF16 X");
        if (!token_pair.empty()) {
            const int64_t len = token_pair[0].numel();
            TORCH_CHECK(len % (64 * h) == 0 && len >= r * h && len <= AlignUp(r + 63 * e, int64_t{64}) * h,
                        "Invalid expert-padded token-axis X length");
            CheckTensor(device, token_pair[0], {len}, fp8, "token-axis X");
            CheckTensor(device, token_pair[1], {len / 32}, e8m0, "token-axis X scales");
        }
        if (source_replay) {
            CheckTensor(device, dispatch, {n, h}, torch::kBFloat16, "source X");
            TORCH_CHECK(PeerLayout(world, max_tokens, h, k, e, 1, true).total <= uint64_t(window_bytes),
                        "W8A8 backward window is too small for native redispatch");
        } else if (raw) {
            TORCH_CHECK(!scales && token_pair.empty(), "Canonical BF16 X supplies both quantization directions");
            CheckTensor(device, dispatch, {r, h}, torch::kBFloat16, "canonical BF16 X");
        } else if (scales) {
            CheckTensor(device, dispatch, {r, h}, fp8, "dispatched X");
            CheckTensor(device, *scales, {r, h / 32}, e8m0, "dispatched X scales");
        } else {
            TORCH_CHECK(!recompute && !token_pair.empty(), "H-axis X and scales are required for GMM1 recompute");
        }
        const auto mapStride = maps.size(1);
        TORCH_CHECK(mapStride == 3 || mapStride == MegaMoeImpl::META_INFO_SIZE, "Invalid W8A8 route record width");
        CheckTensor(device, maps, {r, mapStride}, torch::kInt32, "route metadata");
        CheckTensor(device, offsets, {e + 1}, torch::kInt32, "expert offsets");

    }

    bool CheckWeights(c10::Device device, int64_t e, int64_t h, int64_t f, int64_t dgrad_slots, int64_t fwd_slots,
                      uint32_t save_mode, double limit) const
    {
        using namespace MegaMoeTrainW8A8;
        constexpr auto fp8 = c10::ScalarType::Float8_e4m3fn;
        constexpr auto e8m0 = c10::ScalarType::Float8_e8m0fnu;
        const int64_t r = maps.size(0);
        const bool recompute = !HasSavedGateUp(save_mode);
        CheckTensor(device, weight_pairs[0], {dgrad_slots, h, 2 * f}, fp8, "W1 dgrad");
        CheckTensor(device, weight_pairs[1], {dgrad_slots, h, f / 32, 2}, e8m0, "W1 dgrad scales");
        CheckTensor(device, weight_pairs[2], {dgrad_slots, f, h}, fp8, "W2 dgrad");
        CheckTensor(device, weight_pairs[3], {dgrad_slots, f, h / 64, 2}, e8m0, "W2 dgrad scales");
        const bool rowMajorRecompute = recompute && CheckW8A8ForwardWeight(
            weight_pairs[4], weight_pairs[5], device, fwd_slots, h, 2 * f, "W1 recompute");
        if (compressed.size() == 1) {
            const auto& saved = compressed.front();
            CheckTensor(saved, 2, "packed saved Gate/Up");
            TORCH_CHECK(saved.size(0) >= r && saved.size(0) % 32 == 0, "Invalid packed Gate/Up capacity");
            const int64_t bytes_per_row = 2 * (f + f / 32) + (limit > 0 ? 3 * (f / 8) : 0);
            CheckTensor(device, saved, {saved.size(0), bytes_per_row}, torch::kUInt8, "packed saved Gate/Up");
            return rowMajorRecompute;
        }
        if (save_mode == kSaveBf16) {
            CheckTensor(device, compressed[0], {r, f}, torch::kBFloat16, "saved Gate");
            CheckTensor(device, compressed[1], {r, f}, torch::kBFloat16, "saved Up");
        } else if (!recompute) {
            TORCH_CHECK(compressed.size() == (limit > 0 ? 7 : 4), "Incomplete saved W8A8 Gate/Up");
            for (size_t i = 0; i < 4; ++i) {
                CheckTensor(device, compressed[i], {r, i % 2 == 0 ? f : f / 32}, i % 2 == 0 ? fp8 : e8m0, "saved Gate/Up");
            }
            for (size_t i = 4; i < compressed.size(); ++i) {
                CheckTensor(device, compressed[i], {r, f / 8}, torch::kUInt8, "saved clipping mask");
            }
        }

        return rowMajorRecompute;
    }

    void CheckAliases(const torch::Tensor& dw1, const torch::Tensor& dw2, bool has_grad_out,
                      bool quantized_dy) const
    {
        if (!has_grad_out && shared.empty()) return;
        std::array<const torch::Tensor*, 4> outputs{&dw1, &dw2};
        size_t count = 2;
        if (!shared.empty()) {
            outputs[count++] = &shared[4];
            outputs[count++] = &shared[5];
        }
        auto no_overlap = [](const torch::Tensor& out, const torch::Tensor& in) {
            const auto disjoint = in.is_contiguous() ? DisjointContiguous(out, in)
                                                     : at::get_overlap_status(out, in) == at::MemOverlapStatus::No;
            TORCH_CHECK(disjoint, "W8A8 gradient output buffers must not overlap inputs or one another");
        };
        for (size_t i = has_grad_out ? 0 : 2; i < count; ++i) {
            const auto& out = *outputs[i];
            TORCH_CHECK(!out.requires_grad() && reinterpret_cast<uint64_t>(out.data_ptr()) % 32 == 0,
                        "W8A8 gradient output buffers must be 32-byte aligned and not require gradients");
            for (size_t j = 0; j < i; ++j) no_overlap(out, *outputs[j]);
            for (const auto* in : {&dy, &packed_p, &dispatch, &maps, &offsets}) no_overlap(out, *in);
            if (scales) no_overlap(out, *scales);
            for (const auto* group : {&weight_pairs, &compressed, &token_pair}) {
                for (const auto& in : *group) no_overlap(out, in);
            }
            for (size_t j = 0; j < shared.size(); ++j) {
                const bool metadata = quantized_dy && (j == 1 || j == 2);
                if (j != 4 && j != 5 && !metadata) no_overlap(out, shared[j]);
            }
        }
    }
};

static std::pair<torch::Tensor, torch::Tensor> PrepareWeightGradients(
    const torch::Tensor& dy, int64_t home, int64_t h, int64_t f, bool transpose_weight_grad, bool fp32_weight_grad,
    const std::vector<torch::Tensor>& weight_grad_out)
{
    const auto device = dy.device();
    const auto dw_dtype = fp32_weight_grad ? torch::kFloat32 : torch::kBFloat16;
    const std::array<int64_t, 3> dw1_shape{home, transpose_weight_grad ? h : 2 * f, transpose_weight_grad ? 2 * f : h};
    const std::array<int64_t, 3> dw2_shape{home, transpose_weight_grad ? f : h, transpose_weight_grad ? h : f};
    TORCH_CHECK(weight_grad_out.empty() || weight_grad_out.size() == 2,
                "W8A8 weight_grad_out must contain both routed gradients");
    const bool has_grad_out = !weight_grad_out.empty();
    auto dw1 = has_grad_out ? weight_grad_out[0] : torch::empty(dw1_shape, dy.options().dtype(dw_dtype));
    auto dw2 = has_grad_out ? weight_grad_out[1] : torch::empty(dw2_shape, dy.options().dtype(dw_dtype));
    if (has_grad_out) {
        CheckTensor(device, dw1, dw1_shape, dw_dtype, "routed dW1 output");
        CheckTensor(device, dw2, dw2_shape, dw_dtype, "routed dW2 output");
    }
    return {std::move(dw1), std::move(dw2)};
}

}  // namespace
