// Copyright (c) 2026, Lu Lu
#pragma once
#include "host_utils.hpp"
#include "shared_bf16_launch.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp"

namespace deepep::megamoe {
// Kept alive until the launch is enqueued on the stream that allocated the workspace.
struct SharedBF16Launch {
    MegaMoeImpl::SharedBF16Args args{};
    std::vector<torch::Tensor> scratch;

    SharedBF16Launch(const std::vector<torch::Tensor>& tensors, const torch::Tensor& like, float limit,
                     bool backward, bool recompute = false, uint32_t blocks = 0, bool clearInKernel = false)
    {
        if (tensors.empty()) return;
        scratch.reserve(backward ? 4 : 3);
        const bool separate = tensors.size() == (backward ? 8U : 5U);
        const size_t suffix = separate ? (backward ? 2U : 1U) : 0U;
        TORCH_CHECK(tensors.size() >= 4U + suffix, "Missing shared tensors");
        const size_t size = tensors.size() - suffix;
        TORCH_CHECK(size == (backward ? 6U : 4U), "Incomplete BF16 shared expert state");
        args.megatron = shared::SetLayout(args, tensors, like, limit, recompute, separate, true);
        const int64_t m = args.m, h = args.h, f = args.f;
        const auto input = shared::BindInputs(tensors, like, [](const torch::Tensor& tensor) {
            c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), c10_npu::getCurrentNPUStream());
        });
        auto temp = [&](at::IntArrayRef shape) {
            return reinterpret_cast<uint64_t>(scratch.emplace_back(torch::empty(shape, like.options())).data_ptr());
        };
        args.x = input(0, {m, h}, "shared X");
        const auto w1Shape = tensors[1].sizes();
        const auto w2Shape = tensors[2].sizes();
        args.w1 = input(1, w1Shape, "shared_l1_weights");
        args.w2 = input(2, w2Shape, "shared_l2_weights");
        args.gateUp = input(3, {2, m, f}, "shared Gate/Up");
        args.activation = temp({m, f});
        if (backward) {
            args.dy = separate ? input(size, {m, h}, "shared dY") : reinterpret_cast<uint64_t>(like.data_ptr());
            args.dh = temp({m, f});
            args.dz = temp({m, 2 * f});
            args.dx = separate ? input(size + 1, {m, h}, "shared dX") : temp({m, h});
            const auto dwDtype = tensors.at(4).scalar_type();
            TORCH_CHECK(dwDtype == torch::kFloat32 || dwDtype == torch::kBFloat16,
                        "shared dW must be float32 or bfloat16");
            args.fp32WeightGrad = dwDtype == torch::kFloat32 ? 1U : 0U;
            args.dw1 = input(4, w1Shape, "shared dW1", dwDtype);
            args.dw2 = input(5, w2Shape, "shared dW2", dwDtype);
        } else {
            args.output = separate ? input(size, {m, h}, "shared Y") : temp({m, h});
            TORCH_CHECK(blocks > 0, "Missing BF16 shared forward block count");
            const int64_t lines = (2 + MegaMoeImpl::SharedActivationChunks(m)) * blocks +
                                  MegaMoeImpl::SharedDownRowGroups(m);
            const auto options = like.options().dtype(torch::kInt32);
            const int64_t shape[] = {lines, MegaMoeImpl::INT_CACHELINE};
            scratch.emplace_back(clearInKernel ? torch::empty(shape, options) : torch::zeros(shape, options));
            args.forwardFlags = reinterpret_cast<uint64_t>(scratch.back().data_ptr());
        }
    }
};
}  // namespace deepep::megamoe
