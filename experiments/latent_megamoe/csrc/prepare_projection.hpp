#pragma once

#include <ATen/MemoryOverlap.h>
#include <cmath>
#include "forward_projection.hpp"
#include "latent_launch.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace deepep::megamoe {
inline ProjectionArgs PrepareProjection(const ForwardProjection* p, const torch::Tensor& x,
                                        const torch::Tensor& combined)
{
    if (!p) return {};
    const auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && p->input.dim() == 2,
                "Expected BF16 projection scratch and input matrices");
    const auto m = x.size(0), h = p->input.size(1), d = x.size(1);
    TORCH_CHECK(m > 0 && m <= 65536 && d > 0 && d < h && d % 64 == 0 && h % 64 == 0 && h <= 8192 &&
                    (!p->norm || d <= 16384) && p->eps > 0 && std::isfinite(p->eps),
                "Unsupported projection shape or epsilon");
    const auto address = [&](const torch::Tensor& t, at::IntArrayRef shape, c10::ScalarType dtype = torch::kBFloat16) {
        TORCH_CHECK(t.device() == x.device() && t.is_contiguous() && t.sizes() == shape && t.scalar_type() == dtype &&
                        !t.requires_grad(),
                    "Invalid projection shape, type, gradient, layout or device");
        at::assert_no_overlap(x, t);
        at::assert_no_overlap(combined, t);
        if (&t != &p->output) at::assert_no_overlap(p->output, t);
        c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), stream);
        return reinterpret_cast<uint64_t>(t.data_ptr());
    };
    for (const auto& t : p->sharedStorage) {
        at::assert_no_overlap(p->output, t);
        c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), stream);
    }
    if (p->gate.defined()) {
        TORCH_CHECK(h == 4352 && d == 2048 && m <= 8192, "Expected Kimi H4352 D2048 and at most 8192 rows");
    }
    return {address(p->input, {m, h}),
            address(p->down.first, {d, h}, c10::ScalarType::Float8_e4m3fn),
            p->norm ? address(*p->norm, {d}) : 0,
            address(p->up.first, {h, d}, c10::ScalarType::Float8_e4m3fn),
            p->shared ? address(*p->shared, {m, h}) : 0,
            address(p->output, {m, h}),
            static_cast<uint32_t>(m),
            static_cast<uint32_t>(h),
            static_cast<uint32_t>(d),
            p->eps,
            p->mx,
            address(p->down.second, {d, h / 64, 2}, c10::ScalarType::Float8_e8m0fnu),
            address(p->up.second, {h, d / 64, 2}, c10::ScalarType::Float8_e8m0fnu),
            address(p->quant, {m * h}, torch::kUInt8),
            address(p->quantScale, {m * h / 32}, torch::kUInt8),
            p->gate.defined() ? address(p->gate, {576, h}) : 0,
            p->gate.defined() ? address(p->bias, {576}, torch::kFloat32) : 0};
}
}  // namespace deepep::megamoe
