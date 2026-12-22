// EP64 A4W4 with pre-registered HCCL windows and CTP return queues.
#pragma once

#include <cmath>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernels/mega_moe_ht/mega_moe_timer.hpp"
#include "kernels/mega_moe_ht/launch.hpp"
#include "ll_transport/transport.hpp"

namespace deepep::megamoe {

inline void ll_a4_forward(const LlTransport& t, int64_t bs, const std::vector<torch::Tensor>& weights,
                          const torch::Tensor& out, const torch::Tensor& counts,
                          const c10::optional<torch::Tensor>& timer, float clamp)
{
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto device = stream.unwrap().device();
    auto valid = [&](const torch::Tensor& x) { return x.defined() && x.device() == device && x.is_contiguous(); };
    TORCH_CHECK(bs > 0 && bs <= 1024 && std::isfinite(clamp) && clamp > 0, "Invalid LL batch or clamp");
    TORCH_CHECK(valid(counts) && counts.scalar_type() == torch::kInt32 && counts.dim() == 1 &&
                    (counts.numel() == 6 || counts.numel() == 7),
                "EP64 LL expects six or seven local int32 expert counts");
    const auto local = counts.numel();
    TORCH_CHECK(t.rank < 64 && t.channels() && valid(t.buffer) && t.buffer.scalar_type() == torch::kUInt8 &&
                    t.buffer.numel() == (local == 6 ? 478150656 : 482344960) && valid(t.offsets) &&
                    t.offsets.scalar_type() == torch::kInt64 && t.offsets.numel() == 64 && valid(t.rows) &&
                    t.rows.scalar_type() == torch::kInt32 && t.rows.numel() == 32,
                "Invalid EP64 LL window, rank or transport");
    TORCH_CHECK(valid(out) && out.scalar_type() == torch::kBFloat16 && out.sizes() == torch::IntArrayRef({bs, 5120}),
                "EP64 LL expects BF16 [BS,5120] output");
#ifdef DEEPEP_MEGAMOE_TIMER
    TORCH_CHECK(!timer || (valid(*timer) && timer->scalar_type() == torch::kInt64 &&
                           timer->numel() == HtPipelineTiming::TOTAL_BUFFER_SIZE),
                "Invalid EP64 LL timer");
#else
    TORCH_CHECK(!timer, "This build disables MegaMoE device timers");
#endif
    // Raw ND or NZ tensors with the same byte count must not be passed as
    // the kernel's K64 FP4 strips or K32 FP8 strips. The scale pairs stay K64.
    TORCH_CHECK(weights.size() == 8, "Expected four packed LL weight and scale pairs");
    for (size_t i = 0; i < 4; ++i) {
        const bool routed = i < 2;
        const int64_t experts = routed ? local : 1;
        const int64_t n = i % 2 ? 5120 : 4608;
        const int64_t k = i % 2 ? 2304 : 5120;
        const auto& weight = weights[2 * i];
        const auto& scale = weights[2 * i + 1];
        TORCH_CHECK(valid(weight) && weight.scalar_type() == torch::kUInt8 &&
                        weight.sizes() == torch::IntArrayRef({experts, n / 256, k / (routed ? 64 : 32), 256, 32}),
                    "Invalid packed LL weight at projection ", i);
        TORCH_CHECK(valid(scale) && scale.scalar_type() == torch::kInt16 &&
                        scale.sizes() == torch::IntArrayRef({experts, n / 256, k / 64, 256}),
                    "Invalid packed LL scale at projection ", i);
    }
    auto ptr = [](const torch::Tensor& x) { return reinterpret_cast<uint64_t>(x.data_ptr()); };
    const LlA4Args args{ptr(out),
                        ptr(counts),
                        ptr(weights[0]),
                        ptr(weights[1]),
                        ptr(weights[2]),
                        ptr(weights[3]),
                        ptr(weights[4]),
                        ptr(weights[5]),
                        ptr(weights[6]),
                        ptr(weights[7]),
                        ptr(t.buffer),
                        ptr(t.offsets),
                        timer ? ptr(*timer) : 0,
                        t.rank,
                        static_cast<uint32_t>(bs),
                        clamp};
    const auto global_experts = static_cast<uint32_t>(local * 64);
    deepep_launch_ll_a4(stream.stream(), args, t.channels(), ptr(t.rows), global_experts);
    auto record = [&](const torch::Tensor& x) {
        c10_npu::NPUCachingAllocator::recordStream(x.storage().data_ptr(), stream);
    };
    record(out);
    record(counts);
    record(t.offsets);
    record(t.rows);
    for (const auto& weight : weights) record(weight);
    if (timer) record(*timer);
}

}  // namespace deepep::megamoe
