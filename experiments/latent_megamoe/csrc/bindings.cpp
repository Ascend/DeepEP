#include <cmath>
#include "bindings.hpp"
#include "forward_projection.hpp"
#include "host_utils.hpp"
#include "shmem.h"
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"

extern "C" void launch_mega_moe_shared_only(uint32_t, uint32_t, void*, uint64_t, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                            uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t,
                                            uint32_t, bool, bool, float);

namespace {
torch::Tensor PrepareSharedMx(const torch::Tensor& x, const torch::Tensor& w1, const torch::Tensor& w2,
                              const torch::Tensor& s1, const torch::Tensor& s2, int64_t experts,
                              const c10::optional<torch::Tensor>& table, const c10::optional<float>& clamp,
                              deepep::megamoe::ForwardProjection* projection)
{
    using namespace deepep::megamoe;
    CheckTensor(x, 2, "shared input");
    CheckTensor(w1, 3, "shared_l1_weights");
    CheckTensor(w2, 3, "shared_l2_weights");
    CheckTensor(s1, 4, "shared_l1_scales");
    CheckTensor(s2, 4, "shared_l2_scales");
    auto stream = c10_npu::getCurrentNPUStream();
    const auto bs = x.size(0), h = x.size(1), j = w1.size(1) / 2;
    TORCH_CHECK(x.device() == stream.unwrap().device() && x.scalar_type() == torch::kBFloat16 && bs > 0 &&
                    bs <= 65536 && h >= 1024 && h <= 8192 && h % 64 == 0 && j >= 256 && j <= 4096 && j % 128 == 0 &&
                    experts >= 1 && experts <= 8,
                "Invalid quantized shared expert dimensions or device");
    const bool fp8 = w1.scalar_type() == c10::ScalarType::Float8_e4m3fn;
    const int64_t packing = fp8 ? 1 : 2;
    const int64_t n = table ? 1 : experts;
    TORCH_CHECK((fp8 || w1.scalar_type() == torch::kUInt8) && w1.scalar_type() == w2.scalar_type() &&
                    s1.scalar_type() == c10::ScalarType::Float8_e8m0fnu && s1.scalar_type() == s2.scalar_type() &&
                    w1.sizes() == torch::IntArrayRef({n, 2 * j, h / packing}) &&
                    w2.sizes() == torch::IntArrayRef({n, h, j / packing}) &&
                    s1.sizes() == torch::IntArrayRef({n, 2 * j, h / 64, 2}) &&
                    s2.sizes() == torch::IntArrayRef({n, h, j / 64, 2}),
                "Shared experts require matching FP8 or packed FP4 weights and E8M0 scales");
    auto ptr = [](const torch::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    auto* a = ptr(w1);
    auto* b = ptr(w2);
    auto* c = ptr(s1);
    auto* d = ptr(s2);
    if (table) {
        CheckTensor(*table, 2, "shared weight table");
        TORCH_CHECK(table->device() == x.device() && table->scalar_type() == torch::kInt64 &&
                        table->sizes() == torch::IntArrayRef({4, experts}),
                    "Invalid shared weight table");
        auto* rows = table->data_ptr<int64_t>();
        a = reinterpret_cast<uint8_t*>(rows);
        b = reinterpret_cast<uint8_t*>(rows + experts);
        c = reinterpret_cast<uint8_t*>(rows + 2 * experts);
        d = reinterpret_cast<uint8_t*>(rows + 3 * experts);
        c10_npu::NPUCachingAllocator::recordStream(table->storage().data_ptr(), stream);
    }
    for (const auto* tensor : {&x, &w1, &w2, &s1, &s2}) {
        TORCH_CHECK(tensor->device() == x.device() && !tensor->requires_grad(),
                    "Expected same-device inference inputs");
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    const auto platform = GetPlatformInfo();
    const int64_t input = bs * h, active = bs * experts * j;
    auto scratch =
        torch::empty({5 * active + (projection ? 0 : input + AlignUp<int64_t>(input / 32, 512)) + active / 32},
                     x.options().dtype(torch::kUInt8));
    auto out = torch::empty({experts, bs, h}, x.options());
    const auto groups = experts * CeilDiv(bs, 256);
    if (projection) {
        TORCH_CHECK(fp8 && experts <= 2 && !projection->shared, "Expected one or two full-width MXFP8 shared experts");
        // AIV1 handshake, shared GMM1, shared activation and per-group GMM2 counters.
        // The kernel resets these cache lines before the local input barrier.
        auto flags = torch::empty({(3 * platform.aic + groups) * 16}, x.options().dtype(torch::kInt32));
        projection->shared = out.select(0, 0);
        projection->sharedStorage = {w1, w2, s1, s2, scratch, flags};
        if (table) projection->sharedStorage.push_back(*table);
        projection->mx = {reinterpret_cast<uint64_t>(a),
                          reinterpret_cast<uint64_t>(b),
                          reinterpret_cast<uint64_t>(c),
                          reinterpret_cast<uint64_t>(d),
                          reinterpret_cast<uint64_t>(ptr(scratch)),
                          reinterpret_cast<uint64_t>(ptr(flags)),
                          experts == 2 ? reinterpret_cast<uint64_t>(ptr(out)) + input * 2 : 0,
                          static_cast<uint32_t>(experts),
                          static_cast<uint32_t>(table.has_value()),
                          static_cast<uint32_t>(j),
                          0U};
        return {};
    }
    auto flags = torch::zeros({(platform.aic + groups) * 16}, x.options().dtype(torch::kInt32));
    launch_mega_moe_shared_only(platform.block_dim, platform.ub, stream.stream(), shmemx_get_ffts_config(), ptr(x), a,
                                b, c, d, ptr(out), ptr(scratch), ptr(flags), bs, h, j, experts, fp8, table.has_value(),
                                clamp.value_or(std::numeric_limits<float>::max()));
    return out;
}

torch::Tensor SharedMx(const torch::Tensor& x, const torch::Tensor& w1, const torch::Tensor& w2,
                       const torch::Tensor& s1, const torch::Tensor& s2, int64_t experts,
                       const c10::optional<torch::Tensor>& table, const c10::optional<float>& clamp)
{
    return PrepareSharedMx(x, w1, w2, s1, s2, experts, table, clamp, nullptr);
}

// Bind validated resources only. The optimized wave owns all device work.
void BindSharedMx(deepep::megamoe::ForwardProjection& projection, const torch::Tensor& w1, const torch::Tensor& w2,
                  const torch::Tensor& s1, const torch::Tensor& s2, int64_t experts,
                  const c10::optional<torch::Tensor>& table)
{
    PrepareSharedMx(projection.input, w1, w2, s1, s2, experts, table, c10::nullopt, &projection);
}

}  // namespace

PYBIND11_MODULE(_C, m)
{
    BindMegaMoE(m);
    m.def("_bind_router", [](deepep::megamoe::ForwardProjection& p, torch::Tensor gate, torch::Tensor bias) {
        TORCH_CHECK(gate.defined() && bias.defined(), "Invalid Kimi router");
        p.gate = std::move(gate);
        p.bias = std::move(bias);
    });
    m.def("shared_mx", &SharedMx, "Full-width MXFP8 shared FFN with FP8 or packed FP4 weights");
    m.def("bind_shared_mx", &BindSharedMx, "Bind shared MXFP8 resources without launching a kernel");
}
