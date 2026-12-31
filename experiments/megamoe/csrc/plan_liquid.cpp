// Copyright (c) 2026, Lu Lu
#include "plan_liquid.hpp"
#include "forward.hpp"
#include "shmem.h"
#include "kernels/mega_moe/liquid/cycle_trace.hpp"
#include <ATen/MemoryOverlap.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"

extern "C" void mega_moe_liquid_kernel_do(
    uint32_t blocks, void* stream, uint8_t* peers, uint8_t* scratch, uint8_t* x, uint8_t* xScale, uint8_t* ids,
    uint8_t* probabilities, uint8_t* w1, uint8_t* sf1, uint8_t* w2, uint8_t* meta2,
    uint8_t* s1, uint8_t* smooth, uint8_t* y, uint8_t* stats, uint8_t* cycles, bool ids64, MegaMoeLiquid::Config config);

namespace deepep::megamoe {
namespace {
MegaMoeLiquid::Config Config(int64_t capacity, int64_t h, int64_t i, int64_t k, int64_t e, int64_t p) {
    TORCH_CHECK(capacity > 0 && capacity <= 65536 && h >= 128 && h <= 16384 && h % 128 == 0 &&
                i >= 128 && i <= 16384 && i % 128 == 0 && k > 0 && k <= 8 &&
                e > 0 && p > 0 && p <= 128 && e * p <= 16384 && k <= e * p,
                "Invalid MXFP4 Liquid shape");
    return {0, uint32_t(capacity), uint32_t(h), uint32_t(i), uint32_t(k), uint32_t(e),
            0, uint32_t(p), GetPlatformInfo().aic, 0};
}
}
int64_t liquid_buffer_size(int64_t b, int64_t h, int64_t i, int64_t k, int64_t e, int64_t p) {
    return MegaMoeLiquid::Layout(Config(b, h, i, k, e, p)).wireBytes;
}

void Plan::init_liquid(torch::Tensor like, int64_t capacity, int64_t intermediate, int64_t topk,
                       int64_t experts, int64_t rank, int64_t world, uint64_t address, uint64_t bytes) {
    CheckTensor(like, 2, "x");
    liquid_ = std::make_unique<LiquidState>();
    liquid_->config = Config(capacity, like.size(1), intermediate, topk, experts, world);
    liquid_->device = like.get_device();
    platform_ = GetPlatformInfo();
    TORCH_CHECK(rank >= 0 && rank < world, "Invalid rank");
    liquid_->config.rank = rank;
    MegaMoeLiquid::Layout layout(liquid_->config);
    if (world == 1) {
        liquid_->local_window = torch::zeros({int64_t(layout.wireBytes)}, like.options().dtype(torch::kUInt8));
        address = reinterpret_cast<uintptr_t>(liquid_->local_window.data_ptr());
        bytes = layout.wireBytes;
    }
    TORCH_CHECK(address != 0 && bytes >= layout.wireBytes, "Liquid symmetric window is too small");
    auto host = torch::empty({world}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    if (world == 1) host.data_ptr<int64_t>()[0] = address;
    else {
        for (int64_t peer = 0; peer < world; ++peer) {
            void* ptr = aclshmem_ptr(reinterpret_cast<void*>(address), static_cast<int32_t>(peer));
            TORCH_CHECK(ptr != nullptr, "Liquid requires an MTE-accessible SHMEM window for peer ", peer);
            host.data_ptr<int64_t>()[peer] = reinterpret_cast<intptr_t>(ptr);
        }
    }
    liquid_->peers = host.to(like.device());
    workspace_ = torch::empty({int64_t(layout.workspaceBytes)}, like.options().dtype(torch::kUInt8));
}

void Plan::mxfp4_liquid_mega_moe(torch::Tensor y, torch::Tensor x, torch::Tensor xScale, torch::Tensor ids, torch::Tensor probabilities,
                         torch::Tensor w1, torch::Tensor sf1, torch::Tensor w2, torch::Tensor meta2,
                         torch::Tensor s1, torch::Tensor smooth, int64_t rotate,
                         c10::optional<torch::Tensor> stats, c10::optional<torch::Tensor> cycles) {
    TORCH_CHECK(liquid_, "This plan was not initialized for MXFP4 Liquid");
    auto c = liquid_->config;
    CheckTensor(x, 2, "x"); CheckTensor(y, 2, "y");
    CheckTensor(ids, 2, "topk_idx"); CheckTensor(probabilities, 2, "topk_weights");
    TORCH_CHECK(x.scalar_type() == torch::kInt8 && y.scalar_type() == torch::kBFloat16 &&
                x.size(1) == c.hidden && y.size(1) == c.hidden && y.size(0) > 0 &&
                y.size(0) <= c.capacity && x.size(0) >= y.size(0), "Invalid Liquid input/output shape");
    TORCH_CHECK((ids.scalar_type() == torch::kInt32 || ids.scalar_type() == torch::kInt64) &&
                probabilities.scalar_type() == torch::kFloat32 && ids.size(1) == c.topk &&
                probabilities.size(1) == c.topk && ids.size(0) >= y.size(0) &&
                probabilities.size(0) >= y.size(0), "Invalid Liquid routes");
    CheckTensor(xScale, 2, "x_scale");
    TORCH_CHECK(xScale.scalar_type() == torch::kFloat32 && xScale.size(1) == 1 &&
                xScale.size(0) >= y.size(0), "x_scale must be FP32 [tokens,1]");
    TORCH_CHECK((rotate == 32 || rotate == 64 || rotate == 128 || rotate == 256) &&
                c.hidden % rotate == 0, "Invalid rotate_block");
    c.bs = y.size(0); c.rotate = rotate;
    const int64_t nblocks = (c.hidden + 255) / 256;
    TORCH_CHECK(w1.scalar_type() == torch::kUInt8 && w1.numel() == int64_t(c.experts) * c.intermediate * c.hidden &&
                sf1.scalar_type() == torch::kUInt8 && sf1.numel() == int64_t(c.experts) * 2 * c.intermediate * c.hidden / 32 &&
                w2.scalar_type() == torch::kUInt8 && w2.numel() == int64_t(c.experts) * nblocks * c.intermediate * 128 &&
                meta2.scalar_type() == torch::kUInt8 && meta2.numel() == int64_t(c.experts) * nblocks * (c.intermediate / 64) * 512 &&
                s1.scalar_type() == torch::kFloat32 && s1.numel() == int64_t(c.experts) * nblocks * 256 &&
                smooth.scalar_type() == torch::kFloat32 && smooth.numel() == c.intermediate,
                "Liquid packed weights do not match the plan");
    auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index() == liquid_->device, "Use LiquidPlan on its creating device");
    auto protect = [&](const torch::Tensor& t) {
        TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1 && t.is_contiguous(),
                    "Liquid tensor must be contiguous on NPU");
        TORCH_CHECK(t.get_device() == liquid_->device, "Liquid tensor is on another device");
        c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), stream);
    };
    for (const auto& t : {x, xScale, ids, probabilities, w1, sf1, w2, meta2, s1, smooth, liquid_->peers, workspace_}) {
        protect(t); at::assert_no_overlap(y, t);
    }
    protect(y);
    if (liquid_->local_window.defined()) protect(liquid_->local_window);
    if (stats) {
        protect(*stats);
        TORCH_CHECK(stats->scalar_type() == torch::kInt32 && stats->dim() == 1 && stats->numel() == c.experts,
                    "Invalid cumulative expert statistics");
        at::assert_no_overlap(y, *stats);
        for (const auto& t : {x, xScale, ids, probabilities, w1, sf1, w2, meta2, s1, smooth})
            at::assert_no_overlap(*stats, t);
    }
    if (cycles) {
        protect(*cycles);
        TORCH_CHECK(cycles->scalar_type() == torch::kInt64 && cycles->dim() == 2 &&
                    cycles->size(0) == int64_t(c.cores) * 3 && cycles->size(1) == MegaMoeLiquid::cycleTraceStride, "Invalid Liquid cycle trace buffer");
        for (const auto& t : {x, xScale, ids, probabilities, w1, sf1, w2, meta2, s1, smooth, y})
            at::assert_no_overlap(*cycles, t);
        if (stats) at::assert_no_overlap(*cycles, *stats);
    }
    auto ptr = [](const torch::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    mega_moe_liquid_kernel_do(platform_.block_dim, stream.stream(), ptr(liquid_->peers), ptr(workspace_), ptr(x), ptr(xScale), ptr(ids),
        ptr(probabilities), ptr(w1), ptr(sf1), ptr(w2), ptr(meta2), ptr(s1), ptr(smooth), ptr(y),
        stats ? ptr(*stats) : nullptr, cycles ? ptr(*cycles) : nullptr, ids.scalar_type() == torch::kInt64, c);
}
}  // namespace deepep::megamoe
