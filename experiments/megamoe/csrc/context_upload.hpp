// Copyright (c) 2026, Lu Lu

#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>

#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

namespace deepep::megamoe {

// A recycled allocation can still have writes queued on its stream. Enqueue
// the upload on that stream too. The pinned allocator tracks the source until
// the nonblocking copy completes, even after the host context goes out of scope.
template <typename Context>
inline torch::Tensor UploadContext(const Context& context, const torch::Tensor& like)
{
    static_assert(std::is_trivially_copyable_v<Context>);
    const c10_npu::NPUGuard guard(like.device());
    constexpr int64_t bytes = sizeof(Context);
    const auto options = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU).pinned_memory(true);
    auto cpu = torch::empty({bytes}, options);
    std::memcpy(cpu.data_ptr(), &context, bytes);
    auto device = torch::empty({bytes}, like.options().dtype(torch::kUInt8));
    device.copy_(cpu, /*non_blocking=*/true);
    return device;
}

}  // namespace deepep::megamoe
