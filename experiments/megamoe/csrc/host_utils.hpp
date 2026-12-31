// Copyright (c) 2026, Lu Lu
// Modified by guofanfeng 2026

// Host-side shared helpers for MegaMoE quantized and BF16 paths.
// Device/kernel code must not include this header.

#pragma once

#include <cstdint>
#include <algorithm>
#include <vector>

#include <torch/extension.h>
#include "shmem.h"
#ifndef HCCL_COMM_H_
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#endif
#include "tiling/platform/platform_ascendc.h"

namespace deepep::megamoe {

inline void FillPeerAddresses(uint64_t* addresses, void* window, int64_t world)
{
    for (int64_t peer = 0; peer < world; ++peer) {
        void* address = aclshmem_ptr(window, static_cast<int32_t>(peer));
        TORCH_CHECK(address != nullptr, "MegaMoE cannot resolve SHMEM peer ", peer);
        addresses[peer] = reinterpret_cast<uint64_t>(address);
    }
}

inline bool DisjointContiguous(const torch::Tensor& a, const torch::Tensor& b)
{
    if (a.numel() == 0 || b.numel() == 0) return true;
    const auto first = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto second = reinterpret_cast<uintptr_t>(b.data_ptr());
    return first < second ? second - first >= a.nbytes() : first - second >= b.nbytes();
}

#ifndef HCCL_COMM_H_
// Remember the allocations made on a producer stream without retaining tensors across microbatches.
// An unpack hook may replace the storage; views into the original allocation still match.
class StreamAllocations {
public:
    void RememberAllocation(const torch::Tensor& tensor)
    {
        const auto& storage = tensor.storage();
        allocations_.erase(std::remove_if(allocations_.begin(), allocations_.end(),
                                          [](const Allocation& a) { return a.storage.expired(); }),
                           allocations_.end());
        allocations_.push_back({storage.getWeakStorageImpl(), storage.data(), storage.data_ptr().get_context(),
                                storage.nbytes(), c10_npu::getCurrentNPUStream(tensor.get_device()).unwrap()});
    }

    void RecordIfForeign(const torch::Tensor& tensor) const
    {
        const auto stream = c10_npu::getCurrentNPUStream(tensor.get_device());
        const auto& storage = tensor.storage();
        for (const auto& a : allocations_) {
            if (a.stream == stream.unwrap() && a.storage.lock().get() == storage.unsafeGetStorageImpl() &&
                a.data == storage.data() && a.context == storage.data_ptr().get_context() &&
                a.bytes == storage.nbytes()) {
                return;
            }
        }
        c10_npu::NPUCachingAllocator::recordStream(storage.data_ptr(), stream);
    }

private:
    struct Allocation {
        c10::weak_intrusive_ptr<c10::StorageImpl> storage;
        const void* data;
        const void* context;
        size_t bytes;
        c10::Stream stream;
    };
    std::vector<Allocation> allocations_;
};
#endif

struct PlatformInfo {
    uint32_t aic;
    uint32_t aiv;
    uint32_t ub;
    uint32_t block_dim;
    uint32_t system_workspace;
};

template <typename T, typename U>
constexpr auto CeilDiv(T value, U divisor)
{
    return (value + divisor - 1) / divisor;
}

template <typename T, typename U>
constexpr auto AlignUp(T value, U alignment)
{
    return CeilDiv(value, alignment) * alignment;
}

inline PlatformInfo GetPlatformInfo()
{
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "failed to get AscendC platform information");
    uint64_t ub = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    const uint32_t aic = platform->GetCoreNumAic();
    const uint32_t aiv = platform->GetCoreNumAiv();
    TORCH_CHECK(aic > 0 && aiv > 0 && ub > 0, "invalid A5 platform resources");
    return {aic, aiv, static_cast<uint32_t>(ub), platform->CalcTschBlockDim(aiv, aic, aiv),
            platform->GetLibApiWorkSpaceSize()};
}

inline bool Is28Core(const PlatformInfo& p)
{
    return p.aic == 28 && p.aiv == 56 && p.block_dim == p.aic;
}

inline bool Is28Core()
{
    return Is28Core(GetPlatformInfo());
}

inline void CheckNpuContiguous(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, name, " must be an NPU tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

inline void CheckTensor(const torch::Tensor& t, int64_t dims, const char* name)
{
    TORCH_CHECK(t.defined(), name, " must be defined");
    CheckNpuContiguous(t, name);
    TORCH_CHECK(t.dim() == dims, name, " must be ", dims, "D");
}

inline void CheckTensor(c10::Device device, const torch::Tensor& t, torch::IntArrayRef shape,
                        c10::ScalarType dtype, const char* name)
{
    TORCH_CHECK(t.defined(), name, " must be defined");
    CheckNpuContiguous(t, name);
    TORCH_CHECK(t.device() == device && t.scalar_type() == dtype && t.sizes() == shape,
                name, " must match expected device, dtype and shape");
}

// The scale axes also distinguish the layouts when the FP8 matrix is square.
inline bool CheckW8A8ForwardWeight(const torch::Tensor& data, const torch::Tensor& scale,
                                   c10::Device device, int64_t e, int64_t k, int64_t n, const char* name)
{
    CheckTensor(data, 3, name);
    CheckTensor(scale, 4, name);
    TORCH_CHECK(data.device() == device && scale.device() == device &&
                    data.scalar_type() == c10::ScalarType::Float8_e4m3fn &&
                    scale.scalar_type() == c10::ScalarType::Float8_e8m0fnu,
                name, " requires E4M3 values and E8M0 scales on the plan device");
    const int64_t groups = CeilDiv(k, int64_t{64});
    const bool rowMajor = data.sizes() == torch::IntArrayRef({e, k, n}) &&
                          scale.sizes() == torch::IntArrayRef({e, groups, n, 2});
    TORCH_CHECK(rowMajor || (data.sizes() == torch::IntArrayRef({e, n, k}) &&
                             scale.sizes() == torch::IntArrayRef({e, n, groups, 2})),
                name, " expects [E,K,N]/[E,K/64,N,2] or [E,N,K]/[E,N,K/64,2]");
    return rowMajor;
}

}  // namespace deepep::megamoe
