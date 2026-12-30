// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>
#include <vector>
#include <torch/extension.h>

namespace deepep::megamoe::shared {

// All three launch ABIs use one physical shared FFN. The weight slots carry
// only shape metadata when the projections consume separately packed MX pairs.
template <class Args>
inline bool SetLayout(Args& args, const std::vector<torch::Tensor>& tensors, const torch::Tensor& like,
                      float limit, bool recompute, bool separate, bool allowTranspose)
{
    const auto& x = tensors[0];
    const auto& w1 = tensors[1];
    const auto& w2 = tensors[2];
    TORCH_CHECK(x.defined() && x.device().type() == c10::DeviceType::PrivateUse1 &&
                    x.is_contiguous() && x.dim() == 2, "shared X must be a contiguous 2D NPU tensor");
    TORCH_CHECK(w1.defined() && w1.dim() == 3 && w2.defined() && w2.dim() == 3, "Shared weights must be 3D");
    const int64_t m = like.size(0), h = separate ? x.size(1) : like.size(1);
    TORCH_CHECK(h > 0 && h % 64 == 0 && h <= INT32_MAX, "Invalid shared hidden width");
    // Resolve both weights together. W1 can be square at H=2F and W2 at H=F.
    const bool transpose = allowTranspose && w1.size(1) == h && w2.size(2) == h && w1.size(2) / 2 == w2.size(1);
    const int64_t f = w2.size(transpose ? 1 : 2);
    TORCH_CHECK(f > 0 && f % 64 == 0 && f <= INT32_MAX / 2 &&
                    m * f <= UINT32_MAX / 2 && h * f <= UINT32_MAX / 2 && m * h <= UINT32_MAX,
                "Invalid shared expert width or element count");
    TORCH_CHECK(w1.sizes() == at::IntArrayRef({1, transpose ? h : 2 * f, transpose ? 2 * f : h}) &&
                    w2.sizes() == at::IntArrayRef({1, transpose ? f : h, transpose ? h : f}),
                "Inconsistent shared expert weight layouts");
    args.m = m;
    args.h = h;
    args.f = f;
    args.limit = limit;
    args.recompute = recompute;
    args.separateOutput = separate;
    return transpose;
}

// The caller supplies the stream policy. The BF16 plan records every input,
// whereas W8A8 can recognize allocations already owned by this stream.
template <class Record>
inline auto BindInputs(const std::vector<torch::Tensor>& tensors, const torch::Tensor& like, Record record)
{
    return [&tensors, &like, record](size_t index, at::IntArrayRef shape, const char* name,
                                     torch::ScalarType dtype = torch::kBFloat16) {
        const auto& tensor = tensors.at(index);
        TORCH_CHECK(tensor.defined() && tensor.device() == like.device() && tensor.is_contiguous() &&
                        tensor.scalar_type() == dtype && tensor.sizes() == shape,
                    name, " must be contiguous with shape ", shape, " and dtype ", dtype, " on ", like.device());
        record(tensor);
        return reinterpret_cast<uint64_t>(tensor.data_ptr());
    };
}
}  // namespace deepep::megamoe::shared
