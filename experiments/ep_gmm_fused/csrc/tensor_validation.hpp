// Copyright (c) 2026, Lu Lu
// Modified by zhu-mingzhe71 2026

#ifndef DEEPEP_EP_GMM_FUSED_TENSOR_VALIDATION_HPP
#define DEEPEP_EP_GMM_FUSED_TENSOR_VALIDATION_HPP

#include "tiling_validation.hpp"

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>

namespace deepep::ep_gmm_fused {

// E4M3 payload plus a fixed suffix with up to 256 E8M0 scales. Restrict
// both projections to shapes supported by the transpose in backward too.
inline void CheckPackedMx(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& send, const at::Tensor& recv,
                          int64_t epSize, int64_t expertNum, int64_t rows, bool dispatch)
{
    TORCH_CHECK(epSize >= 1 && epSize <= 8 && expertNum > 0 && expertNum % epSize == 0 && expertNum / epSize <= 32,
                "invalid MXFP8 expert topology");
    TORCH_CHECK(
        x.dim() == 2 && weight.dim() == 3 && weight.size(0) == expertNum / epSize && weight.size(2) == x.size(1),
        "expected packed MXFP8 x[M,P] and weight[E,N,P]");
    TORCH_CHECK(x.scalar_type() == at::kByte && weight.scalar_type() == at::kByte && x.is_contiguous() &&
                    weight.is_contiguous(),
                "expected contiguous packed uint8 tensors");
    TORCH_CHECK(send.numel() == expertNum && recv.numel() == expertNum && send.scalar_type() == at::kLong &&
                    recv.scalar_type() == at::kLong && send.is_contiguous() && recv.is_contiguous(),
                "invalid MXFP8 count tables");
    TORCH_CHECK(x.device() == weight.device() && x.device() == send.device() && x.device() == recv.device(),
                "all MXFP8 operands must be on the same device");
    const auto k = x.size(1) - TilingValidation::kMxTrailerBytes;
    const auto n = weight.size(1);
    TORCH_CHECK(k >= 256 && k <= TilingValidation::kMxMaxWidth && k % 256 == 0 && n >= 256 &&
                    n <= TilingValidation::kMxMaxWidth && n % 256 == 0,
                "MXFP8 K and N must be multiples of 256 in [256, 8192]");
    const auto sent = dispatch ? x.size(0) : rows;
    const auto received = dispatch ? rows : x.size(0);
    TORCH_CHECK(sent > 0 && sent <= UINT32_MAX && received >= 0 && received <= UINT32_MAX && received <= epSize * sent,
                "invalid MXFP8 routed row counts");
}

// Call after dtype/device/contiguity checks. ATen compares the occupied byte
// intervals of contiguous views, including views with different storage offsets.
inline void CheckNoOverlap(const at::Tensor& output, const at::Tensor& input, const char* outputName,
                           const char* inputName)
{
    if (output.numel() == 0 || input.numel() == 0) {
        return;
    }
    TORCH_CHECK(at::get_overlap_status(output, input) == at::MemOverlapStatus::No, outputName, " must not overlap ",
                inputName);
}

inline at::Tensor GroupedMatMulAllToAllVUdmaMeta(const at::Tensor& x, const at::Tensor& weight, const at::Tensor&,
                                                 const at::Tensor&, int64_t epSize, int64_t expertNum,
                                                 at::IntArrayRef tiling)
{
    if (!tiling.empty()) {
        TilingValidation::GroupedMatMul parsed{};
        const char* error = TilingValidation::ParseGroupedMatMul(tiling.data(), tiling.size(), parsed);
        TORCH_CHECK(error == nullptr, "invalid GroupedMatMul tiling: ", error);
    }
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 3, "expected x[m,k] and weight[e,k,n]");
    TORCH_CHECK(epSize > 0 && expertNum > 0 && expertNum % epSize == 0, "invalid expert topology");
    TORCH_CHECK(false,
                "gmm_alltoallv has a route-dependent output shape; Meta/FakeTensor and torch.compile "
                "require out= with shape [sum(local_tokens_per_expert), n]");
}

inline at::Tensor GroupedMatMulAllToAllVUdmaOutMeta(const at::Tensor& x, const at::Tensor& weight, const at::Tensor&,
                                                    const at::Tensor&, int64_t epSize, int64_t expertNum,
                                                    const at::Tensor& output, at::IntArrayRef tiling)
{
    if (!tiling.empty()) {
        TilingValidation::GroupedMatMul parsed{};
        const char* error = TilingValidation::ParseGroupedMatMul(tiling.data(), tiling.size(), parsed);
        TORCH_CHECK(error == nullptr, "invalid GroupedMatMul tiling: ", error);
    }
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 3, "expected x[m,k] and weight[e,k,n]");
    TORCH_CHECK(epSize > 0 && expertNum > 0 && expertNum % epSize == 0, "invalid expert topology");
    TORCH_CHECK(output.dim() == 2 && output.size(1) == weight.size(2), "invalid out shape");
    return output;
}

}  // namespace deepep::ep_gmm_fused
#endif
