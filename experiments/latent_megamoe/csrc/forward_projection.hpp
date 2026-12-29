#pragma once

#include <torch/extension.h>
#include <vector>
#include "projection_args.hpp"

namespace deepep::megamoe {
struct ForwardProjection {
    using Weight = std::pair<torch::Tensor, torch::Tensor>;
    torch::Tensor input;
    Weight down, up;
    torch::Tensor output;
    c10::optional<torch::Tensor> norm, shared;
    float eps;
    // Down and Up are ordered on one stream. Reuse the larger H-wide MX buffer.
    torch::Tensor quant = torch::empty({input.numel()}, input.options().dtype(torch::kUInt8));
    torch::Tensor quantScale = torch::empty({input.numel() / 32}, input.options().dtype(torch::kUInt8));
    LatentSharedArgs mx{};
    std::vector<torch::Tensor> sharedStorage;
    torch::Tensor gate, bias;
};
}  // namespace deepep::megamoe
