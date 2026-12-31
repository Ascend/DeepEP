// Copyright (c) 2026, Lu Lu
#pragma once
#include <torch/extension.h>
#include "kernels/mega_moe/liquid/layout.hpp"

namespace deepep::megamoe {
struct LiquidState {
    MegaMoeLiquid::Config config;
    torch::Tensor peers, local_window;
    int device;
};
int64_t liquid_buffer_size(int64_t capacity, int64_t hidden, int64_t intermediate, int64_t topk,
                          int64_t experts, int64_t world);
}  // namespace deepep::megamoe
