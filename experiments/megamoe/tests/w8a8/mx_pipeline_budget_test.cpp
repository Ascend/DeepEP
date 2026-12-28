// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#include "catlass_gmm/mx_pipeline_budget.hpp"

using MegaMoeTrainW8A8::MxPipelineBudget;

template <uint32_t M, uint32_t N, uint32_t K, uint32_t KiB = 512>
constexpr bool Matches(uint32_t stages, uint32_t blocks)
{
    using P = MxPipelineBudget<M, N, K, KiB * 1024>;
    return P::kDataStages == stages && P::kScaleStages == 2 && P::kScaleKBlocks == blocks &&
           2 * stages + P::kScaleStages <= 8 &&
           (M + N) * K * (stages * 32 + 2 * blocks) / 32 <= KiB * 1024;
}

// Production and all matmulbench panels must retain their original settings.
static_assert(Matches<256, 256, 256>(3, 16));
static_assert(Matches<128, 256, 256>(3, 16));
static_assert(Matches<256, 128, 256>(3, 16));
static_assert(Matches<128, 128, 256>(3, 16));
static_assert(Matches<128, 128, 512>(3, 8));

// A smaller L1 first limits Scale span, then forces one fewer data stage.
static_assert(Matches<256, 256, 256, 416>(3, 4));
static_assert(Matches<256, 256, 256, 392>(3, 1));
static_assert(Matches<256, 256, 256, 384>(2, 16));
static_assert(Matches<256, 256, 256, 288>(2, 4));

int main() {}
