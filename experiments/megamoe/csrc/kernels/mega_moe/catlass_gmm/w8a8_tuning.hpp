// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Independent data/SF staging follows DeepGEMM-Ascend fd5d22d's fp8_gemm.hpp.
#pragma once
#include "mx_pipeline_budget.hpp"

namespace MegaMoeTrainW8A8 {
template <uint32_t M, uint32_t N, uint32_t K>
using MxBudget = MxPipelineBudget<M, N, K, Catlass::Arch::Ascend950::L1_SIZE>;

template <uint32_t M, uint32_t N, uint32_t K>
struct MxTilePolicy : Catlass::Gemm::MmadMx<Catlass::Arch::Ascend950, true,
    MxBudget<M, N, K>::kScaleKBlocks, 1, false,
    MxBudget<M, N, K>::kDataStages, MxBudget<M, N, K>::kDataStages, 2, 2> {
    using L1Tile = tla::Shape<tla::Int<M>, tla::Int<N>, tla::Int<K>>;
    static constexpr uint32_t kScaleStages = MxBudget<M, N, K>::kScaleStages;
};

using TunedMxPolicy = MxTilePolicy<256, 256, 256>;
} // namespace MegaMoeTrainW8A8
