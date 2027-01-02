// Copyright (c) 2026, Lu Lu
// Host plan and buffer calculator for Atlas A3 MegaMoE.

#pragma once

#include <cstdint>
#include <string>
#include <tuple>
#include <torch/extension.h>
#include "tiling_a3.hpp"

namespace deepep::megamoe::a3 {

int64_t CalculateSymmetricWindowBytes(int64_t worldSize, int64_t numExperts, int64_t maxTokensPerRank, int64_t topK,
                                      int64_t hidden, const std::string& mmaType);

int64_t CalculateWorkspaceBytes(int64_t worldSize, int64_t numExperts, int64_t maxTokensPerRank, int64_t topK,
                                int64_t hidden, int64_t intermediate, int64_t sharedExperts, const std::string& mmaType,
                                int64_t maxRecvTokens = 0);

class A3Plan {
public:
    A3Plan(uintptr_t symmetricAddress, int64_t symmetricBytes, int rank, int worldSize, int64_t numExperts,
           int64_t maxTokensPerRank, int64_t topK, int64_t hidden, int64_t intermediate, int64_t sharedExperts,
           const std::string& mmaType, int64_t maxRecvTokens = 0,
           c10::optional<torch::Tensor> workspaceHint = c10::nullopt,
           c10::optional<torch::Tensor> contextHint = c10::nullopt);

    std::tuple<torch::Tensor, torch::Tensor> forward(
        torch::Tensor x, c10::optional<torch::Tensor> xScales, torch::Tensor topkIds, torch::Tensor topkWeights,
        torch::Tensor weight1, torch::Tensor weight2, c10::optional<torch::Tensor> weightScales1,
        c10::optional<torch::Tensor> weightScales2, c10::optional<torch::Tensor> bias1,
        c10::optional<torch::Tensor> bias2, c10::optional<torch::Tensor> sharedWeight1,
        c10::optional<torch::Tensor> sharedWeight2, c10::optional<torch::Tensor> sharedScales1,
        c10::optional<torch::Tensor> sharedScales2, c10::optional<torch::Tensor> sharedBias1,
        c10::optional<torch::Tensor> sharedBias2, c10::optional<torch::Tensor> out,
        c10::optional<torch::Tensor> cumulativeCounts, c10::optional<double> activationClamp,
        c10::optional<uint32_t> externalEpoch = c10::nullopt, bool endBarrier = false, bool discardCounts = false);

    void set_workspace(torch::Tensor workspace);

    void close();

    int64_t workspace_bytes() const
    {
        return workspace_.defined() ? workspace_.numel() : 0;
    }

    torch::Tensor workspace_tensor() const
    {
        return workspace_;
    }

    torch::Tensor context_tensor() const
    {
        return context_;
    }

    uint32_t epoch() const
    {
        return epoch_;
    }

private:
    void EnsureDeviceResources(const torch::Tensor& reference, int64_t batchTokens);

    uintptr_t symmetricAddress_{0};
    int64_t symmetricBytes_{0};
    int rank_{0};
    int worldSize_{0};
    int64_t numExperts_{0};
    int64_t localExperts_{0};
    int64_t maxTokensPerRank_{0};
    int64_t topK_{0};
    int64_t hidden_{0};
    int64_t intermediate_{0};
    int64_t sharedExperts_{0};
    uint64_t maxRecvRows_{0};
    MmaMode mode_{MmaMode::kBf16};
    A3WindowLayout windowLayout_{};
    uint32_t aicNum_{0};
    uint32_t aivNum_{0};
    uint64_t fftsAddr_{0};
    uint32_t epoch_{0};
    torch::Tensor context_;
    torch::Tensor workspace_;
    torch::Tensor scratchCounts_;
};

}  // namespace deepep::megamoe::a3
