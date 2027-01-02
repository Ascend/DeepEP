// Copyright (c) 2026, Lu Lu
// Host validation, SHMEM peer address initialization, and kernel launch for Atlas A3 MegaMoE.

#include "plan_a3.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>

#include <ATen/MemoryOverlap.h>
#include <acl/acl.h>
#include "shmem.h"
#include "tiling/platform/platform_ascendc.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace deepep::megamoe::a3 {
namespace {

MmaMode ParseMmaMode(const std::string& mmaType)
{
    if (mmaType == "bf16xbf16") return MmaMode::kBf16;
    if (mmaType == "int8xint8") return MmaMode::kW8A8;
    if (mmaType == "int8xint4") return MmaMode::kW4A8;
    TORCH_CHECK(false, "Atlas A3 MegaMoE mma_type must be 'bf16xbf16', 'int8xint8', or 'int8xint4', got '", mmaType,
                "'");
}

void ValidateCommonConfig(int64_t worldSize, int64_t numExperts, int64_t maxTokensPerRank, int64_t topK, int64_t hidden,
                          int64_t intermediate, int64_t sharedExperts, MmaMode mode)
{
    TORCH_CHECK(worldSize >= 2 && worldSize <= static_cast<int64_t>(kMaxEpRanks),
                "world_size must be in [2, 1024], got ", worldSize);
    TORCH_CHECK(numExperts >= worldSize && numExperts % worldSize == 0,
                "num_experts must be divisible by world_size, got num_experts=", numExperts,
                ", world_size=", worldSize);
    const int64_t localExperts = numExperts / worldSize;
    TORCH_CHECK(localExperts >= 1 && localExperts <= static_cast<int64_t>(kMaxLocalExperts),
                "local experts per rank must be in [1, 128], got ", localExperts);
    TORCH_CHECK(maxTokensPerRank >= 1 && maxTokensPerRank <= 65536,
                "num_max_tokens_per_rank must be in [1, 65536], got ", maxTokensPerRank);
    TORCH_CHECK(topK >= 1 && topK <= static_cast<int64_t>(kMaxTopK) && topK <= numExperts,
                "num_topk must be in [1, min(32, num_experts)], got ", topK);
    TORCH_CHECK(maxTokensPerRank * worldSize * std::min(topK, localExperts) <= std::numeric_limits<int32_t>::max(),
                "Atlas A3 receive capacity must fit in int32 expert offsets");
    TORCH_CHECK(sharedExperts >= 0 && sharedExperts <= static_cast<int64_t>(kMaxSharedExperts),
                "num_shared_experts must be in [0, 8], got ", sharedExperts);

    const int64_t alignK = (mode == MmaMode::kBf16) ? 32 : 64;
    TORCH_CHECK(hidden >= 256 && hidden <= 16384 && hidden % alignK == 0,
                "hidden must be in [256, 16384] and divisible by ", alignK, ", got ", hidden);
    TORCH_CHECK(intermediate >= 128 && intermediate <= 16384 && intermediate % alignK == 0,
                "intermediate_hidden must be in [128, 16384] and divisible by ", alignK, ", got ", intermediate);
}

uint64_t ResolveMaxRecvRows(int64_t worldSize, int64_t localExperts, int64_t maxTokensPerRank, int64_t topK,
                            int64_t maxRecvTokens)
{
    // The gather writes every routed row. A smaller workspace cannot safely hold skewed routes.
    const int64_t fullCapacity = maxTokensPerRank * worldSize * std::min(topK, localExperts);
    TORCH_CHECK(maxRecvTokens == 0 || maxRecvTokens == fullCapacity,
                "Atlas A3 max_recv_tokens must be omitted or equal to the full receive capacity ", fullCapacity);
    return static_cast<uint64_t>(fullCapacity);
}

void CheckNpuTensor(const torch::Tensor& t, int64_t dims, const char* name)
{
    TORCH_CHECK(t.defined(), name, " must be defined");
    TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1, name, " must be on NPU");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.dim() == dims, name, " must be ", dims, "D, got ", t.dim(), "D");
}

}  // namespace

int64_t CalculateSymmetricWindowBytes(int64_t worldSize, int64_t numExperts, int64_t maxTokensPerRank, int64_t topK,
                                      int64_t hidden, const std::string& mmaType)
{
    const MmaMode mode = ParseMmaMode(mmaType);
    ValidateCommonConfig(worldSize, numExperts, maxTokensPerRank, topK, hidden, 256, 0, mode);
    const auto layout = A3WindowLayout::Compute(
        static_cast<uint32_t>(worldSize), static_cast<uint32_t>(numExperts / worldSize),
        static_cast<uint32_t>(maxTokensPerRank), static_cast<uint32_t>(topK), static_cast<uint32_t>(hidden), mode);
    return static_cast<int64_t>(layout.totalBytes);
}

int64_t CalculateWorkspaceBytes(int64_t worldSize, int64_t numExperts, int64_t maxTokensPerRank, int64_t topK,
                                int64_t hidden, int64_t intermediate, int64_t sharedExperts, const std::string& mmaType,
                                int64_t maxRecvTokens)
{
    const MmaMode mode = ParseMmaMode(mmaType);
    ValidateCommonConfig(worldSize, numExperts, maxTokensPerRank, topK, hidden, intermediate, sharedExperts, mode);
    const int64_t localExperts = numExperts / worldSize;
    const uint64_t maxRecv = ResolveMaxRecvRows(worldSize, localExperts, maxTokensPerRank, topK, maxRecvTokens);
    const auto ws = A3WorkspaceLayout::Compute(
        maxRecv, static_cast<uint32_t>(maxTokensPerRank), static_cast<uint32_t>(localExperts),
        static_cast<uint32_t>(sharedExperts), static_cast<uint32_t>(hidden), static_cast<uint32_t>(intermediate), mode);
    return static_cast<int64_t>(ws.totalBytes);
}

A3Plan::A3Plan(uintptr_t symmetricAddress, int64_t symmetricBytes, int rank, int worldSize, int64_t numExperts,
               int64_t maxTokensPerRank, int64_t topK, int64_t hidden, int64_t intermediate, int64_t sharedExperts,
               const std::string& mmaType, int64_t maxRecvTokens, c10::optional<torch::Tensor> workspaceHint,
               c10::optional<torch::Tensor> contextHint)
    : symmetricAddress_(symmetricAddress),
      symmetricBytes_(symmetricBytes),
      rank_(rank),
      worldSize_(worldSize),
      numExperts_(numExperts),
      localExperts_(numExperts / std::max(1, worldSize)),
      maxTokensPerRank_(maxTokensPerRank),
      topK_(topK),
      hidden_(hidden),
      intermediate_(intermediate),
      sharedExperts_(sharedExperts),
      mode_(ParseMmaMode(mmaType))
{
    ValidateCommonConfig(worldSize, numExperts, maxTokensPerRank, topK, hidden, intermediate, sharedExperts, mode_);
    TORCH_CHECK(rank >= 0 && rank < worldSize, "invalid rank ", rank, " for world_size=", worldSize);
    maxRecvRows_ = ResolveMaxRecvRows(worldSize, localExperts_, maxTokensPerRank, topK, maxRecvTokens);
    windowLayout_ = A3WindowLayout::Compute(static_cast<uint32_t>(worldSize), static_cast<uint32_t>(localExperts_),
                                            static_cast<uint32_t>(maxTokensPerRank), static_cast<uint32_t>(topK),
                                            static_cast<uint32_t>(hidden), mode_);
    TORCH_CHECK(symmetricAddress_ != 0 && symmetricBytes_ > 0 &&
                    static_cast<uint64_t>(symmetricBytes_) >= windowLayout_.totalBytes,
                "SHMEM symmetric window too small: need ", windowLayout_.totalBytes, " bytes, got ", symmetricBytes_);
    TORCH_CHECK(aclshmem_my_pe() == rank && aclshmem_n_pes() == worldSize,
                "SHMEM PE identity disagrees with A3Plan rank/world_size");

    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "Failed to query AscendC platform information");
    aicNum_ = platform->GetCoreNumAic();
    aivNum_ = platform->GetCoreNumAiv();
    TORCH_CHECK(aicNum_ > 0U && aivNum_ > 0U, "Invalid Atlas A3 AIC/AIV core counts");
    fftsAddr_ = shmemx_get_ffts_config();
    TORCH_CHECK(symmetricAddress_ % kAlign64 == 0, "A3 SHMEM window must be 64-byte aligned");

    c10::Device targetDevice(c10::DeviceType::PrivateUse1, c10_npu::current_device());
    if (workspaceHint.has_value() && workspaceHint->defined()) {
        set_workspace(*workspaceHint);
        targetDevice = workspace_.device();
    } else {
        const auto maxWs = A3WorkspaceLayout::Compute(
            maxRecvRows_, static_cast<uint32_t>(maxTokensPerRank_), static_cast<uint32_t>(localExperts_),
            static_cast<uint32_t>(sharedExperts_), static_cast<uint32_t>(hidden_), static_cast<uint32_t>(intermediate_),
            mode_);
        workspace_ = torch::empty({static_cast<int64_t>(maxWs.totalBytes)},
                                  torch::TensorOptions().dtype(torch::kUInt8).device(targetDevice));
    }

    if (contextHint.has_value() && contextHint->defined()) {
        CheckNpuTensor(*contextHint, 1, "context_hint");
        TORCH_CHECK(contextHint->scalar_type() == torch::kUInt8 &&
                        static_cast<size_t>(contextHint->numel()) == sizeof(A3ShmemContext) &&
                        contextHint->device() == targetDevice,
                    "context_hint must be uint8 [sizeof(A3ShmemContext)] on the plan device");
        context_ = *contextHint;
    } else {
        // Initialize SHMEM peer pointers before graph capture so forward() never copies from host stack memory.
        A3ShmemContext hostCtx{};
        hostCtx.rankId = static_cast<uint32_t>(rank_);
        hostCtx.worldSize = static_cast<uint32_t>(worldSize_);
        hostCtx.windowBytes = static_cast<uint64_t>(symmetricBytes_);
        void* localWindow = reinterpret_cast<void*>(symmetricAddress_);
        for (int peer = 0; peer < worldSize_; ++peer) {
            void* peerAddr = aclshmem_ptr(localWindow, peer);
            TORCH_CHECK(peerAddr != nullptr, "Atlas A3 MegaMoE cannot resolve SHMEM peer ", peer,
                        " via MTE; ensure all EP ranks share an MTE-accessible domain");
            hostCtx.peerWindows[peer] = reinterpret_cast<uint64_t>(peerAddr);
        }
        auto cpuView = torch::from_blob(&hostCtx, {static_cast<int64_t>(sizeof(A3ShmemContext))},
                                        torch::TensorOptions().dtype(torch::kUInt8));
        context_ = torch::empty(cpuView.sizes(), workspace_.options());
        context_.copy_(cpuView);
    }
    scratchCounts_ = torch::empty({localExperts_}, workspace_.options().dtype(torch::kInt32));
}

void A3Plan::set_workspace(torch::Tensor workspace)
{
    if (!workspace.defined()) {
        workspace_ = torch::Tensor();
        return;
    }
    CheckNpuTensor(workspace, 1, "workspace");
    TORCH_CHECK(workspace.scalar_type() == torch::kUInt8, "workspace must be uint8");
    if (context_.defined()) {
        TORCH_CHECK(workspace.device() == context_.device(), "workspace device differs from A3Plan device");
    }
    workspace_ = std::move(workspace);
}

void A3Plan::EnsureDeviceResources(const torch::Tensor& reference, int64_t batchTokens)
{
    TORCH_CHECK(context_.defined() && context_.device() == reference.device(),
                "A3Plan NPU device changed across calls");
    const auto wsLayout =
        A3WorkspaceLayout::Compute(maxRecvRows_, static_cast<uint32_t>(batchTokens),
                                   static_cast<uint32_t>(localExperts_), static_cast<uint32_t>(sharedExperts_),
                                   static_cast<uint32_t>(hidden_), static_cast<uint32_t>(intermediate_), mode_);
    TORCH_CHECK(workspace_.defined() && workspace_.device() == reference.device(),
                "A3Plan workspace device changed across calls");
    TORCH_CHECK(static_cast<uint64_t>(workspace_.numel()) >= wsLayout.totalBytes,
                "A3Plan launch exceeds preallocated workspace: need ", wsLayout.totalBytes, " bytes, got ",
                workspace_.numel());
    TORCH_CHECK(scratchCounts_.defined() && scratchCounts_.device() == reference.device(),
                "A3Plan scratch counts device changed across calls");
}

void A3Plan::close()
{
    symmetricAddress_ = 0;
    context_ = torch::Tensor();
    workspace_ = torch::Tensor();
    scratchCounts_ = torch::Tensor();
}

std::tuple<torch::Tensor, torch::Tensor> A3Plan::forward(
    torch::Tensor x, c10::optional<torch::Tensor> xScales, torch::Tensor topkIds, torch::Tensor topkWeights,
    torch::Tensor weight1, torch::Tensor weight2, c10::optional<torch::Tensor> weightScales1,
    c10::optional<torch::Tensor> weightScales2, c10::optional<torch::Tensor> bias1, c10::optional<torch::Tensor> bias2,
    c10::optional<torch::Tensor> sharedWeight1, c10::optional<torch::Tensor> sharedWeight2,
    c10::optional<torch::Tensor> sharedScales1, c10::optional<torch::Tensor> sharedScales2,
    c10::optional<torch::Tensor> sharedBias1, c10::optional<torch::Tensor> sharedBias2,
    c10::optional<torch::Tensor> out, c10::optional<torch::Tensor> cumulativeCounts,
    c10::optional<double> activationClamp, c10::optional<uint32_t> externalEpoch, bool endBarrier, bool discardCounts)
{
    TORCH_CHECK(symmetricAddress_ != 0, "A3Plan has been closed");
    CheckNpuTensor(x, 2, "x");
    CheckNpuTensor(topkIds, 2, "topk_ids");
    CheckNpuTensor(topkWeights, 2, "topk_weights");
    CheckNpuTensor(weight1, 3, "weight1");
    CheckNpuTensor(weight2, 3, "weight2");

    const int64_t bs = x.size(0);
    const int64_t h = x.size(1);
    TORCH_CHECK(bs >= 1 && bs <= maxTokensPerRank_, "x token count ", bs, " must be in [1, ", maxTokensPerRank_, "]");
    TORCH_CHECK(h == hidden_, "x hidden dimension ", h, " differs from SymmBuffer hidden ", hidden_);
    TORCH_CHECK(topkIds.scalar_type() == torch::kInt32 && topkIds.sizes() == torch::IntArrayRef({bs, topK_}),
                "topk_ids must be int32 [B, K]");
    TORCH_CHECK((topkWeights.scalar_type() == torch::kFloat32 || topkWeights.scalar_type() == torch::kBFloat16) &&
                    topkWeights.sizes() == topkIds.sizes(),
                "topk_weights must be float32 or bfloat16 [B, K]");

    const bool prequant = xScales.has_value();
    if (mode_ == MmaMode::kBf16) {
        TORCH_CHECK(!prequant && x.scalar_type() == torch::kBFloat16, "BF16 MegaMoE requires BF16 x without x_scales");
    } else if (prequant) {
        TORCH_CHECK(x.scalar_type() == torch::kInt8, "pre-quantized x must be int8 on Atlas A3");
        CheckNpuTensor(*xScales, 1, "x_scales");
        TORCH_CHECK(
            xScales->scalar_type() == torch::kFloat32 && xScales->size(0) == bs && xScales->device() == x.device(),
            "x_scales must be float32 [B] on the same NPU as x");
    } else {
        TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bfloat16 (or pre-quantized int8 with x_scales)");
    }

    const int64_t twoI = 2 * intermediate_;
    bool transposeW = false;
    if (mode_ == MmaMode::kBf16) {
        TORCH_CHECK(weight1.scalar_type() == torch::kBFloat16 && weight2.scalar_type() == torch::kBFloat16,
                    "BF16 MegaMoE requires bfloat16 weights");
        const bool canonical = weight1.sizes() == torch::IntArrayRef({localExperts_, twoI, hidden_}) &&
                               weight2.sizes() == torch::IntArrayRef({localExperts_, hidden_, intermediate_});
        const bool transposed = weight1.sizes() == torch::IntArrayRef({localExperts_, hidden_, twoI}) &&
                                weight2.sizes() == torch::IntArrayRef({localExperts_, intermediate_, hidden_});
        TORCH_CHECK(canonical || transposed,
                    "BF16 weights must have shape ([L, 2I, H], [L, H, I]) or ([L, H, 2I], [L, I, H])");
        transposeW = transposed;
    } else {
        const int64_t pack = (mode_ == MmaMode::kW4A8) ? 2 : 1;
        const auto expectedDtype = (mode_ == MmaMode::kW4A8) ? torch::kUInt8 : torch::kInt8;
        TORCH_CHECK(weight1.scalar_type() == expectedDtype && weight2.scalar_type() == expectedDtype,
                    mode_ == MmaMode::kW4A8 ? "W4A8 weights must be packed uint8 (2xINT4 per byte)"
                                            : "W8A8 weights must be int8");
        TORCH_CHECK(weight1.sizes() == torch::IntArrayRef({localExperts_, twoI, hidden_ / pack}) &&
                        weight2.sizes() == torch::IntArrayRef({localExperts_, hidden_, intermediate_ / pack}),
                    "Quantized weight shapes mismatch expected ([L, 2I, H/", pack, "], [L, H, I/", pack, "])");
        TORCH_CHECK(weightScales1.has_value() && weightScales2.has_value(),
                    "Quantized MegaMoE requires float32 per-channel weight_scales1 and weight_scales2");
        CheckNpuTensor(*weightScales1, 2, "weight_scales1");
        CheckNpuTensor(*weightScales2, 2, "weight_scales2");
        TORCH_CHECK(weightScales1->scalar_type() == torch::kFloat32 &&
                        weightScales2->scalar_type() == torch::kFloat32 &&
                        weightScales1->sizes() == torch::IntArrayRef({localExperts_, twoI}) &&
                        weightScales2->sizes() == torch::IntArrayRef({localExperts_, hidden_}),
                    "weight_scales1/2 must be float32 ([L, 2I], [L, H])");
        if (mode_ == MmaMode::kW4A8) {
            TORCH_CHECK(bias1.has_value() && bias2.has_value(),
                        "W4A8 MSD requires compensation bias1 [L, 2I] and bias2 [L, H] "
                        "(call transform_weights_for_mega_moe)");
        }
        if (bias1.has_value()) {
            CheckNpuTensor(*bias1, 2, "bias1");
            TORCH_CHECK(
                bias1->scalar_type() == torch::kFloat32 && bias1->sizes() == torch::IntArrayRef({localExperts_, twoI}),
                "bias1 must be float32 [L, 2I]");
        }
        if (bias2.has_value()) {
            CheckNpuTensor(*bias2, 2, "bias2");
            TORCH_CHECK(bias2->scalar_type() == torch::kFloat32 &&
                            bias2->sizes() == torch::IntArrayRef({localExperts_, hidden_}),
                        "bias2 must be float32 [L, H]");
        }
    }

    const bool hasShared = sharedExperts_ > 0;
    TORCH_CHECK(sharedWeight1.has_value() == hasShared && sharedWeight2.has_value() == hasShared,
                "shared weights must match SymmBuffer num_shared_experts=", sharedExperts_);
    if (hasShared) {
        const int64_t pack = (mode_ == MmaMode::kW4A8) ? 2 : 1;
        CheckNpuTensor(*sharedWeight1, 3, "shared_weight1");
        CheckNpuTensor(*sharedWeight2, 3, "shared_weight2");
        TORCH_CHECK(sharedWeight1->scalar_type() == weight1.scalar_type() &&
                        sharedWeight2->scalar_type() == weight2.scalar_type(),
                    "shared weights must use the same dtype as routed weights");
        if (transposeW) {
            TORCH_CHECK(sharedWeight1->sizes() == torch::IntArrayRef({sharedExperts_, hidden_, twoI}) &&
                            sharedWeight2->sizes() == torch::IntArrayRef({sharedExperts_, intermediate_, hidden_}),
                        "transposed shared weights must have shape ([S, H, 2I], [S, I, H])");
        } else {
            TORCH_CHECK(
                sharedWeight1->sizes() == torch::IntArrayRef({sharedExperts_, twoI, hidden_ / pack}) &&
                    sharedWeight2->sizes() == torch::IntArrayRef({sharedExperts_, hidden_, intermediate_ / pack}),
                "shared weights must have shape ([S, 2I, H/", pack, "], [S, H, I/", pack, "])");
        }
        if (mode_ != MmaMode::kBf16) {
            TORCH_CHECK(sharedScales1.has_value() && sharedScales2.has_value(),
                        "Quantized shared experts require float32 shared_scales1 and shared_scales2");
            CheckNpuTensor(*sharedScales1, 2, "shared_scales1");
            CheckNpuTensor(*sharedScales2, 2, "shared_scales2");
            TORCH_CHECK(sharedScales1->scalar_type() == torch::kFloat32 &&
                            sharedScales2->scalar_type() == torch::kFloat32 &&
                            sharedScales1->sizes() == torch::IntArrayRef({sharedExperts_, twoI}) &&
                            sharedScales2->sizes() == torch::IntArrayRef({sharedExperts_, hidden_}),
                        "shared_scales1/2 must be float32 ([S, 2I], [S, H])");
            if (mode_ == MmaMode::kW4A8) {
                TORCH_CHECK(sharedBias1.has_value() && sharedBias2.has_value(),
                            "W4A8 shared experts require MSD compensation shared_bias1/2");
            }
        }
    }

    torch::Tensor y = out.has_value() ? *out : torch::empty({bs, hidden_}, x.options().dtype(torch::kBFloat16));
    CheckNpuTensor(y, 2, "y");
    TORCH_CHECK(y.scalar_type() == torch::kBFloat16 && y.sizes() == torch::IntArrayRef({bs, hidden_}) &&
                    y.device() == x.device(),
                "y must be bfloat16 [B, H] on the same NPU as x");
    at::assert_no_internal_overlap(y);
    at::assert_no_overlap(y, x);

    EnsureDeviceResources(x, bs);
    torch::Tensor counts;
    bool accumulateCounts = false;
    if (cumulativeCounts.has_value()) {
        counts = *cumulativeCounts;
        CheckNpuTensor(counts, 1, "cumulative_local_expert_recv_stats");
        TORCH_CHECK(
            counts.scalar_type() == torch::kInt32 && counts.size(0) == localExperts_ && counts.device() == x.device(),
            "cumulative_local_expert_recv_stats must be int32 [local_experts] on the same NPU");
        accumulateCounts = true;
    } else if (discardCounts) {
        counts = scratchCounts_;
    } else {
        counts = torch::empty({localExperts_}, x.options().dtype(torch::kInt32));
    }

    float clamp = std::numeric_limits<float>::max();
    if (activationClamp.has_value()) {
        TORCH_CHECK(std::isfinite(*activationClamp) && *activationClamp > 0.0 &&
                        *activationClamp <= std::numeric_limits<float>::max(),
                    "activation_clamp must be None or a positive finite float");
        clamp = static_cast<float>(*activationClamp);
    }

    uint32_t launchEpoch = 0U;
    if (externalEpoch.has_value()) {
        TORCH_CHECK(*externalEpoch != 0U, "A3Plan launch epoch wrapped around; recreate SymmBuffer");
        launchEpoch = *externalEpoch;
        epoch_ = launchEpoch;
    } else {
        ++epoch_;
    }

    A3MegaMoeTiling tiling{};
    tiling.numTokens = static_cast<uint32_t>(bs);
    tiling.maxTokens = static_cast<uint32_t>(maxTokensPerRank_);
    tiling.hidden = static_cast<uint32_t>(hidden_);
    tiling.intermediate = static_cast<uint32_t>(intermediate_);
    tiling.topK = static_cast<uint32_t>(topK_);
    tiling.worldSize = static_cast<uint32_t>(worldSize_);
    tiling.localExperts = static_cast<uint32_t>(localExperts_);
    tiling.sharedExperts = static_cast<uint32_t>(sharedExperts_);
    tiling.aicNum = aicNum_;
    tiling.aivNum = aivNum_;
    tiling.mmaMode = static_cast<uint32_t>(mode_);
    tiling.topkWeightIsBf16 = (topkWeights.scalar_type() == torch::kBFloat16) ? 1U : 0U;
    tiling.prequantizedInput = prequant ? 1U : 0U;
    tiling.transposeWeights = transposeW ? 1U : 0U;
    tiling.accumulateCounts = accumulateCounts ? 1U : 0U;
    tiling.epoch = launchEpoch;
    tiling.clampLimit = clamp;
    tiling.endBarrier = endBarrier ? 1U : 0U;
    tiling.maxRecvRows = maxRecvRows_;
    tiling.window = windowLayout_;
    tiling.workspace = A3WorkspaceLayout::Compute(maxRecvRows_, tiling.numTokens, tiling.localExperts,
                                                  tiling.sharedExperts, tiling.hidden, tiling.intermediate, mode_);

    const auto stream = c10_npu::getCurrentNPUStream();
    auto ptr = [](const torch::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    auto opt = [&](const c10::optional<torch::Tensor>& t) -> const uint8_t* {
        return t.has_value() ? static_cast<const uint8_t*>(t->data_ptr()) : nullptr;
    };

    mega_moe_a3_launch(aicNum_, stream.stream(), ptr(context_), ptr(x), opt(xScales), ptr(topkIds), ptr(topkWeights),
                       ptr(weight1), ptr(weight2), opt(weightScales1), opt(weightScales2), opt(bias1), opt(bias2),
                       opt(sharedWeight1), opt(sharedWeight2), opt(sharedScales1), opt(sharedScales2), opt(sharedBias1),
                       opt(sharedBias2), ptr(y), ptr(counts), ptr(workspace_), &tiling, fftsAddr_);

    const std::initializer_list<const torch::Tensor*> tensors{&context_, &x, &topkIds, &topkWeights, &weight1,
                                                              &weight2,  &y, &counts,  &workspace_};
    for (const auto* tensor : tensors) {
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    for (const auto* optTensor : {&xScales, &weightScales1, &weightScales2, &bias1, &bias2, &sharedWeight1,
                                  &sharedWeight2, &sharedScales1, &sharedScales2, &sharedBias1, &sharedBias2}) {
        if (optTensor->has_value()) {
            c10_npu::NPUCachingAllocator::recordStream(optTensor->value().storage().data_ptr(), stream);
        }
    }
    return {y, counts};
}

}  // namespace deepep::megamoe::a3
