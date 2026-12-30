// Copyright (c) 2026, Lu Lu
// Modified by guofanfeng 2026

#include "plan.hpp"
#include "balance.hpp"
#include "host_utils.hpp"
#include "kernel_launch.hpp"
#include "shared_bf16.hpp"
#include "home_weights.hpp"

#include <algorithm>
#include <limits>

#include "kernels/mega_moe/common/mega_moe_bf16_layout.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "kernels/mega_moe/common/mega_moe_workspace_backward.hpp"

namespace {

constexpr std::size_t kBackwardTopkPartialUbBytes = 128ULL * 1024ULL;
constexpr std::size_t kA5Fp32PerVectorRegister = 64ULL;

using MegaMoeBF16BackwardWorkspaceLayout = MegaMoeBF16Impl::BackwardWorkspaceLayout;

}  // namespace

namespace deepep::megamoe::bf16 {

BackwardResult BF16Plan::backward(torch::Tensor gradY, torch::Tensor topkWeights, torch::Tensor weight1,
                                  torch::Tensor weight2, torch::Tensor expertTokenNums,
                                  torch::Tensor trainingSavedState, torch::Tensor dispatchOutput, int64_t maxRecvTokens,
                                  double swigluLimit, const std::string& save_gmm1_output, bool captureTimer,
                                  c10::optional<torch::Tensor> physicalMap, int64_t balanceOffset, int64_t homeExperts,
                                  const std::vector<torch::Tensor>& shared, bool recomputeShared, bool sourceReplay,
                                  const std::vector<torch::Tensor>& homeWeights, bool compactReplicaWeights,
                                  bool restoreReplicasInKernel, c10::optional<torch::Tensor> peerHomeWeights,
                                  c10::optional<std::vector<torch::Tensor>> weightGradOut,
                                  bool fp32WeightGrad)
{
    TORCH_CHECK(address_ != 0, "training operator has been closed");
    TORCH_CHECK(weight_before_gmm2_, "BF16 backward requires a need_grad=True Plan");
    if (compactReplicaWeights) {
        TORCH_CHECK(homeWeights.size() == 2, "compact_replica_weights requires two home_weights tensors");
        CheckTensor(homeWeights[0], 3, "home weight");
    }
    const torch::Tensor timer =
        captureTimer ? AllocateTimer(gradY, topkWeights, weight1, weight2, maxRecvTokens, 1, save_gmm1_output)
                     : torch::Tensor();
    const auto stream = c10_npu::getCurrentNPUStream();
    auto context = Context(gradY, stream);
    const int worldSize = world_size_;
    CheckTensor(gradY, 2, "grad_y");
    CheckTensor(topkWeights, 2, "topk_weights");
    CheckTensor(weight1, 3, "weight1");
    CheckTensor(weight2, 3, "weight2");
    CheckTensor(expertTokenNums, 1, "expert_token_nums");
    CheckTensor(trainingSavedState, 1, "training_saved_state");
    CheckTensor(dispatchOutput, sourceReplay ? 2 : 1, sourceReplay ? "source X" : "dispatch_output");
    const int64_t m = gradY.size(0);
    const int64_t k = gradY.size(1);
    const int64_t expertPerRank = compactReplicaWeights ? (homeWeights[0].size(0) + weight1.size(0)) : weight1.size(0);
    const auto weightLayout = ResolveWeightLayout(weight1, weight2, k);
    const int64_t n = weightLayout.n;
    TORCH_CHECK(topkWeights.size(0) == m, "topk_weights must have shape [m, topk]");
    const int64_t topk = topkWeights.size(1);
    TORCH_CHECK(expertTokenNums.numel() == expertPerRank, "expert_token_nums must have one entry per local expert");
    // Only persistent saved-state is consumed by backward; NPU/contiguous/dims via CheckTensor.
    TORCH_CHECK(trainingSavedState.scalar_type() == torch::kUInt8, "training_saved_state must be UInt8");
    TORCH_CHECK(gradY.scalar_type() == torch::kBFloat16, "grad_y must be bfloat16");
    const auto topkWeightType = TopkWeightType(topkWeights.scalar_type());
    const auto topkWeightBytes = MegaMoeBF16Impl::TopkWeightBytes(topkWeightType);
    TORCH_CHECK(weight1.scalar_type() == torch::kBFloat16, "weight1 must be bfloat16");
    TORCH_CHECK(weight2.scalar_type() == torch::kBFloat16, "weight2 must be bfloat16");
    TORCH_CHECK(expertTokenNums.scalar_type() == torch::kInt32, "expert_token_nums must be int32");
    auto tiling = TilingForCall(m, k, n, topk, expertPerRank, maxRecvTokens, swigluLimit, save_gmm1_output,
                                      topkWeightType, weightLayout.transW);
    tiling.fp32WeightGrad = fp32WeightGrad ? 1U : 0U;
    if (physicalMap) {
        CheckTensor(*physicalMap, 2, "physical_map");
        TORCH_CHECK(physicalMap->device() == gradY.device() && physicalMap->scalar_type() == torch::kInt32 &&
                        physicalMap->size(0) == worldSize && physicalMap->size(1) == expertPerRank,
                    "physical_map must be int32 [EP, physical slots] on the backward device");
        TORCH_CHECK(homeExperts > 0 && homeExperts < expertPerRank,
                    "tile gradient return requires replica capacity");
        const auto extra = balance_buffer_size(worldSize, k, n / 2, homeExperts, expertPerRank - homeExperts,
                                               peerHomeWeights.has_value(), /*grad_element_bytes=*/4U);
        TORCH_CHECK(balanceOffset >= 0 && balanceOffset % 512 == 0 && uint64_t(balanceOffset) >= peer_bytes_ &&
                        uint64_t(balanceOffset) <= SymmetricBufferBytes() &&
                        uint64_t(extra) <= SymmetricBufferBytes() - uint64_t(balanceOffset),
                    "invalid tile gradient return window");
        if (fp32WeightGrad && udma_stages_ != 0U) {
            // 56 UDMA lanes (24 AIV1 weight QPs + 32 AIV0 token QPs) x 8 double-buffered 128x256 FP32 tiles = 56 MiB.
            constexpr int64_t kOwnerDwScratchBytes = 56LL * 8LL * 128LL * 256LL * 4LL;
            if (!owner_dw_scratch_.defined() || owner_dw_scratch_.device() != gradY.device() ||
                owner_dw_scratch_.numel() < kOwnerDwScratchBytes) {
                owner_dw_scratch_ = torch::empty({kOwnerDwScratchBytes}, gradY.options().dtype(torch::kUInt8));
            }
            c10_npu::NPUCachingAllocator::recordStream(owner_dw_scratch_.storage().data_ptr(), stream);
            tiling.ownerDwScratch = reinterpret_cast<uint64_t>(owner_dw_scratch_.data_ptr());
        }
    } else {
        TORCH_CHECK(balanceOffset == 0 && homeExperts == 0, "missing tile gradient physical map");
        TORCH_CHECK(!restoreReplicasInKernel, "restore_replicas_in_kernel requires physical_map and balance_offset");
    }
    if (restoreReplicasInKernel) {
        TORCH_CHECK(homeExperts > 0 && homeExperts < expertPerRank,
                    "restore_replicas_in_kernel requires replica capacity");
        tiling.restoreReplicasInKernel = static_cast<uint32_t>(expertPerRank - homeExperts);
    }
    if (peerHomeWeights.has_value()) {
        CheckTensor(*peerHomeWeights, 2, "peer_home_weights");
        TORCH_CHECK(peerHomeWeights->device() == gradY.device() &&
                        peerHomeWeights->scalar_type() == torch::kInt64 && peerHomeWeights->size(0) == 2 &&
                        peerHomeWeights->size(1) == static_cast<int64_t>(MegaMoeBalance::kMaxWorld),
                    "peer_home_weights must be int64 [2, kMaxWorld] on the backward device");
        tiling.peerHomeWeights = reinterpret_cast<uint64_t>(peerHomeWeights->data_ptr());
        c10_npu::NPUCachingAllocator::recordStream(peerHomeWeights->storage().data_ptr(),
                                                   c10_npu::getCurrentNPUStream());
    }
    const MegaMoeBF16Impl::DispatchOutputLayout dispatchOutputLayout(k, maxRecvTokens, topkWeightBytes);
    BindHomeWeights(tiling, homeWeights, weight1, weight2, compactReplicaWeights);
    SharedBF16Launch local(shared, gradY, swigluLimit, true, recomputeShared);
    tiling.shared = local.args;
    const torch::Tensor sourceX = sourceReplay ? dispatchOutput : torch::Tensor();
    if (sourceReplay) {
        TORCH_CHECK(sourceX.scalar_type() == torch::kBFloat16 && sourceX.device() == gradY.device() &&
                        sourceX.sizes() == gradY.sizes(), "source X must match grad_y's BF16 shape and device");
        tiling.replaySourceX = reinterpret_cast<uint64_t>(sourceX.data_ptr());
        dispatchOutput = torch::empty({static_cast<int64_t>(dispatchOutputLayout.totalBytes)},
                                      gradY.options().dtype(torch::kUInt8));
        c10_npu::NPUCachingAllocator::recordStream(sourceX.storage().data_ptr(), c10_npu::getCurrentNPUStream());
    } else {
        TORCH_CHECK(dispatchOutput.scalar_type() == torch::kUInt8 &&
                        static_cast<uint64_t>(dispatchOutput.numel()) >= dispatchOutputLayout.totalBytes,
                    "dispatch_output must be UInt8 with at least ", dispatchOutputLayout.totalBytes, " bytes");
    }

    using SwigluUb = MegaMoeBF16Impl::BackwardSwigluUbLayout;
    const std::size_t ubRestoreBytes = AlignUp(static_cast<std::size_t>(worldSize) * expertPerRank, 128ULL) * 4ULL;
    const std::size_t dispatchElements =
        AlignUp(static_cast<std::size_t>(tiling.dispatchRows) * static_cast<std::size_t>(k), 32ULL);
    const std::size_t ubP0ScratchBytes = 4ULL * dispatchElements +
                                         AlignUp(2ULL * static_cast<std::size_t>(k) * sizeof(uint16_t), 32ULL) +
                                         ubRestoreBytes;
    const std::size_t ubUnpermuteBytes = 3ULL * AlignUp(6ULL * static_cast<std::size_t>(k), 32ULL);
    const std::size_t dpPartialTiles = MegaMoeBF16Impl::BackwardTopkPartialCount(tiling.savedGateUpMode, n / 2);
    const std::size_t alignedDpPartialTiles = AlignUp(dpPartialTiles * sizeof(float), 32ULL) / sizeof(float);
    TORCH_CHECK((alignedDpPartialTiles + kA5Fp32PerVectorRegister - 1) * sizeof(float) <= kBackwardTopkPartialUbBytes,
                "MegaMoe BF16 backward n=", n, " exceeds the P6 partial-reduction UB capacity");
    const std::size_t ubTopkBytes =
        kBackwardTopkPartialUbBytes + AlignUp(1024ULL * topkWeightBytes, 32ULL) +
        AlignUp(static_cast<std::size_t>(worldSize) * expertPerRank * sizeof(int32_t), 32ULL);
    const std::size_t ubResetBytes = MegaMoeBF16Impl::ForwardDispatchUbLayout::kCountResetChunkBytes;
    // These phases own UB at different times. Include the post-P6 count
    // reset and the P6 route and prefix buffers in the UB budget.
    const uint32_t savedMode = tiling.savedGateUpMode;
    const std::size_t p1UbBytes =
        savedMode == MegaMoeBF16Impl::kSaveMxFp8 ? SwigluUb::kMxScratchEnd : SwigluUb::kWorkTileBytes;
    const std::size_t ubFootprint =
        std::max({p1UbBytes, ubP0ScratchBytes, ubUnpermuteBytes, ubTopkBytes, ubResetBytes});
    const uint64_t ubBudget = std::min<uint64_t>(platform_.ub, 248ULL * 1024ULL);
    TORCH_CHECK(ubFootprint <= ubBudget, "MegaMoe BF16 backward k=", k, " exceeds the UB budget (kernel needs ",
                ubFootprint, " bytes, have ", ubBudget, ")");
    tiling.doubleBufferDxUnpermute = ubUnpermuteBytes + AlignUp(k * sizeof(uint16_t), 32ULL) <= ubBudget;

    const auto savedStateLayout = MakeSavedStateLayout(tiling, k, n, maxRecvTokens);
    TORCH_CHECK(static_cast<std::size_t>(trainingSavedState.numel()) * trainingSavedState.element_size() >=
                    savedStateLayout.totalBytes,
                "MegaMoe BF16 training_saved_state is too small: need ", savedStateLayout.totalBytes, " bytes");
    const uint32_t splitExperts = MegaMoeBF16Impl::BackwardDispatchSplitExperts(tiling.savedGateUpMode, tiling.n / 2,
                                                                                static_cast<uint32_t>(expertPerRank));
    const MegaMoeBF16BackwardWorkspaceLayout backwardLayout(tiling, splitExperts, platform_.aic * 2);
    TORCH_CHECK(backwardLayout.controlOffset <= backwardLayout.totalBytes &&
                    backwardLayout.totalBytes <= static_cast<std::size_t>(std::numeric_limits<int64_t>::max()),
                "invalid MegaMoe BF16 backward workspace initialization range");
    // Match W8A8 FlexBal: only serialized FlexBal calls (physicalMap) persist
    // backward_workspace_ across invocations; non-FlexBal calls use a transient
    // arena so multi-stream callers remain isolated.
    torch::Tensor transientWorkspace;
    auto& arena = physicalMap ? backward_workspace_ : transientWorkspace;
    if (!arena.defined() || arena.device() != gradY.device() ||
        static_cast<std::size_t>(arena.numel()) < backwardLayout.totalBytes) {
        arena = torch::empty({static_cast<int64_t>(backwardLayout.totalBytes)},
                             gradY.options().dtype(torch::kUInt8));
        if (physicalMap) backward_workspace_stream_ = stream.unwrap();
    }
    if (physicalMap) {
        c10_npu::NPUCachingAllocator::recordStream(arena.storage().data_ptr(), stream);
    }
    torch::Tensor backwardWorkspace = arena;
    // Clear backward workspace control counters and local SHMEM window control
    // cooperatively inside the backward kernel entry (~2 us, zero extra host memset launches).
    tiling.bf16Switches |= kMegaMoeBf16ClearBwdControl;

    // P5 unpermutes and sums packed dX into every gradX token row; P6 writes
    // every TopK route once. The kernel overwrites every non-empty expert's
    // weight-gradient plane and clears only the experts whose effective row
    // count is zero, so none of these outputs needs a full pre-clear here.
    auto gradX = torch::empty({m, k}, gradY.options());
    auto gradTopkWeights = torch::empty_like(topkWeights);
    const auto dwDtype = fp32WeightGrad ? torch::kFloat32 : torch::kBFloat16;
    const int64_t gradExperts =
        physicalMap ? homeExperts : (compactReplicaWeights ? homeWeights[0].size(0) : expertPerRank);
    torch::Tensor gradWeight1, gradWeight2;
    if (weightGradOut.has_value() && !weightGradOut->empty()) {
        TORCH_CHECK(weightGradOut->size() == 2, "weight_grad_out must contain two tensors (dw1, dw2)");
        gradWeight1 = (*weightGradOut)[0];
        gradWeight2 = (*weightGradOut)[1];
        CheckTensor(gradWeight1, 3, "weight_grad_out[0]");
        CheckTensor(gradWeight2, 3, "weight_grad_out[1]");
        TORCH_CHECK(gradWeight1.device() == gradY.device() && gradWeight2.device() == gradY.device() &&
                        gradWeight1.scalar_type() == dwDtype &&
                        gradWeight2.scalar_type() == dwDtype &&
                        gradWeight1.sizes() == torch::IntArrayRef({gradExperts, weight1.size(1), weight1.size(2)}) &&
                        gradWeight2.sizes() == torch::IntArrayRef({gradExperts, weight2.size(1), weight2.size(2)}),
                    "weight_grad_out shapes, dtypes or device do not match BF16 backward gradients");
        c10_npu::NPUCachingAllocator::recordStream(gradWeight1.storage().data_ptr(), stream);
        c10_npu::NPUCachingAllocator::recordStream(gradWeight2.storage().data_ptr(), stream);
    } else {
        gradWeight1 = torch::empty({gradExperts, weight1.size(1), weight1.size(2)}, weight1.options().dtype(dwDtype));
        gradWeight2 = torch::empty({gradExperts, weight2.size(1), weight2.size(2)}, weight2.options().dtype(dwDtype));
    }

    auto ptr = [](const torch::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    auto* map = physicalMap ? ptr(*physicalMap) : nullptr;
    const uint32_t block_dim = platform_.aic;
    if (timer.defined()) {
        mega_moe_bf16_backward_timer_kernel_do(
            block_dim, stream.stream(), ptr(context), ptr(gradY), ptr(topkWeights), ptr(weight1), ptr(weight2),
            ptr(gradX), ptr(gradTopkWeights), ptr(gradWeight1), ptr(gradWeight2), ptr(trainingSavedState),
            ptr(dispatchOutput), ptr(backwardWorkspace), reinterpret_cast<const uint8_t*>(&tiling), ffts_addr_,
            splitExperts, ptr(timer), map, balanceOffset, homeExperts);
    } else {
        mega_moe_bf16_backward_kernel_do(block_dim, stream.stream(), ptr(context), ptr(gradY), ptr(topkWeights),
                                         ptr(weight1), ptr(weight2), ptr(gradX), ptr(gradTopkWeights), ptr(gradWeight1),
                                         ptr(gradWeight2), ptr(trainingSavedState), ptr(dispatchOutput),
                                         ptr(backwardWorkspace), reinterpret_cast<const uint8_t*>(&tiling), ffts_addr_,
                                         splitExperts, map, balanceOffset, homeExperts);
    }
    for (const auto* tensor : {&gradY, &topkWeights, &weight1, &weight2}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    if (stream.unwrap() != context_->origin_) {
        c10_npu::NPUCachingAllocator::recordStream(context.storage().data_ptr(), stream);
    }
    // Rebuilt dispatch and hook-restored storage can belong to a different stream.
    RecordIfForeign(trainingSavedState);
    RecordIfForeign(dispatchOutput);
    if (physicalMap) RecordIfForeign(*physicalMap);
    return {gradX, gradTopkWeights, gradWeight1, gradWeight2, timer};
}

}  // namespace deepep::megamoe::bf16
