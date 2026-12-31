// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

#include "plan.hpp"
#include "bench_launch_barrier.hpp"
#include "shared_w8a8.hpp"
#include "w8a8_udma_policy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <ATen/MemoryOverlap.h>
#include "kernel_launch.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_peermem.hpp"
#include "kernels/mega_moe/timer/ascend_timer.hpp"

namespace deepep::megamoe {

static int64_t W8ForwardReadyBytes(const MegaMoeTilingData& t)
{
    return (CeilDiv<int64_t>(t.maxOutputSize, 256) + t.moeExpertPerRank) * 64;
}

static int64_t W8ForwardStagingBytes(const MegaMoeTilingData& t)
{
    int64_t dispatchScratch = 0;
#ifdef DEEPEP_MEGAMOE_UDMA
    if (t.udmaStages & MegaMoeTransport::ForwardDispatch) {
        const int64_t wire = AlignUp(int64_t{2} * t.h, int64_t{512}) + AlignUp(int64_t{4} * t.topK, int64_t{512}) + 512;
        dispatchScratch = int64_t{t.aicNum} * t.dispatchBufferConfig.bufferCount * wire;
        if (MegaMoeTransport::UseTunedDispatchWindow(t)) {
            const int64_t recordBytes = t.bf16Dispatch
                ? MegaMoeImpl::Bf16DispatchLayout(t.h, t.topK).wireBytes
                : MegaMoeImpl::CalcQuantTokenScaleBytes(t.h, 1, t.topK, true);
            dispatchScratch = std::max(dispatchScratch,
                int64_t{t.aicNum} * MegaMoeTransport::TunedDispatchWindowRows(t) * recordBytes);
        }
    }
#endif
    return W8ForwardReadyBytes(t) + dispatchScratch;
}

torch::Tensor AllocateW8A8Timer(const torch::Tensor& like, uint32_t groups, int64_t rows, int64_t ffn, int64_t experts,
                                int64_t topk, bool fp32_topk, bool backward, bool recompute, int64_t sharedElements,
                                bool flexbal)
{
#ifndef DEEPEP_MEGAMOE_TIMER
    TORCH_CHECK(false, "Rebuild with DEEPEP_MEGAMOE_TIMER=ON before capturing training timers");
#endif
    using namespace MegaMoeTrainTimer;
    constexpr int64_t tile = 256;
    const int64_t h = like.size(1);
    TORCH_CHECK(groups > 0 && groups <= kMaxCoreGroups, "unsupported W8A8 Timer AIC count");
    const int64_t rowTiles = CeilDiv(rows, tile) + experts;
    const int64_t coreTiles = CeilDiv(rowTiles * CeilDiv(std::max(h, ffn), tile), int64_t{groups}) + experts;
    const int64_t dw1Tiles = experts * CeilDiv(CeilDiv(2 * ffn, tile) * CeilDiv(h, tile), int64_t{groups});
    // Each GMM1 tile produces up to two 128-row activation records. Wave and
    // expert boundaries can assign one additional tile to the same core.
    const int64_t activationTiles = CeilDiv(rowTiles * CeilDiv(ffn, tile), int64_t{groups}) + rowTiles;
    // A shared activation fragment records four 1024-element stripes per AIV0.
    const int64_t sharedTiles = CeilDiv(sharedElements, int64_t{4096} * groups);
    // A second peer span and an X replay can each add a record per expert.
    const int64_t dispatchTiles = recompute ? 0 : rowTiles + 2 * experts;
    // Each borrowed dW2 tile may split one dHp wait into two intervals.
    const int64_t dw2Tiles = recompute ? 0 : experts * CeilDiv(CeilDiv(ffn, tile) * CeilDiv(h, tile), int64_t{groups});
    const int64_t sharedBackwardTiles = sharedElements && backward
        ? 2 * CeilDiv(like.size(0), int64_t{MegaMoeImpl::kBf16SharedDownRows}) : 0;
    const int64_t bound = backward ? std::max({coreTiles + dw2Tiles + sharedBackwardTiles, dw1Tiles, dispatchTiles})
                                   : 2 * activationTiles + sharedTiles;
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    // Flag polls and dX peer retirement can outnumber cube tasks.
    const int64_t diagnosticBound = flexbal
        ? std::max<int64_t>(bound + 16, backward ? 4096 : 2048)
        : std::max<int64_t>(bound + 16, backward ? 768 : 64);
#else
    const int64_t diagnosticBound = bound + 16;
#endif
    const int64_t capacity = AlignUp(std::max(diagnosticBound, int64_t{64}), int64_t{64});
    TORCH_CHECK(capacity <= kMaxCapacity, "W8A8 Timer task capacity requires ", capacity,
                " records per type, limit ", kMaxCapacity);
    const Layout layout{static_cast<int>(groups * 3), static_cast<int>(capacity),
                        flexbal ? DYNAMIC_TYPE_COUNT : kUpstreamDynamicTypes};
    const int64_t elements = layout.Elements(!backward || !recompute);
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    const int64_t budgetMiB = flexbal ? 1536 : 512;
#else
    const int64_t budgetMiB = 640;
#endif
    const int64_t requiredBytes = elements * sizeof(int64_t);
    const int64_t limitBytes = budgetMiB * 1024 * 1024;
    TORCH_CHECK(requiredBytes <= limitBytes, "W8A8 Timer exceeds its per-phase budget (",
                backward ? "backward" : "forward", "): required ", requiredBytes, " bytes, limit ", limitBytes,
                " bytes, AIC groups ", groups, ", rows ", rows, ", records per type ", capacity);
    auto timer = torch::zeros({elements}, like.options().dtype(torch::kInt64));
    const std::vector<int64_t> header{kMagic,
                                      backward ? (recompute ? kVersion : kBackwardWaveVersion) : kForwardWaveVersion,
                                      groups * 3,
                                      capacity,
                                      backward,
                                      FIXED_TIMING_COUNT,
                                      layout.dynamicTypes,
                                      kMetadataWords,
                                      rows,
                                      like.size(0),
                                      h,
                                      ffn,
                                      experts,
                                      topk,
                                      fp32_topk,
                                      kProtocolFlags | (recompute ? 0 : 2)};
    timer.narrow(0, 0, kHeaderWords).copy_(torch::tensor(header, torch::kInt64));
    return timer;
}

// Keep routed saved tensors on their producer stream. FlexBal packs its
// optional offsets alongside the route records, never alongside counts.
static W8A8ForwardState PrepareW8A8Forward(
    MegaMoeTilingData& tiling, c10::Device device, const torch::Tensor& x, const torch::Tensor& ids,
    const torch::Tensor& p, const torch::Tensor& w1, const torch::Tensor& w2, const torch::Tensor& s1,
    const torch::Tensor& s2, const torch::Tensor& out, int64_t slots, double limit,
    const std::string& save_gate_up, bool save_dispatched_x, bool fp32_topk, bool dispatch_bf16,
    const StreamAllocations& inputs, const c10_npu::NPUStream& stream, bool replica)
{
    TORCH_CHECK(tiling.topkWeightsPrefetch == 1 && std::isfinite(limit) && limit >= 0 &&
                    limit <= std::numeric_limits<float>::max(),
                "Invalid W8A8 training plan or SwiGLU clamp");
    const int64_t m = tiling.bs, h = tiling.h, n = tiling.hiddenDim;
    const int64_t e = tiling.moeExpertPerRank, k = tiling.topK, capacity = tiling.maxOutputSize;
    constexpr auto fp8 = c10::ScalarType::Float8_e4m3fn;
    constexpr auto e8m0 = c10::ScalarType::Float8_e8m0fnu;
    CheckTensor(device, x, {m, h}, torch::kBFloat16, "x");
    CheckTensor(device, out, {m, h}, torch::kBFloat16, "out");
    CheckTensor(device, ids, {m, k}, torch::kInt32, "topk_idx");
    CheckTensor(device, p, {m, k}, fp32_topk ? torch::kFloat32 : torch::kBFloat16, "topk_weights");
    const bool rowMajor = CheckW8A8ForwardWeight(w1, s1, device, slots, h, n, "W1");
    TORCH_CHECK(CheckW8A8ForwardWeight(w2, s2, device, slots, n / 2, h, "W2") == rowMajor,
                "W1 and W2 must use the same W8A8 forward layout");
    for (const auto* input : {&x, &ids, &p, &w1, &w2, &s1, &s2}) {
        TORCH_CHECK(DisjointContiguous(out, *input), "W8A8 output must not overlap an input");
    }

    auto options = x.options();
    // Offsets and the route metadata have the same autograd lifetime. Keep
    // returned counts separate so holding counts cannot pin saved metadata.
    const int64_t routeColumns = MegaMoeImpl::META_INFO_SIZE;
    const int64_t offsetWords = replica ? AlignUp(e + 1, int64_t{128}) : 0;
    auto metadata = torch::empty({offsetWords + capacity * routeColumns}, options.dtype(torch::kInt32));
    const bool save_bf16 = save_gate_up == "bf16";
    const bool save_mx = save_gate_up == "mxfp8";
    TORCH_CHECK(save_bf16 || save_mx || save_gate_up == "none", "W8A8 save_gate_up must be none, bf16 or mxfp8");
    torch::Tensor gate_up;
    if (save_bf16) {
        gate_up = torch::empty({2, capacity, n / 2}, options.dtype(torch::kBFloat16));
    } else if (save_mx) {
        gate_up = torch::empty({(capacity + 31) / 32 * 32, n + n / 32 + (limit > 0 ? 3 * (n / 16) : 0)},
                               options.dtype(torch::kUInt8));
    }
    W8A8ForwardState saved{
        torch::empty({e}, options.dtype(torch::kInt32)),
        replica ? metadata.narrow(0, 0, e + 1) : torch::Tensor{},
        save_dispatched_x ? torch::empty({capacity, h}, options.dtype(dispatch_bf16 ? torch::kBFloat16 : fp8))
                          : torch::Tensor{},
        save_dispatched_x && !dispatch_bf16 ? torch::empty({capacity, h / 32}, options.dtype(e8m0)) : torch::Tensor{},
        metadata.narrow(0, offsetWords, capacity * routeColumns).view({capacity, routeColumns}),
        gate_up,
        torch::Tensor{}};
    tiling.w8a8RowMajorWeight = rowMajor;
    tiling.w8a8RowMajorWeightScale = rowMajor;
    if (replica) tiling.savedExpertOffsets = reinterpret_cast<uint64_t>(saved.offsets.data_ptr());
    tiling.bf16RouteWeight = !fp32_topk;
    tiling.saveGateUpBf16 = save_bf16;
    tiling.saveClipMasks = save_mx && limit > 0;
    tiling.clampLimit = limit > 0 ? static_cast<float>(limit) : std::numeric_limits<float>::max();
    // Saved planes, routes and counts are allocated on this launch stream.
    for (const auto* tensor : {&x, &ids, &out}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    for (const auto* tensor : {&p, &w1, &w2, &s1, &s2}) {
        inputs.RecordIfForeign(*tensor);
    }
    return saved;
}

}  // namespace deepep::megamoe
