// Copyright (c) 2026, Lu Lu
// Unified 6-stage fused MegaMoE pipeline for Atlas A3 (Ascend910_93 / dav-c220) over CANN SHMEM:
//   Stage 1 (AIV): Source token quantization & zero-redundancy SHMEM publish + route slot scatter
//                  -> Cross-rank SHMEM Barrier (Phase 0)
//   Stage 2 (AIV): Expert prefix scan + MTE gather of dispatched tokens into local workspace
//                  -> Local V->C flag (ID 4)
//   Stage 3 (AIC): CATLASS AtlasA2 Grouped GEMM1 (routed experts + optional shared experts)
//                  -> Local C->V flag (ID 5)
//   Stage 4 (AIV): Dequant + FP32 SwiGLU (+ re-quant / MSD split for W8A8 & W4A8)
//                  -> Local V->C flag (ID 6)
//   Stage 5 (AIC): CATLASS AtlasA2 Grouped GEMM2 (routed experts + optional shared experts)
//                  -> Local C->V flag (ID 7)
//   Stage 6 (AIV): Dequant & MTE writeback to source ranks' SHMEM combine slots
//                  -> Cross-rank SHMEM Barrier (Phase 1)
//                  -> FP32 TopK-weighted Combine + Shared Expert accumulation -> BF16 output y[B, H]

#pragma once

#include "kernel_operator.h"
#include "catlass_gmm_a3.hpp"
#include "epilogue_a3.hpp"

namespace deepep::megamoe::a3::device {

// Hardware cross-core flags (0..7 are open to user mode-2 AIC<->AIV sync; 8/9/10/14 reserved by barriers).
constexpr uint16_t kFlagV2CGmm1 = 4U;
constexpr uint16_t kFlagC2VSwiglu = 5U;
constexpr uint16_t kFlagV2CGmm2 = 6U;
constexpr uint16_t kFlagC2VCombine = 7U;

template <MmaMode Mode>
class MegaMoeA3Op {
public:
    __aicore__ inline void Run(GM_ADDR contextGM, GM_ADDR xGM, GM_ADDR xScalesGM, GM_ADDR topkIdsGM,
                               GM_ADDR topkWeightsGM, GM_ADDR weight1GM, GM_ADDR weight2GM, GM_ADDR weightScales1GM,
                               GM_ADDR weightScales2GM, GM_ADDR bias1GM, GM_ADDR bias2GM, GM_ADDR sharedWeight1GM,
                               GM_ADDR sharedWeight2GM, GM_ADDR sharedScales1GM, GM_ADDR sharedScales2GM,
                               GM_ADDR sharedBias1GM, GM_ADDR sharedBias2GM, GM_ADDR yGM, GM_ADDR expertTokenNumsGM,
                               GM_ADDR workspaceGM, const A3MegaMoeTiling& t)
    {
        if constexpr (g_coreType == AscendC::AIC) {
            RunAic(weight1GM, weight2GM, sharedWeight1GM, sharedWeight2GM, xGM, workspaceGM, t);
        } else {
            RunAiv(contextGM, xGM, xScalesGM, topkIdsGM, topkWeightsGM, weightScales1GM, weightScales2GM, bias1GM,
                   bias2GM, sharedScales1GM, sharedScales2GM, sharedBias1GM, sharedBias2GM, yGM, expertTokenNumsGM,
                   workspaceGM, t);
        }
    }

private:
    // Each expert has one slot per source token. If validation was skipped, ignore repeated
    // IDs consistently during dispatch and combine so we never write or read a missing slot.
    __aicore__ inline bool IsDuplicateRoute(const __gm__ int32_t* ids, uint32_t k, int32_t expert)
    {
        for (uint32_t prior = 0U; prior < k; ++prior) {
            if (ids[prior] == expert) {
                return true;
            }
        }
        return false;
    }

    __aicore__ inline uint32_t AdvanceDeviceEpoch(const __gm__ A3ShmemContext* ctx, uint64_t offset, uint32_t aivIdx)
    {
        if (aivIdx != 0U) {
            return 0U;
        }
        auto* slot = reinterpret_cast<__gm__ uint32_t*>(ctx->peerWindows[ctx->rankId] + offset);
        InvalidateSingleCacheLine(slot);
        const uint32_t next = *reinterpret_cast<__gm__ volatile uint32_t*>(slot) + 1U;
        const uint32_t epoch = (next == 0U) ? 1U : next;
        *slot = epoch;
        InvalidateSingleCacheLine(slot);
        return epoch;
    }

    __aicore__ inline void CrossRankBarrier(const __gm__ A3ShmemContext* ctx, uint64_t syncOffset, uint32_t epoch,
                                            uint32_t aivIdx)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        if (aivIdx == 0U) {
            const uint32_t myRank = ctx->rankId;
            const uint32_t world = ctx->worldSize;
            const int32_t targetVal = static_cast<int32_t>(epoch);

            // Publish arrival into every peer's symmetric window slot for myRank.
            for (uint32_t peer = 0U; peer < world; ++peer) {
                auto* remoteSlot = reinterpret_cast<__gm__ int32_t*>(ctx->peerWindows[peer] + syncOffset +
                                                                     static_cast<uint64_t>(myRank) * kAlign64);
                *remoteSlot = targetVal;
                InvalidateSingleCacheLine(remoteSlot);
            }

            // Wait until every peer has published epoch into our local window.
            const uint64_t localBase = ctx->peerWindows[myRank] + syncOffset;
            for (uint32_t peer = 0U; peer < world; ++peer) {
                auto* localSlot = reinterpret_cast<__gm__ int32_t*>(localBase + static_cast<uint64_t>(peer) * kAlign64);
                do {
                    InvalidateSingleCacheLine(localSlot);
                } while (*reinterpret_cast<__gm__ volatile int32_t*>(localSlot) != targetVal);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
    }

    __aicore__ inline void RunAic(GM_ADDR weight1GM, GM_ADDR weight2GM, GM_ADDR sharedWeight1GM,
                                  GM_ADDR sharedWeight2GM, GM_ADDR xGM, GM_ADDR workspaceGM, const A3MegaMoeTiling& t)
    {
        using Traits = GemmTraits<Mode>;
        using ElementGmm1Out = typename Traits::ElementGmm1Out;
        using ElementGmm2Out = typename Traits::ElementGmm2Out;

        const uint32_t aicIdx = AscendC::GetBlockIdx();
        const uint32_t aicNum = t.aicNum;
        const uint32_t twoI = 2U * t.intermediate;
        const auto* expertOffsets =
            reinterpret_cast<const __gm__ int32_t*>(workspaceGM + t.workspace.expertOffsetsOffset);

        Catlass::Arch::Resource<Catlass::Arch::AtlasA2> resource;

        // Wait for Stage 2 (AIV token gather & expertOffsets ready).
        AscendC::CrossCoreWaitFlag<0x2>(kFlagV2CGmm1);
        for (uint32_t le = 0U; le <= t.localExperts; le += kIntCacheLine) {
            InvalidateSingleCacheLine(const_cast<__gm__ int32_t*>(expertOffsets + le));
        }

        // Stage 3: Routed GMM1 + Optional Shared Expert GMM1.
        {
            if (t.transposeWeights != 0U) {
                RunGroupedGemmOnAic<Mode, ElementGmm1Out, Catlass::layout::RowMajor>(
                    resource, workspaceGM + t.workspace.gmm1InOffset, weight1GM,
                    workspaceGM + t.workspace.gmm1OutOffset, expertOffsets, t.localExperts, 0U, twoI, t.hidden, aicIdx,
                    aicNum);
            } else {
                RunGroupedGemmOnAic<Mode, ElementGmm1Out, Catlass::layout::ColumnMajor>(
                    resource, workspaceGM + t.workspace.gmm1InOffset, weight1GM,
                    workspaceGM + t.workspace.gmm1OutOffset, expertOffsets, t.localExperts, 0U, twoI, t.hidden, aicIdx,
                    aicNum);
            }
            if (t.sharedExperts > 0U && sharedWeight1GM != nullptr) {
                GM_ADDR sharedIn = (Mode == MmaMode::kBf16) ? xGM : (workspaceGM + t.workspace.sharedGmm1InOffset);
                for (uint32_t s = 0U; s < t.sharedExperts; ++s) {
                    const uint64_t wBytes =
                        (Mode == MmaMode::kBf16)
                            ? (static_cast<uint64_t>(twoI) * t.hidden * sizeof(bfloat16_t))
                            : ((Mode == MmaMode::kW8A8) ? (static_cast<uint64_t>(twoI) * t.hidden)
                                                        : (static_cast<uint64_t>(twoI) * t.hidden / 2ULL));
                    const uint64_t outRows = (Mode == MmaMode::kW4A8) ? (2ULL * t.numTokens) : t.numTokens;
                    const uint64_t outBytes = outRows * twoI * sizeof(ElementGmm1Out);
                    if (t.transposeWeights != 0U) {
                        RunGroupedGemmOnAic<Mode, ElementGmm1Out, Catlass::layout::RowMajor>(
                            resource, sharedIn, sharedWeight1GM + s * wBytes,
                            workspaceGM + t.workspace.sharedGmm1OutOffset + s * outBytes, nullptr, 1U, t.numTokens,
                            twoI, t.hidden, aicIdx, aicNum);
                    } else {
                        RunGroupedGemmOnAic<Mode, ElementGmm1Out, Catlass::layout::ColumnMajor>(
                            resource, sharedIn, sharedWeight1GM + s * wBytes,
                            workspaceGM + t.workspace.sharedGmm1OutOffset + s * outBytes, nullptr, 1U, t.numTokens,
                            twoI, t.hidden, aicIdx, aicNum);
                    }
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagC2VSwiglu);

        // Wait for Stage 4 (AIV SwiGLU & intermediate quantization ready).
        AscendC::CrossCoreWaitFlag<0x2>(kFlagV2CGmm2);

        // Stage 5: Routed GMM2 + Optional Shared Expert GMM2.
        {
            if (t.transposeWeights != 0U) {
                RunGroupedGemmOnAic<Mode, ElementGmm2Out, Catlass::layout::RowMajor>(
                    resource, workspaceGM + t.workspace.gmm2InOffset, weight2GM,
                    workspaceGM + t.workspace.gmm2OutOffset, expertOffsets, t.localExperts, 0U, t.hidden,
                    t.intermediate, aicIdx, aicNum);
            } else {
                RunGroupedGemmOnAic<Mode, ElementGmm2Out, Catlass::layout::ColumnMajor>(
                    resource, workspaceGM + t.workspace.gmm2InOffset, weight2GM,
                    workspaceGM + t.workspace.gmm2OutOffset, expertOffsets, t.localExperts, 0U, t.hidden,
                    t.intermediate, aicIdx, aicNum);
            }
            if (t.sharedExperts > 0U && sharedWeight2GM != nullptr) {
                if (t.transposeWeights != 0U) {
                    RunGroupedGemmOnAic<Mode, ElementGmm2Out, Catlass::layout::RowMajor>(
                        resource, workspaceGM + t.workspace.sharedGmm2InOffset, sharedWeight2GM,
                        workspaceGM + t.workspace.sharedGmm2OutOffset, nullptr, t.sharedExperts, t.numTokens, t.hidden,
                        t.intermediate, aicIdx, aicNum);
                } else {
                    RunGroupedGemmOnAic<Mode, ElementGmm2Out, Catlass::layout::ColumnMajor>(
                        resource, workspaceGM + t.workspace.sharedGmm2InOffset, sharedWeight2GM,
                        workspaceGM + t.workspace.sharedGmm2OutOffset, nullptr, t.sharedExperts, t.numTokens, t.hidden,
                        t.intermediate, aicIdx, aicNum);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(kFlagC2VCombine);
    }

    __aicore__ inline void Stage1PrepareSourceAndPublishRoutes(AivUbScratch& ub, const __gm__ A3ShmemContext* ctx,
                                                               GM_ADDR xGM, GM_ADDR xScalesGM, GM_ADDR topkIdsGM,
                                                               GM_ADDR workspaceGM, const A3MegaMoeTiling& t,
                                                               uint32_t aivIdx)
    {
        const uint32_t myRank = ctx->rankId;
        const uint64_t localWin = ctx->peerWindows[myRank];
        const uint32_t B = t.numTokens;
        const uint32_t H = t.hidden;
        const uint32_t K = t.topK;

        // 1a. Publish source tokens (quantized once per token) into local SHMEM window (+ shared workspace if S > 0).
        for (uint32_t tok = aivIdx; tok < B; tok += t.aivNum) {
            if constexpr (Mode == MmaMode::kBf16) {
                AscendC::GlobalTensor<bfloat16_t> gmSrc;
                AscendC::GlobalTensor<bfloat16_t> gmWin;
                gmSrc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(xGM) + static_cast<uint64_t>(tok) * H);
                gmWin.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(localWin + t.window.sourcePayloadOffset) +
                                      static_cast<uint64_t>(tok) * H);
                auto buf = ub.bf16Buf0.Get<bfloat16_t>();
                for (uint32_t c = 0U; c < H; c += kColChunk) {
                    const uint32_t len = (c + kColChunk <= H) ? kColChunk : (H - c);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(buf, gmSrc[c], len);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(gmWin[c], buf, len);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            } else {
                auto* winPayload = reinterpret_cast<__gm__ int8_t*>(localWin + t.window.sourcePayloadOffset) +
                                   static_cast<uint64_t>(tok) * H;
                auto* winScale = reinterpret_cast<__gm__ float*>(localWin + t.window.sourceScaleOffset) + tok;
                if (t.prequantizedInput != 0U) {
                    AscendC::GlobalTensor<int8_t> gmSrc;
                    AscendC::GlobalTensor<int8_t> gmDst;
                    gmSrc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(xGM) + static_cast<uint64_t>(tok) * H);
                    gmDst.SetGlobalBuffer(winPayload);
                    auto i8Buf = ub.i8Buf0.Get<int8_t>();
                    for (uint32_t c = 0U; c < H; c += kColChunk) {
                        const uint32_t len = (c + kColChunk <= H) ? kColChunk : (H - c);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopy(i8Buf, gmSrc[c], len);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopy(gmDst[c], i8Buf, len);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    const float sc = LoadScalarFloatFromGm(reinterpret_cast<__gm__ const float*>(xScalesGM) + tok);
                    StoreScalarFloatToGm(ub, winScale, sc);
                } else {
                    const auto* srcRow =
                        reinterpret_cast<__gm__ const bfloat16_t*>(xGM) + static_cast<uint64_t>(tok) * H;
                    QuantizeBf16GmRow<false>(ub, srcRow, winPayload, winScale, H);
                }
                // If shared experts are active, populate local sharedGmm1In & sharedInScale.
                if (t.sharedExperts > 0U) {
                    const float sc = LoadScalarFloatFromGm(winScale);
                    StoreScalarFloatToGm(
                        ub, reinterpret_cast<__gm__ float*>(workspaceGM + t.workspace.sharedInScaleOffset) + tok, sc);
                    if constexpr (Mode == MmaMode::kW4A8) {
                        auto* sharedMsd =
                            reinterpret_cast<__gm__ int8_t*>(workspaceGM + t.workspace.sharedGmm1InOffset) +
                            static_cast<uint64_t>(tok) * H;
                        ConvertInt8GmRowToMsdInt4(ub, winPayload, sharedMsd, H);
                    } else {
                        AscendC::GlobalTensor<int8_t> gmSrc;
                        AscendC::GlobalTensor<int8_t> gmDst;
                        gmSrc.SetGlobalBuffer(winPayload);
                        gmDst.SetGlobalBuffer(
                            reinterpret_cast<__gm__ int8_t*>(workspaceGM + t.workspace.sharedGmm1InOffset) +
                            static_cast<uint64_t>(tok) * H);
                        auto i8Buf = ub.i8Buf0.Get<int8_t>();
                        for (uint32_t c = 0U; c < H; c += kColChunk) {
                            const uint32_t len = (c + kColChunk <= H) ? kColChunk : (H - c);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopy(i8Buf, gmSrc[c], len);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopy(gmDst[c], i8Buf, len);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    }
                }
            }
        }

        // 1b. Partition global experts [0, worldSize * localExperts) across AIVs and scatter route slots + counts.
        // Invalidate each AIV's private scalar D-cache for topkIds so in-place reused SymmBuffer.topk_idx is fresh.
        const uint32_t totalExperts = t.worldSize * t.localExperts;
        const uint32_t totalRoutes = B * K;
        const auto* topkIds = reinterpret_cast<__gm__ const int32_t*>(topkIdsGM);
        for (uint32_t idx = 0U; idx < totalRoutes; idx += kIntCacheLine) {
            InvalidateSingleCacheLine(const_cast<__gm__ int32_t*>(topkIds + idx));
        }
        // A contiguous tensor slice may start partway through a cache line.
        InvalidateSingleCacheLine(const_cast<__gm__ int32_t*>(topkIds + totalRoutes - 1U));
        auto outSlots = ub.routeOutBuf.Get<int32_t>();

        for (uint32_t globalE = aivIdx; globalE < totalExperts; globalE += t.aivNum) {
            const uint32_t dstRank = globalE / t.localExperts;
            const uint32_t localE = globalE % t.localExperts;
            const uint64_t dstWin = ctx->peerWindows[dstRank];
            const uint64_t dstSlotBase =
                dstWin + t.window.routeSlotOffset +
                (static_cast<uint64_t>(localE) * t.worldSize + myRank) * t.maxTokens * sizeof(int32_t);

            uint32_t written = 0U;
            uint32_t staged = 0U;
            for (uint32_t idx = 0U; idx < totalRoutes; ++idx) {
                if (topkIds[idx] == static_cast<int32_t>(globalE)) {
                    const uint32_t tok = idx / K;
                    const uint32_t kSlot = idx % K;
                    if (IsDuplicateRoute(topkIds + tok * K, kSlot, static_cast<int32_t>(globalE))) {
                        continue;
                    }
                    outSlots.SetValue(staged++, static_cast<int32_t>((tok << 8U) | (kSlot & 0xFFU)));
                    if (staged == kRouteScanChunk) {
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::GlobalTensor<int32_t> gmSlot;
                        gmSlot.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(dstSlotBase) + written);
                        AscendC::DataCopyPad(gmSlot, outSlots,
                                             {1U, static_cast<uint32_t>(staged * sizeof(int32_t)), 0U, 0U, 0U});
                        AscendC::PipeBarrier<PIPE_ALL>();
                        written += staged;
                        staged = 0U;
                    }
                }
            }
            if (staged > 0U) {
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::GlobalTensor<int32_t> gmSlot;
                gmSlot.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(dstSlotBase) + written);
                AscendC::DataCopyPad(gmSlot, outSlots,
                                     {1U, static_cast<uint32_t>(staged * sizeof(int32_t)), 0U, 0U, 0U});
                AscendC::PipeBarrier<PIPE_ALL>();
                written += staged;
            }

            // Always publish count (including 0) via MTE3 4-byte masked store to avoid scalar D-cache false sharing
            // when multiple AIVs concurrently publish adjacent localExperts for the same (myRank, dstRank).
            auto* dstCountPtr = reinterpret_cast<__gm__ int32_t*>(
                dstWin + t.window.routeCountOffset +
                (static_cast<uint64_t>(myRank) * t.window.alignedLocalExperts + localE) * sizeof(int32_t));
            StoreScalarInt32ToGm(ub, dstCountPtr, static_cast<int32_t>(written));
        }
    }

    __aicore__ inline uint32_t Stage2GatherDispatchedTokens(AivUbScratch& ub, const __gm__ A3ShmemContext* ctx,
                                                            GM_ADDR expertTokenNumsGM, GM_ADDR workspaceGM,
                                                            const A3MegaMoeTiling& t, uint32_t aivIdx)
    {
        const uint32_t myRank = ctx->rankId;
        const uint64_t localWin = ctx->peerWindows[myRank];
        const auto* routeCounts = reinterpret_cast<const __gm__ int32_t*>(localWin + t.window.routeCountOffset);
        auto* expertOffsets = reinterpret_cast<__gm__ int32_t*>(workspaceGM + t.workspace.expertOffsetsOffset);
        auto* outCounts = reinterpret_cast<__gm__ int32_t*>(expertTokenNumsGM);

        // Every AIV reads routeCounts[s, e] for ALL s in [0, worldSize), so every AIV must invalidate all
        // routeCount cache lines in its own private scalar D-cache before reading.
        for (uint32_t s = 0U; s < t.worldSize; ++s) {
            for (uint32_t le = 0U; le < t.window.alignedLocalExperts; le += kIntCacheLine) {
                InvalidateSingleCacheLine(const_cast<__gm__ int32_t*>(
                    routeCounts + static_cast<uint64_t>(s) * t.window.alignedLocalExperts + le));
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        if (aivIdx == 0U) {
            if (outCounts != nullptr && t.accumulateCounts != 0U) {
                for (uint32_t le = 0U; le < t.localExperts; le += kIntCacheLine) {
                    InvalidateSingleCacheLine(outCounts + le);
                }
                InvalidateSingleCacheLine(outCounts + t.localExperts - 1U);
            }
            int32_t prefix = 0;
            expertOffsets[0] = 0;
            for (uint32_t e = 0U; e < t.localExperts; ++e) {
                int32_t countE = 0;
                for (uint32_t s = 0U; s < t.worldSize; ++s) {
                    countE += routeCounts[static_cast<uint64_t>(s) * t.window.alignedLocalExperts + e];
                }
                if (outCounts != nullptr) {
                    outCounts[e] = (t.accumulateCounts != 0U) ? (outCounts[e] + countE) : countE;
                    InvalidateSingleCacheLine(outCounts + e);
                }
                prefix += countE;
                expertOffsets[e + 1U] = prefix;
            }
            for (uint32_t le = 0U; le <= t.localExperts; le += kIntCacheLine) {
                InvalidateSingleCacheLine(expertOffsets + le);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        for (uint32_t le = 0U; le <= t.localExperts; le += kIntCacheLine) {
            InvalidateSingleCacheLine(expertOffsets + le);
        }

        const uint32_t totalRecvRows = static_cast<uint32_t>(expertOffsets[t.localExperts]);
        if (totalRecvRows == 0U) {
            return 0U;
        }

        auto* combineMeta = reinterpret_cast<__gm__ RoutedRowMeta*>(workspaceGM + t.workspace.combineMetaOffset);
        const uint32_t H = t.hidden;

        // Gather each local expert's rows from remote SHMEM sourcePayload buffers.
        for (uint32_t e = 0U; e < t.localExperts; ++e) {
            const uint32_t eStart = static_cast<uint32_t>(expertOffsets[e]);
            const uint32_t eEnd = static_cast<uint32_t>(expertOffsets[e + 1U]);
            if (eStart == eEnd) {
                continue;
            }

            uint32_t srcCursor = eStart;
            for (uint32_t s = 0U; s < t.worldSize; ++s) {
                const uint32_t cnt =
                    static_cast<uint32_t>(routeCounts[static_cast<uint64_t>(s) * t.window.alignedLocalExperts + e]);
                if (cnt == 0U) {
                    continue;
                }
                const auto* slotArr = reinterpret_cast<const __gm__ int32_t*>(
                    localWin + t.window.routeSlotOffset +
                    (static_cast<uint64_t>(e) * t.worldSize + s) * t.maxTokens * sizeof(int32_t));
                const uint64_t peerWin = ctx->peerWindows[s];

                for (uint32_t i = aivIdx; i < cnt; i += t.aivNum) {
                    InvalidateSingleCacheLine(const_cast<__gm__ int32_t*>(slotArr + i));
                    const uint32_t encoded = static_cast<uint32_t>(slotArr[i]);
                    const uint32_t srcToken = encoded >> 8U;
                    const uint32_t kSlot = encoded & 0xFFU;
                    const uint32_t dstRow = srcCursor + i;

                    StoreRoutedRowMetaToGm(ub, combineMeta + dstRow, s, srcToken, kSlot);

                    if constexpr (Mode == MmaMode::kBf16) {
                        AscendC::GlobalTensor<bfloat16_t> gmPeer;
                        AscendC::GlobalTensor<bfloat16_t> gmLocal;
                        gmPeer.SetGlobalBuffer(
                            reinterpret_cast<__gm__ bfloat16_t*>(peerWin + t.window.sourcePayloadOffset) +
                            static_cast<uint64_t>(srcToken) * H);
                        gmLocal.SetGlobalBuffer(
                            reinterpret_cast<__gm__ bfloat16_t*>(workspaceGM + t.workspace.gmm1InOffset) +
                            static_cast<uint64_t>(dstRow) * H);
                        auto buf = ub.bf16Buf0.Get<bfloat16_t>();
                        for (uint32_t c = 0U; c < H; c += kColChunk) {
                            const uint32_t len = (c + kColChunk <= H) ? kColChunk : (H - c);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopy(buf, gmPeer[c], len);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopy(gmLocal[c], buf, len);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    } else {
                        const auto* peerTokenPtr =
                            reinterpret_cast<__gm__ const int8_t*>(peerWin + t.window.sourcePayloadOffset) +
                            static_cast<uint64_t>(srcToken) * H;
                        const float sc = LoadScalarFloatFromGm(
                            reinterpret_cast<__gm__ const float*>(peerWin + t.window.sourceScaleOffset) + srcToken);
                        StoreScalarFloatToGm(
                            ub, reinterpret_cast<__gm__ float*>(workspaceGM + t.workspace.routedScaleOffset) + dstRow,
                            sc);

                        if constexpr (Mode == MmaMode::kW4A8) {
                            auto* dstMsd = reinterpret_cast<__gm__ int8_t*>(workspaceGM + t.workspace.gmm1InOffset) +
                                           static_cast<uint64_t>(dstRow) * H;
                            ConvertInt8GmRowToMsdInt4(ub, peerTokenPtr, dstMsd, H);
                        } else {
                            AscendC::GlobalTensor<int8_t> gmPeer;
                            AscendC::GlobalTensor<int8_t> gmLocal;
                            gmPeer.SetGlobalBuffer(const_cast<__gm__ int8_t*>(peerTokenPtr));
                            gmLocal.SetGlobalBuffer(
                                reinterpret_cast<__gm__ int8_t*>(workspaceGM + t.workspace.gmm1InOffset) +
                                static_cast<uint64_t>(dstRow) * H);
                            auto i8Buf = ub.i8Buf0.Get<int8_t>();
                            for (uint32_t c = 0U; c < H; c += kColChunk) {
                                const uint32_t len = (c + kColChunk <= H) ? kColChunk : (H - c);
                                AscendC::PipeBarrier<PIPE_ALL>();
                                AscendC::DataCopy(i8Buf, gmPeer[c], len);
                                AscendC::PipeBarrier<PIPE_ALL>();
                                AscendC::DataCopy(gmLocal[c], i8Buf, len);
                                AscendC::PipeBarrier<PIPE_ALL>();
                            }
                        }
                    }
                }
                srcCursor += cnt;
            }
        }
        return totalRecvRows;
    }

    __aicore__ inline void Stage4SwigluAndQuant(AivUbScratch& ub, GM_ADDR weightScales1GM, GM_ADDR bias1GM,
                                                GM_ADDR sharedScales1GM, GM_ADDR sharedBias1GM, GM_ADDR workspaceGM,
                                                const A3MegaMoeTiling& t, uint32_t totalRecvRows, uint32_t aivIdx)
    {
        const auto* expertOffsets =
            reinterpret_cast<const __gm__ int32_t*>(workspaceGM + t.workspace.expertOffsetsOffset);
        const uint32_t I = t.intermediate;
        const uint32_t twoI = 2U * I;
        constexpr uint64_t kRowMul = (Mode == MmaMode::kW4A8) ? 2ULL : 1ULL;
        constexpr uint64_t kInElemBytes = (Mode == MmaMode::kBf16) ? 2ULL : 1ULL;

        // Routed experts SwiGLU.
        for (uint32_t e = 0U; e < t.localExperts; ++e) {
            const uint32_t eStart = static_cast<uint32_t>(expertOffsets[e]);
            const uint32_t eEnd = static_cast<uint32_t>(expertOffsets[e + 1U]);
            const auto* w1Scale =
                (weightScales1GM != nullptr)
                    ? (reinterpret_cast<__gm__ const float*>(weightScales1GM) + static_cast<uint64_t>(e) * twoI)
                    : nullptr;
            const auto* w1Bias =
                (bias1GM != nullptr)
                    ? (reinterpret_cast<__gm__ const float*>(bias1GM) + static_cast<uint64_t>(e) * twoI)
                    : nullptr;

            for (uint32_t r = eStart + aivIdx; r < eEnd; r += t.aivNum) {
                const float tokScale =
                    (Mode == MmaMode::kBf16)
                        ? 1.0F
                        : LoadScalarFloatFromGm(
                              reinterpret_cast<__gm__ const float*>(workspaceGM + t.workspace.routedScaleOffset) + r);
                GM_ADDR gmm1Row = workspaceGM + t.workspace.gmm1OutOffset +
                                  static_cast<uint64_t>(r) * kRowMul * twoI * sizeof(int32_t);
                GM_ADDR gmm2InRow =
                    workspaceGM + t.workspace.gmm2InOffset + static_cast<uint64_t>(r) * I * kInElemBytes;
                auto* actScalePtr =
                    (Mode == MmaMode::kBf16)
                        ? nullptr
                        : (reinterpret_cast<__gm__ float*>(workspaceGM + t.workspace.actScaleOffset) + r);
                RunSwigluRow<Mode>(ub, gmm1Row, gmm2InRow, actScalePtr, I, w1Scale, w1Bias, tokScale, t.clampLimit);
            }
        }

        // Optional shared experts SwiGLU.
        for (uint32_t s = 0U; s < t.sharedExperts; ++s) {
            const auto* sw1Scale =
                (sharedScales1GM != nullptr)
                    ? (reinterpret_cast<__gm__ const float*>(sharedScales1GM) + static_cast<uint64_t>(s) * twoI)
                    : nullptr;
            const auto* sw1Bias =
                (sharedBias1GM != nullptr)
                    ? (reinterpret_cast<__gm__ const float*>(sharedBias1GM) + static_cast<uint64_t>(s) * twoI)
                    : nullptr;
            for (uint32_t tok = aivIdx; tok < t.numTokens; tok += t.aivNum) {
                const uint64_t rowIdx = static_cast<uint64_t>(s) * t.numTokens + tok;
                const float tokScale = (Mode == MmaMode::kBf16)
                                           ? 1.0F
                                           : LoadScalarFloatFromGm(reinterpret_cast<__gm__ const float*>(
                                                                       workspaceGM + t.workspace.sharedInScaleOffset) +
                                                                   tok);
                GM_ADDR gmm1Row =
                    workspaceGM + t.workspace.sharedGmm1OutOffset + rowIdx * kRowMul * twoI * sizeof(int32_t);
                GM_ADDR gmm2InRow = workspaceGM + t.workspace.sharedGmm2InOffset + rowIdx * I * kInElemBytes;
                auto* actScalePtr =
                    (Mode == MmaMode::kBf16)
                        ? nullptr
                        : (reinterpret_cast<__gm__ float*>(workspaceGM + t.workspace.sharedActScaleOffset) + rowIdx);
                RunSwigluRow<Mode>(ub, gmm1Row, gmm2InRow, actScalePtr, I, sw1Scale, sw1Bias, tokScale, t.clampLimit);
            }
        }
        (void)totalRecvRows;
    }

    __aicore__ inline void Stage6CombineAndReduce(AivUbScratch& ub, const __gm__ A3ShmemContext* ctx, GM_ADDR topkIdsGM,
                                                  GM_ADDR topkWeightsGM, GM_ADDR weightScales2GM, GM_ADDR bias2GM,
                                                  GM_ADDR sharedScales2GM, GM_ADDR sharedBias2GM, GM_ADDR yGM,
                                                  GM_ADDR workspaceGM, const A3MegaMoeTiling& t, uint32_t totalRecvRows,
                                                  uint32_t aivIdx, uint32_t launchEpoch)
    {
        const auto* expertOffsets =
            reinterpret_cast<const __gm__ int32_t*>(workspaceGM + t.workspace.expertOffsetsOffset);
        const auto* combineMeta =
            reinterpret_cast<const __gm__ RoutedRowMeta*>(workspaceGM + t.workspace.combineMetaOffset);
        const uint32_t H = t.hidden;
        const uint32_t K = t.topK;
        constexpr uint64_t kRowMul = (Mode == MmaMode::kW4A8) ? 2ULL : 1ULL;
        constexpr uint64_t kOutElemBytes = (Mode == MmaMode::kBf16) ? 2ULL : 4ULL;

        // 6a. Dequantize routed GMM2 outputs and write back to source ranks' SHMEM combineReturn slots.
        if (totalRecvRows > 0U) {
            for (uint32_t e = 0U; e < t.localExperts; ++e) {
                const uint32_t eStart = static_cast<uint32_t>(expertOffsets[e]);
                const uint32_t eEnd = static_cast<uint32_t>(expertOffsets[e + 1U]);
                const auto* w2Scale =
                    (weightScales2GM != nullptr)
                        ? (reinterpret_cast<__gm__ const float*>(weightScales2GM) + static_cast<uint64_t>(e) * H)
                        : nullptr;
                const auto* w2Bias =
                    (bias2GM != nullptr)
                        ? (reinterpret_cast<__gm__ const float*>(bias2GM) + static_cast<uint64_t>(e) * H)
                        : nullptr;

                for (uint32_t r = eStart + aivIdx; r < eEnd; r += t.aivNum) {
                    InvalidateSingleCacheLine(const_cast<__gm__ RoutedRowMeta*>(combineMeta + r));
                    const RoutedRowMeta meta{
                        combineMeta[r].srcRank,
                        combineMeta[r].srcToken,
                        combineMeta[r].kSlot,
                        combineMeta[r].reserved,
                    };
                    auto* remoteReturn = reinterpret_cast<__gm__ bfloat16_t*>(
                        ctx->peerWindows[meta.srcRank] + t.window.combineReturnOffset +
                        (static_cast<uint64_t>(meta.srcToken) * K + meta.kSlot) * H * sizeof(bfloat16_t));
                    const float actScale =
                        (Mode == MmaMode::kBf16)
                            ? 1.0F
                            : LoadScalarFloatFromGm(
                                  reinterpret_cast<__gm__ const float*>(workspaceGM + t.workspace.actScaleOffset) + r);
                    GM_ADDR gmm2Row = workspaceGM + t.workspace.gmm2OutOffset +
                                      static_cast<uint64_t>(r) * kRowMul * H * kOutElemBytes;
                    WriteGmm2RowToBf16Gm<Mode>(ub, gmm2Row, remoteReturn, H, w2Scale, w2Bias, actScale);
                }
            }
        }

        // Synchronize across all ranks so every Combine slot has landed in local SHMEM.
        CrossRankBarrier(ctx, t.window.syncPhase1Offset, launchEpoch, aivIdx);

        // 6b. FP32 weighted reduction across valid TopK slots (+ shared experts) -> BF16 y[B, H].
        const uint32_t myRank = ctx->rankId;
        const uint64_t localCombineBase = ctx->peerWindows[myRank] + t.window.combineReturnOffset;
        const int32_t totalExperts = static_cast<int32_t>(t.worldSize * t.localExperts);
        const auto* topkIds = reinterpret_cast<__gm__ const int32_t*>(topkIdsGM);
        const auto* weightsFp32 = reinterpret_cast<__gm__ const float*>(topkWeightsGM);
        const auto* weightsBf16 = reinterpret_cast<__gm__ const uint16_t*>(topkWeightsGM);

        auto accFp32 = ub.fp32Buf0.Get<float>();
        auto slotFp32 = ub.fp32Buf1.Get<float>();
        auto slotBf16 = ub.bf16Buf0.Get<bfloat16_t>();
        auto outBf16 = ub.bf16Buf1.Get<bfloat16_t>();

        for (uint32_t tok = aivIdx; tok < t.numTokens; tok += t.aivNum) {
            const uint64_t tkBase = static_cast<uint64_t>(tok) * K;
            for (uint32_t k = 0U; k < K; ++k) {
                InvalidateSingleCacheLine(const_cast<__gm__ int32_t*>(topkIds + tkBase + k));
                if (t.topkWeightIsBf16 != 0U) {
                    InvalidateSingleCacheLine(const_cast<__gm__ uint16_t*>(weightsBf16 + tkBase + k));
                } else {
                    InvalidateSingleCacheLine(const_cast<__gm__ float*>(weightsFp32 + tkBase + k));
                }
            }
            AscendC::GlobalTensor<bfloat16_t> gmY;
            gmY.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(yGM) + static_cast<uint64_t>(tok) * H);

            for (uint32_t offset = 0U; offset < H; offset += kColChunk) {
                const uint32_t len = (offset + kColChunk <= H) ? kColChunk : (H - offset);
                const int32_t n = static_cast<int32_t>(len);
                AscendC::Duplicate(accFp32, 0.0F, n);
                AscendC::PipeBarrier<PIPE_V>();

                // Accumulate routed TopK slots in source slot order.
                for (uint32_t k = 0U; k < K; ++k) {
                    const uint64_t tk = static_cast<uint64_t>(tok) * K + k;
                    const int32_t eid = topkIds[tk];
                    if (eid < 0 || eid >= totalExperts || IsDuplicateRoute(topkIds + tkBase, k, eid)) {
                        continue;
                    }
                    float prob = 0.0F;
                    if (t.topkWeightIsBf16 != 0U) {
                        const uint32_t bits = static_cast<uint32_t>(weightsBf16[tk]) << 16U;
                        prob = *reinterpret_cast<const float*>(&bits);
                    } else {
                        prob = weightsFp32[tk];
                    }

                    AscendC::GlobalTensor<bfloat16_t> gmSlot;
                    gmSlot.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(localCombineBase) + tk * H);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(slotBf16, gmSlot[offset], len);
                    AscendC::PipeBarrier<PIPE_ALL>();

                    AscendC::Cast(slotFp32, slotBf16, AscendC::RoundMode::CAST_NONE, n);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(slotFp32, slotFp32, prob, n);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(accFp32, accFp32, slotFp32, n);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                // Add shared expert outputs (unweighted residual FFN sum, matching A5 MegaMoE contract).
                for (uint32_t s = 0U; s < t.sharedExperts; ++s) {
                    const uint64_t rowIdx = static_cast<uint64_t>(s) * t.numTokens + tok;
                    GM_ADDR sharedRow =
                        workspaceGM + t.workspace.sharedGmm2OutOffset + rowIdx * kRowMul * H * kOutElemBytes;
                    if constexpr (Mode == MmaMode::kBf16) {
                        AscendC::GlobalTensor<bfloat16_t> gmShared;
                        gmShared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sharedRow));
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopy(slotBf16, gmShared[offset], len);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(slotFp32, slotBf16, AscendC::RoundMode::CAST_NONE, n);
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        const auto* sw2Scale = (sharedScales2GM != nullptr)
                                                   ? (reinterpret_cast<__gm__ const float*>(sharedScales2GM) +
                                                      static_cast<uint64_t>(s) * H)
                                                   : nullptr;
                        const auto* sw2Bias =
                            (sharedBias2GM != nullptr)
                                ? (reinterpret_cast<__gm__ const float*>(sharedBias2GM) + static_cast<uint64_t>(s) * H)
                                : nullptr;
                        const float sActScale = LoadScalarFloatFromGm(
                            reinterpret_cast<__gm__ const float*>(workspaceGM + t.workspace.sharedActScaleOffset) +
                            rowIdx);
                        LoadGmm1BranchChunkFp32<Mode>(ub, slotFp32, sharedRow, offset, H, len, sw2Scale, sw2Bias,
                                                      sActScale);
                    }
                    AscendC::Add(accFp32, accFp32, slotFp32, n);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::Cast(outBf16, accFp32, AscendC::RoundMode::CAST_RINT, n);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(gmY[offset], outBf16, len);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        if (t.endBarrier != 0U) {
            CrossRankBarrier(ctx, t.window.syncPhase2Offset, launchEpoch, aivIdx);
        }
    }

    __aicore__ inline void RunAiv(GM_ADDR contextGM, GM_ADDR xGM, GM_ADDR xScalesGM, GM_ADDR topkIdsGM,
                                  GM_ADDR topkWeightsGM, GM_ADDR weightScales1GM, GM_ADDR weightScales2GM,
                                  GM_ADDR bias1GM, GM_ADDR bias2GM, GM_ADDR sharedScales1GM, GM_ADDR sharedScales2GM,
                                  GM_ADDR sharedBias1GM, GM_ADDR sharedBias2GM, GM_ADDR yGM, GM_ADDR expertTokenNumsGM,
                                  GM_ADDR workspaceGM, const A3MegaMoeTiling& t)
    {
        const uint32_t aivIdx = AscendC::GetBlockIdx();
        const auto* ctx = reinterpret_cast<const __gm__ A3ShmemContext*>(contextGM);
        const uint32_t launchEpoch =
            (t.epoch != 0U) ? t.epoch : AdvanceDeviceEpoch(ctx, t.window.deviceEpochOffset, aivIdx);

        AscendC::TPipe pipe;
        AivUbScratch ub;
        ub.Init(pipe);

        // Stage 1: Quantize local source tokens & scatter route metadata to target ranks' SHMEM windows.
        Stage1PrepareSourceAndPublishRoutes(ub, ctx, xGM, xScalesGM, topkIdsGM, workspaceGM, t, aivIdx);
        CrossRankBarrier(ctx, t.window.syncPhase0Offset, launchEpoch, aivIdx);

        // Stage 2: Gather dispatched rows into local workspace & notify AIC for GMM1.
        const uint32_t totalRecvRows = Stage2GatherDispatchedTokens(ub, ctx, expertTokenNumsGM, workspaceGM, t, aivIdx);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(kFlagV2CGmm1);

        // Wait for AIC GMM1 across ALL AIC cores (each AIV waits for its paired AIC, then SyncAll<true>() ensures
        // every AIC core has finished PIPE_FIX before any AIV reads gmm1Out), then run Stage 4 SwiGLU & notify AIC.
        AscendC::CrossCoreWaitFlag<0x2>(kFlagC2VSwiglu);
        AscendC::SyncAll<true>();
        Stage4SwigluAndQuant(ub, weightScales1GM, bias1GM, sharedScales1GM, sharedBias1GM, workspaceGM, t,
                             totalRecvRows, aivIdx);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(kFlagV2CGmm2);

        // Wait for AIC GMM2 across ALL AIC cores, then run Stage 6 Combine writeback, Phase-1 barrier & FP32 reduce.
        AscendC::CrossCoreWaitFlag<0x2>(kFlagC2VCombine);
        AscendC::SyncAll<true>();
        Stage6CombineAndReduce(ub, ctx, topkIdsGM, topkWeightsGM, weightScales2GM, bias2GM, sharedScales2GM,
                               sharedBias2GM, yGM, workspaceGM, t, totalRecvRows, aivIdx, launchEpoch);
    }
};

}  // namespace deepep::megamoe::a3::device
