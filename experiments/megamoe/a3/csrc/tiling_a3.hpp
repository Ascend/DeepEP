// Copyright (c) 2026, Lu Lu
// Host/Device shared tiling and symmetric SHMEM layout for Atlas A3 MegaMoE.

#pragma once

#include <cstdint>

namespace deepep::megamoe::a3 {

constexpr uint32_t kMaxEpRanks = 1024U;
constexpr uint32_t kMaxLocalExperts = 128U;
constexpr uint32_t kMaxSharedExperts = 8U;
constexpr uint32_t kMaxTopK = 32U;
constexpr uint64_t kAlign32 = 32ULL;
constexpr uint64_t kAlign64 = 64ULL;
constexpr uint64_t kAlign512 = 512ULL;
constexpr uint64_t kShmemPageAlign = 2ULL * 1024ULL * 1024ULL;
constexpr uint32_t kIntCacheLine = 16U;  // 16 * int32_t == 64B D-cache line.

enum class MmaMode : uint32_t {
    kBf16 = 0U,  // A16W16: BF16 activation x BF16 weight
    kW8A8 = 1U,  // A8W8-INT: per-token INT8 activation x per-channel INT8 weight
    kW4A8 = 2U,  // A8W4-INT: per-token INT8 (MSD 2xINT4) activation x per-channel INT4 weight + MSD bias
};

constexpr uint64_t AlignUp64(uint64_t value, uint64_t align)
{
    return (value + align - 1ULL) / align * align;
}

// Device-resident SHMEM peer address table populated once by Host via aclshmem_ptr(window, peer).
struct A3ShmemContext {
    uint32_t rankId;
    uint32_t worldSize;
    uint64_t windowBytes;
    uint64_t peerWindows[kMaxEpRanks];
};

// Metadata for one routed expert row on the receiving expert rank.
struct alignas(16) RoutedRowMeta {
    uint32_t srcRank;
    uint32_t srcToken;
    uint32_t kSlot;
    uint32_t reserved;
};

// Deterministic symmetric SHMEM window layout shared identically by every rank in the EP group.
struct A3WindowLayout {
    uint64_t deviceEpochOffset;    // [64B] persistent device-side monotonic launch counter (ACLGraph-safe)
    uint64_t syncPhase0Offset;     // [worldSize * 64B] phase-0 barrier (routes & source tokens published)
    uint64_t syncPhase1Offset;     // [worldSize * 64B] phase-1 barrier (combine expert outputs returned)
    uint64_t syncPhase2Offset;     // [worldSize * 64B] optional end barrier when sharing window via base=
    uint64_t routeCountOffset;     // [worldSize * alignedLocalExperts * 4B] per-(srcRank, localExpert) counts
    uint64_t routeSlotOffset;      // [localExperts * worldSize * maxTokens * 4B] encoded (tokenIdx << 8) | kSlot
    uint64_t sourcePayloadOffset;  // [maxTokens * sourceRowBytes] zero-redundancy source token storage
    uint64_t sourceScaleOffset;    // [maxTokens * 4B] per-token FP32 dequant scale (W8A8 / W4A8)
    uint64_t combineReturnOffset;  // [maxTokens * topK * hidden * 2B] BF16 per-(token, kSlot) return buffer
    uint64_t totalBytes;
    uint32_t alignedLocalExperts;
    uint32_t sourceRowBytes;

    static constexpr A3WindowLayout Compute(uint32_t worldSize, uint32_t localExperts, uint32_t maxTokens,
                                            uint32_t topK, uint32_t hidden, MmaMode mode)
    {
        A3WindowLayout l{};
        l.alignedLocalExperts = static_cast<uint32_t>(AlignUp64(localExperts, kIntCacheLine));
        l.sourceRowBytes = (mode == MmaMode::kBf16) ? (hidden * 2U) : hidden;

        uint64_t cursor = kAlign512;  // Keep offset 0 reserved for alignment/guard.
        l.deviceEpochOffset = cursor;
        cursor += kAlign512;

        l.syncPhase0Offset = cursor;
        cursor += AlignUp64(static_cast<uint64_t>(worldSize) * kAlign64, kAlign512);

        l.syncPhase1Offset = cursor;
        cursor += AlignUp64(static_cast<uint64_t>(worldSize) * kAlign64, kAlign512);

        l.syncPhase2Offset = cursor;
        cursor += AlignUp64(static_cast<uint64_t>(worldSize) * kAlign64, kAlign512);

        l.routeCountOffset = cursor;
        cursor += AlignUp64(static_cast<uint64_t>(worldSize) * l.alignedLocalExperts * sizeof(int32_t), kAlign512);

        l.routeSlotOffset = cursor;
        cursor += AlignUp64(static_cast<uint64_t>(localExperts) * worldSize * maxTokens * sizeof(int32_t), kAlign512);

        l.sourcePayloadOffset = cursor;
        cursor += AlignUp64(static_cast<uint64_t>(maxTokens) * l.sourceRowBytes, kAlign512);

        l.sourceScaleOffset = cursor;
        if (mode != MmaMode::kBf16) {
            cursor += AlignUp64(static_cast<uint64_t>(maxTokens) * sizeof(float), kAlign512);
        }

        l.combineReturnOffset = cursor;
        cursor += AlignUp64(static_cast<uint64_t>(maxTokens) * topK * hidden * sizeof(uint16_t), kAlign512);

        l.totalBytes = AlignUp64(cursor, kShmemPageAlign);
        return l;
    }
};

// Local NPU workspace layout for expert GEMMs, intermediate activations, and optional shared experts.
struct A3WorkspaceLayout {
    uint64_t expertOffsetsOffset;   // [(localExperts + 1) * 4B] prefix offsets of routed rows per local expert
    uint64_t combineMetaOffset;     // [maxRecvRows * sizeof(RoutedRowMeta)] return route per row
    uint64_t gmm1InOffset;          // BF16: [R, H]*2B | W8A8: [R, H]*1B | W4A8: [2R, H/2]*1B (== R*H bytes)
    uint64_t routedScaleOffset;     // [R * 4B] per-row FP32 input scale (W8A8 / W4A8)
    uint64_t gmm1OutOffset;         // BF16: [R, 2I]*4B (float) | W8A8: [R, 2I]*4B (i32) | W4A8: [2R, 2I]*4B (i32)
    uint64_t gmm2InOffset;          // BF16: [R, I]*2B | W8A8: [R, I]*1B | W4A8: [2R, I/2]*1B (== R*I bytes)
    uint64_t actScaleOffset;        // [R * 4B] per-row FP32 post-SwiGLU scale (W8A8 / W4A8)
    uint64_t gmm2OutOffset;         // BF16: [R, H]*2B | W8A8: [R, H]*4B (i32) | W4A8: [2R, H]*4B (i32)
    uint64_t sharedGmm1InOffset;    // [B, H] quantized shared expert input (W8A8 / W4A8 when S > 0)
    uint64_t sharedInScaleOffset;   // [B * 4B] per-token FP32 scale for shared experts
    uint64_t sharedGmm1OutOffset;   // [S, (2)B, 2I]*4B
    uint64_t sharedGmm2InOffset;    // [S, B, I]
    uint64_t sharedActScaleOffset;  // [S, B]*4B
    uint64_t sharedGmm2OutOffset;   // BF16: [S, B, H]*2B | W8A8: [S, B, H]*4B | W4A8: [S, 2B, H]*4B
    uint64_t totalBytes;

    static constexpr A3WorkspaceLayout Compute(uint64_t maxRecvRows, uint32_t batchTokens, uint32_t localExperts,
                                               uint32_t sharedExperts, uint32_t hidden, uint32_t intermediate,
                                               MmaMode mode)
    {
        A3WorkspaceLayout w{};
        const uint64_t twoI = 2ULL * intermediate;
        const uint64_t mFactor = (mode == MmaMode::kW4A8) ? 2ULL : 1ULL;
        const uint64_t inElemBytes = (mode == MmaMode::kBf16) ? 2ULL : 1ULL;
        const uint64_t gmm2OutElemBytes = (mode == MmaMode::kBf16) ? 2ULL : 4ULL;

        uint64_t cursor = 0ULL;
        w.expertOffsetsOffset = cursor;
        cursor += AlignUp64(static_cast<uint64_t>(localExperts + 1U) * sizeof(int32_t), kAlign512);

        w.combineMetaOffset = cursor;
        cursor += AlignUp64(maxRecvRows * sizeof(RoutedRowMeta), kAlign512);

        w.gmm1InOffset = cursor;
        cursor += AlignUp64(maxRecvRows * hidden * inElemBytes, kAlign512);

        w.routedScaleOffset = cursor;
        if (mode != MmaMode::kBf16) {
            cursor += AlignUp64(maxRecvRows * sizeof(float), kAlign512);
        }

        w.gmm1OutOffset = cursor;
        cursor += AlignUp64(mFactor * maxRecvRows * twoI * sizeof(int32_t), kAlign512);

        w.gmm2InOffset = cursor;
        cursor += AlignUp64(maxRecvRows * intermediate * inElemBytes, kAlign512);

        w.actScaleOffset = cursor;
        if (mode != MmaMode::kBf16) {
            cursor += AlignUp64(maxRecvRows * sizeof(float), kAlign512);
        }

        w.gmm2OutOffset = cursor;
        cursor += AlignUp64(mFactor * maxRecvRows * hidden * gmm2OutElemBytes, kAlign512);

        w.sharedGmm1InOffset = cursor;
        w.sharedInScaleOffset = cursor;
        w.sharedGmm1OutOffset = cursor;
        w.sharedGmm2InOffset = cursor;
        w.sharedActScaleOffset = cursor;
        w.sharedGmm2OutOffset = cursor;

        if (sharedExperts > 0U) {
            const uint64_t b = batchTokens;
            const uint64_t s = sharedExperts;
            if (mode != MmaMode::kBf16) {
                w.sharedGmm1InOffset = cursor;
                cursor += AlignUp64(b * hidden * inElemBytes, kAlign512);
                w.sharedInScaleOffset = cursor;
                cursor += AlignUp64(b * sizeof(float), kAlign512);
            }
            w.sharedGmm1OutOffset = cursor;
            cursor += AlignUp64(s * mFactor * b * twoI * sizeof(int32_t), kAlign512);

            w.sharedGmm2InOffset = cursor;
            cursor += AlignUp64(s * b * intermediate * inElemBytes, kAlign512);

            if (mode != MmaMode::kBf16) {
                w.sharedActScaleOffset = cursor;
                cursor += AlignUp64(s * b * sizeof(float), kAlign512);
            }
            w.sharedGmm2OutOffset = cursor;
            cursor += AlignUp64(s * mFactor * b * hidden * gmm2OutElemBytes, kAlign512);
        }

        w.totalBytes = AlignUp64(cursor + kAlign512, kAlign512);
        return w;
    }
};

struct A3MegaMoeTiling {
    uint32_t numTokens;          // Active batch size B on each rank (1 <= B <= maxTokens)
    uint32_t maxTokens;          // Pre-allocated capacity per rank
    uint32_t hidden;             // Hidden size H
    uint32_t intermediate;       // Post-SwiGLU intermediate size I (GMM1 output width is 2 * I)
    uint32_t topK;               // TopK per token
    uint32_t worldSize;          // EP group world size
    uint32_t localExperts;       // Routed experts per rank (L = num_experts / worldSize)
    uint32_t sharedExperts;      // Shared experts per rank (0..kMaxSharedExperts)
    uint32_t aicNum;             // Active AIC (Cube) cores
    uint32_t aivNum;             // Active AIV (Vector) cores (= 2 * aicNum)
    uint32_t mmaMode;            // MmaMode enum value
    uint32_t topkWeightIsBf16;   // 0: float32 topk_weights, 1: bfloat16 topk_weights
    uint32_t prequantizedInput;  // 0: x is BF16, 1: x is pre-quantized INT8 with FP32 x_scales [B]
    uint32_t transposeWeights;   // 0: canonical [E, N, K] (ColumnMajor B), 1: [E, K, N] (RowMajor B, BF16 only)
    uint32_t accumulateCounts;   // 0: write per-call expert counts, 1: add onto cumulative buffer
    uint32_t epoch;              // 0: device-side monotonic epoch (ACLGraph-safe), >0: explicit override
    float clampLimit;            // Positive SwiGLU clamp, or <= 0 / FLT_MAX when disabled
    uint32_t endBarrier;         // 1: run end-of-call barrier when sharing window across serial SymmBuffers
    uint64_t maxRecvRows;        // Maximum routed rows receivable by this rank
    A3WindowLayout window;
    A3WorkspaceLayout workspace;
};

}  // namespace deepep::megamoe::a3

// Host <-> Device launch entrypoint exported by libmegamoe_kernel.so.
extern "C" void mega_moe_a3_launch(uint32_t block_dim, void* stream, const uint8_t* context, const uint8_t* x,
                                   const uint8_t* x_scales, const uint8_t* topk_ids, const uint8_t* topk_weights,
                                   const uint8_t* weight1, const uint8_t* weight2, const uint8_t* weight_scales1,
                                   const uint8_t* weight_scales2, const uint8_t* bias1, const uint8_t* bias2,
                                   const uint8_t* shared_weight1, const uint8_t* shared_weight2,
                                   const uint8_t* shared_scales1, const uint8_t* shared_scales2,
                                   const uint8_t* shared_bias1, const uint8_t* shared_bias2, uint8_t* y,
                                   uint8_t* expert_token_nums, uint8_t* workspace,
                                   const deepep::megamoe::a3::A3MegaMoeTiling* tiling, uint64_t ffts_addr);
