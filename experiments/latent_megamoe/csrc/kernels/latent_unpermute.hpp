// Copyright (c) 2026, Lu Lu
#pragma once

// Included inside each MTE wave namespace after the common scratch and weight loaders.
// Both FIX tiles and the first shared input tile remain live below this
// region. The second shared input borrows the packed arena between calls.
constexpr uint32_t kReductionBase = Latent::kAux + Latent::kTileBytes;
constexpr uint32_t kReductionBytes = 136U * 1024;
constexpr uint32_t kWeightBytes = 64U * 16 * sizeof(float);
constexpr uint32_t kQuantBase = kReductionBase + kReductionBytes + kWeightBytes;
static_assert(kReductionBytes >= 2U * 16 * 2048 * sizeof(bfloat16_t) + 4U * 2048);
static_assert(kQuantBase + 4096U + 3U * 256 <= Latent::Arch::UB_SIZE);

// The striped consumer needs only MXFP8 data and E8M0 scales. Keep the
// BF16 RMSNorm rounding boundary in UB and publish directly to UpProj.
__aicore__ inline void StoreUpInput(LocalTensor<bfloat16_t> row, const ProjectionArgs& p, uint64_t token)
{
    const uint32_t width = p.latent;
    const uint32_t groups = width / 32;
    LocalTensor<uint8_t> q(TPosition::VECCALC, kQuantBase, 4096);
    LocalTensor<uint8_t> sf(TPosition::VECCALC, kQuantBase + 4096, 256);
    LocalTensor<uint16_t> exponents(TPosition::VECCALC, kQuantBase + 4352, 128);
    LocalTensor<uint16_t> inv(TPosition::VECCALC, kQuantBase + 4608, 128);
    GlobalTensor<uint8_t> data, scales;
    data.SetGlobalBuffer((GM_ADDR)p.quant);
    scales.SetGlobalBuffer((GM_ADDR)p.quantScale);
    PipeBarrier<PIPE_V>();
    MegaMoeImpl::Mxfp8::ComputeFp8Token<bfloat16_t, fp8_e4m3fn_t>(
        (__ubuf__ bfloat16_t*)row.GetPhyAddr(), (__ubuf__ uint16_t*)exponents.GetPhyAddr(),
        (__ubuf__ uint16_t*)sf.GetPhyAddr(), (__ubuf__ uint16_t*)inv.GetPhyAddr(), (__ubuf__ int8_t*)q.GetPhyAddr(),
        width, groups);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    DataCopy(data[token * width], q, width);
    DataCopyPad(scales[token * groups], sf, {1U, groups, 0U, 0U, 0U});
}

// A complete BF16 row must be available before applying RMSNorm.
// 仅复用host已经批准的dataRes/dataResFp32前缀，不侵占其后的top-k权重区。
// 同一token的top-k结果在GM连续，以一次2D搬运收集；两个槽分别由MTE3归还。
template <bool HasSharedOutput, bool Preweight, uint32_t Gmm1TileM, uint32_t Base = 0>
__aicore__ inline bool TryFusedTokenUnpermute(const MoeStageCommonConfig& common, const Params& params,
                                              TokenUnpermuteScratch& scratch,
                                              const MegaMoeUnpermuteBufferConfig& buffers, const WorkRange& range,
                                              const GlobalTensor<bfloat16_t>& input, GlobalTensor<bfloat16_t>& output)
{
    static_assert(Gmm1TileM > 0 && (Base == 0 || Base == kReductionBase), "Invalid reduction tile or UB offset");
    const uint32_t prefixBytes = (buffers.inputBufferCount + 1U) * (buffers.bf16SlotElementCount * sizeof(bfloat16_t) +
                                                                    buffers.fp32SlotElementCount * sizeof(float));
    constexpr uint32_t sharedRows = HasSharedOutput ? 1U : 0U;
    const uint32_t rowsPerToken = common.topK + sharedRows;
    uint32_t available = prefixBytes;
    const bool normalize = params.projection && params.projection->norm;
    // Two additional BF16 rows after the two input tiles, before TopK weights.
    if (normalize) {
        if (available <= 4U * common.tokenHiddenDim) return false;
        available -= 4U * common.tokenHiddenDim;
    }
    const uint32_t capacity = common.topK == 0U ? 0U : available / (2U * rowsPerToken * sizeof(bfloat16_t));
    uint32_t chunk = (capacity / 128U) * 128U;
    chunk = chunk < common.tokenHiddenDim ? chunk : common.tokenHiddenDim;
    // 非整向量尾部保留原实现；不能越界读GM或使用未初始化的BF16 lane。
    if (LatentRagged(params) || common.sharedExpertNum != sharedRows || common.tokenHiddenDim % 128U != 0U ||
        chunk == 0U || common.topK > 65535U) {
        return false;
    }
    const uint32_t slotElements = rowsPerToken * chunk;
    LocalTensor<bfloat16_t> packed(TPosition::VECCALC, Base, 2U * slotElements);
    LocalTensor<bfloat16_t> row(TPosition::VECCALC, Base + (normalize ? available : 0U), 2U * common.tokenHiddenDim);
    auto gamma = row[common.tokenHiddenDim];
    if (normalize) {
        Latent::LoadGamma(gamma, *params.projection);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    }
    GlobalTensor<bfloat16_t> sharedResult;
    uint32_t lastSharedGroup = ~uint32_t{0};
    if constexpr (HasSharedOutput) {
        sharedResult.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.sharedExpertResultPtr));
    }
    // Normalized output has its own row buffer. Return a packed input slot at
    // its last vector read instead of waiting for the unrelated output copy.
    if constexpr (Base != 0) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    } else {
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
    uint32_t sequence = 0U;
    for (uint32_t batch = 0; batch < range.count; batch += buffers.tokensPerBatch) {
        const uint32_t count = Min(static_cast<uint32_t>(buffers.tokensPerBatch), range.count - batch);
        if constexpr (!Preweight) LoadTokenUnpermuteWeights<float>(common, params, scratch, range.start, batch, count);
        for (uint32_t local = 0; local < count; ++local) {
            const uint64_t token = range.start + batch + local;
            if constexpr (HasSharedOutput) {
                const uint32_t group = token / Gmm1TileM;
                // 本核顺序处理连续 token，已就绪的组在本次 launch 内无需重复轮询。
                if (group != lastSharedGroup) {
                    WaitForSharedExpertResult<Gmm1TileM>(common, params, group, 0U);
                    lastSharedGroup = group;
                }
            }
            for (uint32_t channel = 0; channel < common.tokenHiddenDim; channel += chunk) {
                const uint32_t columns = Min(chunk, common.tokenHiddenDim - channel);
                const uint32_t slot = sequence++ % 2U;
                const auto event = static_cast<TEventID>(slot);
                auto tile = packed[slot * slotElements];
                if constexpr (Base != 0) {
                    WaitFlag<HardEvent::V_MTE2>(event);
                } else {
                    WaitFlag<HardEvent::MTE3_MTE2>(event);
                }
                DataCopyPad(
                    tile, input[token * common.topK * common.tokenHiddenDim + channel],
                    {static_cast<uint16_t>(common.topK), columns * 2U, (common.tokenHiddenDim - columns) * 2U, 0U, 0U},
                    {false, 0U, 0U, 0U});
                if constexpr (HasSharedOutput) {
                    // 共享行来自本地 workspace，追加到本次实际宽度的 TopK 紧凑行之后。
                    DataCopy(tile[common.topK * columns], sharedResult[token * common.tokenHiddenDim + channel],
                             columns);
                }
                SetFlag<HardEvent::MTE2_V>(event);
                WaitFlag<HardEvent::MTE2_V>(event);
                auto dst = reinterpret_cast<__ubuf__ bfloat16_t*>(tile.GetPhyAddr());
                if (normalize) {
                    if (!channel) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                    dst = reinterpret_cast<__ubuf__ bfloat16_t*>(row.GetPhyAddr()) + channel;
                }
                WeightedUnpermuteVf<HasSharedOutput, Preweight>(
                    reinterpret_cast<__ubuf__ bfloat16_t*>(tile.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(scratch.topKWeightsTensor.GetPhyAddr()) + local * common.topK,
                    common.topK, columns, dst);
                if (normalize) {
                    SetFlag<HardEvent::V_MTE2>(event);
                    if constexpr (Base == 0) {
                        WaitFlag<HardEvent::V_MTE2>(event);
                        SetFlag<HardEvent::MTE3_MTE2>(event);
                    }
                    continue;
                }
                SetFlag<HardEvent::V_MTE3>(event);
                WaitFlag<HardEvent::V_MTE3>(event);
                DataCopy(output[token * common.tokenHiddenDim + channel], tile, columns);
                SetFlag<HardEvent::MTE3_MTE2>(event);
            }
            if (normalize) {
                Latent::Normalize(row, gamma, common.tokenHiddenDim, params.projection->eps);
                if constexpr (Base == kReductionBase) {
                    StoreUpInput(row, *params.projection, token);
                } else {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                    DataCopy(output[token * common.tokenHiddenDim], row, common.tokenHiddenDim);
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            }
        }
        // 下一批会覆写同一权重区，必须保证本批VF已经读完权重；不排空输出MTE3。
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
    if constexpr (Base != 0) {
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    } else {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
    if (normalize) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    return true;
}
template <uint32_t Gmm1TileM>
struct StripeReduction {
    const MoeStageCommonConfig& common;
    const Params& params;
    TokenUnpermuteScratch& scratch;
    WorkRange pending{};

    uint32_t burst = 1;

    __aicore__ inline void Advance()
    {
        Advance(burst);
    }
    __aicore__ inline void Advance(uint32_t limit)
    {
        if (!pending.count) return;
        GlobalTensor<bfloat16_t> expanded, combined;
        expanded.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
        combined.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));
        MegaMoeUnpermuteBufferConfig buffers{};
        buffers.bf16SlotElementCount = kReductionBytes / sizeof(bfloat16_t);
        buffers.tokensPerBatch = 64;
        scratch.topKWeightsTensor =
            LocalTensor<float>(TPosition::VECCALC, kReductionBase + kReductionBytes, kWeightBytes / sizeof(float));
        WorkRange range{pending.start, Min(limit, pending.count)};
        expanded.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        TryFusedTokenUnpermute<false, false, Gmm1TileM, kReductionBase>(common, params, scratch, buffers, range,
                                                                        expanded, combined);
        pending.start += range.count;
        pending.count -= range.count;
    }
};

// AIV1 starts while shared GMM2 drains. AIV0 joins after its shared work.
// Prepare each following stripe during the current MMAD.
// Each stripe has disjoint FP8 and scale ranges in the original H-wide buffer.
template <uint32_t TileM>
__aicore__ inline void ProjectReducedStripes(const ProjectionArgs& p, const MoeStageCommonConfig& common,
                                             const Params& params, TokenUnpermuteScratch& scratch)
{
    constexpr uint32_t rows = Latent::kPrefillRows;
    StripeReduction<TileM> next{common, params, scratch};
    const auto saved = GetCtrlSpr<60, 60>();
    SetCtrlSpr<60, 60>(0);
    if constexpr (g_coreType == AIV) {
        PipeBarrier<PIPE_ALL>();
        next.pending = TilingByJobContext(Min(rows, p.rows), GetBlockIdx(), 2U * GetBlockNum(), 1U);
        next.Advance(next.pending.count);
    }
    uint32_t cursor = 0;
    for (uint32_t start = 0; start < p.rows; start += rows) {
        ProjectionArgs stripe = p;
        stripe.rows = Min(rows, p.rows - start);
        const uint64_t offset = static_cast<uint64_t>(start) * p.hidden * sizeof(bfloat16_t);
        stripe.shared += offset;
        if (stripe.mx.second) stripe.mx.second += offset;
        stripe.output += offset;
        stripe.quant += static_cast<uint64_t>(start) * p.latent;
        stripe.quantScale += static_cast<uint64_t>(start) * p.latent / 32;
        if constexpr (g_coreType == AIV) {
            const uint32_t end = start + stripe.rows;
            next.pending = TilingByJobContext(Min(rows, p.rows - end), GetBlockIdx(), 2U * GetBlockNum(), 1U);
            next.pending.start += end;
            // Spread MTE2 reads over this core's UP tiles instead of issuing
            // four rows unconditionally at the beginning of every tile.
            const uint32_t core = GetBlockIdx() / 2U;
            const uint32_t first = (core + GetBlockNum() - cursor) % GetBlockNum();
            const uint32_t tiles = Latent::ProjectionTiles(stripe.rows, p.hidden);
            const uint32_t owned = first < tiles ? 1U + (tiles - 1U - first) / GetBlockNum() : 0U;
            next.burst = Latent::ReductionBurst(next.pending.count, owned);
        }
        // One publication point covers both MX arrays and shared GMM2.
        Latent::Fence();
        if (start + stripe.rows == p.rows) {
            // The packed arena is now dead. Use both shared-input slots.
            Latent::ProjectTiles<false, false, false, void>(stripe, nullptr, Latent::Dispatch{}, nullptr, cursor);
        } else {
            Latent::ProjectTiles<false>(stripe, nullptr, Latent::Dispatch{}, &next, cursor);
        }
        cursor = (cursor + Latent::ProjectionTiles(stripe.rows, p.hidden)) % GetBlockNum();
        if constexpr (g_coreType == AIV) next.Advance(next.pending.count);
    }
    SetCtrlSpr<60, 60>(saved);
}
