// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// W8A8 training-only ping-pong DMA; preserve the existing FP32 route order
// and the separate routed/shared BF16 rounding boundaries.
#pragma once

namespace MegaMoeImpl {
constexpr uint32_t kPackedForwardRoutes = 8;
constexpr uint32_t kPackedForwardCols = 3584;
// Two inputs (routes + shared) and two results share the same UB budget.
// Keep all DMA lengths below 65536 BF16 elements, including the last panel.
constexpr uint32_t kPackedUbBytes = Catlass::Arch::Ascend950::UB_SIZE < 224U * 1024U
    ? Catlass::Arch::Ascend950::UB_SIZE : 224U * 1024U;

struct PackedFoldLayout {
    uint32_t hidden, routes, width, inputBytes, earlyRows;
};

__aicore__ inline PackedFoldLayout PackedLayout(const MoeStageCommonConfig& common)
{
    // FlexBal admits at most 32 routes and H is a multiple of 256.
    static_assert(kPackedUbBytes >= 4U * (32U + 2U) * 256U);
    const uint32_t h = common.tokenHiddenDim, k = common.topK;
    const uint32_t limit = kPackedUbBytes / (4U * (k + 2U)) / 256U * 256U;
    uint32_t width = h;
    uint32_t early = 0;
    if (h > limit) {
        const uint32_t parts = (h + limit - 1U) / limit;
        width = ((h + parts * 256U - 1U) / (parts * 256U)) * 256U;
    } else {
        // After the two route readers retire, their space can hold Shared.
        // Never overwrite the rounded route outputs that follow these slots.
        const uint32_t spare = kPackedUbBytes / (2U * h) - 2U * k;
        early = spare < 2U * k ? spare : 2U * k;
        early = early < 16U ? early / 4U * 4U : 16U;
    }
    return {h, k, width, (k + 1U) * width * 2U, early};
}

template <bool AddShared, uint32_t FixedRoutes>
__simd_vf__ inline void ReducePackedForward(__ubuf__ bfloat16_t* result, __ubuf__ bfloat16_t* input,
                                            uint32_t routeCount, uint32_t width)
{
    const uint32_t routes = FixedRoutes ? FixedRoutes : routeCount;
    using MegaMoeSharedBF16::toBF;
    using MegaMoeSharedBF16::toFloat;
    for (uint32_t col = 0; col < width; col += 64) {
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<bfloat16_t> raw;
        Reg::RegTensor<float> sum, value;
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, input + col);
        Reg::Cast<float, bfloat16_t, toFloat>(sum, raw, mask);
        for (uint32_t route = 1; route < routes; ++route) {
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(
                raw, input + route * width + col);
            Reg::Cast<float, bfloat16_t, toFloat>(value, raw, mask);
            Reg::Add(sum, sum, value, mask);
        }
        // Retain the routed BF16 rounding boundary before adding shared Down.
        Reg::Cast<bfloat16_t, float, toBF>(raw, sum, mask);
        if constexpr (AddShared) {
            Reg::Cast<float, bfloat16_t, toFloat>(sum, raw, mask);
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(
                raw, input + routes * width + col);
            Reg::Cast<float, bfloat16_t, toFloat>(value, raw, mask);
            Reg::Add(sum, sum, value, mask);
            Reg::Cast<bfloat16_t, float, toBF>(raw, sum, mask);
        }
        Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(result + col, raw, mask);
    }
}

// Each FP32 vector visits routes 0..routes-1 in order. Interleave adjacent
// 64-col vectors, never partial route sums. Seed both directly from route 0 so
// even an all-negative-zero column keeps its sign.
template <bool AddShared, uint32_t FixedRoutes>
__simd_vf__ inline void ReducePackedForwardPair(__ubuf__ bfloat16_t* result, __ubuf__ bfloat16_t* input,
                                                uint32_t routeCount, uint32_t width)
{
    using MegaMoeSharedBF16::toBF;
    using MegaMoeSharedBF16::toFloat;
    const uint32_t routes = FixedRoutes ? FixedRoutes : routeCount;
    for (uint32_t col = 0; col < width; col += 128U) {
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<bfloat16_t> raw0, raw1;
        Reg::RegTensor<float> sum0, sum1, value0, value1;
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw0, input + col);
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw1, input + col + 64U);
        Reg::Cast<float, bfloat16_t, toFloat>(sum0, raw0, mask);
        Reg::Cast<float, bfloat16_t, toFloat>(sum1, raw1, mask);
        for (uint32_t route = 1; route < routes; ++route) {
            const uint32_t offset = route * width + col;
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw0, input + offset);
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw1, input + offset + 64U);
            Reg::Cast<float, bfloat16_t, toFloat>(value0, raw0, mask);
            Reg::Cast<float, bfloat16_t, toFloat>(value1, raw1, mask);
            Reg::Add(sum0, sum0, value0, mask);
            Reg::Add(sum1, sum1, value1, mask);
        }
        // Round routed output before adding the shared row.
        Reg::Cast<bfloat16_t, float, toBF>(raw0, sum0, mask);
        Reg::Cast<bfloat16_t, float, toBF>(raw1, sum1, mask);
        if constexpr (AddShared) {
            Reg::Cast<float, bfloat16_t, toFloat>(sum0, raw0, mask);
            Reg::Cast<float, bfloat16_t, toFloat>(sum1, raw1, mask);
            const uint32_t shared = routes * width + col;
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw0, input + shared);
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw1, input + shared + 64U);
            Reg::Cast<float, bfloat16_t, toFloat>(value0, raw0, mask);
            Reg::Cast<float, bfloat16_t, toFloat>(value1, raw1, mask);
            Reg::Add(sum0, sum0, value0, mask);
            Reg::Add(sum1, sum1, value1, mask);
            Reg::Cast<bfloat16_t, float, toBF>(raw0, sum0, mask);
            Reg::Cast<bfloat16_t, float, toBF>(raw1, sum1, mask);
        }
        Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(result + col, raw0, mask);
        Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(result + col + 64U, raw1, mask);
    }
}

// Keep common route counts statically bounded on the hot path and use paired
// 128-column ILP whenever the panel width is a multiple of 128.
template <bool AddShared>
__aicore__ inline void FoldPanel(LocalTensor<bfloat16_t> result, LocalTensor<bfloat16_t> input,
                                 uint32_t routes, uint32_t width)
{
    auto* out = reinterpret_cast<__ubuf__ bfloat16_t*>(result.GetPhyAddr());
    auto* in = reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr());
    if (width % 128U == 0U) {
        if (routes == 8U) ReducePackedForwardPair<AddShared, 8U>(out, in, routes, width);
        else if (routes == 6U) ReducePackedForwardPair<AddShared, 6U>(out, in, routes, width);
        else ReducePackedForwardPair<AddShared, 0U>(out, in, routes, width);
        return;
    }
    if (routes == kPackedForwardRoutes) ReducePackedForward<AddShared, kPackedForwardRoutes>(out, in, routes, width);
    else ReducePackedForward<AddShared, 0U>(out, in, routes, width);
}

__aicore__ inline void LoadPackedForward(const TokenUnpermuteConfig& context,
                                        const GlobalTensor<bfloat16_t>& source, const GlobalTensor<bfloat16_t>& shared,
                                        const PackedFoldLayout& p, uint32_t token, uint32_t column, uint32_t slot,
                                        int32_t& readyGroup)
{
    const uint32_t width = p.hidden - column < p.width ? p.hidden - column : p.width;
    const auto event = slot ? EVENT_ID1 : EVENT_ID0;
    LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * p.inputBytes, p.inputBytes / 2U};
    WaitFlag<HardEvent::V_MTE2>(event);
    DataCopyPad(input, source[uint64_t(token) * p.routes * p.hidden + column],
                DataCopyExtParams{static_cast<uint16_t>(p.routes), width * 2U,
                                  (p.hidden - width) * 2U, 0, 0},
                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
    const int32_t group = token / context.sharedDownRows;
    if (group != readyGroup) {
        WaitUntilGmFlagAtLeast(context.sharedDownReady + group * INT_CACHELINE, p.hidden / 256U);
        readyGroup = group;
    }
    DataCopy(input[p.routes * width], shared[uint64_t(token) * p.hidden + column], width);
    SetFlag<HardEvent::MTE2_V>(event);
}

__aicore__ inline void UnpermuteW8A8Packed(const TokenUnpermuteConfig& context,
                                          const MoeStageCommonConfig& common, const Params& params,
                                          uint32_t firstToken, uint32_t tokenCount, bool bypass = true,
                                          int32_t readyGroup = -1)
{
    if constexpr (g_coreType == AIC) return;
    if (!tokenCount) return;
    const auto p = PackedLayout(common);
    GlobalTensor<bfloat16_t> source, shared, output;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    if (bypass) source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(context.sharedOutput));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));
    shared.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    const uint32_t end = firstToken + tokenCount;
    // A caller that checked this Down group can pass its ID. Crossing into another group still waits.
    uint32_t token = firstToken, column = 0U, slot = 0U;
    LoadPackedForward(context, source, shared, p, token, column, slot, readyGroup);
    while (token < end) {
        const uint32_t width = p.hidden - column < p.width ? p.hidden - column : p.width;
        const bool last = column + width == p.hidden;
        const uint32_t nextToken = token + uint32_t(last), nextCol = last ? 0U : column + width;
        const bool prefetch = nextToken < end && nextToken / context.sharedDownRows == uint32_t(readyGroup);
        if (prefetch) LoadPackedForward(context, source, shared, p, nextToken, nextCol, slot ^ 1U, readyGroup);
        const auto event = slot ? EVENT_ID1 : EVENT_ID0;
        LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * p.inputBytes, p.inputBytes / 2U};
        LocalTensor<bfloat16_t> result{TPosition::VECOUT, 2U * p.inputBytes + slot * p.width * 2U, p.width};
        WaitFlag<HardEvent::MTE3_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        FoldPanel<true>(result, input, p.routes, width);
        SetFlag<HardEvent::V_MTE2>(event);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        DataCopy(output[uint64_t(token) * p.hidden + column], result, width);
        SetFlag<HardEvent::MTE3_V>(event);
        token = nextToken;
        column = nextCol;
        slot ^= 1U;
        if (token < end && !prefetch)
            LoadPackedForward(context, source, shared, p, token, column, slot, readyGroup);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void UnpermuteW8A8Packed(const TokenUnpermuteConfig& context,
                                          const MoeStageCommonConfig& common, const Params& params)
{
    const auto range = TilingByJobContext(common.tokenNum, context.job.jobIndex, context.job.totalJobs, 1U);
    UnpermuteW8A8Packed(context, common, params, range.start, range.count, false);
}

__simd_vf__ inline void AddPackedShared(__ubuf__ bfloat16_t* routed, __ubuf__ bfloat16_t* shared,
                                        uint32_t elements)
{
    using MegaMoeSharedBF16::toBF;
    using MegaMoeSharedBF16::toFloat;
    for (uint32_t col = 0; col < elements; col += 64U) {
        auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<bfloat16_t> raw;
        Reg::RegTensor<float> sum, value;
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, routed + col);
        Reg::Cast<float, bfloat16_t, toFloat>(sum, raw, mask);
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, shared + col);
        Reg::Cast<float, bfloat16_t, toFloat>(value, raw, mask);
        Reg::Add(sum, sum, value, mask);
        Reg::Cast<bfloat16_t, float, toBF>(raw, sum, mask);
        Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(routed + col, raw, mask);
    }
}

// A full-row prefix can run ahead of Shared only after the rank handshake.
__aicore__ inline void FoldBeforeShared(const TokenUnpermuteConfig& context, const Params& params,
                                       uint32_t begin, __gm__ int32_t* ready, const PackedFoldLayout& p)
{
    const uint32_t inputStride = 2U * p.routes * p.hidden;
    const uint32_t elements = p.earlyRows * p.hidden;
    GlobalTensor<bfloat16_t> source, shared, output;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.peermemInfo.combineSendPtr));
    source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    shared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(context.sharedOutput));
    shared.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));
    LocalTensor<bfloat16_t> routed{TPosition::VECOUT, 2U * inputStride, elements};
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    // Route visibility is independent of Shared Down. Keep a separate
    // barrier after the eventual column wait for the Shared payload.
    DataSyncBarrier<MemDsbT::ALL>();
    for (uint32_t i = 0; i < p.earlyRows; ++i) {
        const uint32_t slot = i % 2U;
        const auto event = slot ? EVENT_ID1 : EVENT_ID0;
        LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * inputStride,
                                      p.routes * p.hidden};
        WaitFlag<HardEvent::V_MTE2>(event);
        DataCopy(input, source[uint64_t(begin + i) * p.routes * p.hidden],
                 p.routes * p.hidden);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        FoldPanel<false>(routed[i * p.hidden], input, p.routes, p.hidden);
        SetFlag<HardEvent::V_MTE2>(event);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitUntilGmFlagAtLeast(ready, p.hidden / 256U);
    DataSyncBarrier<MemDsbT::ALL>();
    LocalTensor<bfloat16_t> down{TPosition::VECIN, 0U, elements};
    DataCopy(down, shared[uint64_t(begin) * p.hidden], elements);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    AddPackedShared(reinterpret_cast<__ubuf__ bfloat16_t*>(routed.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ bfloat16_t*>(down.GetPhyAddr()), elements);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output[uint64_t(begin) * p.hidden], routed, elements);
    // The ordinary suffix reuses both the route and result regions.
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

// A worker can straddle a Down group. Wait only for the group whose
// payload is being consumed and never read a prefix beyond its end.
__aicore__ inline void UnpermuteFinalPacked(const TokenUnpermuteConfig& context,
                                           const MoeStageCommonConfig& common, const Params& params,
                                           uint32_t worker, bool early)
{
    if constexpr (g_coreType == AIC) return;
    const auto range = TilingByJobContext(common.tokenNum, worker, context.job.totalJobs, 1U);
    const auto p = PackedLayout(common);
    const uint32_t columns = p.hidden / 256U;
    const uint32_t end = range.start + range.count;
    for (uint32_t begin = range.start; begin < end;) {
        const uint32_t group = begin / context.sharedDownRows;
        const uint32_t boundary = (group + 1U) * context.sharedDownRows;
        const uint32_t next = boundary < end ? boundary : end;
        auto* ready = context.sharedDownReady + group * INT_CACHELINE;
        uint32_t prefix = 0;
        if (early && p.earlyRows && next - begin >= p.earlyRows && columns >= 4U &&
            uint32_t(ReadGmByPassDCache(ready)) <= columns - 4U) {
            FoldBeforeShared(context, params, begin, ready, p);
            prefix = p.earlyRows;
        } else {
            WaitUntilGmFlagAtLeast(ready, columns);
            DataSyncBarrier<MemDsbT::ALL>();
        }
        // Both the early prefix and the ordinary path observed this group's Down release.
        UnpermuteW8A8Packed(context, common, params, begin + prefix, next - begin - prefix, true,
                            static_cast<int32_t>(group));
        begin = next;
    }
}
} // namespace MegaMoeImpl
