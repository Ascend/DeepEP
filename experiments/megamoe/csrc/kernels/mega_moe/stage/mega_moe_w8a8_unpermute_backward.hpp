// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// BF16-style two input/two output DMA slots; preserve FP32 TopK accumulation.
#pragma once

// One lane per hidden column. Keep the reference FP32 left fold (including
// +0 on the first route). SharedMode: 0=routed only, 1=merged shared, 2=gate+up.
template <int SharedMode>
__simd_vf__ inline void ReduceSharedDxToken(__ubuf__ bfloat16_t* dst, __ubuf__ bfloat16_t* src,
                                           uint32_t hidden, uint32_t topk)
{
    static constexpr Reg::CastTrait toFloat = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                               Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait toBf16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                              Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    uint32_t remaining = hidden;
    for (uint16_t i = 0; i < hidden / 64U; ++i) {
        const uint32_t col = i * 64U;
        auto mask = Reg::UpdateMask<float>(remaining);
        Reg::RegTensor<bfloat16_t> raw, routedBf, gateBf, upBf, sharedBf, outBf;
        Reg::RegTensor<float> acc, next, routed, gate, up, combined, shared, result;
        Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, src + col);
        Reg::Cast<float, bfloat16_t, toFloat>(acc, raw, mask);
        Reg::Adds(acc, acc, 0.0F, mask);
        for (uint16_t k = 1; k < topk; ++k) {
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, src + k * hidden + col);
            Reg::Cast<float, bfloat16_t, toFloat>(next, raw, mask);
            Reg::Add(acc, acc, next, mask);
        }
        Reg::Cast<bfloat16_t, float, toBf16>(routedBf, acc, mask);
        if constexpr (SharedMode == 0) {
            Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + col, routedBf, mask);
        } else {
            Reg::Cast<float, bfloat16_t, toFloat>(routed, routedBf, mask);
            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(gateBf, src + topk * hidden + col);
            if constexpr (SharedMode == 1) {
                Reg::Cast<float, bfloat16_t, toFloat>(shared, gateBf, mask);
            } else {
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(upBf, src + (topk + 1U) * hidden + col);
                Reg::Cast<float, bfloat16_t, toFloat>(gate, gateBf, mask);
                Reg::Cast<float, bfloat16_t, toFloat>(up, upBf, mask);
                Reg::Add(combined, gate, up, mask);
                Reg::Cast<bfloat16_t, float, toBf16>(sharedBf, combined, mask);
                Reg::Cast<float, bfloat16_t, toFloat>(shared, sharedBf, mask);
            }
            Reg::Add(result, routed, shared, mask);
            Reg::Cast<bfloat16_t, float, toBf16>(outBf, result, mask);
            Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + col, outBf, mask);
        }
    }
}

__aicore__ inline void FusedTrain::CombinePipelined(bool backward, uint32_t worker, uint32_t workers, bool splitOwner)
{
    // Fit two complete tokens in the original 240 KiB UB. Each slot holds
    // [K routed rows][shared dX or Gate + Up][output], all contiguous BF16.
    const bool hasShared = a.shared.f != 0U;
    const bool merged = hasShared && a.shared.mxDy.data;
    const uint32_t sharedRows = hasShared ? (merged ? 1U : 2U) : 0U;
    constexpr uint32_t kTokenBytes = 120U * 1024U;
    const uint32_t h = a.hidden;
    const uint32_t k = a.topk;
    if (backward && k && h && h <= 8192U && h % 64U == 0U &&
        (uint64_t(k) + sharedRows + 1U) * h * sizeof(bfloat16_t) <= kTokenBytes) {
        GlobalTensor<bfloat16_t> source, gate, up, dst;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(Peer(a.rank, peer.result)));
        if (hasShared) {
            gate.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.shared.dxGate));
            gate.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            if (!merged) {
                up.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.shared.dxUp));
                up.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
        }
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.output));
        source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        const uint32_t routed = k * h;
        const uint32_t inputs = routed + sharedRows * h;
        auto issue = [&](uint32_t slot, uint64_t token) __aicore__ {
            const auto id = slot ? EVENT_ID1 : EVENT_ID0;
            LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * kTokenBytes, inputs};
            WaitFlag<HardEvent::V_MTE2>(id);
            DataCopy(input, source[token * routed], routed);
            if (hasShared) {
                DataCopy(input[routed], gate[token * h], h);
                if (!merged) DataCopy(input[routed + h], up[token * h], h);
            }
            SetFlag<HardEvent::MTE2_V>(id);
        };
        // A donated second fold can run on either lane. In owner mode the
        // first logical partition alone handles dX. Keep both partitions
        // for CopyTopkGradient, including a late handoff on the same AIV.
        const uint32_t stride = GetBlockNum();
        const uint32_t first = splitOwner ? (worker < stride ? worker : a.tokens)
                                          : ((worker & 1U) ? a.tokens : worker / 2U);
        uint32_t slot = 0;
        if (first < a.tokens) issue(0U, first);
        for (uint64_t token = first; token < a.tokens; token += stride, slot ^= 1U) {
            if (token + stride < a.tokens) issue(slot ^ 1U, token + stride);
            const auto id = slot ? EVENT_ID1 : EVENT_ID0;
            const uint32_t base = slot * kTokenBytes;
            LocalTensor<bfloat16_t> input{TPosition::VECIN, base, inputs};
            LocalTensor<bfloat16_t> out{TPosition::VECOUT, base + inputs * 2U, h};
            WaitFlag<HardEvent::MTE2_V>(id);
            WaitFlag<HardEvent::MTE3_V>(id);
            auto* inPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(input.GetPhyAddr());
            auto* outPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(out.GetPhyAddr());
            if (!hasShared) {
                __VEC_SCOPE__ { ReduceSharedDxToken<0>(outPtr, inPtr, h, k); }
            } else if (merged) {
                __VEC_SCOPE__ { ReduceSharedDxToken<1>(outPtr, inPtr, h, k); }
            } else {
                __VEC_SCOPE__ { ReduceSharedDxToken<2>(outPtr, inPtr, h, k); }
            }
            SetFlag<HardEvent::V_MTE2>(id);
            SetFlag<HardEvent::V_MTE3>(id);
            WaitFlag<HardEvent::V_MTE3>(id);
            DataCopy(dst[token * h], out, h);
            SetFlag<HardEvent::MTE3_V>(id);
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        PipeBarrier<PIPE_ALL>();
        CopyTopkGradient(worker, workers);
        return;
    }
    const uint32_t width = 8192, tiles = (a.hidden + width - 1) / width;
    constexpr uint32_t kInSlotBytes = 57344U;
    LocalTensor<float> temp{TPosition::VECCALC, 114688U, 8192};
    LocalTensor<float> sum{TPosition::VECCALC, 147456U, 8192};
    LocalTensor<bfloat16_t> sharedGateBuf{TPosition::VECIN, 212992U, 8192};
    LocalTensor<bfloat16_t> sharedUpBuf{TPosition::VECIN, 229376U, 8192};
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    uint32_t outputSlot = 0;
    const uint64_t peerResultBase = reinterpret_cast<uint64_t>(Peer(a.rank, peer.result));
    for (uint64_t task = worker; task < uint64_t(a.tokens) * tiles; task += workers, outputSlot ^= 1) {
        const uint32_t token = task / tiles, col = (task % tiles) * width,
                       n = a.hidden - col < width ? a.hidden - col : width;
        LocalTensor<bfloat16_t> result{TPosition::VECOUT, 180224U + outputSlot * 16384U, 8192};
        const auto outId = outputSlot ? EVENT_ID1 : EVENT_ID0;
        if (backward && a.shared.f) {
            const uint64_t offset = (uint64_t(token) * a.hidden + col) * sizeof(bfloat16_t);
            GlobalTensor<bfloat16_t> gGate, gUp;
            gGate.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.shared.dxGate + offset));
            gGate.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            DataCopyPad(sharedGateBuf, gGate, DataCopyExtParams{1, n * 2, 0, 0, 0},
                        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            if (!merged) {
                gUp.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.shared.dxUp + offset));
                gUp.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                DataCopyPad(sharedUpBuf, gUp, DataCopyExtParams{1, n * 2, 0, 0, 0},
                            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        const bool contiguous = (tiles == 1U) && (n == a.hidden) && ((n * 2U) % 32U == 0U);
        const uint32_t maxBurst = contiguous ? (kInSlotBytes / (n * 2U)) : 1U;
        const uint32_t halfTopk = (a.topk + 1U) / 2U;
        const uint32_t burst = maxBurst >= halfTopk ? halfTopk : (maxBurst >= 1U ? maxBurst : 1U);
        const uint32_t chunks = (a.topk + burst - 1U) / burst;
        auto loadChunk = [&](uint32_t cIdx) __aicore__ {
            const uint32_t slot = cIdx & 1U;
            const auto id = slot ? EVENT_ID1 : EVENT_ID0;
            const uint32_t kStart = cIdx * burst;
            const uint32_t kTake = a.topk - kStart < burst ? a.topk - kStart : burst;
            LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * kInSlotBytes, kInSlotBytes / sizeof(bfloat16_t)};
            GlobalTensor<bfloat16_t> source;
            source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(peerResultBase) +
                                   (uint64_t(token) * a.topk + kStart) * a.hidden + col);
            source.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            WaitFlag<HardEvent::V_MTE2>(id);
            DataCopyPad(input, source, DataCopyExtParams{1, kTake * n * 2U, 0, 0, 0},
                        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(id);
        };
        for (uint32_t c = 0; c < (chunks < 2U ? chunks : 2U); ++c) loadChunk(c);
        WaitFlag<HardEvent::MTE3_V>(outId);
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t slot = c & 1U;
            const auto id = slot ? EVENT_ID1 : EVENT_ID0;
            const uint32_t kStart = c * burst;
            const uint32_t kTake = a.topk - kStart < burst ? a.topk - kStart : burst;
            LocalTensor<bfloat16_t> input{TPosition::VECIN, slot * kInSlotBytes, kInSlotBytes / sizeof(bfloat16_t)};
            WaitFlag<HardEvent::MTE2_V>(id);
            for (uint32_t j = 0; j < kTake; ++j) {
                const bool first = (kStart + j) == 0U;
                MegaMoeBF16Routing::AccumulateUnpermuteRoute(sum, temp, input[j * n], n, first);
                if (first) {
                    Adds(sum, sum, 0.0f, n);
                    PipeBarrier<PIPE_V>();
                }
            }
            SetFlag<HardEvent::V_MTE2>(id);
            if (c + 2U < chunks) loadChunk(c + 2U);
        }
        if (backward && a.shared.f) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            PipeBarrier<PIPE_V>();
            if (merged) {
                Cast(result, sum, RoundMode::CAST_RINT, n);
                PipeBarrier<PIPE_V>();
                Cast(sum, result, RoundMode::CAST_NONE, n);
                Cast(temp, sharedGateBuf, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                Add(sum, sum, temp, n);
                PipeBarrier<PIPE_V>();
                Cast(result, sum, RoundMode::CAST_RINT, n);
            } else {
                __VEC_SCOPE__
                {
                    static constexpr AscendC::Reg::CastTrait toFloat = {
                        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
                    static constexpr AscendC::Reg::CastTrait toBf16 = {
                        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                        AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
                    auto* sPtr = reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr());
                    auto* gPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(sharedGateBuf.GetPhyAddr());
                    auto* uPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(sharedUpBuf.GetPhyAddr());
                    auto* dstPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(result.GetPhyAddr());
                    uint32_t remaining = n;
                    for (uint16_t i = 0; i < (n + 63U) / 64U; ++i) {
                        auto mask = AscendC::Reg::UpdateMask<float>(remaining);
                        AscendC::Reg::RegTensor<float> s, rf, gf, uf, shF, shRf, outF;
                        AscendC::Reg::RegTensor<bfloat16_t> rBf, gBf, uBf, shBf, outBf;
                        AscendC::Reg::DataCopy(s, sPtr + i * 64U);
                        AscendC::Reg::Cast<bfloat16_t, float, toBf16>(rBf, s, mask);
                        AscendC::Reg::Cast<float, bfloat16_t, toFloat>(rf, rBf, mask);
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(gBf, gPtr + i * 64U);
                        AscendC::Reg::Cast<float, bfloat16_t, toFloat>(gf, gBf, mask);
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(uBf, uPtr + i * 64U);
                        AscendC::Reg::Cast<float, bfloat16_t, toFloat>(uf, uBf, mask);
                        AscendC::Reg::Add(shF, gf, uf, mask);
                        AscendC::Reg::Cast<bfloat16_t, float, toBf16>(shBf, shF, mask);
                        AscendC::Reg::Cast<float, bfloat16_t, toFloat>(shRf, shBf, mask);
                        AscendC::Reg::Add(outF, rf, shRf, mask);
                        AscendC::Reg::Cast<bfloat16_t, float, toBf16>(outBf, outF, mask);
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(dstPtr + i * 64U, outBf,
                                                                                                   mask);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        } else {
            Cast(result, sum, RoundMode::CAST_RINT, n);
        }
        SetFlag<HardEvent::V_MTE3>(outId);
        WaitFlag<HardEvent::V_MTE3>(outId);
        GlobalTensor<bfloat16_t> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a.output) + uint64_t(token) * a.hidden + col);
        DataCopyPad(output, result, DataCopyExtParams{1, n * 2, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(outId);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
    if (backward) CopyTopkGradient(worker, workers);
}

__aicore__ inline void FusedTrain::CopyTopkGradient(uint32_t worker, uint32_t workers)
{
    const uint64_t bytes = uint64_t(a.tokens) * a.topk * WeightBytes();
    const uint64_t stripe = ((bytes + workers * 32 - 1) / (workers * 32)) * 32;
    const uint64_t offset = uint64_t(worker) * stripe;
    if (offset >= bytes) return;
    Copy(a.dpOutput + offset, reinterpret_cast<uint64_t>(Peer(a.rank, peer.dp)) + offset,
         bytes - offset < stripe ? bytes - offset : stripe);
}
