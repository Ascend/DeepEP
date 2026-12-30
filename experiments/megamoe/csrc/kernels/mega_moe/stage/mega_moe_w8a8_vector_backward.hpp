// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Tile consumers for the ordinary MXFP8 training pipeline.
// Include inside namespace MegaMoeTrainW8A8 after the FusedTrain declaration.
#pragma once
#include "mega_moe_w8a8_hp_pipe.hpp"

// With recompute, Gate is private scratch. Once a full N256 tile is in UB,
// the high 128 FP32 products occupy exactly its retired 256 BF16 elements.
// Saved BF16 belongs to the caller and must never be used as scratch.
__aicore__ inline bool CacheDpProducts(const TrainParams& a)
{
    if constexpr (MegaMoeFlexTrain::kOnly) return true;
    return HasSavedGateUp(a.saveMode) || (a.saveMode == kSaveNone && a.ffn % 256U == 0U);
}

__aicore__ inline uint64_t DpHighPlane(const TrainParams& a)
{
    if constexpr (MegaMoeFlexTrain::kOnly) return a.hp;
    return a.saveMode == kSaveNone && CacheDpProducts(a) ? a.gate : a.hp;
}

__aicore__ inline void FusedTrain::GradientTile(uint32_t e, uint32_t localRow, uint32_t col, uint32_t rows,
                                                uint32_t cols, bool publishEarlyDx)
{
    if (!rows || !cols) return;
    BwdSwi swi;
    BwdSwi::Arguments args;
    const bool compressed = SaveMode() == MegaMoeTrainW8A8::kSaveMxFp8;
    args.gatePlaneGmAddr = Addr(compressed ? a.gateq : a.gate);
    args.upPlaneGmAddr = Addr(compressed ? a.upq : a.up);
    if (compressed) {
        args.gateScaleGmAddr = Addr(a.sqg);
        args.upScaleGmAddr = Addr(a.squ);
        if (a.limit > 0) {
            args.gateHighGmAddr = Addr(a.gateHigh);
            args.upLowGmAddr = Addr(a.upLow);
            args.upHighGmAddr = Addr(a.upHigh);
        }
    }
    args.gradZGmAddr = Addr(a.dz);
    args.hpGmAddr = Addr(DpHighPlane(a));
    // The low FP32 products overwrite the consumed dHp tile.
    args.dpLow = CacheDpProducts(a) ? Addr(a.db) : nullptr;
    args.packedTopkWeightsGmAddr = Addr(a.packedP);
    args.baseM = 128;
    args.baseN = 256;
    args.swigluLimit = a.limit > 0 ? a.limit : kMegaMoeSwigluLimitDisabled;
    constexpr bool aggressivePipe = true;
    args.savedGateUpMode = SaveMode();
    args.topkWeightType = MegaMoeFlexTrain::Fp32Topk(a);
    args.aggressivePipe = aggressivePipe;
    const uint32_t hpBefore = PadBegin(e);
    args.hpTokenDataGmAddr = Addr(a.bt + uint64_t(hpBefore) * a.ffn);
    args.hpTokenScaleGmAddr = Addr(a.sbt + uint64_t(hpBefore / 32U) * a.ffn);
    args.hpTokenPitch = TokenPitch(e);
    args.hpTokenLocalRow = localRow;
    args.hpTokenCol = col;
    swi.Init(args);
    swi.UpdateGlobalAddr(0);
    swi.UpdateNextProblem({0, a.ffn * 2, a.hidden, 0});

    LocalTensor<bfloat16_t> first{TPosition::VECIN, 0, 32768};
    LocalTensor<bfloat16_t> second{TPosition::VECIN, 65536, 32768};
#if defined(DEEPEP_MEGAMOE_TRAIN_ONLY) && DEEPEP_MEGAMOE_TRAIN_ONLY
    // ConsumeGradientTile assigns each AIV a single nonempty slice of at most 128 rows.
    {
        constexpr uint32_t base = 0;
        const uint32_t batch = rows;
#else
    for (uint32_t base = 0; base < rows; base += 128) {
        const uint32_t batch = rows - base < 128 ? rows - base : 128;
#endif
        const uint32_t row = Begin(e) + localRow + base;
        const uint64_t offset = uint64_t(row) * a.ffn + col;
        // The aggressive MX path queues dHp and P between its first two loads.
        const bool groupedLoad = readyGrad_ && compressed && aggressivePipe && cols == 256U;
        if (groupedLoad) {
            SyncFunc<HardEvent::S_MTE2>();
            SyncFunc<HardEvent::V_MTE2>();
            SyncFunc<HardEvent::MTE3_MTE2>();
        } else {
            // The Gate/Up MTE2 fence also covers this dHp load.
            LoadBFMatrix<false>(first, a.db + offset * 2, batch, cols, a.ffn);
        }
        bool hpCarried = false;
        swi.SetHpTokenRow(localRow + base);
        swi.template SwiGLUGrad<false>({batch, cols, 0, 0}, {int64_t(offset), 0, 0, 0, 0, 0},
                                       HpTokenConsumer{this, e, localRow + base, col, hpCarried},
                                       groupedLoad ? Addr(a.db + offset * 2) : nullptr);
        const bool publishHp = readyGrad_ && UsesDyStripes(e, Rows(e));
        const bool publishFeature = readyGrad_ && publishEarlyDx;
        // Independent MTE3->S tickets. Do not recycle the quantizer's
        // MTE3->V ping-pong slots as scalar completion signals.
        if (publishHp) SetFlag<HardEvent::MTE3_S>(EVENT_ID6);

        // SwiGLUGrad leaves dGate/dUp in UB 0/65536.
        // Feature-quant scratch starts at UB 131072; both BF16 outputs remain
        // intact through the two quantizers. Keep these feature-direction
        // representations independent of the token-direction wgrad work.
        const uint64_t dzOffset = uint64_t(row) * (2 * a.ffn) + col;
        const bool paired128 = FullDzTokenTile(batch, cols);
        if (paired128 || aggressivePipe) {
            // In the full Hp path QuantizeTileSlot consumes the matching Hp
            // credit before writing each feature slot, including shared slot 1.
            if (!hpCarried) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
            }
            quant.QuantizeTileSlot(0U, first, Addr(a.dzq), Addr(a.sz), batch, cols, 2 * a.ffn, dzOffset, true, readyGrad_);
            quant.QuantizeTileSlot(1U, second, Addr(a.dzq), Addr(a.sz), batch, cols, 2 * a.ffn,
                                   dzOffset + a.ffn, true, readyGrad_);
            if (!paired128) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
            }
        } else {
            quant.QuantizeTile(first, Addr(a.dzq), Addr(a.sz), batch, cols, 2 * a.ffn, dzOffset, true);
            quant.QuantizeTile(second, Addr(a.dzq), Addr(a.sz), batch, cols, 2 * a.ffn, dzOffset + a.ffn, true);
        }
        if (publishFeature) SetFlag<HardEvent::MTE3_S>(EVENT_ID7);
        if (publishHp) {
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID6);
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
            MegaMoeTrainTimerRestoreTask restore(timer_);
            MegaMoeTrainTimerPassiveScope published(timer_, MegaMoeTrainTimer::AIV_BW_SWIGLU_GRAD, e,
                localRow + base, batch, col, 128, 256, Rows(e), cols, 0x4276);
#endif
            DataSyncBarrier<MemDsbT::ALL>();
            AscendC::AtomicAdd(HpStripeLine(e, col / 256U), static_cast<int32_t>(batch));
            DataSyncBarrier<MemDsbT::ALL>();
        }
        QuantizeDzTokens(first, second, e, localRow + base, col, batch, cols, paired128, publishFeature);
        if (paired128) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
    }
}

#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
// Restore full rows before reducing so FlexBal page boundaries never change the FP32 tree.
__aicore__ inline void ReduceDualAxisRows(LocalTensor<float> sums, LocalTensor<float> products,
                                           uint32_t rows, uint32_t f, uint32_t scratchOffset)
{
    for (uint32_t i = 0; i < rows; ++i) {
        auto sum = MegaMoeImpl::ReduceTopkGradRowDualAxis(products[i * f], f, scratchOffset);
        SyncFunc<HardEvent::V_S>();
        sums.SetValue(i, sum.GetValue(0));
        SyncFunc<HardEvent::S_V>();
    }
}
#endif

// Across independent rows, keep the existing single group's fold and carries.
__aicore__ inline void ReduceDpSingleGroupBatch(LocalTensor<float> sums, LocalTensor<float> products,
                                                uint32_t rows, uint32_t f, uint32_t width,
                                                uint32_t stripeCount, uint32_t scratchOffset)
{
    constexpr uint32_t vectorGuardBytes = 256U;
    const uint32_t elements = rows * width;
    const uint32_t slotBytes = elements * sizeof(float) + vectorGuardBytes;
    LocalTensor<float> left{TPosition::VECCALC, scratchOffset, elements};
    LocalTensor<float> right{TPosition::VECCALC, scratchOffset + slotBytes, elements};
    LocalTensor<float> carry{TPosition::VECCALC, scratchOffset + 2U * slotBytes, 33U * 8U};

    const auto loadStripe = [&](LocalTensor<float> dest, uint32_t col) __aicore__ {
        const uint32_t remaining = f - col;
        const uint32_t valid = remaining < width ? remaining : width;
        if (valid < width) {
            AscendC::Duplicate(dest, 0.0F, elements);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::Muls(dest[row * width], products[row * f + col], 1.0F, valid);
        }
        PipeBarrier<PIPE_V>();
    };

    uint32_t main = 1;
    while (2U * main < stripeCount) main *= 2U;
    // Pack all full stripes of a prefetched 8-row batch into a single AR.
    // Bit-reversed stripe order pairs consecutive original stripes at each
    // half reduction, keeping the previous carry tree and operand order.
    const uint32_t packedElements = main * elements;
    const uint32_t packedSlotBytes = packedElements * sizeof(float) + vectorGuardBytes;
    if (rows == 8U && main >= 4U && main <= 8U && width % 64U == 0U &&
        stripeCount * width == f && scratchOffset == 140288U &&
        scratchOffset + 2U * packedSlotBytes + 33U * 32U + vectorGuardBytes <= 248U * 1024U) {
        LocalTensor<float> packed{TPosition::VECCALC, scratchOffset, packedElements};
        LocalTensor<float> temp{TPosition::VECCALC, scratchOffset + packedSlotBytes, packedElements};
        LocalTensor<float> folded{TPosition::VECCALC, scratchOffset + 2U * packedSlotBytes, 33U * 8U};
        for (uint32_t stripe = 0; stripe < main; ++stripe) {
            const uint32_t rev = ((stripe & 1U) << 2U) | (stripe & 2U) | (stripe >> 2U);
            const uint32_t offset = (rev * main / 8U) * elements;
            // Both inputs are ready in the current product slot. Each output
            // stripe owns disjoint rows, so only the AR consumer needs a fence.
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t col = row * f + stripe * width;
                auto dst = packed[offset + row * width];
                if (stripe + main < stripeCount) {
                    AscendC::Add(dst, products[col], products[col + main * width], width);
                } else {
                    AscendC::Muls(dst, products[col], 1.0F, width);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        uint32_t packedShape[2] = {rows * main, width};
        auto packedScratch = temp.ReinterpretCast<uint8_t>();
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
            folded, packed, packedScratch, packedShape, false);
        PipeBarrier<PIPE_V>();
        bool fromFolded = true;
        for (uint32_t n = rows * main / 2U; n >= rows; n >>= 1U) {
            auto src = fromFolded ? folded : packed;
            auto dst = n == rows ? sums : (fromFolded ? packed : folded);
            AscendC::Muls(temp, src, 1.0F, n);
            PipeBarrier<PIPE_V>();
            AscendC::Add(dst, temp, src[n], n);
            PipeBarrier<PIPE_V>();
            fromFolded = !fromFolded;
        }
        return;
    }
    uint32_t shape[2] = {rows, width};
    auto scratch = right.ReinterpretCast<uint8_t>();
    for (uint32_t stripe = 0; stripe < main; ++stripe) {
        loadStripe(left, stripe * width);
        if (stripe + main < stripeCount) {
            loadStripe(right, (stripe + main) * width);
            AscendC::Add(left, left, right, elements);
            PipeBarrier<PIPE_V>();
        }
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(sums, left, scratch, shape, false);
        PipeBarrier<PIPE_V>();
        uint32_t level = 0;
        for (uint32_t active = stripe; active & 1U; active >>= 1U) {
            AscendC::Add(sums, carry[(level + 1U) * 8U], sums, rows);
            PipeBarrier<PIPE_V>();
            ++level;
        }
        if (stripe + 1U < main) {
            AscendC::Muls(carry[(level + 1U) * 8U], sums, 1.0F, rows);
            PipeBarrier<PIPE_V>();
        }
    }
}

__aicore__ inline void FusedTrain::ComputeDp(uint32_t worker, uint32_t workers, uint32_t* nextRow,
                                            uint32_t readyRows, uint32_t maxBatches, __gm__ int32_t* dxReady, int32_t dxColumns)
{
    const uint32_t rows = Total();
    if (rows == 0) {
        return;
    }
    const uint32_t f = a.ffn;
    const auto plan = MegaMoeBF16Impl::MakeTopkGradReductionPlan(rows, f, VCores());

    // Up to eight rows of dHp occupy [0,4096). The current batch of FP32
    // products fits before the Gate tile at 64 KiB. Restore the original column
    // order before reduction for both cached and recomputed products.
    constexpr uint32_t kProductsOffset = 4096;
    constexpr uint32_t kReductionScratchOffset = 65536;
    constexpr uint32_t kProductsBytes = kReductionScratchOffset - kProductsOffset;
    const uint32_t maxRows = kProductsBytes / (f * sizeof(float));
    const uint32_t batch = maxRows < 8 ? maxRows : 8;
    uint32_t row = nextRow ? *nextRow : worker * batch;
    if (row >= rows || row + Min(batch, rows - row) > readyRows) return;
    LocalTensor<float> products{TPosition::VECCALC, kProductsOffset, kProductsBytes / sizeof(float)};
    constexpr uint32_t kSumsOffset = 134144U;
    LocalTensor<float> sums{TPosition::VECCALC, kSumsOffset, 8};
    const bool cachedProducts = CacheDpProducts(a);
    BwdSwi swi;
    if (!cachedProducts) {
        BwdSwi::Arguments args;
        args.gatePlaneGmAddr = Addr(a.gate);
        args.upPlaneGmAddr = Addr(a.up);
        args.swigluLimit = a.limit > 0 ? a.limit : kMegaMoeSwigluLimitDisabled;
        args.savedGateUpMode = SaveMode();
        swi.Init(args);
        swi.UpdateNextProblem({0, 2 * f, a.hidden, 0});
        swi.SetDpInput(Addr(a.db));
    }

    SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
    // Product and route-map slots are disjoint from the grouped reduction scratch.
    constexpr uint32_t kGroupedScratchOffset = 140288U;
    constexpr uint32_t kGroupedScratchOverhead = 33U * 32U + 3U * 256U;
    constexpr uint32_t kUbBytes = 248U * 1024U;
    const uint32_t stride = workers * batch;
    const auto fitsGrouped = [&](uint32_t take) __aicore__ {
        return kGroupedScratchOffset + 2U * take * plan.width * sizeof(float) + kGroupedScratchOverhead <= kUbBytes;
    };
    const auto useNarrowGroupedBatch = [&]() __aicore__ {
        const uint32_t next = row + stride;
        return batch >= 2U && plan.width < f && maxBatches > 1U && next < rows &&
               next + Min(batch, rows - next) <= readyRows &&
               CeilDiv(f, plan.width) <= plan.stripesPerGroup && fitsGrouped(batch);
    };
    if (a.world <= 128U && !dxReady && cachedProducts && f % 256U == 0U &&
        a.mapStride <= kDpMapSlotBytes / (8U * sizeof(int32_t)) && (batch == 8U || useNarrowGroupedBatch())) {
        // MTE2 can preload the next batch without changing the selected row striping.
        static_assert(kReductionScratchOffset + kProductsBytes <= kDpMapBase);
        constexpr uint32_t kHalfTile = 128U;
        const uint32_t stripeCount = CeilDiv(f, plan.width);
        constexpr uint32_t kMaxColumns = kProductsBytes / (8U * sizeof(float));
        static_assert(kGroupedScratchOffset + kMaxColumns * (8U + 32U) + 33U * 32U <= kUbBytes);
        GlobalTensor<float> lo, hi;
        lo.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.db));
        hi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(DpHighPlane(a)));
        lo.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        hi.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        // The previous dP scatter, current reduction and next prefetch each
        // need their own route map. BF16 alternates cast outputs. FP32 has no
        // cast, so keep its previous AR result intact until the scalar read.
        const bool overlap = plan.width == f;
        constexpr uint32_t kResultStride = 256U;
        static_assert(kSumsOffset + 2U * kResultStride <= 135168U);
        const auto arResult = [&](uint32_t slot) __aicore__ {
            const uint32_t offset = kSumsOffset + (MegaMoeFlexTrain::Fp32Topk(a) ? slot * kResultStride : 0U);
            return LocalTensor<float>{TPosition::VECCALC, offset, 8};
        };
        const auto loadProducts = [&](uint32_t row, uint32_t slot, uint32_t map) __aicore__ {
            const auto event = slot ? EVENT_ID1 : EVENT_ID0;
            LocalTensor<float> view{TPosition::VECCALC, slot ? kReductionScratchOffset : kProductsOffset,
                                    kProductsBytes / sizeof(float)};
            const uint32_t take = rows - row < batch ? rows - row : batch;
            const auto offset = uint64_t(row) * f / 2U;
            const auto blocks = static_cast<uint16_t>(take * (f / 256U));
            const DataCopyExtParams copy{blocks, kHalfTile * sizeof(float), 0,
                                         kHalfTile * sizeof(float) / 32U, 0};
            const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            WaitFlag<HardEvent::V_MTE2>(event);
            DataCopyPad(view, lo[offset], copy, pad);
            DataCopyPad(view[kHalfTile], hi[offset], copy, pad);
            LoadDpMaps(row, take, DpMapSlot(map));
            SetFlag<HardEvent::MTE2_V>(event);
        };
        const auto eligible = [&](uint32_t start) __aicore__ {
            return start < rows && start + Min(batch, rows - start) <= readyRows;
        };
        uint32_t pendingRow = 0U, pendingCount = 0U, pendingSlot = 0U, pendingMap = 0U;
        uint32_t map = 0U;
        if (maxBatches && eligible(row)) loadProducts(row, 0U, map);
        for (uint32_t slot = 0U, count = 0U; count < maxBatches && eligible(row);
             row += stride, slot ^= 1U, ++count) {
            const auto event = slot ? EVENT_ID1 : EVENT_ID0;
            const uint32_t next = row + stride;
            const uint32_t nextMap = overlap ? (map == 2U ? 0U : map + 1U) : (slot ^ 1U);
            if (count + 1U < maxBatches && eligible(next)) loadProducts(next, slot ^ 1U, nextMap);
            LocalTensor<float> view{TPosition::VECCALC, slot ? kReductionScratchOffset : kProductsOffset,
                                    kProductsBytes / sizeof(float)};
            const uint32_t take = rows - row < batch ? rows - row : batch;
            WaitFlag<HardEvent::MTE2_V>(event);
            PipeBarrier<PIPE_V>();
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
            auto result = (plan.width == f) ? arResult(slot) : sums;
            if (plan.width == f && MegaMoeFlexTrain::Fp32Topk(a)) SyncFunc<HardEvent::S_V>();
            ReduceDualAxisRows(result, view, take, f, kGroupedScratchOffset);
#else
            if (plan.width == f) {
                uint32_t shape[2] = {take, f};
                auto result = arResult(slot);
                if (MegaMoeFlexTrain::Fp32Topk(a)) SyncFunc<HardEvent::S_V>();
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
                    result, view, view.ReinterpretCast<uint8_t>(), shape, false);
            } else if (stripeCount <= plan.stripesPerGroup && fitsGrouped(take)) {
                ReduceDpSingleGroupBatch(sums, view, take, f, plan.width, stripeCount, kGroupedScratchOffset);
            } else {
                for (uint32_t i = 0; i < take; ++i) {
                    auto sum = MegaMoeImpl::ReduceTopkGradGroupedRow(view[i * f], f, plan, kGroupedScratchOffset);
                    SyncFunc<HardEvent::V_S>();
                    sums.SetValue(i, sum.GetValue(0));
                    SyncFunc<HardEvent::S_V>();
                }
            }
#endif
            SetFlag<HardEvent::V_MTE2>(event);
            if (overlap) {
                // Queue this AR and any cast before scattering the preceding results.
                // Wait before advancing so the slot and its map are safe to read.
                if (!MegaMoeFlexTrain::Fp32Topk(a)) {
                    LocalTensor<bfloat16_t> compact{TPosition::VECOUT, 135168U + slot * 64U, 32};
                    PipeBarrier<PIPE_V>();
                    SyncFunc<HardEvent::S_V>();
                    Cast(compact, sums, RoundMode::CAST_RINT, take);
                }
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                if (pendingCount) SendDpRows(pendingRow, pendingCount, arResult(pendingSlot), pendingSlot, true, pendingMap);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                pendingRow = row;
                pendingCount = take;
                pendingSlot = slot;
                pendingMap = map;
            } else {
                SyncFunc<HardEvent::V_S>();
                SendDpRows(row, take, sums, slot, true);
            }
            map = nextMap;
        }
        if (pendingCount) SendDpRows(pendingRow, pendingCount, arResult(pendingSlot), pendingSlot, true, pendingMap);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
        if (nextRow) *nextRow = row;
        return;
    }
    // With the original synchronous loads, the reduction can reuse the original scratch.
    const uint32_t syncStripes = a.world > 128U && cachedProducts && f % 256U == 0U && plan.width < f
        ? CeilDiv(f, plan.width) : 0U;
    uint32_t dpSlot = 0U;
    for (uint32_t count = 0U; row < rows && count < maxBatches; row += workers * batch, dpSlot ^= 1U, ++count) {
        const uint32_t take = rows - row < batch ? rows - row : batch;
        if (row + take > readyRows || (dxReady && ReadGmByPassDCache(dxReady) >= dxColumns)) break;
        if (cachedProducts && f % 256U == 0) {
            constexpr uint32_t kHalfTile = 128;
            GlobalTensor<float> lo, hi;
            lo.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.db));
            hi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(DpHighPlane(a)));
            lo.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            hi.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            const uint64_t off = uint64_t(row) * f / 2U;
            const uint16_t blocks = static_cast<uint16_t>(take * (f / 256U));
            // Each GM plane is contiguous. Interleave its half-tiles in UB
            // without changing the feature order seen by ReduceSum.
            const DataCopyExtParams copy{blocks, kHalfTile * sizeof(float), 0,
                                         kHalfTile * sizeof(float) / 32U, 0};
            const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            SyncFunc<HardEvent::V_MTE2>();
            DataCopyPad(products, lo[off], copy, pad);
            DataCopyPad(products[kHalfTile], hi[off], copy, pad);
            SyncFunc<HardEvent::MTE2_V>();
        } else {
            for (uint32_t col = 0; col < f; col += 256) {
                const uint32_t cols = f - col < 256 ? f - col : 256;
                if (cachedProducts) {
                    GlobalTensor<float> lo, hi;
                    lo.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.db));
                    hi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(DpHighPlane(a)));
                    lo.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    hi.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    const uint32_t half = cols / 2;
                    const uint64_t off = (uint64_t(row) * f + col) / 2;
                    DataCopyExtParams p{uint16_t(take), half * 4, (f / 2 - half) * 4, (f - half) / 8, 0};
                    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
                    SyncFunc<HardEvent::V_MTE2>();
                    DataCopyPad(products[col], lo[off], p, pad);
                    DataCopyPad(products[col + half], hi[off], p, pad);
                    SyncFunc<HardEvent::MTE2_V>();
                } else {
                    swi.LoadDpProducts(row, col, take, cols, products);
                }
            }
        }
        PipeBarrier<PIPE_V>();
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
        ReduceDualAxisRows(sums, products, take, f, kReductionScratchOffset);
#else
        if (plan.width == f) {
            uint32_t shape[2] = {take, f};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
                sums, products, products.ReinterpretCast<uint8_t>(), shape, false);
        } else if (take > 1U && syncStripes && syncStripes <= plan.stripesPerGroup &&
                   kReductionScratchOffset + 2U * take * plan.width * sizeof(float) +
                       kGroupedScratchOverhead <= kDpMapBase) {
            ReduceDpSingleGroupBatch(sums, products, take, f, plan.width, syncStripes, kReductionScratchOffset);
        } else {
            for (uint32_t i = 0; i < take; ++i) {
                auto sum = MegaMoeImpl::ReduceTopkGradGroupedRow(products[i * f], f, plan, kReductionScratchOffset);
                SyncFunc<HardEvent::V_S>();
                sums.SetValue(i, sum.GetValue(0));
                SyncFunc<HardEvent::S_V>();
            }
        }
#endif
        SyncFunc<HardEvent::V_S>();
        SendDpRows(row, take, sums, dpSlot);
    }
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
    if (nextRow) *nextRow = row;
}

// All F1792 plans accepted by GroupedDpUb consist of one complete stripe
// group. Stage the eight rows stripe-major so a single AR call can reduce
// each stripe separately. Each final Add handles eight independent rows.
// Match ReduceTopkGradGroupedRow's leading fold and adjacent binary tree.
__aicore__ inline void ReduceGroupedDpBatch(LocalTensor<float> dst, LocalTensor<float> src, uint32_t width)
{
    constexpr uint32_t rows = DpUb::batch;
    constexpr uint32_t bank = rows * 1024U * sizeof(float);
    constexpr uint32_t base = GroupedDpUb::scratch;
    static_assert(rows == 8U && base + 2U * bank + 8U * rows * sizeof(float) <= DpUb::maps + DpUb::sendShift);
    LocalTensor<float> folded{TPosition::VECCALC, base, bank / sizeof(float)};
    LocalTensor<uint8_t> tmp{TPosition::VECCALC, base + bank, bank};
    LocalTensor<float> partial{TPosition::VECCALC, base + 2U * bank, rows * 8U};
    const uint32_t count = 1792U / width;
    const uint32_t main = width == 128U ? 8U : width == 256U ? 4U : width == 448U ? 2U : 1U;
    for (uint32_t j = 0; j < main; ++j) {
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t offset = i * 1792U + j * width;
            auto out = folded[(j * rows + i) * width];
            if (j + main < count) {
                AscendC::Add(out, src[offset], src[offset + main * width], width);
            } else {
                AscendC::Muls(out, src[offset], 1.0F, width);
            }
        }
    }
    PipeBarrier<PIPE_V>();
    uint32_t shape[2] = {main * rows, width};
    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(partial, folded, tmp, shape, false);
    PipeBarrier<PIPE_V>();
    for (uint32_t step = 1; step < main; step *= 2U) {
        for (uint32_t j = 0; j < main; j += 2U * step) {
            AscendC::Add(partial[j * rows], partial[j * rows], partial[(j + step) * rows], rows);
        }
        PipeBarrier<PIPE_V>();
    }
    AscendC::Muls(dst, partial, 1.0F, rows);
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::ComputeFlexDp(uint32_t worker, uint32_t workers, uint32_t* dxVisit,
                                                 uint32_t* dxSequence, uint32_t page, OwnerDpPair* pair)
{
    const bool wholePage = page != UINT32_MAX;
    const uint32_t total = Total();
    const uint32_t rows = wholePage ? page + FlexDpPages::rows : total;
    if (rows == 0) return;
    const uint32_t f = a.ffn;
    // The plan depends on all physical rows, never on the size of a page.
    if (!flexDpPlan_.width)
        flexDpPlan_ = MegaMoeBF16Impl::MakeTopkGradReductionPlan(total, f, VCores());
    const auto plan = flexDpPlan_;

    // The recompute path needs the Gate tile at 64 KiB. Cached FP32 products
    // can use that space and leave 32 KiB for grouped reduction before the
    // return maps at 128 KiB. Both paths preserve the column reduction order.
    static_assert(DpUb::end <= Catlass::Arch::Ascend950::UB_SIZE);
    constexpr uint32_t kProductsOffset = DpUb::products;
    constexpr uint32_t kGateOffset = DpUb::gate;
    constexpr uint32_t kCachedReductionOffset = DpUb::alternate;
    constexpr uint32_t kMaxBatchRows = DpUb::batch;
    constexpr uint32_t kFloatBytes = sizeof(float);
#if defined(DEEPEP_MEGAMOE_TRAIN_ONLY) && DEEPEP_MEGAMOE_TRAIN_ONLY
    // FlexBal requires F divisible by 256. Recompute also caches both
    // product planes in this case, with Gate as the high plane.
    constexpr bool cachedProducts = true;
#else
    const bool compressed = SaveMode() == kSaveMxFp8;
    const bool cachedProducts = CacheDpProducts(a);
#endif
    const uint32_t dpBatch = DpBatchRows(f);
    const uint32_t targetBatch = dpBatch ? dpBatch : kMaxBatchRows;
    const uint64_t fullBatchBytes = uint64_t(f) * targetBatch * kFloatBytes;
    const bool cachedProductsFit = a.balanceMap && cachedProducts && f % 256U == 0 &&
                                   fullBatchBytes > kGateOffset - kProductsOffset &&
                                   fullBatchBytes <= kCachedReductionOffset - kProductsOffset;
    const uint32_t reductionScratchOffset = cachedProductsFit ? kCachedReductionOffset : kGateOffset;
    const uint32_t productsBytes = reductionScratchOffset - kProductsOffset;
    const uint32_t maxRows = productsBytes / (f * kFloatBytes);
    const uint32_t batch = maxRows < targetBatch ? maxRows : targetBatch;
    LocalTensor<float> products{TPosition::VECCALC, kProductsOffset, productsBytes / kFloatBytes};
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
    const bool fullWidthReduce = true;
    const bool grouped1792 = false;
#else
    const bool fullWidthReduce = plan.width == f;
    const bool grouped1792 =
        DEEPEP_MEGAMOE_W8A8_OVERLAP_DP && UsesFlexVectorPath() && cachedProducts &&
        batch == kMaxBatchRows && a.mapStride <= 8U && !fullWidthReduce &&
        f == 1792U && GroupedDpUb::Supports(plan.width, plan.stripesPerGroup);
#endif
    const bool flexBatch = DEEPEP_MEGAMOE_W8A8_OVERLAP_DP && UsesFlexVectorPath() &&
                           cachedProducts && dpBatch != 0U && batch == dpBatch && a.mapStride <= 8U &&
                           (fullWidthReduce || grouped1792);
    // Standalone full-width dP can stage the next cached batch in the alternate
    // bank. Keep page service, dX polling and owner handoffs on their old paths.
    const bool prefetchMaps = flexBatch ||
        (DEEPEP_MEGAMOE_W8A8_OVERLAP_DP && !wholePage && !dxVisit && !pair &&
         a.balanceMap && a.flexbalFastPath && cachedProducts && a.mapStride <= 8U &&
         fullWidthReduce && f % 256U == 0 && fullBatchBytes <= kGateOffset - kProductsOffset &&
         UsesReplicaSchedule());
    const bool pipeline = prefetchMaps ||
                          (cachedProductsFit && fullWidthReduce && a.flexbalFastPath && UsesReplicaSchedule());
    const uint32_t sendShift = pipeline ? DpUb::sendShift : 0;
    // In the terminal dP pass scalar scatters the preceding batch while AR
    // reduces the next one. Keep either the BF16 cast or the original FP32
    // sums live alongside the matching map until the scatter has read them.
    const bool overlap = (a.backwardTransportFlags & kDpOverlap) && readyGrad_ && dxVisit && !wholePage &&
                         flexBatch && fullWidthReduce && a.mapStride <= 8U;
    const bool stageFp32 = overlap && MegaMoeFlexTrain::Fp32Topk(a);
    const uint32_t alternateOffset = grouped1792 ? GroupedDpUb::alternate : kCachedReductionOffset;
    LocalTensor<float> alternate{TPosition::VECCALC, alternateOffset, productsBytes / kFloatBytes};
#if !defined(DEEPEP_MEGAMOE_TRAIN_ONLY) || !DEEPEP_MEGAMOE_TRAIN_ONLY
    // Avoid constructing BwdSwi on the hot cachedProducts == true path.
#endif

    const auto loadCached = [&](LocalTensor<float> destination, uint32_t row, uint32_t take) __aicore__ {
        constexpr uint32_t kHalfTile = 128;
        GlobalTensor<float> lo, hi;
        lo.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.db));
        hi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(DpHighPlane(a)));
        lo.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        hi.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        const uint64_t off = uint64_t(row) * f / 2U;
        const uint16_t blocks = static_cast<uint16_t>(take * (f / 256U));
        // Interleave the GM half-tiles in UB without changing ReduceSum's column order.
        const DataCopyExtParams copy{blocks, kHalfTile * sizeof(float), 0,
                                     kHalfTile * sizeof(float) / 32U, 0};
        const DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        SyncFunc<HardEvent::V_MTE2>();
        DataCopyPad(destination, lo[off], copy, pad);
        DataCopyPad(destination[kHalfTile], hi[off], copy, pad);
    };
    const uint32_t base = wholePage ? page : flexDpPages_.TailRow(0U);
    const bool assist = pair && pair->tail.assistFirst != UINT32_MAX;
    const uint32_t first = assist ? pair->tail.assistFirst : base + worker * batch;
    uint32_t stride = workers * batch * (assist ? 2U : 1U);
    if (dxVisit || wholePage) {
        SyncFunc<HardEvent::MTE3_MTE2>();
        SyncFunc<HardEvent::S_MTE2>();
    }
    if (pipeline && first < rows) {
        loadCached(products, first, rows - first < batch ? rows - first : batch);
    }
    bool second = false;
    SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
    uint32_t dpSlot = 0U;
    DpWindow window(dpBatch ? dpBatch : DpUb::batch);
    uint32_t pendingTake = 0U;
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    uint32_t pendingRow = 0U;
#endif
    const auto waitCompact = []() __aicore__ {
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID4);
    };
    for (uint32_t row = first; row < rows; dpSlot ^= 1U) {
        // Acquire both results before reusing either event. Only the UB
        // contents of the previous bank stay live during the next reduction.
        if (pendingTake) waitCompact();
        const uint32_t shift = sendShift + (overlap ? dpSlot * DpUb::stageBytes : 0U);
        const uint32_t take = rows - row < batch ? rows - row : batch;
        // Both prefetch and the loop cursor must skip exactly the same pages.
        uint32_t next = wholePage ? row + stride : flexDpPages_.TailRow(row + stride);
        // The current batch belongs to this lane and may be prefetched.
        // Split only its untouched successor, before either prefetch path.
        if (pair && pair->tail.Probe(next, rows) &&
            ReadGmByPassDCache(pair->other) == int32_t(OwnerDpTail::finished)) {
            DataSyncBarrier<MemDsbT::ALL>();
            WriteGmByPassDCache(pair->mine, int32_t(next + OwnerDpTail::bias));
            DataSyncBarrier<MemDsbT::ALL>();
            next = pair->tail.Give(next, flexDpPages_);
            stride *= 2U;
        }
        const bool pollDx = dxVisit && *dxVisit < a.experts && window.PollAfterBatch(next < rows);
        auto current = second ? alternate : products;
        if (pipeline) {
            SyncFunc<HardEvent::MTE2_V>();
            // Queue this batch's small map before the next product load.
            // Scalar can scatter the sums without waiting for that load.
            if (prefetchMaps) {
                LoadFlexDpMaps(row, take, shift);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID4);
            }
            if (next < rows && !pollDx) {
                loadCached(second ? products : alternate, next, rows - next < batch ? rows - next : batch);
            }
            second = !second;
#if defined(DEEPEP_MEGAMOE_TRAIN_ONLY) && DEEPEP_MEGAMOE_TRAIN_ONLY
        } else {
#else
        } else if (cachedProducts && f % 256U == 0) {
#endif
            loadCached(products, row, take);
            SyncFunc<HardEvent::MTE2_V>();
#if !defined(DEEPEP_MEGAMOE_TRAIN_ONLY) || !DEEPEP_MEGAMOE_TRAIN_ONLY
        } else {
            for (uint32_t col = 0; col < f; col += 256) {
                const uint32_t cols = f - col < 256 ? f - col : 256;
                if (cachedProducts) {
                    GlobalTensor<float> lo, hi;
                    lo.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a.db));
                    hi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(DpHighPlane(a)));
                    lo.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    hi.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                    const uint32_t half = cols / 2;
                    const uint64_t off = (uint64_t(row) * f + col) / 2;
                    DataCopyExtParams p{uint16_t(take), half * 4, (f / 2 - half) * 4, (f - half) / 8, 0};
                    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
                    SyncFunc<HardEvent::V_MTE2>();
                    DataCopyPad(products[col], lo[off], p, pad);
                    DataCopyPad(products[col + half], hi[off], p, pad);
                    SyncFunc<HardEvent::MTE2_V>();
                } else {
                    BwdSwi swi;
                    BwdSwi::Arguments args;
                    args.gatePlaneGmAddr = Addr(compressed ? a.gateq : a.gate);
                    args.upPlaneGmAddr = Addr(compressed ? a.upq : a.up);
                    args.gateScaleGmAddr = Addr(a.sqg);
                    args.upScaleGmAddr = Addr(a.squ);
                    args.gateHighGmAddr = Addr(a.gateHigh);
                    args.upLowGmAddr = Addr(a.upLow);
                    args.upHighGmAddr = Addr(a.upHigh);
                    args.swigluLimit = a.limit > 0 ? a.limit : kMegaMoeSwigluLimitDisabled;
                    args.savedGateUpMode = SaveMode();
                    swi.Init(args);
                    swi.UpdateNextProblem({0, 2 * f, a.hidden, 0});
                    swi.SetDpInput(Addr(a.db));
                    swi.LoadDpProducts(row, col, take, cols, products);
                }
            }
#endif
        }
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
        const bool traceDp = timer_ && FlexPipeline(MegaMoeTransport::kFlexDp);
        MegaMoeBalance::GradientPoll reduce;
        if (traceDp) reduce.Start(timer_, MegaMoeTrainTimer::AIV_BW_DP_SEND, 0, row, take, 0x4404);
#endif
        LocalTensor<float> sums{TPosition::VECCALC, DpUb::sums + (stageFp32 ? shift : sendShift), kMaxBatchRows};
        if (stageFp32) SyncFunc<HardEvent::S_V>();
        PipeBarrier<PIPE_V>();
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
        // Both product banks are live when prefetching. A pipelined batch fits
        // eight rows of F <= 2944, so one row needs 64 partials and 8 result slots.
        constexpr uint32_t afterBanks = DpUb::alternate + (DpUb::alternate - DpUb::products);
        static_assert(afterBanks + (64U + 8U) * sizeof(float) <= DpUb::maps + DpUb::sendShift);
        ReduceDualAxisRows(sums, current, take, f, pipeline ? afterBanks : reductionScratchOffset);
#else
        if (plan.width == f) {
            uint32_t shape[2] = {take, f};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
                sums, current, current.ReinterpretCast<uint8_t>(), shape, false);
        } else if (grouped1792 && take == kMaxBatchRows) {
            ReduceGroupedDpBatch(sums, current, plan.width);
        } else if (grouped1792) {
            // The last 1-7 rows still have one complete stripe group each.
            // Reduce just the live rows into sums, preserving the per-row carry tree.
            ReduceDpSingleGroupBatch(sums, current, take, f, plan.width, plan.stripesPerGroup,
                                     GroupedDpUb::scratch);
        } else {
            for (uint32_t i = 0; i < take; ++i) {
                auto sum = MegaMoeImpl::ReduceTopkGradGroupedRow(current[i * f], f, plan, reductionScratchOffset);
                SyncFunc<HardEvent::V_S>();
                sums.SetValue(i, sum.GetValue(0));
                SyncFunc<HardEvent::S_V>();
            }
        }
#endif
        if (overlap) {
            if (!stageFp32) {
                LocalTensor<bfloat16_t> compact{TPosition::VECOUT, DpUb::compact + shift, 32};
                PipeBarrier<PIPE_V>();
                SyncFunc<HardEvent::S_V>();
                Cast(compact, sums, RoundMode::CAST_RINT, take);
            }
            SetFlag<HardEvent::V_S>(EVENT_ID4);
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
            reduce.Stop();
#endif
            if (pendingTake) {
                const uint32_t prev = dpSlot ^ 1U;
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
                if (traceDp)
                    reduce.Start(timer_, MegaMoeTrainTimer::AIV_BW_DP_SEND, 0, pendingRow, pendingTake, 0x4405);
#endif
                const uint32_t prevShift = sendShift + prev * DpUb::stageBytes;
                LocalTensor<float> prevSums{TPosition::VECCALC, DpUb::sums + prevShift, kMaxBatchRows};
                SendFlexDpRows(pendingTake, prevSums, prev, prevShift, !stageFp32);
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
                reduce.Stop();
#endif
            }
            pendingTake = take;
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
            pendingRow = row;
#endif
            // Never carry a staged batch across a dX poll, an assist pass
            // or the final drain. Both MTE3_S credits are joined below.
            if (pollDx || next >= rows) {
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
                if (traceDp) reduce.Start(timer_, MegaMoeTrainTimer::AIV_BW_DP_SEND, 0, row, take, 0x4405);
#endif
                waitCompact();
                SendFlexDpRows(take, sums, dpSlot, shift, !stageFp32);
                pendingTake = 0U;
            }
        } else {
            SyncFunc<HardEvent::V_S>();
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
            reduce.Stop();
            if (traceDp) reduce.Start(timer_, MegaMoeTrainTimer::AIV_BW_DP_SEND, 0, row, take, 0x4405);
#endif
            if (prefetchMaps) {
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID4);
            } else {
                LoadFlexDpMaps(row, take, sendShift);
                SyncFunc<HardEvent::MTE2_S>();
            }
            SendFlexDpRows(take, sums, dpSlot, sendShift);
        }
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
        reduce.Stop();
#endif
        if (pollDx) {
            // Release both MTE3_S credits, including event 3 used for UDMA
            // submissions. The dX payload stays in GM until the final quiet.
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
            while (SendNextDxRowGroup(*dxVisit, *dxSequence, false)) {}
            SyncFunc<HardEvent::MTE3_MTE2>();
            SyncFunc<HardEvent::S_MTE2>();
            if (pipeline) loadCached(second ? alternate : products, next, rows - next < batch ? rows - next : batch);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
        }
        row = next;
    }
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
}

// Token-direction MX quantization consumes complete 64-row groups.
__aicore__ inline void ZeroTokenTail(LocalTensor<uint16_t> tile, uint32_t columns, uint32_t validRows)
{
    if (validRows == 64) return;
    auto* values = reinterpret_cast<__ubuf__ uint16_t*>(tile.GetPhyAddr());
    __VEC_SCOPE__
    {
        uint32_t full = 64U;
        uint32_t live = validRows;
        auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        auto group = Reg::UpdateMask<uint16_t>(full);
        auto used = Reg::UpdateMask<uint16_t>(live);
        Reg::MaskReg padding;
        Reg::Xor(padding, group, used, all);
        Reg::RegTensor<uint16_t> zero;
        Reg::Duplicate(zero, uint16_t(0), all);
        for (uint16_t column = 0; column < columns; ++column) {
            Reg::DataCopy(values + column * 64U, zero, padding);
        }
    }
    PipeBarrier<PIPE_V>();
}

// Quantize Hp from the third UB tile before it is reused by SwiGLUGrad.
template <bool PreserveDUp>
__aicore__ inline bool FusedTrain::QuantizeHpUb(LocalTensor<bfloat16_t> hp, uint32_t stride, uint32_t e, uint32_t row,
                                                uint32_t column, uint32_t rows, uint32_t columns)
{
    constexpr bool aggressivePipe = true;
    if constexpr (PreserveDUp) {
        if (CanPipeHp(readyGrad_ && aggressivePipe, (a.backwardTransportFlags & kHpPipe) != 0U,
                      rows, columns, stride)) {
            const uint32_t before = PadBegin(e);
            QuantizeFullHp(hp, Addr(a.bt + uint64_t(before) * a.ffn), Addr(a.sbt + uint64_t(before / 32) * a.ffn),
                           TokenPitch(e), row, column);
            return true;
        }
    }
    using Layout = std::conditional_t<PreserveDUp, HpTokenQuantPreserveGradUbLayout, HpTokenQuantUbLayout>;
    static_assert(Layout::totalBytesWithClipMasks <= Catlass::Arch::Ascend950::UB_SIZE);
    LocalTensor<uint16_t> transposed{TPosition::VECCALC, Layout::transpose, 64 * 128};
    MegaMoeTrainW8A8Vec::TrainMxQuantWithLayout<Layout> hpQuant;
    const uint32_t pad = TokenPitch(e), before = PadBegin(e);
    if (aggressivePipe) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
    }
    uint32_t qSlot = 0U;
    for (uint32_t token = 0; token < rows; token += 64) {
        const uint32_t valid = rows - token < 64 ? rows - token : 64;
        for (uint32_t band = 0; band < columns; band += 128, qSlot ^= 1U) {
            const uint32_t cols = columns - band < 128 ? columns - band : 128;
            if (!aggressivePipe) SyncFunc<HardEvent::MTE3_V>();
            PipeBarrier<PIPE_V>();
            const uint64_t srcBase = reinterpret_cast<uint64_t>(hp.GetPhyAddr()) + uint64_t(token * stride + band) * 2;
            const uint64_t dstBase = reinterpret_cast<uint64_t>(transposed.GetPhyAddr());
            uint64_t dstList[16], srcList[16];
            for (uint32_t block = 0; block < 4; ++block) {
                for (uint32_t i = 0; i < 16; ++i) {
                    srcList[i] = srcBase + uint64_t(block * 16 + i) * stride * 2;
                    dstList[i] = dstBase + (i * 64 + block * 16) * 2;
                }
                TransDataTo5HD<uint16_t>(dstList, srcList,
                                         TransDataTo5HDParams{false, false, uint8_t(cols / 16), 64, 1});
            }
            PipeBarrier<PIPE_V>();
            ZeroTokenTail(transposed, cols, valid);
            if (aggressivePipe) {
                hpQuant.QuantizeTileSlot(qSlot, transposed.ReinterpretCast<bfloat16_t>(),
                                         Addr(a.bt + uint64_t(before) * a.ffn),
                                         Addr(a.sbt + uint64_t(before / 32) * a.ffn), cols, 64, pad,
                                         uint64_t(column + band) * pad + row + token, true, readyGrad_);
            } else {
                hpQuant.QuantizeTile(transposed.ReinterpretCast<bfloat16_t>(), Addr(a.bt + uint64_t(before) * a.ffn),
                                     Addr(a.sbt + uint64_t(before / 32) * a.ffn), cols, 64, pad,
                                     uint64_t(column + band) * pad + row + token, true);
            }
        }
    }
    if (aggressivePipe) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    }
    // Retire the quantized writes before the caller reuses the UB tiles.
    SyncFunc<HardEvent::MTE3_MTE2>();
    return false;
}

__aicore__ inline void FusedTrain::QuantizeDzTokens(LocalTensor<bfloat16_t> gate, LocalTensor<bfloat16_t> up,
                                                    uint32_t e, uint32_t localRow, uint32_t feature, uint32_t rows,
                                                    uint32_t cols, bool paired128, bool publishFeature)
{
    // QuantizeTileSlot reads no clip masks. The saved-mask decoder and Hp
    // consumer have retired before feature quantization starts. Both source
    // planes and all live quantizer scratch remain below this transpose.
    constexpr uint32_t ubEnd = Catlass::Arch::Ascend950::UB_SIZE;
    static_assert(ubEnd >= SavedGateUpQuantUbLayout::totalBytes + 128 * 128 * sizeof(uint16_t));
    static_assert(ubEnd >= SavedGateUpQuantUbLayout::totalBytesWithClipMasks + 64 * 128 * sizeof(uint16_t));
    static_assert(ubEnd % 32 == 0);
    const uint32_t depth = paired128 ? 128U : 64U;
    LocalTensor<uint16_t> transposed{TPosition::VECCALC, ubEnd - depth * 128U * 2U, depth * 128U};
    const uint32_t pad = TokenPitch(e), before = PadBegin(e);
    const uint32_t width = 2U * a.ffn;
    const auto q = Addr(a.zt + uint64_t(before) * width);
    const auto scale = Addr(a.szt + uint64_t(before / 32) * width);
    constexpr bool aggressivePipe = true;
    // Full tiles inherit the feature credits. In the ready path, seed
    // and drain short tiles only once. Legacy keeps its plane-major order
    // and independent credits, including for non-EP32 shapes.
    const uint32_t bands = (cols + 127U) / 128U;
    const uint32_t planes = readyGrad_ ? 2U : 1U;
    for (uint32_t firstPlane = 0; firstPlane < 2U; firstPlane += planes) {
        if (aggressivePipe && !paired128) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
        uint32_t qSlot = 0U;
        for (uint32_t token = 0; token < rows; token += depth) {
            const uint32_t validRows = rows - token < depth ? rows - token : depth;
            for (uint32_t part = 0; part < planes * bands; ++part, qSlot ^= 1U) {
                const DzTokenBand plane{firstPlane, part, bands};
                const uint32_t band = plane.column;
                const uint32_t columns = cols - band < 128 ? cols - band : 128;
                PipeBarrier<PIPE_V>();
                const auto src = plane.up ? up.GetPhyAddr() : gate.GetPhyAddr();
                const uint64_t srcBase = reinterpret_cast<uint64_t>(src) + uint64_t(token * cols + band) * 2;
                const uint64_t dstBase = reinterpret_cast<uint64_t>(transposed.GetPhyAddr());
                uint64_t dstList[16], srcList[16];
                for (uint32_t block = 0; block < depth / 16U; ++block) {
                    for (uint32_t i = 0; i < 16; ++i) {
                        srcList[i] = srcBase + uint64_t(block * 16 + i) * cols * 2;
                        dstList[i] = dstBase + (i * depth + block * 16) * 2;
                    }
                    TransDataTo5HD<uint16_t>(dstList, srcList,
                                             TransDataTo5HDParams{false, false, uint8_t(columns / 16), uint16_t(depth), 1});
                }
                PipeBarrier<PIPE_V>();
                if (!paired128) ZeroTokenTail(transposed, columns, validRows);
                const uint64_t offset = plane.Offset(feature, a.ffn, pad, localRow + token);
                if (aggressivePipe) {
                    quant.QuantizeTileSlot(qSlot, transposed.ReinterpretCast<bfloat16_t>(), q, scale,
                                           columns, depth, pad, offset, true, readyGrad_);
                } else {
                    quant.QuantizeTile(transposed.ReinterpretCast<bfloat16_t>(), q, scale, columns, 64, pad, offset, true);
                }
                // The ticket was enqueued before the first transpose. dX can
                // proceed as soon as the two feature stores retire.
                if (publishFeature && !firstPlane && !token && !part) {
                    WaitFlag<HardEvent::MTE3_S>(EVENT_ID7);
                    PublishDzFeature(e, localRow, rows, feature);
                }
            }
        }
        if (aggressivePipe && !paired128) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
    }
}

__aicore__ inline void FusedTrain::TokenQuantRange(uint64_t source, uint64_t q, uint64_t scale, uint32_t width,
                                                   uint32_t worker, uint32_t workers, uint32_t expert)
{
    if (!workers || worker >= workers) return;
    // A scheduler-selected subset of AIVs prepares wgrad independently of
    // dX and Combine. Each expert's token axis has separate 64-row padding.
    // [64 tokens,128 features] -> [128 features,64 tokens], using the same
    // 16x16 transpose and MX quantizer as the validated ordinary path.
    for (uint32_t e = 0; e < a.experts; ++e) {
        if (expert != 0xffffffffU && e != expert) continue;
        TokenQuantRows(source, q, scale, width, worker, workers, Rows(e), Begin(e), PadBegin(e), TokenPitch(e));
    }
}

DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void FusedTrain::TokenQuantRows(uint64_t source, uint64_t q, uint64_t scale, uint32_t width,
                                                  uint32_t worker, uint32_t workers, uint32_t rows, uint32_t firstRow,
                                                  uint32_t paddedBefore, uint32_t pitch)
{
    const uint32_t pad = (rows + 63) / 64 * 64;
    const uint32_t stride = pitch ? pitch : pad;
    constexpr uint32_t tileRows = 128;
    constexpr uint32_t matBytes = tileRows * 128U * sizeof(uint16_t);  // 32 KiB
    static_assert(32768U + 2U * matBytes <= MegaMoeTrainW8A8::SavedGateUpQuantUbLayout::gateData,
                  "TokenQuantRows 2x32 KiB matrix ping-pong must fit below quant scratch");
    LocalTensor<uint16_t> input{TPosition::VECIN, 0, tileRows * 128};
    const uint32_t bands = (width + 127) / 128;
    const uint32_t tokenTiles = (pad + tileRows - 1) / tileRows;
    const uint32_t totalTasks = bands * tokenTiles;
    if (worker >= totalTasks) return;
    auto loadMat = [&](uint32_t t, uint32_t slot) __aicore__ {
        const uint32_t band = t % bands;
        const uint32_t token = (t / bands) * tileRows;
        const uint32_t depth = pad - token < tileRows ? pad - token : tileRows;
        const uint32_t feature = band * 128U;
        const uint32_t columns = width - feature < 128U ? width - feature : 128U;
        const uint32_t validRows = rows - token < depth ? rows - token : depth;
        const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
        LocalTensor<uint16_t> mat{TPosition::VECIN, 32768U + slot * matBytes, tileRows * 128U};
        WaitFlag<HardEvent::V_MTE2>(ev);
        if (validRows < depth) {
            Duplicate(mat, uint16_t(0), depth * 128U);
            SyncFunc<HardEvent::V_MTE2>();
        }
        GlobalTensor<uint16_t> src;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(source) + uint64_t(firstRow + token) * width + feature);
        src.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        if (validRows) {
            DataCopyPad(
                mat, src,
                DataCopyExtParams{uint16_t(validRows), columns * 2U, (width - columns) * 2U, (128U - columns) * 2U / 32U, 0},
                DataCopyPadExtParams<uint16_t>{false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(ev);
    };
    constexpr bool aggressivePipe = true;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    if (aggressivePipe) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
    }
    loadMat(worker, 0U);
    uint32_t slot = 0U;
    for (uint32_t task = worker; task < totalTasks; task += workers, slot ^= 1U) {
        const uint32_t nextTask = task + workers;
        bool prefetchedNext = false;
        if (aggressivePipe && nextTask < totalTasks) {
            const uint32_t nToken = (nextTask / bands) * tileRows;
            const uint32_t nDepth = pad - nToken < tileRows ? pad - nToken : tileRows;
            const uint32_t nValid = rows - nToken < nDepth ? rows - nToken : nDepth;
            if (nValid == nDepth) {
                loadMat(nextTask, slot ^ 1U);
                prefetchedNext = true;
            }
        }
        const uint32_t band = task % bands;
        const uint32_t token = (task / bands) * tileRows;
        const uint32_t depth = pad - token < tileRows ? pad - token : tileRows;
        const uint32_t feature = band * 128U;
        const uint32_t columns = width - feature < 128U ? width - feature : 128U;
        const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
        LocalTensor<uint16_t> mat{TPosition::VECIN, 32768U + slot * matBytes, tileRows * 128U};
        WaitFlag<HardEvent::MTE2_V>(ev);
        uint64_t dstList[16], srcList[16];
        const uint64_t srcBase = reinterpret_cast<uint64_t>(mat.GetPhyAddr());
        const uint64_t dstBase = reinterpret_cast<uint64_t>(input.GetPhyAddr());
        for (uint32_t tokenBlock = 0; tokenBlock < depth / 16U; ++tokenBlock) {
            for (uint32_t i = 0; i < 16U; ++i) {
                srcList[i] = srcBase + (tokenBlock * 16U + i) * 128U * 2U;
                dstList[i] = dstBase + (i * depth + tokenBlock * 16U) * 2U;
            }
            TransDataTo5HD<uint16_t>(dstList, srcList,
                                     TransDataTo5HDParams{false, false, uint8_t(columns / 16U), uint16_t(depth), 1});
        }
        SetFlag<HardEvent::V_MTE2>(ev);
        PipeBarrier<PIPE_V>();
        if (aggressivePipe) {
            quant.QuantizeTileSlot(slot, input.ReinterpretCast<bfloat16_t>(), Addr(q + uint64_t(paddedBefore) * width),
                                   Addr(scale + uint64_t(paddedBefore / 32U) * width), columns, depth, stride,
                                   uint64_t(feature) * stride + token, true);
        } else {
            quant.QuantizeTile(input.ReinterpretCast<bfloat16_t>(), Addr(q + uint64_t(paddedBefore) * width),
                               Addr(scale + uint64_t(paddedBefore / 32U) * width), columns, depth, stride,
                               uint64_t(feature) * stride + token, true);
        }
        if (nextTask < totalTasks && !prefetchedNext) {
            loadMat(nextTask, slot ^ 1U);
        }
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    if (aggressivePipe) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    }
}

__aicore__ inline void FusedTrain::DecodeRange(uint64_t q, uint64_t scale, uint64_t out, uint32_t width,
                                               uint32_t worker, uint32_t workers, uint32_t rows)
{
    if (!workers || worker >= workers) return;
    // Identical decode and BF16 rounding to Decode(), with an explicit AIV
    // partition. The caller joins all decoder workers before consuming out.
    LocalTensor<int8_t> data{TPosition::VECIN, 0, 8192};
    LocalTensor<int8_t> scales{TPosition::VECIN, 8192, 256};
    LocalTensor<bfloat16_t> scaleBf{TPosition::VECCALC, 12288, 512};
    LocalTensor<float> scaleFp{TPosition::VECCALC, 16384, 1024};
    LocalTensor<float> decoded{TPosition::VECCALC, 32768, 8192};
    LocalTensor<bfloat16_t> bf{TPosition::VECOUT, 65536, 8192};
    const uint64_t total = uint64_t(rows == 0xffffffffU ? Total() : rows) * width;
    for (uint64_t off = uint64_t(worker) * 8192; off < total; off += uint64_t(workers) * 8192) {
        const uint32_t n = total - off < 8192 ? total - off : 8192;
        const uint32_t groups = n / 32;
        GlobalTensor<int8_t> gd, gs;
        gd.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(q) + off);
        gs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(scale) + off / 32);
        gd.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        gs.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        SyncFunc<HardEvent::MTE3_MTE2>();
        SyncFunc<HardEvent::V_MTE2>();
        DataCopyPad(data, gd, DataCopyExtParams{1, n, 0, 0, 0}, DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
        DataCopyPad(scales, gs, DataCopyExtParams{1, groups, 0, 0, 0}, DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
        SyncFunc<HardEvent::MTE2_V>();
        auto source = reinterpret_cast<__ubuf__ fp8_e4m3fn_t*>(data.GetPhyAddr());
        auto scaleSource = reinterpret_cast<__ubuf__ fp8_e8m0_t*>(scales.GetPhyAddr());
        auto sbf = reinterpret_cast<__ubuf__ bfloat16_t*>(scaleBf.GetPhyAddr());
        auto sfp = reinterpret_cast<__ubuf__ float*>(scaleFp.GetPhyAddr());
        auto dst = reinterpret_cast<__ubuf__ float*>(decoded.GetPhyAddr());
        __VEC_SCOPE__
        {
            static constexpr Reg::CastTrait cast = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                    Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            for (uint16_t begin = 0; begin < groups; begin += 32) {
                const uint32_t count = groups - begin < 32 ? groups - begin : 32;
                uint32_t rem = count;
                auto mask = Reg::UpdateMask<bfloat16_t>(rem);
                Reg::RegTensor<fp8_e8m0_t> se;
                Reg::RegTensor<bfloat16_t> sw, sr;
                Reg::RegTensor<float> sf;
                Reg::DataCopy<fp8_e8m0_t, Reg::LoadDist::DIST_UNPACK_B8>(se, scaleSource + begin);
                Reg::Cast<bfloat16_t, fp8_e8m0_t, cast>(sw, se, mask);
                Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_INTLV_B16>(sbf + begin * 2, sw, sw, mask);
                Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
                rem = count * 2;
                auto fmask = Reg::UpdateMask<float>(rem);
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sr, sbf + begin * 2);
                Reg::Cast<float, bfloat16_t, cast>(sf, sr, fmask);
                Reg::DataCopy<float, Reg::StoreDist::DIST_INTLV_B32>(sfp + begin * 4, sf, sf, fmask);
            }
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            uint32_t remaining = n;
            for (uint16_t i = 0; i < (n + 63) / 64; ++i) {
                auto mask = Reg::UpdateMask<float>(remaining);
                Reg::RegTensor<float> s, x, result;
                Reg::RegTensor<fp8_e4m3fn_t> qv;
                Reg::DataCopy<float, Reg::LoadDist::DIST_E2B_B32>(s, sfp + i * 8);
                Reg::DataCopy<fp8_e4m3fn_t, Reg::LoadDist::DIST_UNPACK4_B8>(qv, source + i * 64);
                Reg::Cast<float, fp8_e4m3fn_t, cast>(x, qv, mask);
                Reg::Mul(result, s, x, mask);
                Reg::DataCopy(dst + i * 64, result, mask);
            }
        }
        PipeBarrier<PIPE_V>();
        Cast(bf, decoded, RoundMode::CAST_RINT, n);
        SyncFunc<HardEvent::V_MTE3>();
        GlobalTensor<bfloat16_t> go;
        go.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out) + off);
        go.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        DataCopyPad(go, bf, DataCopyExtParams{1, n * 2, 0, 0, 0});
        SyncFunc<HardEvent::MTE3_V>();
    }
}

__aicore__ inline void FusedTrain::TokenQuantTile(uint64_t source, uint64_t q, uint64_t scale, uint32_t width,
                                                  uint32_t e, uint32_t localRow, uint32_t feature, uint32_t rows,
                                                  uint32_t cols)
{
    const uint32_t expertRows = Rows(e);
    if (!rows || !cols || localRow >= expertRows || feature >= width) return;
    // localRow is 64-aligned. rows spans complete 64-token groups, except
    // the true expert tail; all valid rows of those groups must be ready.
    // feature is 64-aligned and cols <= 256. Do not quantize a partial live
    // token group: its scale must include every token belonging to it.
    const uint32_t endRow = rows < expertRows - localRow ? localRow + rows : expertRows;
    const uint32_t endFeature = cols < width - feature ? feature + cols : width;
    const uint32_t pad = TokenPitch(e);
    const uint32_t paddedBefore = PadBegin(e);
    LocalTensor<uint16_t> input{TPosition::VECIN, 0, 8192};
    LocalTensor<uint16_t> matrix{TPosition::VECIN, 32768, 8192};
    for (uint32_t token = localRow; token < endRow; token += 64) {
        const uint32_t validRows = endRow - token < 64 ? endRow - token : 64;
        for (uint32_t band = feature; band < endFeature; band += 128) {
            const uint32_t columns = endFeature - band < 128 ? endFeature - band : 128;
            SyncFunc<HardEvent::MTE2_V>();
            Duplicate(matrix, uint16_t(0), 8192);
            SyncFunc<HardEvent::V_MTE2>();
            GlobalTensor<uint16_t> src;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(source) + uint64_t(Begin(e) + token) * width + band);
            src.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad(
                matrix, src,
                DataCopyExtParams{uint16_t(validRows), columns * 2, (width - columns) * 2, (128 - columns) * 2 / 32, 0},
                DataCopyPadExtParams<uint16_t>{false, 0, 0, 0});
            SyncFunc<HardEvent::MTE2_V>();
            uint64_t dstList[16], srcList[16];
            const uint64_t srcBase = reinterpret_cast<uint64_t>(matrix.GetPhyAddr());
            const uint64_t dstBase = reinterpret_cast<uint64_t>(input.GetPhyAddr());
            for (uint32_t tokenBlock = 0; tokenBlock < 4; ++tokenBlock) {
                for (uint32_t i = 0; i < 16; ++i) {
                    srcList[i] = srcBase + (tokenBlock * 16 + i) * 128 * 2;
                    dstList[i] = dstBase + (i * 64 + tokenBlock * 16) * 2;
                }
                TransDataTo5HD<uint16_t>(dstList, srcList,
                                         TransDataTo5HDParams{false, false, uint8_t(columns / 16), 64, 1});
            }
            PipeBarrier<PIPE_V>();
            quant.QuantizeTile(input.ReinterpretCast<bfloat16_t>(), Addr(q + uint64_t(paddedBefore) * width),
                               Addr(scale + uint64_t(paddedBefore / 32) * width), columns, 64, pad,
                               uint64_t(band) * pad + token, true);
        }
    }
}
