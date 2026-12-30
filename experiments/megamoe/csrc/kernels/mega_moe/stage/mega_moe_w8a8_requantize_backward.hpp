// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Received feature-oriented FP8 -> BF16 UB -> token-oriented FP8.
#pragma once

template <uint32_t TileRows, uint32_t TileColumns, bool DyPipe>
__aicore__ inline void FusedTrain::RequantizeTokenTiles(uint64_t input, uint64_t inputScale, uint64_t output,
                                                        uint64_t outputScale, uint32_t width, uint32_t worker,
                                                        uint32_t workers, uint32_t expert, bool gradient, bool waitReplay)
{
    if (!workers || worker >= workers) return;
    constexpr bool wide = TileColumns > 128;
    constexpr uint32_t tileElements = TileRows * TileColumns;
    constexpr uint32_t scaleOffset = wide ? tileElements : 32768;
    constexpr uint32_t decodedOffset = wide ? scaleOffset + TileRows * 32 : 65536;
    constexpr uint32_t transposeOffset = decodedOffset + tileElements * sizeof(bfloat16_t);
    constexpr uint32_t quantOffset = transposeOffset + tileElements * sizeof(uint16_t);
    using StandardLayout = std::conditional_t<wide, SinglePlaneQuantUbLayout<TileColumns, TileRows, quantOffset>,
                                              SavedGateUpQuantUbLayout>;
    using Layout = std::conditional_t<DyPipe, DyPipeUbLayout, StandardLayout>;
    static_assert(!DyPipe || (TileRows == 128U && TileColumns == 256U && decodedOffset == DyPipeUbLayout::decoded &&
                             transposeOffset == DyPipeUbLayout::transpose && quantOffset == DyPipeUbLayout::gateData));
    static_assert(tileElements <= scaleOffset && scaleOffset + TileRows * 32 <= decodedOffset);
    static_assert(quantOffset <= Layout::gateData && Layout::totalBytes <= Catlass::Arch::Ascend950::UB_SIZE);
    MegaMoeTrainW8A8Vec::TrainMxQuantWithLayout<Layout, !wide> tokenQuant;
    // X uses the same disjoint decode, transpose and store banks as piped
    // dY. A prefetched X panel still acquires its replay group before DMA.
    const bool prefetch = a.flexbalFastPath && (gradient ? !waitReplay : DyPipe);
    LocalTensor<int8_t> data{TPosition::VECIN, 0, tileElements};
    // Short per-row scale DMA occupies one 32-byte UB block per row.
    LocalTensor<int8_t> scales{TPosition::VECIN, scaleOffset, TileRows * 32};
    LocalTensor<bfloat16_t> bf{TPosition::VECCALC, decodedOffset, tileElements};
    // The overlapped path keeps the transpose disjoint from the FP8 input.
    LocalTensor<uint16_t> transposed{TPosition::VECCALC, prefetch ? transposeOffset : 0U, tileElements};
    for (uint32_t e = 0; e < a.experts; ++e) {
        if (expert != 0xffffffffU && expert != e) continue;
        const uint32_t rows = Rows(e), pad = (rows + 63) / 64 * 64, before = PadBegin(e);
        // Counts/offsets are immutable for this invocation. Resolve reused
        // expert bands once, not via scalar GM reads in every transpose tile.
        const uint64_t gradientData = gradient ? DqData(e) : 0;
        const uint64_t gradientScale = gradient ? DqScale(e) : 0;
        const uint32_t bands = (width + TileColumns - 1) / TileColumns;
        const uint32_t firstRow = gradient ? 0 : Begin(e);
        const uint32_t packed = gradient ? a.dyRowBytes : a.replayRowBytes;
        const uint32_t dataPitch = packed ? packed : width;
        const uint32_t scalePitch = packed ? packed : width / 32U;
        const uint32_t tasks = bands * ((pad + TileRows - 1) / TileRows);
        // Only whole X256 experts reach this specialization. A run may
        // cross a feature boundary, so replay groups are not monotone.
        const bool xStripes = DyPipe && !gradient && waitReplay && UsesXStripes(e, rows);
        const bool stripes = xStripes ||
            (gradient && TileRows == 128U && TileColumns == 256U && prefetch && UsesDyStripes(e, rows));
        const DyStripePlan plan(rows);
        const uint32_t start = stripes ? worker * plan.run : worker;
        const uint32_t marks = gradient && !waitReplay && !stripes && TileRows == 128U && TileColumns == 256U
                                   ? HotDyMarks(e, rows) : 0U;
        const uint32_t span = (HotDyReads::rowsPerMark / 128U) * bands;
        uint32_t mark = 0, boundary = span;
        uint32_t slot = 0, pendingCount = 0, pendingStripe = 0;
        const auto retireStripe = [&]() __aicore__ {
            if (!pendingCount) return;
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID6);
            // One ticket covers both data and scales. The observed last
            // publication on each boundary stripe bounds its release time.
#ifdef DEEPEP_MEGAMOE_TIMER
            MegaMoeTrainTimerPassiveScope release(xStripes && (pendingStripe == 0 || pendingStripe + 1U == bands)
                ? timer_ : nullptr, MegaMoeTrainTimer::AIV_BW_DISPATCH, e, 0, pendingCount,
                pendingStripe * 256U, 128, 256, plan.depth, 256, 0x4282);
#endif
            auto* line = xStripes ? XStripeLine(e, pendingStripe) : DyStripeLine(e, pendingStripe);
            DataSyncBarrier<MemDsbT::ALL>();
            AscendC::AtomicAdd(line, static_cast<int32_t>(pendingCount));
            DataSyncBarrier<MemDsbT::ALL>();
            pendingCount = 0;
        };
        if constexpr (DyPipe) {
            if (start >= tasks) continue;
            // Entry is between retired gradient tiles. Keep MTE3_V credits
            // distinct from the single MTE3_S stripe publication ticket.
            SyncFunc<HardEvent::MTE3_V>();
            SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
        uint32_t readyGroup = UINT32_MAX;
        const auto load = [&](uint32_t task) __aicore__ {
            const uint32_t feature = (stripes ? task / plan.depth : task % bands) * TileColumns;
            const uint32_t token = (stripes ? task % plan.depth : task / bands) * TileRows;
            if (waitReplay && readyGroup != token / 256U) {
                readyGroup = token / 256U;
                const uint32_t remaining = rows - readyGroup * 256U;
                WaitReplayRows(e, readyGroup, remaining < 256U ? remaining : 256U);
            }
            const uint32_t depth = pad - token < TileRows ? pad - token : TileRows;
            const uint32_t columns = width - feature < TileColumns ? width - feature : TileColumns;
            const uint32_t valid = rows - token < depth ? rows - token : depth;
            // Padding is a real zero operand, never a read across experts.
            if (valid < depth || columns < TileColumns) {
                Duplicate(data.ReinterpretCast<uint8_t>(), uint8_t(0), tileElements);
                Duplicate(scales.ReinterpretCast<uint8_t>(), uint8_t(127), TileRows * 32);
            }
            SyncFunc<HardEvent::V_MTE2>();
            const uint64_t row = uint64_t(firstRow) + token;
            const uint64_t dataAddress = (gradient ? gradientData : input) + row * dataPitch + feature;
            const uint64_t scaleAddress = (gradient ? gradientScale : inputScale) + row * scalePitch + feature / 32U;
            GlobalTensor<int8_t> gd, gs;
            gd.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dataAddress));
            gs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(scaleAddress));
            gd.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            gs.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad(data, gd, DataCopyExtParams{uint16_t(valid), columns, dataPitch - columns, (TileColumns - columns) / 32, 0},
                        DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
            DataCopyPad(scales, gs, DataCopyExtParams{uint16_t(valid), columns / 32, scalePitch - columns / 32U, 0, 0},
                        DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
        };
        if (prefetch && start < tasks) load(start);
        for (uint32_t task = start; task < tasks;) {
            const uint32_t next = stripes ? plan.Next(task, workers) : task + workers;
            const uint32_t feature = (stripes ? task / plan.depth : task % bands) * TileColumns;
            const uint32_t token = (stripes ? task % plan.depth : task / bands) * TileRows;
            const uint32_t depth = pad - token < TileRows ? pad - token : TileRows;
            const uint32_t columns = width - feature < TileColumns ? width - feature : TileColumns;
            MegaMoeTrainTimerPassiveScope timer(waitReplay && task == start ? timer_ : nullptr,
                                                MegaMoeTrainTimer::AIV_BW_DISPATCH, e, token, TileRows, feature,
                                                TileRows, TileColumns, 0, 0, 0x2053);
            if constexpr (DyPipe) {
                // V-only quantization scratch reuses the previous BF16 decode.
                // GM sources live in two separate slots above the transpose.
                PipeBarrier<PIPE_V>();
            } else {
                SyncFunc<HardEvent::MTE3_V>();
            }
            if (!prefetch) load(task);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
            // Row-major task IDs advance by 32 even under lane rotation.
            // Each lane crosses every complete mark exactly once. Both GM
            // reads have retired, and decode only needs the captured UB data.
            if (mark < marks && next >= boundary) {
                SyncFunc<HardEvent::MTE2_S>();
                DataSyncBarrier<MemDsbT::ALL>();
                AscendC::AtomicAdd(DyStripeLine(e, mark), int32_t(1));
                DataSyncBarrier<MemDsbT::ALL>();
                ++mark;
                boundary += span;
            }
            MegaMoeTrainW8A8Vec::DecodeMxFp8Rows(data, scales, bf, depth, TileColumns);
            PipeBarrier<PIPE_V>();
            // Decode retires all FP8 and scale reads. The next MTE2 load can
            // run alongside the transpose and token quantization of this tile.
            if (prefetch && next < tasks) load(next);
            uint64_t dstList[16], srcList[16];
            const uint64_t srcBase = reinterpret_cast<uint64_t>(bf.GetPhyAddr());
            const uint64_t dstBase = reinterpret_cast<uint64_t>(transposed.GetPhyAddr());
            for (uint32_t block = 0; block < depth / 16; ++block) {
                for (uint32_t i = 0; i < 16; ++i) {
                    srcList[i] = srcBase + (block * 16 + i) * TileColumns * 2;
                    dstList[i] = dstBase + (i * depth + block * 16) * 2;
                }
                TransDataTo5HD<uint16_t>(dstList, srcList,
                                         TransDataTo5HDParams{false, false, uint8_t(columns / 16), uint16_t(depth), 1});
            }
            PipeBarrier<PIPE_V>();
            if constexpr (DyPipe) {
                tokenQuant.QuantizeTileSlot(slot, transposed.ReinterpretCast<bfloat16_t>(),
                    Addr(output + uint64_t(before) * width), Addr(outputScale + uint64_t(before / 32) * width),
                    columns, depth, TokenPitch(e), uint64_t(feature) * TokenPitch(e) + token, true, true);
                slot ^= 1U;
                retireStripe();
            } else {
                tokenQuant.QuantizeTile(transposed.ReinterpretCast<bfloat16_t>(), Addr(output + uint64_t(before) * width),
                                   Addr(outputScale + uint64_t(before / 32) * width), columns, depth, TokenPitch(e),
                                   uint64_t(feature) * TokenPitch(e) + token, true);
            }
            if (stripes) {
                const uint32_t count = plan.PublishCount(task);
                if (count) {
                    // Both FP8 and E8M0 planes, including the zero padded K tail.
                    if constexpr (DyPipe) {
                        SetFlag<HardEvent::MTE3_S>(EVENT_ID6);
                        pendingCount = count;
                        pendingStripe = feature / 256U;
                    } else {
                        SyncFunc<HardEvent::MTE3_S>();
                        DataSyncBarrier<MemDsbT::ALL>();
                        AscendC::AtomicAdd(DyStripeLine(e, feature / 256U), static_cast<int32_t>(count));
                        DataSyncBarrier<MemDsbT::ALL>();
                    }
                }
            }
            task = next;
        }
        if constexpr (DyPipe) {
            retireStripe();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
            SyncFunc<HardEvent::MTE3_MTE2>();
        }
    }
}

__aicore__ inline void FusedTrain::RequantizeToken(uint64_t input, uint64_t inputScale, uint64_t output,
                                                   uint64_t outputScale, uint32_t width, uint32_t worker,
                                                   uint32_t workers, uint32_t expert, bool gradient, bool waitReplay,
                                                   uint32_t skipTasks, uint32_t taskLimit)
{
    if (!workers || worker >= workers) return;
    // Reuse the two 256-feature store banks for complete X experts.
    // Keep narrow panels for short experts and partial cursor ranges. The
    // physical offset rotates the extra panels, without changing row pitch.
    if (!gradient && waitReplay && readyGrad_ && a.flexbalFastPath &&
        width == a.hidden && width % 256U == 0U && workers == kFlexWorkers &&
        expert < a.experts && !skipTasks && taskLimit == UINT32_MAX) {
        const uint32_t bands = width / 256U;
        if (((Rows(expert) + 127U) / 128U) * bands >= workers) {
            const uint32_t phase = ((PadBegin(expert) / 128U) * bands) % workers;
            const uint32_t lane = (worker + workers - phase) % workers;
            RequantizeTokenTiles<128, 256, true>(input, inputScale, output, outputScale, width,
                                                 lane, workers, expert, false, true);
            return;
        }
    }
    // Admitted FlexBal dY can feed the wider panel from its current-call
    // feature planes. Other routes use the upstream double-buffered decoder.
    if (gradient && a.flexbalFastPath) {
        if (expert < a.experts && width % 256 == 0 &&
            uint64_t(width / 256) * ((uint64_t(Rows(expert)) + 127U) / 128U) >= workers) {
            bool paired = false;
            uint32_t lane = worker;
            if (readyGrad_ && !waitReplay && workers == kFlexWorkers) {
                DyPipeRotation rotation;
                if (a.backwardTransportFlags & kDyPipe) {
                    // Preserve the explicit all-expert pipeline and its exact prefix.
                    paired = true;
                    for (uint32_t i = 0; i < expert; ++i) {
                        const uint32_t rows = Rows(i);
                        rotation.Advance(rows, UsesDyStripes(i, rows), width / 256U);
                    }
                } else {
                    // Complete runs over successive experts can otherwise leave the
                    // same lanes an extra run every time. Phase by the local slot,
                    // without scanning the prefix or changing stripe publication.
                    const uint32_t rows = Rows(expert);
                    const DyStripePlan plan(rows);
                    const uint32_t runs = (width / 256U) * (plan.depth / plan.run);
                    paired = rows % (128U * plan.run) == 0U && runs % kFlexWorkers != 0U &&
                             UsesDyStripes(expert, rows);
                    if (paired) rotation.prefix = expert * runs;
                }
                if (paired) lane = rotation.Lane(worker);
            }
            if (paired) {
                RequantizeTokenTiles<128, 256, true>(input, inputScale, output, outputScale, width, lane,
                                                     workers, expert, true, false);
            } else {
                RequantizeTokenTiles<128, 256>(input, inputScale, output, outputScale, width, worker, workers, expert,
                                               gradient, waitReplay);
            }
        } else {
            RequantizeTokenTiles<128, 128>(input, inputScale, output, outputScale, width, worker, workers, expert,
                                          gradient, waitReplay);
        }
        return;
    }
    worker += skipTasks * workers;
    constexpr uint32_t tileRows = 128, tileColumns = 128;
    constexpr uint32_t tileElements = tileRows * tileColumns;
    constexpr uint32_t scaleBytes = tileRows * 32U;
    constexpr uint32_t ppSlotBytes = tileElements + scaleBytes;  // 20 KiB per slot
    constexpr uint32_t ppBase = 65536U;
    static_assert(ppBase + 2U * ppSlotBytes <= MegaMoeTrainW8A8::SavedGateUpQuantUbLayout::gateData,
                  "RequantizeToken 2x20 KiB ping-pong must fit below quant scratch (128 KiB)");
    LocalTensor<uint16_t> transposed{TPosition::VECIN, 0, tileElements};
    LocalTensor<bfloat16_t> bf{TPosition::VECCALC, 32768U, tileElements};
    for (uint32_t e = 0; e < a.experts; ++e) {
        if (expert != 0xffffffffU && expert != e) continue;
        const uint32_t rows = Rows(e), pad = (rows + 63) / 64 * 64, before = PadBegin(e);
        const uint32_t stride = TokenPitch(e);
        const uint64_t gradientData = gradient ? DqData(e) : 0;
        const uint64_t gradientScale = gradient ? DqScale(e) : 0;
        const uint32_t bands = (width + 127) / 128;
        const uint32_t firstRow = gradient ? 0 : Begin(e);
        // For a direct GET the two streams start H bytes apart but advance
        // by the same physical pitch. Do not divide the row offset by 32.
        const uint32_t packed = gradient ? a.dyRowBytes : a.replayRowBytes;
        const uint32_t dataPitch = packed ? packed : width;
        const uint32_t scalePitch = packed ? packed : width / 32U;
        const uint32_t tasks = bands * ((pad + tileRows - 1) / tileRows);
        // The prefetch and the main loop must stop at the very same frontier.
        const uint32_t totalTasks = tasks < taskLimit ? tasks : taskLimit;
        uint32_t readyGroup = UINT32_MAX;
        auto issueLoad = [&](uint32_t t, uint32_t slot) __aicore__ {
            const uint32_t feature = (t % bands) * 128U, token = (t / bands) * tileRows;
            const uint32_t group = token / 256U;
            if (waitReplay && readyGroup != group) {
                const uint32_t remaining = rows - group * 256U;
                WaitReplayRows(e, group, remaining < 256U ? remaining : 256U);
                readyGroup = group;
            }
            const uint32_t depth = pad - token < tileRows ? pad - token : tileRows;
            const uint32_t columns = width - feature < 128U ? width - feature : 128U;
            const uint32_t valid = rows - token < depth ? rows - token : depth;
            const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
            const uint32_t base = ppBase + slot * ppSlotBytes;
            LocalTensor<int8_t> dBuf{TPosition::VECIN, base, tileElements};
            LocalTensor<int8_t> sBuf{TPosition::VECIN, base + tileElements, scaleBytes};
            WaitFlag<HardEvent::V_MTE2>(ev);
            if (valid < depth || columns < 128U) {
                Duplicate(dBuf.ReinterpretCast<uint8_t>(), uint8_t(0), tileElements);
                Duplicate(sBuf.ReinterpretCast<uint8_t>(), uint8_t(127), scaleBytes);
                SyncFunc<HardEvent::V_MTE2>();
            }
            const uint64_t row = uint64_t(firstRow) + token;
            const uint64_t dataAddress = (gradient ? gradientData : input) + row * dataPitch + feature;
            const uint64_t scaleAddress = (gradient ? gradientScale : inputScale) + row * scalePitch + feature / 32U;
            GlobalTensor<int8_t> gd, gs;
            gd.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dataAddress));
            gs.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(scaleAddress));
            gd.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            gs.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            DataCopyPad(dBuf, gd, DataCopyExtParams{uint16_t(valid), columns, dataPitch - columns, (128U - columns) / 32U, 0},
                        DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
            DataCopyPad(sBuf, gs, DataCopyExtParams{uint16_t(valid), columns / 32U, scalePitch - columns / 32U, 0, 0},
                        DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(ev);
        };
        if (worker >= totalTasks) continue;
        const bool aggressivePipe = (a.hidden < 7168U) || (a.tokens < 2048U);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        if (aggressivePipe) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
        issueLoad(worker, 0U);
        uint32_t slot = 0U;
        for (uint32_t task = worker; task < totalTasks; task += workers, slot ^= 1U) {
            const uint32_t nextTask = task + workers;
            bool prefetchedNext = false;
            if (aggressivePipe && nextTask < totalTasks) {
                const uint32_t nFeature = (nextTask % bands) * 128U, nToken = (nextTask / bands) * tileRows;
                const uint32_t nDepth = pad - nToken < tileRows ? pad - nToken : tileRows;
                const uint32_t nCols = width - nFeature < 128U ? width - nFeature : 128U;
                const uint32_t nValid = rows - nToken < nDepth ? rows - nToken : nDepth;
                if (nValid == nDepth && nCols == 128U) {
                    issueLoad(nextTask, slot ^ 1U);
                    prefetchedNext = true;
                }
            }
            const uint32_t feature = (task % bands) * 128U, token = (task / bands) * tileRows;
            const uint32_t depth = pad - token < tileRows ? pad - token : tileRows;
            const uint32_t columns = width - feature < 128U ? width - feature : 128U;
            const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
            const uint32_t base = ppBase + slot * ppSlotBytes;
            LocalTensor<int8_t> dBuf{TPosition::VECIN, base, tileElements};
            LocalTensor<int8_t> sBuf{TPosition::VECIN, base + tileElements, scaleBytes};
            MegaMoeTrainTimerPassiveScope timer(waitReplay && task == worker ? timer_ : nullptr,
                                                MegaMoeTrainTimer::AIV_BW_DISPATCH, e, token, tileRows, feature,
                                                tileRows, tileColumns, 0, 0, 0x2053);
            WaitFlag<HardEvent::MTE2_V>(ev);
            MegaMoeTrainW8A8Vec::DecodeMxFp8Rows(dBuf, sBuf, bf, depth, 128U);
            SetFlag<HardEvent::V_MTE2>(ev);
            PipeBarrier<PIPE_V>();
            uint64_t dstList[16], srcList[16];
            const uint64_t srcBase = reinterpret_cast<uint64_t>(bf.GetPhyAddr());
            const uint64_t dstBase = reinterpret_cast<uint64_t>(transposed.GetPhyAddr());
            for (uint32_t block = 0; block < depth / 16U; ++block) {
                for (uint32_t i = 0; i < 16U; ++i) {
                    srcList[i] = srcBase + (block * 16U + i) * 128U * 2U;
                    dstList[i] = dstBase + (i * depth + block * 16U) * 2U;
                }
                TransDataTo5HD<uint16_t>(dstList, srcList,
                                         TransDataTo5HDParams{false, false, uint8_t(columns / 16U), uint16_t(depth), 1});
            }
            PipeBarrier<PIPE_V>();
            if (aggressivePipe) {
                quant.QuantizeTileSlot(slot, transposed.ReinterpretCast<bfloat16_t>(),
                                       Addr(output + uint64_t(before) * width),
                                       Addr(outputScale + uint64_t(before / 32U) * width), columns, depth, stride,
                                       uint64_t(feature) * stride + token, true, readyGrad_);
            } else {
                quant.QuantizeTile(transposed.ReinterpretCast<bfloat16_t>(), Addr(output + uint64_t(before) * width),
                                   Addr(outputScale + uint64_t(before / 32U) * width), columns, depth, stride,
                                   uint64_t(feature) * stride + token, true);
            }
            if (nextTask < totalTasks && !prefetchedNext) {
                issueLoad(nextTask, slot ^ 1U);
            }
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        if (aggressivePipe) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
        }
    }
}
