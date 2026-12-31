// Copyright (c) 2026, Lu Lu
#pragma once
#include "common/mega_moe_shared_bf16_job_rotation.hpp"
#include "common/mega_moe_w8a8_wgrad_schedule.hpp"
#include "common/mega_moe_flexbal_training.hpp"
#include "common/mega_moe_utils.hpp"
#include "timer/ascend_timer_device.hpp"
#include "catlass_gmm/mega_moe_bf16_catlass_impl.hpp"
#include "catlass_gmm/mega_moe_w8a8_catlass_backward.hpp"
#include "epilogue/block_epilogue_mx_quant_backward.hpp"
#include "epilogue/quant/swiglu_fp32_mxfp8_quant.hpp"
#include "stage/mega_moe_shared_saved_gate_up.hpp"

namespace MegaMoeSharedBF16 {
using namespace AscendC;
using MegaMoeImpl::SharedBF16Args;
using MegaMoeImpl::SharedMXPair;
using SharedHpQuant = MegaMoeTrainW8A8Vec::TrainMxQuant;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
using Arch = Catlass::Arch::Ascend950;
using Policy = MegaMoeBF16ForwardCatlassImpl::DispatchPolicy;
using L1 = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<256>>;
using L0 = tla::Shape<tla::Int<128>, tla::Int<256>, tla::Int<64>>;
using WideL1 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<256>>;
using WideL0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<64>>;
using Swizzle = Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

static constexpr Reg::DivSpecificMode kDivMode{Reg::MaskMergeMode::ZEROING, true};

static constexpr Reg::CastTrait toFloat{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                        RoundMode::UNKNOWN};
static constexpr Reg::CastTrait toBF{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                     RoundMode::CAST_RINT};

template <class LA, class LB, class Result>
struct Copy : Catlass::Gemm::Tile::PackedTileCopyTla<Arch, bfloat16_t, LA, bfloat16_t, LB, Result, Row, void> {
    using Base = Catlass::Gemm::Tile::PackedTileCopyTla<Arch, bfloat16_t, LA, bfloat16_t, LB, Result, Row, void>;
    template <class C>
    using CopyL0CToDst = Catlass::Gemm::Tile::CopyL0CToGmTla<Arch, typename Base::TensorL0C, C,
                                                             Catlass::Gemm::Tile::ScaleGranularity::NO_QUANT, false>;
};

template <bool CacheReads = false, class Element = bfloat16_t>
__aicore__ inline GlobalTensor<Element> Plane(uint64_t address)
{
    GlobalTensor<Element> result;
    result.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(address));
    if constexpr (!CacheReads) result.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    return result;
}

template <class LA, class LB, bool CacheReads = false, bool PublishRows = false, bool WaitRows = false,
          class Result = bfloat16_t, bool WideM = false, bool RotateJobs = false>
__aicore__ inline void Matmul(Catlass::Arch::Resource<Arch>& resource, uint64_t left, uint64_t right, uint64_t out,
                              uint32_t m, uint32_t n, uint32_t k, __gm__ int32_t* rowReady = nullptr,
                              uint32_t producers = 0, uint64_t previousTiles = 0)
{
    using L1Shape = std::conditional_t<WideM, WideL1, L1>;
    using L0Shape = std::conditional_t<WideM, WideL0, L0>;
    using MM = Catlass::Gemm::Block::BlockMmadTla<Policy, L1Shape, L0Shape, bfloat16_t, bfloat16_t, Result, void,
                                                  Copy<LA, LB, Result>>;
    MM mm(resource);
    auto a =
        tla::MakeTensor(Plane<CacheReads>(left), tla::MakeLayout<bfloat16_t, LA>(m, k), Catlass::Arch::PositionGM{});
    auto b =
        tla::MakeTensor(Plane<CacheReads>(right), tla::MakeLayout<bfloat16_t, LB>(k, n), Catlass::Arch::PositionGM{});
    auto c = tla::MakeTensor(Plane<false, Result>(out), tla::MakeLayout<Result, Row>(m, n),
                             Catlass::Arch::PositionGM{});
    constexpr uint32_t tileM = WideM ? 256U : MegaMoeImpl::kBf16SharedDownRows;
    constexpr uint32_t tileN = MegaMoeImpl::kBf16SharedDownColumns;
    Swizzle scheduler({m, n, k}, Catlass::MakeCoord(tileM, tileN));
    uint32_t previousRow = UINT32_MAX;
    uint32_t firstJob = GetBlockIdx();
    if constexpr (RotateJobs) {
        static_assert(WideM && !PublishRows);
        firstJob = MegaMoeImpl::SharedWeightFirstJob(firstJob, GetBlockNum(), previousTiles);
    }
    for (uint32_t job = firstJob; job < scheduler.GetCoreLoops(); job += GetBlockNum()) {
        auto coord = scheduler.GetBlockCoord(job);
        auto shape = scheduler.GetActualBlockShape(coord);
        if constexpr (WaitRows) {
            if (coord.m() != previousRow) {
                MegaMoeImpl::WaitUntilGmFlagAtLeast(rowReady + coord.m() * MegaMoeImpl::INT_CACHELINE, producers);
                previousRow = coord.m();
            }
        }
        const uint32_t i = coord.m() * tileM, j = coord.n() * tileN;
        auto aa = tla::GetTile(a, tla::MakeCoord(i, 0U), tla::MakeShape(shape.m(), shape.k()));
        auto bb = tla::GetTile(b, tla::MakeCoord(0U, j), tla::MakeShape(shape.k(), shape.n()));
        auto cc = tla::GetTile(c, tla::MakeCoord(i, j), tla::MakeShape(shape.m(), shape.n()));
        mm(aa, bb, cc, shape);
        if constexpr (PublishRows) {
            MegaMoeImpl::SyncFuncStatic<HardEvent::FIX_S, EVENT_ID0>();
            DataSyncBarrier<MemDsbT::ALL>();
            AtomicAdd(rowReady + coord.m() * MegaMoeImpl::INT_CACHELINE, int32_t(1));
            DataSyncBarrier<MemDsbT::ALL>();
        }
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void WeightMatmul(Catlass::Arch::Resource<Arch>& resource, uint64_t left, uint64_t right, uint64_t out,
                                    uint32_t m, uint32_t n, uint32_t k, bool fp32, bool wideM = false,
                                    bool rotateJobs = false, uint64_t previousTiles = 0)
{
    if (fp32) {
        if (wideM && rotateJobs) Matmul<Col, Row, true, false, false, float, true, true>(
            resource, left, right, out, m, n, k, nullptr, 0, previousTiles);
        else if (wideM) Matmul<Col, Row, true, false, false, float, true>(resource, left, right, out, m, n, k);
        else Matmul<Col, Row, true, false, false, float>(resource, left, right, out, m, n, k);
    } else {
        if (wideM && rotateJobs) Matmul<Col, Row, true, false, false, bfloat16_t, true, true>(
            resource, left, right, out, m, n, k, nullptr, 0, previousTiles);
        else if (wideM) Matmul<Col, Row, true, false, false, bfloat16_t, true>(resource, left, right, out, m, n, k);
        else Matmul<Col, Row, true>(resource, left, right, out, m, n, k);
    }
}

__aicore__ inline SharedMXPair Offset(SharedMXPair pair, uint64_t elements)
{
    return {pair.data + elements, pair.scale + elements / 32};
}

__aicore__ inline SharedMXPair DxWeight(const SharedBF16Args& s, uint32_t plane)
{
    const uint64_t offset = uint64_t(plane) * s.f * (s.interleavedDgrad ? 1U : s.h);
    return Offset(s.mxW1T, offset);
}

__aicore__ inline void MXMatmul(MegaMoeTrainW8A8::KernelGemm& gemm, SharedMXPair x, SharedMXPair w, uint64_t y,
                                uint32_t m, uint32_t n, uint32_t k, bool syncEnd = true, bool cacheScaleB = false,
                                bool weightOrder = false, bool fp32 = false, uint32_t firstJob = 0xffffffffU,
                                uint32_t weightPitch = 0)
{
    auto params = MegaMoeTrainW8A8::MakeParams(
        reinterpret_cast<GM_ADDR>(x.data), reinterpret_cast<GM_ADDR>(w.data),
        reinterpret_cast<GM_ADDR>(x.scale), reinterpret_cast<GM_ADDR>(w.scale),
        reinterpret_cast<GM_ADDR>(y), m, n, k);
    if (weightPitch) {
        params.layoutB = tla::MakeLayout<MegaMoeTrainW8A8::Data, Col>(weightPitch, n);
        params.layoutMxScaleB = tla::MakeMxScaleLayout<MegaMoeTrainW8A8::Scale, Col, true>(weightPitch / 32U, n);
    }
    const uint32_t jobs =
        firstJob == 0xffffffffU ? 0xffffffffU : ((m + 255U) / 256U) * ((n + 255U) / 256U);
    const bool deferredSync = firstJob != 0xffffffffU && syncEnd;
    if (fp32) {
        gemm.Run<false, float>(params, firstJob, 0xffffffffU, 0, jobs, weightOrder,
                               syncEnd && !deferredSync, cacheScaleB);
    } else {
        gemm.Run(params, firstJob, 0xffffffffU, 0, jobs, weightOrder, syncEnd && !deferredSync, cacheScaleB);
    }
    if (deferredSync) AscendC::PipeBarrier<PIPE_ALL>();
}

template <bool Rebuild, class Layout>
__aicore__ inline void MxProjections(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource,
                                     uint32_t xRowBytes)
{
    constexpr bool rowMajor = std::is_same_v<Layout, Row>;
    MegaMoeTrainW8A8::KernelGemmFor<Layout> gemm(resource);
    const uint32_t mTiles = (s.m + 255U) / 256U;
    const uint32_t nTiles = (s.f + 255U) / 256U;
    const uint32_t sideTiles = mTiles * nTiles;
    // During recomputation the row's dHp flags also release Gate/Up to AIV.
    // Start both planes on the dHp tile owner, including partial last rounds.
    const uint32_t upBase = Rebuild ? (sideTiles + GetBlockNum() - 1U) / GetBlockNum() * GetBlockNum() : sideTiles;
    const uint32_t totalTiles = upBase + sideTiles;
    const auto params = [&](SharedMXPair w, uint64_t y) __aicore__ {
        const auto x = reinterpret_cast<GM_ADDR>(s.mxX.data);
        const auto sx = reinterpret_cast<GM_ADDR>(s.mxX.scale);
        const auto b = reinterpret_cast<GM_ADDR>(w.data);
        const auto sb = reinterpret_cast<GM_ADDR>(w.scale);
        const auto out = reinterpret_cast<GM_ADDR>(y);
        return MegaMoeTrainW8A8::MakeReceivedParams<Layout>(
            x, b, sx, sb, out, s.m, s.f, s.h, xRowBytes, rowMajor ? 2U * s.f : s.f);
    };
    const auto p0 = params(s.mxW1, s.gateUp);
    const auto w1 = rowMajor ? SharedMXPair{s.mxW1.data + s.f, s.mxW1.scale + 2U * s.f}
                             : Offset(s.mxW1, uint64_t(s.f) * s.h);
    const auto p1 = params(w1, s.gateUp + uint64_t(s.m) * s.f * 2U);
    for (uint32_t job = GetBlockIdx(); job < totalTiles; job += GetBlockNum()) {
        if constexpr (Rebuild) {
            if (job >= sideTiles && job < upBase) continue;
        }
        const bool s1 = job >= upBase;
        const uint32_t rem = s1 ? (job - upBase) : job;
        gemm.Run(s1 ? p1 : p0, rem, rem / nTiles, rem % nTiles, 0xffffffffU, false, false, true);
        const uint32_t next = job + GetBlockNum();
        if (next < totalTiles && (!Rebuild || next < sideTiles || next >= upBase)) {
            const bool ns1 = next >= upBase;
            const uint32_t nrem = ns1 ? (next - upBase) : next;
            gemm.PrefetchNext(ns1 ? p1 : p0, nrem, nrem / nTiles, nrem % nTiles, false, true, true);
        }
    }
}

template <bool Rebuild = false>
__aicore__ inline void Projections(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource,
                                   uint32_t xRowBytes = 0)
{
    if (MegaMoeFlexTrain::kOnly || s.mxX.data) {
        if (s.rowMajorForward) MxProjections<Rebuild, Row>(s, resource, xRowBytes);
        else MxProjections<Rebuild, Col>(s, resource, xRowBytes);
        return;
    }
    for (uint32_t i = 0; i < 2; ++i) {
        Matmul<Row, Col>(resource, s.x, s.w1 + uint64_t(i) * s.f * s.h * 2, s.gateUp + uint64_t(i) * s.m * s.f * 2, s.m,
                         s.f, s.h);
    }
}

__aicore__ inline void Fence()
{
    PipeBarrier<PIPE_ALL>();
    DataSyncBarrier<MemDsbT::ALL>();
    SyncAll<false>();
}

template <bool Packet = false>
__aicore__ inline void QuantizeFeatures(uint64_t src, SharedMXPair dst, uint32_t rows, uint32_t width, uint32_t worker,
                                        uint32_t workers, uint32_t packetBytes = 0)
{
    using Layout = MegaMoeTrainW8A8::SavedGateUpQuantUbLayout;
    // A packet is owned by one producer from its first FP8 byte through its last padding byte.
    const uint32_t columns = Packet ? width : Layout::kColumns;
    const uint32_t pitch = Packet ? packetBytes : columns;
    MegaMoeTrainW8A8Vec::TrainMxQuant quant;
    // Full 3-stage pipeline: 2x64 KiB BF16 inputs [0, 128 KiB) + 2x32 KiB MXFP8 outputs [128 KiB, 192 KiB).
    static_assert(2U * Layout::kElements * sizeof(bfloat16_t) <= Layout::gateData,
                  "QuantizeFeatures double-buffered input must fit before gateData");
    const uint64_t elements = uint64_t(rows) * width;
    const uint64_t tiles = Packet ? rows : elements / columns;
    const uint64_t begin = tiles * worker / workers;
    const uint64_t end = tiles * (worker + 1) / workers;
    if (begin < end) {
        uint32_t batch = Layout::kRows;
        if constexpr (Packet) {
            const uint32_t dataRows = Layout::kElements / width;
            const uint32_t scaleRows = Layout::kRows * 32U / (pitch - width);
            const uint32_t limit = dataRows < scaleRows ? dataRows : scaleRows;
            const uint32_t localRows = static_cast<uint32_t>(end - begin);
            const uint32_t batches = (localRows + limit - 1U) / limit;
            batch = (localRows + batches - 1U) / batches;
        }
        auto srcGm = Plane(src);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        auto issueIn = [&](uint64_t idx, uint32_t slot) __aicore__ {
            const uint32_t count = end - idx < batch ? uint32_t(end - idx) : batch;
            const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
            LocalTensor<bfloat16_t> buf{TPosition::VECIN, slot * Layout::kElements * uint32_t(sizeof(bfloat16_t)),
                                        Layout::kElements};
            WaitFlag<HardEvent::V_MTE2>(ev);
            DataCopy(buf, srcGm[idx * columns], count * columns);
            SetFlag<HardEvent::MTE2_V>(ev);
        };
        issueIn(begin, 0U);
        uint32_t slot = 0U;
        for (uint64_t i = begin; i < end; slot ^= 1U) {
            const uint32_t count = end - i < batch ? uint32_t(end - i) : batch;
            const uint64_t next = i + count;
            if (next < end) issueIn(next, slot ^ 1U);
            const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
            LocalTensor<bfloat16_t> buf{TPosition::VECIN, slot * Layout::kElements * uint32_t(sizeof(bfloat16_t)),
                                        Layout::kElements};
            WaitFlag<HardEvent::MTE2_V>(ev);
            quant.QuantizeTileSlot<Packet>(slot, buf, reinterpret_cast<GM_ADDR>(dst.data),
                                           reinterpret_cast<GM_ADDR>(dst.scale), count, columns, pitch, i * pitch, true);
            SetFlag<HardEvent::V_MTE2>(ev);
            i = next;
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    }
    LocalTensor<bfloat16_t> ub{TPosition::VECIN, 0, Layout::kElements};
    const uint32_t tail = Packet ? 0U : elements % columns;
    if (tail && worker + 1 == workers) {
        const uint64_t offset = tiles * columns;
        MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
        DataCopy(ub, Plane(src)[offset], tail);
        MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
        quant.QuantizeOne(ub, reinterpret_cast<GM_ADDR>(dst.data), reinterpret_cast<GM_ADDR>(dst.scale), tail, tail,
                          offset, true);
    }
    PipeBarrier<PIPE_ALL>();
}

// Local MLP weights are unscaled BF16. Match the framework's FP32 activation and inclusive clamp gradient.
template <bool Backward, bool QuantizeDz = false>
DEEPEP_MEGAMOE_FLEX_STAGE
__aicore__ inline void Activation(const SharedBF16Args& s, uint32_t worker = GetBlockIdx(),
                                  uint32_t workers = 2 * GetBlockNum(), uint64_t end = UINT64_MAX,
                                  uint64_t begin = 0)
{
    static_assert(!QuantizeDz || Backward);
    constexpr uint32_t block = QuantizeDz ? 8192 : 1024;
    constexpr uint32_t planeBytes = block * sizeof(bfloat16_t);
    using QuantLayout = MegaMoeTrainW8A8::SavedGateUpQuantUbLayout;
    static_assert(6 * planeBytes <= QuantLayout::gateData);
    static_assert(block <= QuantLayout::kElements && block % QuantLayout::kColumns == 0);
    using PackedTile = SavedGateUpTile<block, 6 * planeBytes>;
    static_assert(6 * planeBytes + PackedTile::kBytes <= QuantLayout::gateData);
    const bool packed = Backward && s.savedGateUp != 0;
    const uint64_t size = uint64_t(s.m) * s.f;
    const uint64_t stop = end < size ? end : size;
    LocalTensor<bfloat16_t> gate{TPosition::VECIN, 0, block}, up{TPosition::VECIN, planeBytes, block},
        grad{TPosition::VECIN, 2 * planeBytes, block}, act{TPosition::VECOUT, 3 * planeBytes, block},
        dg{TPosition::VECOUT, 4 * planeBytes, block}, du{TPosition::VECOUT, 5 * planeBytes, block};
    auto g = reinterpret_cast<__ubuf__ bfloat16_t*>(gate.GetPhyAddr());
    auto u = reinterpret_cast<__ubuf__ bfloat16_t*>(up.GetPhyAddr());
    auto dy = reinterpret_cast<__ubuf__ bfloat16_t*>(grad.GetPhyAddr());
    auto z = reinterpret_cast<__ubuf__ bfloat16_t*>(act.GetPhyAddr());
    auto dzg = reinterpret_cast<__ubuf__ bfloat16_t*>(dg.GetPhyAddr());
    auto dzu = reinterpret_cast<__ubuf__ bfloat16_t*>(du.GetPhyAddr());
    const float bound = s.limit > 0 ? s.limit : 0x1.fffffep127f;
    const bool clipped = s.limit > 0;
    if constexpr (!Backward) {
        if (s.mxActivation.data && (stop - begin) % 64U == 0U) {
            constexpr uint32_t kFp32OutOff = 2U * planeBytes;
            constexpr uint32_t kFp32ScaleOff = kFp32OutOff + block;
            LocalTensor<int8_t> qOut{TPosition::VECOUT, kFp32OutOff, block};
            LocalTensor<int8_t> qScale{TPosition::VECOUT, kFp32ScaleOff, block / 32U};
            GlobalTensor<int8_t> gmData, gmScale;
            gmData.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(s.mxActivation.data));
            gmScale.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(s.mxActivation.scale));
            gmData.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
            gmScale.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
            for (uint64_t i = begin + uint64_t(worker) * block; i < stop; i += uint64_t(workers) * block) {
                const uint32_t count = stop - i < block ? static_cast<uint32_t>(stop - i) : block;
                MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
                MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_V, EVENT_ID0>();
                DataCopy(gate, Plane(s.gateUp)[i], count);
                DataCopy(up, Plane(s.gateUp)[size + i], count);
                MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
                if (s.savedGateUp) SavedGateUp(s).Save(gate, up, i, count, s.limit);
                AscendC::SetCtrlSpr<60, 60>(0);
                MegaMoeImpl::MxQuant::SwiGluFp32ToMxFp8Row<false>(
                    g, u, reinterpret_cast<__ubuf__ uint8_t*>(qOut.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int16_t*>(qScale.GetPhyAddr()), nullptr, 1U, count, count, count, bound);
                MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
                DataCopyPad(gmData[i], qOut, DataCopyExtParams{1, count, 0, 0, 0});
                DataCopyPad(gmScale[i / 32U], qScale, DataCopyExtParams{1, count / 32U, 0, 0, 0});
            }
            PipeBarrier<PIPE_ALL>();
            return;
        }
    }
    for (uint64_t i = begin + uint64_t(worker) * block; i < stop; i += uint64_t(workers) * block) {
        const uint32_t count = stop - i < block ? stop - i : block;
        const uint16_t vectors = count / 64;  // F is an aligned BF16 GEMM width.
        MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
        MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_V, EVENT_ID0>();
        if (packed) {
            PackedTile().Load(s, i, count);
        } else {
            DataCopy(gate, Plane(s.gateUp)[i], count);
            DataCopy(up, Plane(s.gateUp)[size + i], count);
        }
        if constexpr (Backward) DataCopy(grad, Plane(s.dh)[i], count);
        MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
        if constexpr (Backward) {
            if (packed) PackedTile().Decode(gate, up, count, clipped);
        } else {
            if (s.savedGateUp) SavedGateUp(s).Save(gate, up, i, count, s.limit);
        }
        __VEC_SCOPE__
        {
            for (uint16_t j = 0; j < vectors; ++j) {
                const uint32_t off = j * 64U;
                auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                Reg::RegTensor<bfloat16_t> tmp;
                Reg::RegTensor<float> rawG, rawU, gf, uf, one, zero, hi, lo, sig, silu, t, dh, gradG, gradU;
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, g + off);
                Reg::Cast<float, bfloat16_t, toFloat>(rawG, tmp, mask);
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, u + off);
                Reg::Cast<float, bfloat16_t, toFloat>(rawU, tmp, mask);
                Reg::Duplicate(hi, bound, mask);
                Reg::Duplicate(lo, -bound, mask);
                Reg::Duplicate(one, 1.0f, mask);
                Reg::Min(gf, rawG, hi, mask);
                Reg::Min(uf, rawU, hi, mask);
                Reg::Max(uf, uf, lo, mask);
                Reg::Muls(t, gf, -1.0f, mask);
                Reg::Exp(t, t, mask);
                Reg::Adds(t, t, 1.0f, mask);
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
                Reg::Div(sig, one, t, mask);
                Reg::Mul(silu, gf, sig, mask);
                Reg::Mul(t, silu, uf, mask);
                Reg::Cast<bfloat16_t, float, toBF>(tmp, t, mask);
                Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(z + off, tmp, mask);
                if constexpr (Backward) {
                    Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, dy + off);
                    Reg::Cast<float, bfloat16_t, toFloat>(dh, tmp, mask);
                    Reg::Mul(gradU, dh, silu, mask);
                    Reg::Sub(t, one, sig, mask);
                    Reg::Mul(t, gf, t, mask);
                    Reg::Adds(t, t, 1.0f, mask);
                    Reg::Mul(gradG, dh, uf, mask);
                    Reg::Mul(gradG, gradG, sig, mask);
                    Reg::Mul(gradG, gradG, t, mask);
#else
                if (clipped) {
                    Reg::Adds(uf, uf, 0.0f, mask);
                    if constexpr (Backward) Reg::Div(sig, one, t, mask);
                    Reg::Div(silu, gf, t, mask);
                } else {
                    if constexpr (QuantizeDz) {
                        Reg::Div(sig, one, t, mask);
                        Reg::Div(silu, gf, t, mask);
                    } else {
                        if constexpr (Backward) Reg::Div<float, &kDivMode>(sig, one, t, mask);
                        Reg::Div<float, &kDivMode>(silu, gf, t, mask);
                    }
                }
                Reg::Mul(t, silu, uf, mask);
                Reg::Cast<bfloat16_t, float, toBF>(tmp, t, mask);
                Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(z + off, tmp, mask);
                if constexpr (Backward) {
                    Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, dy + off);
                    Reg::Cast<float, bfloat16_t, toFloat>(dh, tmp, mask);
                    Reg::Sub(t, one, sig, mask);
                    Reg::Mul(t, t, gf, mask);
                    Reg::Adds(t, t, 1.0f, mask);
                    if (clipped || QuantizeDz) {
                        // Match CANN ClippedSwigluGrad / SwigluBackwardGroupQuantWithDualAxis order.
                        Reg::Mul(gradU, dh, gf, mask);
                        Reg::Mul(gradU, gradU, sig, mask);
                        Reg::Mul(gradG, t, sig, mask);
                        Reg::Mul(gradG, gradG, uf, mask);
                        Reg::Mul(gradG, gradG, dh, mask);
                    } else {
                        Reg::Mul(gradU, dh, silu, mask);
                        Reg::Mul(gradG, dh, uf, mask);
                        Reg::Mul(gradG, gradG, sig, mask);
                        Reg::Mul(gradG, gradG, t, mask);
                    }
#endif
                    if (!packed) {
                        Reg::MaskReg active;
                        Reg::Duplicate(zero, 0.0f, mask);
                        Reg::Compare<float, CMPMODE::LE>(active, rawG, hi, mask);
                        Reg::Select(gradG, gradG, zero, active);
                        Reg::Compare<float, CMPMODE::LE>(active, rawU, hi, mask);
                        Reg::Select(gradU, gradU, zero, active);
                        Reg::Compare<float, CMPMODE::GE>(active, rawU, lo, mask);
                        Reg::Select(gradU, gradU, zero, active);
                    }
                    Reg::Cast<bfloat16_t, float, toBF>(tmp, gradG, mask);
                    Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dzg + off, tmp, mask);
                    Reg::Cast<bfloat16_t, float, toBF>(tmp, gradU, mask);
                    Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dzu + off, tmp, mask);
                }
            }
        }
        // Only the original BF16 clipping decision can suppress a decoded gradient.
        if (packed && clipped) PackedTile().MaskGradients(dg, du, count);
        MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
        if constexpr (!Backward) {
            if (s.mxActivation.data) {
                SharedHpQuant quant;
                // The tile is contiguous. Each 32-value MX group stays within one activation row.
                quant.QuantizeOne(act, reinterpret_cast<GM_ADDR>(s.mxActivation.data),
                                  reinterpret_cast<GM_ADDR>(s.mxActivation.scale), count, count, i, true);
            } else {
                DataCopy(Plane(s.activation)[i], act, count);
            }
        }
        if constexpr (Backward) {
            DataCopy(Plane(s.activation)[i], act, count);
            DataCopy(Plane(s.dz)[i], dg, count);
            DataCopy(Plane(s.dz)[size + i], du, count);
        }
        if constexpr (QuantizeDz) {
            // Use the same BF16-rounded UB values kept for token-axis quantization.
            const auto quantizeDz = [&](LocalTensor<bfloat16_t> values, uint64_t offset) __aicore__ {
                constexpr uint32_t columns = QuantLayout::kColumns;
                const uint32_t rows = count / columns, tail = count % columns;
                auto data = reinterpret_cast<GM_ADDR>(s.mxDz.data);
                auto scale = reinterpret_cast<GM_ADDR>(s.mxDz.scale);
                MegaMoeTrainW8A8Vec::TrainMxQuant quant;
                if (rows) quant.QuantizeTile(values, data, scale, rows, columns, columns, offset, true);
                if (tail) {
                    const uint32_t head = rows * columns;
                    quant.QuantizeOne(values[head], data, scale, tail, tail, offset + head, true);
                }
            };
            quantizeDz(dg, i);
            quantizeDz(du, size + i);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// Two BF16 slots below the MX scratch. Keep each chunk a whole number
// of 1024-element producer blocks so the row/scale layout stays unchanged.
template <bool Packed>
__aicore__ inline void ActivationBackwardAndQuantizeImpl(const SharedBF16Args& s, uint64_t ownBegin, uint64_t ownEnd)
{
    constexpr uint32_t available = MegaMoeTrainW8A8::SavedGateUpQuantUbLayout::gateData;
    constexpr uint32_t block = available / (2U * 6U * sizeof(bfloat16_t) * 1024U) * 1024U;
    constexpr uint32_t slotBytes = 6U * block * sizeof(bfloat16_t);
    static_assert(block > 0 && block <= MegaMoeTrainW8A8::SavedGateUpQuantUbLayout::kElements);
    static_assert(2U * slotBytes <= MegaMoeTrainW8A8::SavedGateUpQuantUbLayout::gateData);
    // QuantizeTileSlot uses [available,totalBytes). Stage the two compressed
    // input slots beyond that range so the original BF16 slots do not shrink.
    using PackedTile = SavedGateUpTile<block, MegaMoeTrainW8A8::SavedGateUpQuantUbLayout::totalBytes + 256, 2>;
    const uint64_t size = uint64_t(s.m) * s.f;
    const uint64_t stop = ownEnd < size ? ownEnd : size;
    if (ownBegin >= stop) return;
    const float bound = s.limit > 0 ? s.limit : 0x1.fffffep127f;
    const bool clipped = s.limit > 0;
    MegaMoeTrainW8A8Vec::TrainMxQuant quant;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

    const auto issueLoad = [&](uint64_t pos, uint32_t slot) __aicore__ {
        const uint32_t count = stop - pos < block ? static_cast<uint32_t>(stop - pos) : block;
        const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
        const uint32_t base = slot * slotBytes;
        LocalTensor<bfloat16_t> gate{TPosition::VECIN, base + 0U, block};
        LocalTensor<bfloat16_t> up{TPosition::VECIN, base + block * 2U, block};
        LocalTensor<bfloat16_t> grad{TPosition::VECIN, base + block * 4U, block};
        WaitFlag<HardEvent::V_MTE2>(ev);
        if constexpr (Packed) {
            PackedTile(slot).Load(s, pos, count);
        } else {
            DataCopy(gate, Plane(s.gateUp)[pos], count);
            DataCopy(up, Plane(s.gateUp)[size + pos], count);
        }
        DataCopy(grad, Plane(s.dh)[pos], count);
        SetFlag<HardEvent::MTE2_V>(ev);
    };

    // The data and scale stores for the two gradients have independent UB
    // destinations. Only wait for a destination when it is about to be reused.
    SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
    issueLoad(ownBegin, 0U);
    if (ownBegin + block < stop) issueLoad(ownBegin + block, 1U);

    uint32_t chunkIdx = 0;
    for (uint64_t i = ownBegin; i < stop; i += block, ++chunkIdx) {
        const uint32_t slot = chunkIdx & 1U;
        const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
        const uint32_t base = slot * slotBytes;
        const uint32_t count = stop - i < block ? static_cast<uint32_t>(stop - i) : block;
        const uint16_t vectors = static_cast<uint16_t>(count / 64U);
        LocalTensor<bfloat16_t> gate{TPosition::VECIN, base + 0U, block};
        LocalTensor<bfloat16_t> up{TPosition::VECIN, base + block * 2U, block};
        LocalTensor<bfloat16_t> grad{TPosition::VECIN, base + block * 4U, block};
        LocalTensor<bfloat16_t> act{TPosition::VECOUT, base + block * 6U, block};
        LocalTensor<bfloat16_t> dg{TPosition::VECOUT, base + block * 8U, block};
        LocalTensor<bfloat16_t> du{TPosition::VECOUT, base + block * 10U, block};
        auto g = reinterpret_cast<__ubuf__ bfloat16_t*>(gate.GetPhyAddr());
        auto u = reinterpret_cast<__ubuf__ bfloat16_t*>(up.GetPhyAddr());
        auto dy = reinterpret_cast<__ubuf__ bfloat16_t*>(grad.GetPhyAddr());
        auto z = reinterpret_cast<__ubuf__ bfloat16_t*>(act.GetPhyAddr());
        auto dzg = reinterpret_cast<__ubuf__ bfloat16_t*>(dg.GetPhyAddr());
        auto dzu = reinterpret_cast<__ubuf__ bfloat16_t*>(du.GetPhyAddr());

        WaitFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::MTE3_V>(ev);
        if constexpr (Packed) PackedTile(slot).Decode(gate, up, count, clipped);
        __VEC_SCOPE__
        {
            auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::RegTensor<float> one, zero, hi, lo;
            Reg::Duplicate(hi, bound, mask);
            Reg::Duplicate(lo, -bound, mask);
            Reg::Duplicate(one, 1.0f, mask);
            Reg::Duplicate(zero, 0.0f, mask);
            for (uint16_t j = 0; j < vectors; ++j) {
                const uint32_t off = j * 64U;
                Reg::RegTensor<bfloat16_t> tmp;
                Reg::RegTensor<float> rawG, rawU, gf, uf, sig, silu, t, dh, gradG, gradU;
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, g + off);
                Reg::Cast<float, bfloat16_t, toFloat>(rawG, tmp, mask);
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, u + off);
                Reg::Cast<float, bfloat16_t, toFloat>(rawU, tmp, mask);
                Reg::Min(gf, rawG, hi, mask);
                Reg::Min(uf, rawU, hi, mask);
                Reg::Max(uf, uf, lo, mask);
                Reg::Muls(t, gf, -1.0f, mask);
                Reg::Exp(t, t, mask);
                Reg::Adds(t, t, 1.0f, mask);
                if (clipped) Reg::Adds(uf, uf, 0.0f, mask);
                Reg::Div(sig, one, t, mask);
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
                Reg::Mul(silu, gf, sig, mask);
                Reg::Mul(t, silu, uf, mask);
                Reg::Cast<bfloat16_t, float, toBF>(tmp, t, mask);
                Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(z + off, tmp, mask);
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, dy + off);
                Reg::Cast<float, bfloat16_t, toFloat>(dh, tmp, mask);
                // Match FP32 SwiGLU reference gradient order:
                //   dUp   = dH * silu
                //   dGate = ((dH * up) * sig) * (1 + gate * (1 - sig))
                Reg::Mul(gradU, dh, silu, mask);
                Reg::Sub(t, one, sig, mask);
                Reg::Mul(t, gf, t, mask);
                Reg::Adds(t, t, 1.0f, mask);
                Reg::Mul(gradG, dh, uf, mask);
                Reg::Mul(gradG, gradG, sig, mask);
                Reg::Mul(gradG, gradG, t, mask);
#else
                Reg::Div(silu, gf, t, mask);
                Reg::Mul(t, silu, uf, mask);
                Reg::Cast<bfloat16_t, float, toBF>(tmp, t, mask);
                Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(z + off, tmp, mask);
                Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, dy + off);
                Reg::Cast<float, bfloat16_t, toFloat>(dh, tmp, mask);
                Reg::Sub(t, one, sig, mask);
                Reg::Mul(t, t, gf, mask);
                Reg::Adds(t, t, 1.0f, mask);
                // Match CANN ClippedSwigluGrad / SwigluBackwardGroupQuantWithDualAxis order.
                Reg::Mul(gradU, dh, gf, mask);
                Reg::Mul(gradU, gradU, sig, mask);
                Reg::Mul(gradG, t, sig, mask);
                Reg::Mul(gradG, gradG, uf, mask);
                Reg::Mul(gradG, gradG, dh, mask);
#endif
                if constexpr (!Packed) {
                    Reg::MaskReg active;
                    Reg::Duplicate(zero, 0.0f, mask);
                    Reg::Compare<float, CMPMODE::LE>(active, rawG, hi, mask);
                    Reg::Select(gradG, gradG, zero, active);
                    Reg::Compare<float, CMPMODE::LE>(active, rawU, hi, mask);
                    Reg::Select(gradU, gradU, zero, active);
                    Reg::Compare<float, CMPMODE::GE>(active, rawU, lo, mask);
                    Reg::Select(gradU, gradU, zero, active);
                }
                Reg::Cast<bfloat16_t, float, toBF>(tmp, gradG, mask);
                Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dzg + off, tmp, mask);
                Reg::Cast<bfloat16_t, float, toBF>(tmp, gradU, mask);
                Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dzu + off, tmp, mask);
            }
        }
        // Finish reading this slot's masks before releasing it for prefetch.
        if constexpr (Packed) {
            if (clipped) PackedTile(slot).MaskGradients(dg, du, count);
        }
        SetFlag<HardEvent::V_MTE2>(ev);
        if (i + 2U * block < stop) issueLoad(i + 2U * block, slot);
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
        if constexpr (Packed) DataCopy(Plane(s.activation)[i], act, count);
#else
        DataCopy(Plane(s.activation)[i], act, count);
#endif
        DataCopy(Plane(s.dz)[i], dg, count);
        DataCopy(Plane(s.dz)[size + i], du, count);
        SetFlag<HardEvent::MTE3_V>(ev);
        // Ping-pong quantize dg (slot 0 / EVENT_ID4) and du (slot 1 / EVENT_ID5) directly from UB.
        const uint16_t qRows = static_cast<uint16_t>(count / 256U);
        quant.QuantizeTileSlot(0U, dg, reinterpret_cast<GM_ADDR>(s.mxDz.data), reinterpret_cast<GM_ADDR>(s.mxDz.scale),
                               qRows, 256U, 256U, i, true);
        quant.QuantizeTileSlot(1U, du, reinterpret_cast<GM_ADDR>(s.mxDz.data), reinterpret_cast<GM_ADDR>(s.mxDz.scale),
                               qRows, 256U, 256U, size + i, true);
    }
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    SyncFunc<HardEvent::MTE3_S>();
}

// Select the saved layout once per producer slice. Keeping this uniform
// choice outside the VF avoids a branch on each 64-element vector.
__aicore__ inline void ActivationBackwardAndQuantize(const SharedBF16Args& s, uint64_t ownBegin, uint64_t ownEnd)
{
    if (!MegaMoeFlexTrain::kOnly && s.savedGateUp) {
        ActivationBackwardAndQuantizeImpl<true>(s, ownBegin, ownEnd);
    } else {
        ActivationBackwardAndQuantizeImpl<false>(s, ownBegin, ownEnd);
    }
}

// Shared activation may reuse UB only between completed routed epilogues.
struct ActivationCursor {
    const SharedBF16Args* shared = nullptr;
    MegaMoeTrainTimerDevice* timer = nullptr;
    uint32_t next = 0;
    DEEPEP_MEGAMOE_FLEX_STAGE
    __aicore__ inline bool RunTile()
    {
        constexpr uint32_t block = 4096;
        const auto& s = *shared;
        const uint64_t size = uint64_t(s.m) * s.f;
        const uint64_t pos = uint64_t(next) * block;
        if (pos >= size) return false;
        const uint32_t count = size - pos < block ? static_cast<uint32_t>(size - pos) : block;
        MegaMoeTrainTimerTileScope interval(timer, MegaMoeTrainTimer::AIV_SWIGLU, 0, static_cast<uint32_t>(pos / s.f),
                                            0, 1, count, 0, 1, count, 0x1000);
        // A full fused M4096 activation consists of complete 4096-element tiles.
        if (MegaMoeFlexTrain::kOnly || (s.mxActivation.data && (count % 256U == 0U))) {
            static_assert(3U * block * 2U <= MegaMoeTrainW8A8::SavedGateUpQuantUbLayout::gateData);
            LocalTensor<bfloat16_t> gate{TPosition::VECIN, 0U, block};
            LocalTensor<bfloat16_t> up{TPosition::VECIN, block * 2U, block};
            auto g = reinterpret_cast<__ubuf__ bfloat16_t*>(gate.GetPhyAddr());
            auto u = reinterpret_cast<__ubuf__ bfloat16_t*>(up.GetPhyAddr());
            const float bound = s.limit > 0 ? s.limit : 0x1.fffffep127f;
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_MTE2, EVENT_ID0>();
            MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE2, EVENT_ID0>();
            DataCopy(gate, Plane(s.gateUp)[pos], count);
            DataCopy(up, Plane(s.gateUp)[size + pos], count);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            if (!MegaMoeFlexTrain::kOnly && s.savedGateUp) SavedGateUp(s).Save(gate, up, pos, count, s.limit);
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
            LocalTensor<int8_t> qOut{TPosition::VECOUT, block * 4U, block};
            LocalTensor<int8_t> qScale{TPosition::VECOUT, block * 4U + block, block / 32U};
            AscendC::SetCtrlSpr<60, 60>(0);
            MegaMoeImpl::MxQuant::SwiGluFp32ToMxFp8Row<false>(
                g, u, reinterpret_cast<__ubuf__ uint8_t*>(qOut.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int16_t*>(qScale.GetPhyAddr()), nullptr, 1U, count, count, count, bound);
            MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
            GlobalTensor<int8_t> gmData, gmScale;
            gmData.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(s.mxActivation.data));
            gmScale.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(s.mxActivation.scale));
            gmData.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
            gmScale.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
            DataCopyPad(gmData[pos], qOut, DataCopyExtParams{1, count, 0, 0, 0});
            DataCopyPad(gmScale[pos / 32U], qScale, DataCopyExtParams{1, count / 32U, 0, 0, 0});
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID0>();
#else
            LocalTensor<bfloat16_t> act{TPosition::VECOUT, block * 4U, block};
            auto z = reinterpret_cast<__ubuf__ bfloat16_t*>(act.GetPhyAddr());
            const bool clipped = s.limit > 0;
            const uint16_t vectors = static_cast<uint16_t>(count / 64U);
            __VEC_SCOPE__
            {
                auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                Reg::RegTensor<float> hi, lo;
                Reg::Duplicate(hi, bound, mask);
                Reg::Duplicate(lo, -bound, mask);
                for (uint16_t j = 0; j < vectors; ++j) {
                    const uint32_t off = j * 64U;
                    Reg::RegTensor<bfloat16_t> tmp;
                    Reg::RegTensor<float> rawG, rawU, gf, uf, silu, t;
                    Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, g + off);
                    Reg::Cast<float, bfloat16_t, toFloat>(rawG, tmp, mask);
                    Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp, u + off);
                    Reg::Cast<float, bfloat16_t, toFloat>(rawU, tmp, mask);
                    Reg::Min(gf, rawG, hi, mask);
                    Reg::Min(uf, rawU, hi, mask);
                    Reg::Max(uf, uf, lo, mask);
                    Reg::Muls(t, gf, -1.0f, mask);
                    Reg::Exp(t, t, mask);
                    Reg::Adds(t, t, 1.0f, mask);
                    if (clipped) {
                        Reg::Adds(uf, uf, 0.0f, mask);
                        Reg::Div(silu, gf, t, mask);
                    } else {
                        Reg::Div(silu, gf, t, mask);
                    }
                    Reg::Mul(t, silu, uf, mask);
                    Reg::Cast<bfloat16_t, float, toBF>(tmp, t, mask);
                    Reg::DataCopy<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(z + off, tmp, mask);
                }
            }
            SharedHpQuant quant;
            quant.QuantizeTile(act, reinterpret_cast<GM_ADDR>(s.mxActivation.data),
                               reinterpret_cast<GM_ADDR>(s.mxActivation.scale),
                               static_cast<uint16_t>(count / 256U), 256U, 256U, pos, true);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_S, EVENT_ID0>();
#endif
        } else {
            PipeBarrier<PIPE_ALL>();
            Activation<false>(s, static_cast<uint32_t>(pos / 1024U), 1U, pos + count);
        }
        next += GetBlockNum();
        return true;
    }
};

#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
// Recompute shared FP32 SwiGLU directly from BF16 s.gateUp and quantize column-axis
// into s.mxActivationToken without intermediate BF16 rounding.
__aicore__ inline void SharedTokenQuantActivationFp32(const SharedBF16Args& s, uint32_t worker, uint32_t workers)
{
    const uint32_t pad = (s.m + 63U) / 64U * 64U;
    const uint32_t bands = (s.f + 127U) / 128U;
    const uint32_t tokenGroups = pad / 64U;
    const uint32_t totalTasks = bands * tokenGroups;
    if (worker >= totalTasks) return;

    const float bound = s.limit > 0 ? s.limit : 0x1.fffffep127f;
    const uint64_t planeElems = uint64_t(s.m) * s.f;
    GlobalTensor<bfloat16_t> gateGm, upGm;
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(s.gateUp));
    upGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(s.gateUp) + planeElems);
    gateGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    upGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    GlobalTensor<int8_t> dstDataGm, dstScaleGm;
    dstDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(s.mxActivationToken.data));
    dstScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(s.mxActivationToken.scale));
    dstDataGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
    dstScaleGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);

    // 2-slot MTE2 input prefetch (64 KiB) + 2-slot MTE3 output ping-pong (16 KiB) + 22 KiB PIPE_V scratch = 102 KiB.
    LocalTensor<bfloat16_t> gateUb0{TPosition::VECIN, 0U, 64U * 128U};
    LocalTensor<bfloat16_t> upUb0{TPosition::VECIN, 16U * 1024U, 64U * 128U};
    LocalTensor<bfloat16_t> gateUb1{TPosition::VECIN, 32U * 1024U, 64U * 128U};
    LocalTensor<bfloat16_t> upUb1{TPosition::VECIN, 48U * 1024U, 64U * 128U};

    LocalTensor<int8_t> outDataUb0{TPosition::VECOUT, 64U * 1024U, 128U * 32U};
    LocalTensor<int8_t> paddedScaleUb0{TPosition::VECOUT, 68U * 1024U, 128U * 32U};
    LocalTensor<int8_t> outDataUb1{TPosition::VECOUT, 72U * 1024U, 128U * 32U};
    LocalTensor<int8_t> paddedScaleUb1{TPosition::VECOUT, 76U * 1024U, 128U * 32U};

    LocalTensor<float> fp32Ub{TPosition::VECCALC, 80U * 1024U, 32U * 128U};
    LocalTensor<uint16_t> pairedUb{TPosition::VECCALC, 96U * 1024U, 16U * 128U};
    LocalTensor<uint32_t> amaxUb{TPosition::VECCALC, 100U * 1024U, 128U};
    LocalTensor<uint8_t> scale0Ub{TPosition::VECCALC, 100U * 1024U + 512U, 128U};
    LocalTensor<uint8_t> scale1Ub{TPosition::VECCALC, 100U * 1024U + 640U, 128U};
    LocalTensor<uint16_t> pairScratchUb{TPosition::VECCALC, 100U * 1024U + 768U, 128U};

    auto* fpPtr = reinterpret_cast<__ubuf__ float*>(fp32Ub.GetPhyAddr());
    auto* pairedPtr = reinterpret_cast<__ubuf__ uint16_t*>(pairedUb.GetPhyAddr());
    auto* amaxPtr = reinterpret_cast<__ubuf__ uint32_t*>(amaxUb.GetPhyAddr());
    auto* s0Ptr = reinterpret_cast<__ubuf__ uint8_t*>(scale0Ub.GetPhyAddr());
    auto* s1Ptr = reinterpret_cast<__ubuf__ uint8_t*>(scale1Ub.GetPhyAddr());
    auto* psPtr = reinterpret_cast<__ubuf__ uint16_t*>(pairScratchUb.GetPhyAddr());

    auto issueLoad = [&](uint32_t taskIdx, uint32_t inSlot) __aicore__ {
        const auto ev = inSlot ? EVENT_ID1 : EVENT_ID0;
        const uint32_t band = taskIdx % bands;
        const uint32_t token = (taskIdx / bands) * 64U;
        const uint32_t feature = band * 128U;
        const uint32_t cols = s.f - feature < 128U ? s.f - feature : 128U;
        const uint32_t valid64 = s.m > token ? (s.m - token < 64U ? s.m - token : 64U) : 0U;
        auto& gUb = inSlot ? gateUb1 : gateUb0;
        auto& uUb = inSlot ? upUb1 : upUb0;
        WaitFlag<HardEvent::V_MTE2>(ev);
        if (valid64) {
            const uint64_t srcOff = uint64_t(token) * s.f + feature;
            const DataCopyExtParams cp{static_cast<uint16_t>(valid64), cols * 2U, (s.f - cols) * 2U, 0U, 0U};
            const DataCopyPadExtParams<bfloat16_t> padP{false, 0U, 0U, 0U};
            DataCopyPad(gUb, gateGm[srcOff], cp, padP);
            DataCopyPad(uUb, upGm[srcOff], cp, padP);
        }
        SetFlag<HardEvent::MTE2_V>(ev);
    };

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);

    uint32_t inSlot = 0U;
    uint32_t outSlot = 0U;
    issueLoad(worker, 0U);
    if (worker + workers < totalTasks) issueLoad(worker + workers, 1U);

    for (uint32_t task = worker; task < totalTasks; task += workers, inSlot ^= 1U) {
        const auto inEv = inSlot ? EVENT_ID1 : EVENT_ID0;
        const uint32_t band = task % bands;
        const uint32_t token = (task / bands) * 64U;
        const uint32_t feature = band * 128U;
        const uint32_t cols = s.f - feature < 128U ? s.f - feature : 128U;
        const uint32_t valid64 = s.m > token ? (s.m - token < 64U ? s.m - token : 64U) : 0U;
        auto* gPtr = reinterpret_cast<__ubuf__ bfloat16_t*>((inSlot ? gateUb1 : gateUb0).GetPhyAddr());
        auto* uPtr = reinterpret_cast<__ubuf__ bfloat16_t*>((inSlot ? upUb1 : upUb0).GetPhyAddr());

        WaitFlag<HardEvent::MTE2_V>(inEv);
        for (uint32_t half = 0U; half < 2U; ++half, outSlot ^= 1U) {
            const auto outEv = outSlot ? EVENT_ID3 : EVENT_ID2;
            auto& outDataUb = outSlot ? outDataUb1 : outDataUb0;
            auto& paddedScaleUb = outSlot ? paddedScaleUb1 : paddedScaleUb0;
            auto* dataPtr = reinterpret_cast<__ubuf__ uint8_t*>(outDataUb.GetPhyAddr());
            auto* padScalePtr = reinterpret_cast<__ubuf__ uint16_t*>(paddedScaleUb.GetPhyAddr());

            const uint32_t rBase = half * 32U;
            const uint32_t valid32 = valid64 > rBase ? (valid64 - rBase < 32U ? valid64 - rBase : 32U) : 0U;
            if (valid32) {
                const uint16_t valid32_16 = static_cast<uint16_t>(valid32);
                const uint16_t cols16 = static_cast<uint16_t>(cols);
                __VEC_SCOPE__
                {
                    auto mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
                    auto allU32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
                    Reg::RegTensor<float> hi, lo, one;
                    Reg::RegTensor<uint32_t> absMask, amax0, amax1;
                    Reg::Duplicate(hi, bound, mask);
                    Reg::Duplicate(lo, -bound, mask);
                    Reg::Duplicate(one, 1.0f, mask);
                    Reg::Duplicate(absMask, uint32_t(0x7fffffffu), allU32);
                    Reg::Duplicate(amax0, uint32_t(0u), allU32);
                    Reg::Duplicate(amax1, uint32_t(0u), allU32);
                    if (cols16 > 64U) {
                        for (uint16_t r = 0U; r < valid32_16; ++r) {
                            const uint32_t inRow = (rBase + uint32_t(r)) * cols;
                            const uint32_t outRow = uint32_t(r) * cols;
                            Reg::RegTensor<bfloat16_t> tmp0, tmp1;
                            Reg::RegTensor<float> gf0, gf1, uf0, uf1, t0, t1, sig0, sig1, silu0, silu1, h0, h1;
                            Reg::RegTensor<uint32_t> hAbs0, hAbs1;
                            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp0, gPtr + inRow);
                            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp1, gPtr + inRow + 64U);
                            Reg::Cast<float, bfloat16_t, toFloat>(gf0, tmp0, mask);
                            Reg::Cast<float, bfloat16_t, toFloat>(gf1, tmp1, mask);
                            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp0, uPtr + inRow);
                            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp1, uPtr + inRow + 64U);
                            Reg::Cast<float, bfloat16_t, toFloat>(uf0, tmp0, mask);
                            Reg::Cast<float, bfloat16_t, toFloat>(uf1, tmp1, mask);
                            Reg::Min(gf0, gf0, hi, mask);
                            Reg::Min(gf1, gf1, hi, mask);
                            Reg::Min(uf0, uf0, hi, mask);
                            Reg::Min(uf1, uf1, hi, mask);
                            Reg::Max(uf0, uf0, lo, mask);
                            Reg::Max(uf1, uf1, lo, mask);
                            Reg::Muls(t0, gf0, -1.0f, mask);
                            Reg::Muls(t1, gf1, -1.0f, mask);
                            Reg::Exp(t0, t0, mask);
                            Reg::Exp(t1, t1, mask);
                            Reg::Adds(t0, t0, 1.0f, mask);
                            Reg::Adds(t1, t1, 1.0f, mask);
                            Reg::Div(sig0, one, t0, mask);
                            Reg::Div(sig1, one, t1, mask);
                            Reg::Mul(silu0, gf0, sig0, mask);
                            Reg::Mul(silu1, gf1, sig1, mask);
                            Reg::Mul(h0, silu0, uf0, mask);
                            Reg::Mul(h1, silu1, uf1, mask);
                            Reg::DataCopy(fpPtr + outRow, h0, mask);
                            Reg::DataCopy(fpPtr + outRow + 64U, h1, mask);
                            Reg::And(hAbs0, reinterpret_cast<Reg::RegTensor<uint32_t>&>(h0), absMask, allU32);
                            Reg::And(hAbs1, reinterpret_cast<Reg::RegTensor<uint32_t>&>(h1), absMask, allU32);
                            Reg::Max(amax0, amax0, hAbs0, allU32);
                            Reg::Max(amax1, amax1, hAbs1, allU32);
                        }
                        Reg::DataCopy(amaxPtr, amax0, allU32);
                        Reg::DataCopy(amaxPtr + 64U, amax1, allU32);
                    } else {
                        for (uint16_t r = 0U; r < valid32_16; ++r) {
                            const uint32_t inRow = (rBase + uint32_t(r)) * cols;
                            const uint32_t outRow = uint32_t(r) * cols;
                            Reg::RegTensor<bfloat16_t> tmp0;
                            Reg::RegTensor<float> gf0, uf0, t0, sig0, silu0, h0;
                            Reg::RegTensor<uint32_t> hAbs0;
                            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp0, gPtr + inRow);
                            Reg::Cast<float, bfloat16_t, toFloat>(gf0, tmp0, mask);
                            Reg::DataCopy<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(tmp0, uPtr + inRow);
                            Reg::Cast<float, bfloat16_t, toFloat>(uf0, tmp0, mask);
                            Reg::Min(gf0, gf0, hi, mask);
                            Reg::Min(uf0, uf0, hi, mask);
                            Reg::Max(uf0, uf0, lo, mask);
                            Reg::Muls(t0, gf0, -1.0f, mask);
                            Reg::Exp(t0, t0, mask);
                            Reg::Adds(t0, t0, 1.0f, mask);
                            Reg::Div(sig0, one, t0, mask);
                            Reg::Mul(silu0, gf0, sig0, mask);
                            Reg::Mul(h0, silu0, uf0, mask);
                            Reg::DataCopy(fpPtr + outRow, h0, mask);
                            Reg::And(hAbs0, reinterpret_cast<Reg::RegTensor<uint32_t>&>(h0), absMask, allU32);
                            Reg::Max(amax0, amax0, hAbs0, allU32);
                        }
                        Reg::DataCopy(amaxPtr, amax0, allU32);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
            WaitFlag<HardEvent::MTE3_V>(outEv);
            MegaMoeImpl::MxQuant::QuantizeFp32Col32ToMxFp8FromAmax(fpPtr, amaxPtr, pairedPtr, dataPtr,
                                                                    half ? s1Ptr : s0Ptr, valid32, cols);
            if (half == 1U) {
                MegaMoeImpl::MxQuant::PackAndExpandColScalePair(padScalePtr, s0Ptr, s1Ptr, psPtr, cols);
            }
            SetFlag<HardEvent::V_MTE3>(outEv);
            WaitFlag<HardEvent::V_MTE3>(outEv);
            const uint64_t dataOff = uint64_t(feature) * pad + token + rBase;
            DataCopyPad(dstDataGm[dataOff], outDataUb,
                        DataCopyExtParams{static_cast<uint16_t>(cols), 32U, 0U, pad - 32U, 0U});
            if (half == 1U) {
                const uint64_t scaleOff = uint64_t(feature) * (pad / 32U) + token / 32U;
                DataCopyPad(dstScaleGm[scaleOff], paddedScaleUb,
                            DataCopyExtParams{static_cast<uint16_t>(cols), 2U, 0U, pad / 32U - 2U, 0U});
            }
            SetFlag<HardEvent::MTE3_V>(outEv);
        }
        SetFlag<HardEvent::V_MTE2>(inEv);
        if (task + 2U * workers < totalTasks) issueLoad(task + 2U * workers, inSlot);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
}
#endif

__aicore__ inline void BackwardInputs(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource)
{
    if (s.recompute) Projections(s, resource);
    if (s.mxDy.data) {
        MegaMoeTrainW8A8::KernelGemm gemm(resource);
        MXMatmul(gemm, s.mxDy, s.mxW2T, s.dh, s.m, s.f, s.h);
        return;
    }
    Matmul<Row, Row, true, false, false, bfloat16_t, true>(resource, s.dy, s.w2, s.dh, s.m, s.f, s.h);
}

constexpr uint32_t kSharedMxGradientJobs = 5;

__aicore__ inline void BackwardMxProjection(const SharedBF16Args& s, MegaMoeTrainW8A8::KernelGemm& gemm,
                                             uint32_t job)
{
    const bool fp32 = MegaMoeFlexTrain::Fp32WeightGrad(s);
    const uint32_t pad = (s.m + 63) / 64 * 64;
    // Rotate shared dW remainders across cores that received fewer shared dHp tiles
    // instead of stacking dW2, Gate dW1 and Up dW1 remainders on G00/G01.
    const auto rotatedFirst = [&](uint32_t dwIndex) __aicore__ -> uint32_t {
        const uint32_t w = AscendC::GetBlockNum();
        const uint32_t dhpTiles = ((s.m + 255U) / 256U) * ((s.f + 255U) / 256U);
        const uint32_t dwTiles = ((s.h + 255U) / 256U) * ((s.f + 255U) / 256U);
        const uint32_t shift = (dhpTiles + dwIndex * dwTiles) % w;
        return shift ? (AscendC::GetBlockIdx() + w - shift) % w : 0xffffffffU;
    };
    if (s.transposeWeightGrad) {
        // X/dZ are acquired together. The two output halves are columns
        // of a single [H,2F] matrix, not two consecutive [F,H] planes.
        const bool down = job == 0U;
        const auto& a = down ? s.mxDyToken : s.mxDzToken;
        const auto& b = down ? s.mxActivationToken : s.mxXToken;
        const uint32_t m = down ? s.h : 2U * s.f;
        const uint32_t n = down ? s.f : s.h;
        const auto params = MegaMoeTrainW8A8::MakeParams(
            reinterpret_cast<GM_ADDR>(a.data), reinterpret_cast<GM_ADDR>(b.data),
            reinterpret_cast<GM_ADDR>(a.scale), reinterpret_cast<GM_ADDR>(b.scale),
            reinterpret_cast<GM_ADDR>(down ? s.dw2 : s.dw1), m, n, pad);
        const uint32_t first = rotatedFirst(down ? 0U : 1U);
        const uint32_t count = ((m + 255U) / 256U) * ((n + 255U) / 256U);
        gemm.RunWeight(params, true, fp32, first == 0xffffffffU ? AscendC::GetBlockIdx() : first, count);
        return;
    }
    if (job == 0) {
        MXMatmul(gemm, s.mxDyToken, s.mxActivationToken, s.dw2, s.h, s.f, pad, true, false, false, fp32,
                 rotatedFirst(0U));
        return;
    }
    const uint32_t plane = (job - 1) / 2;
    const uint64_t size = uint64_t(plane) * s.h * s.f;
    if (job % 2) {
        const uint64_t dwBytes = fp32 ? sizeof(float) : sizeof(bfloat16_t);
        MXMatmul(gemm, Offset(s.mxDzToken, uint64_t(plane) * s.f * pad), s.mxXToken,
                 s.dw1 + size * dwBytes, s.f, s.h, pad, true, false, false, fp32,
                 rotatedFirst(1U + plane));
    } else {
        MXMatmul(gemm, Offset(s.mxDz, uint64_t(plane) * s.m * s.f), DxWeight(s, plane),
                 plane ? s.dxUp : s.dxGate, s.m, s.h, s.f, true, false, false, false,
                 0xffffffffU, s.interleavedDgrad ? 2U * s.f : 0U);
    }
}

// Each MX producer publishes activation first, then both token-axis dZ planes.
constexpr uint32_t kTokenDzReady = 2U;

// SHARED_VECTOR reserves one line per producer. With only one producer
// the two releases increment the same line in order, reaching 1 and 2.
__aicore__ inline uint32_t TokenDzSlot()
{
    return AscendC::GetBlockNum() > 1U ? 1U : 0U;
}

__aicore__ inline uint32_t TokenDzTarget()
{
    return TokenDzSlot() ? AscendC::GetBlockNum() : kTokenDzReady;
}

template <bool DxAlreadyComputed = false>
__aicore__ inline void BackwardGradientsWithGemm(const SharedBF16Args& s, MegaMoeTrainW8A8::KernelGemm& gemm,
                                                 MegaMoeTrainTimerDevice* capture,
                                                 __gm__ int32_t* vectorReady = nullptr)
{
    const bool fp32 = MegaMoeFlexTrain::Fp32WeightGrad(s);
    MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_GRADS);
    const uint32_t pad = (s.m + 63) / 64 * 64;
    const uint64_t dwBytes = fp32 ? sizeof(float) : sizeof(bfloat16_t);
    const auto dw2Params = MegaMoeTrainW8A8::MakeParams(
        reinterpret_cast<GM_ADDR>(s.mxDyToken.data), reinterpret_cast<GM_ADDR>(s.mxActivationToken.data),
        reinterpret_cast<GM_ADDR>(s.mxDyToken.scale), reinterpret_cast<GM_ADDR>(s.mxActivationToken.scale),
        reinterpret_cast<GM_ADDR>(s.dw2), s.h, s.f, pad);
    gemm.RunWeight(dw2Params, s.transposeWeightGrad, fp32);
    // dW2 only consumes dY and activation. Both dW1 layouts need all dZ producers.
    if (vectorReady) {
        MegaMoeImpl::WaitUntilGmFlagAtLeast(vectorReady + TokenDzSlot() * MegaMoeImpl::INT_CACHELINE,
                                            int32_t(TokenDzTarget()));
    }
    // [H,2F] interleaves Gate and Up rows. Write the joint matrix directly,
    // including when a 256-column tile straddles the two halves.
    const bool jointDw1 = s.transposeWeightGrad || (DxAlreadyComputed && s.f % 256U == 0U);
    if (jointDw1) {
        const uint32_t w = AscendC::GetBlockNum();
        const uint32_t dw2Tiles = ((s.h + 255U) / 256U) * ((s.f + 255U) / 256U);
        const uint32_t firstDw1 = (AscendC::GetBlockIdx() + w - (dw2Tiles % w)) % w;
        const auto dw1Params = MegaMoeTrainW8A8::MakeParams(
            reinterpret_cast<GM_ADDR>(s.mxDzToken.data), reinterpret_cast<GM_ADDR>(s.mxXToken.data),
            reinterpret_cast<GM_ADDR>(s.mxDzToken.scale), reinterpret_cast<GM_ADDR>(s.mxXToken.scale),
            reinterpret_cast<GM_ADDR>(s.dw1), 2U * s.f, s.h, pad);
        const uint32_t dw1Tiles = ((2U * s.f + 255U) / 256U) * ((s.h + 255U) / 256U);
        uint32_t tail = 0U;
        if (DxAlreadyComputed && fp32 && ((s.h | s.f) & 255U) == 0U) {
            tail = MegaMoeTrainW8A8::SharedDw1SplitTail(dw2Tiles, dw1Tiles, w);
        }
        gemm.RunWeight(dw1Params, s.transposeWeightGrad, fp32, firstDw1,
                       dw1Tiles + tail, dw1Tiles - tail);
    }
    for (uint32_t i = 0; i < 2; ++i) {
        uint64_t wf = uint64_t(i) * s.h * s.f;
        if (!jointDw1) {
            MXMatmul(gemm, Offset(s.mxDzToken, uint64_t(i) * s.f * pad), s.mxXToken, s.dw1 + wf * dwBytes,
                     s.f, s.h, pad, false, false, true, fp32);
        }
        if constexpr (!DxAlreadyComputed) {
            MXMatmul(gemm, Offset(s.mxDz, uint64_t(i) * s.m * s.f), DxWeight(s, i), i ? s.dxUp : s.dxGate,
                     s.m, s.h, s.f, false, true, false, false, 0xffffffffU, s.interleavedDgrad ? 2U * s.f : 0U);
        }
    }
}

template <bool DxAlreadyComputed = false>
__aicore__ inline void BackwardGradients(const SharedBF16Args& s, Catlass::Arch::Resource<Arch>& resource,
                                         MegaMoeTrainTimerDevice* capture)
{
    const bool fp32 = MegaMoeFlexTrain::Fp32WeightGrad(s);
    if (s.mxDy.data) {
        MegaMoeTrainW8A8::KernelGemm gemm(resource);
        BackwardGradientsWithGemm<DxAlreadyComputed>(s, gemm, capture);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    const uint64_t dhpTiles = MegaMoeImpl::SharedWideTileCount(s.m, s.f);
    {
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_DW2);
        WeightMatmul(resource, s.dy, s.activation, s.dw2, s.h, s.f, s.m, fp32, true, true, dhpTiles);
    }
    const uint64_t dw2Tiles = MegaMoeImpl::SharedWideTileCount(s.h, s.f);
    const uint64_t dw1SideTiles = MegaMoeImpl::SharedWideTileCount(s.f, s.h);
    for (uint32_t i = 0; i < 2; ++i) {
        uint64_t dz = s.dz + uint64_t(i) * s.m * s.f * 2;
        const uint64_t wElements = uint64_t(i) * s.f * s.h;
        {
            MegaMoeTrainTimerFixedScope timer(
                capture, i ? MegaMoeTrainTimer::AIC_BW_SHARED_DW1_UP : MegaMoeTrainTimer::AIC_BW_SHARED_DW1_GATE);
            const uint64_t dwBytes = fp32 ? sizeof(float) : sizeof(bfloat16_t);
            WeightMatmul(resource, dz, s.x, s.dw1 + wElements * dwBytes, s.f, s.h, s.m, fp32, true, true,
                         dhpTiles + dw2Tiles + uint64_t(i) * dw1SideTiles);
        }
        if constexpr (!DxAlreadyComputed) {
            MegaMoeTrainTimerFixedScope timer(
                capture, i ? MegaMoeTrainTimer::AIC_BW_SHARED_DX_UP : MegaMoeTrainTimer::AIC_BW_SHARED_DX_GATE);
            Matmul<Row, Row, true, false, false, bfloat16_t, true>(resource, dz,
                s.w1 + wElements * sizeof(bfloat16_t), i ? s.dxUp : s.dxGate, s.m, s.h, s.f);
        }
    }
}
template <class Publish, class Fetch>
__aicore__ inline void Backward(const SharedBF16Args& s, MegaMoeTrainTimerDevice* capture, Publish publish, Fetch fetch)
{
    if constexpr (g_coreType == AIC) {
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIC_BW_SHARED_INPUTS);
        Catlass::Arch::Resource<Arch> resource;
        BackwardInputs(s, resource);
    } else {
        publish();
    }
    Fence();
    if constexpr (g_coreType == AIV) {
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIV_BW_SHARED_SWIGLU);
        Activation<true>(s);
    }
    Fence();
    if constexpr (g_coreType == AIC) {
        Catlass::Arch::Resource<Arch> resource;
        BackwardGradients(s, resource, capture);
    } else {
        fetch();
    }
    Fence();
}

// Round routed dX and (gate dX + up dX) separately, then add them in FP32.
__aicore__ inline void AddInputGradients(LocalTensor<bfloat16_t> routed, LocalTensor<bfloat16_t> gate,
                                         LocalTensor<bfloat16_t> up, LocalTensor<float> sum, LocalTensor<float> tmp,
                                         uint32_t n)
{
    PipeBarrier<PIPE_V>();
    Cast(sum, gate, RoundMode::CAST_NONE, n);
    Cast(tmp, up, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Add(sum, sum, tmp, n);
    PipeBarrier<PIPE_V>();
    Cast(gate, sum, RoundMode::CAST_RINT, n);
    Cast(tmp, routed, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Cast(sum, gate, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Add(sum, tmp, sum, n);
    PipeBarrier<PIPE_V>();
    Cast(routed, sum, RoundMode::CAST_RINT, n);
}

__aicore__ inline void AddToRouted(const SharedBF16Args& s, GM_ADDR routed, MegaMoeTrainTimerDevice* capture)
{
    Fence();
    if constexpr (g_coreType == AIV) {
        MegaMoeTrainTimerFixedScope timer(capture, MegaMoeTrainTimer::AIV_SHARED_ADD);
        constexpr uint32_t width = 4096;
        LocalTensor<bfloat16_t> a{TPosition::VECIN, 0, width}, b{TPosition::VECIN, 8192, width};
        LocalTensor<float> sum{TPosition::VECCALC, 16384, width}, tmp{TPosition::VECCALC, 32768, width};
        auto y = Plane(reinterpret_cast<uint64_t>(routed));
        const uint64_t size = uint64_t(s.m) * s.h;
        for (uint64_t i = uint64_t(GetBlockIdx()) * width; i < size; i += uint64_t(2 * GetBlockNum()) * width) {
            const uint32_t n = size - i < width ? size - i : width;
            DataCopy(a, Plane(s.output)[i], n);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            Cast(sum, a, RoundMode::CAST_NONE, n);
            DataCopy(b, y[i], n);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
            Cast(tmp, b, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Add(sum, tmp, sum, n);
            PipeBarrier<PIPE_V>();
            Cast(a, sum, RoundMode::CAST_RINT, n);
            MegaMoeImpl::SyncFuncStatic<HardEvent::V_MTE3, EVENT_ID0>();
            DataCopy(y[i], a, n);
            MegaMoeImpl::SyncFuncStatic<HardEvent::MTE3_MTE2, EVENT_ID0>();
        }
    }
}
}  // namespace MegaMoeSharedBF16
