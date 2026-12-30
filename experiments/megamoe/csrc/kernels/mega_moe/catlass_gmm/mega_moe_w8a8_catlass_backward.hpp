// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Ordinary W8A8 tile policy: no BF16 adaptive/slow-group specialization.
#pragma once
#include "kernel_operator.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/kernel/mx_matmul_tla.hpp"
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_QK_SPLIT_ROW_TLA_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_PV_SPLIT_ROW_TLA_HPP
#include "catlass/gemm/block/block_mmad.hpp"
#undef CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_PV_SPLIT_ROW_TLA_HPP
#undef CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_QK_SPLIT_ROW_TLA_HPP
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/layout.hpp"
#include "block_mmad_mx.hpp"
#include "mega_moe_mx_row_pitch.hpp"
#include "w8a8_tuning.hpp"
#include "../common/mega_moe_weight_swizzle.hpp"
#include "../common/mega_moe_w8a8_wgrad_schedule.hpp"
#include "../common/mega_moe_flexbal_training.hpp"
#include "../common/mega_moe_w8a8_cube_schedule.hpp"

namespace MegaMoeTrainW8A8 {
using MxKSegment = Catlass::Gemm::Block::MxKSegment;
using Arch = Catlass::Arch::Ascend950;
using Data = float8_e4m3_t;
using Scale = float8_e8m0_t;
using Output = bfloat16_t;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
using ScaleA = decltype(tla::MakeMxScaleLayout<Scale, Row, false>(uint32_t{}, uint32_t{}));
using L1 = TunedMxPolicy::L1Tile;
using L0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<128>>;
using Policy = Catlass::Gemm::MmadMx<Arch, true>;
// Scale writers/readers bypass L2, including reinterpreted E8M0 pairs.
// Locally received/quantized FP8 data use NORMAL on both MTE3 and MTE2;
// repeated A/B tile reads can reuse L2 without retaining stale generations.
template <class Delegate>
struct TrainingGmRead {
    template <class TensorDst, class TensorSrc>
    __aicore__ inline void operator()(const TensorDst& dst, const TensorSrc& src)
    {
        auto fresh = src;
        fresh.data().SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        Delegate copy;
        copy(dst, fresh);
    }
};
template <class Delegate>
struct TrainingGmWrite {
    template <class TensorDst, class TensorSrc>
    __aicore__ inline void operator()(const TensorDst& dst, const TensorSrc& src, uint8_t flag = 0)
    {
        auto fresh = dst;
        fresh.data().SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        Delegate copy;
        copy(fresh, src, flag);
    }
};
using Scheduler = Catlass::Gemm::Block::GemmIdentityBlockSwizzle<3, 1>;

template <class BLayout>
struct BackwardMx {
    using ScaleB = decltype(tla::MakeMxScaleLayout<Scale, BLayout, true>(uint32_t{}, uint32_t{}));
    using BaseCopy = Catlass::Gemm::Tile::PackedMxTileCopyTla<
        Arch, Data, Row, Data, BLayout, Scale, ScaleA, Scale, ScaleB, Output, Row>;
    struct Copy : BaseCopy {
        template <class T>
        using CopyL0CToDst = TrainingGmWrite<typename BaseCopy::template CopyL0CToDst<T>>;
    };
    using Mmad = Catlass::Gemm::Block::BlockMmadTla<Policy, L1, L0, Data, Data, Output, void, Copy>;
    using Gemm = Catlass::Gemm::Kernel::MxMatmulTla<Mmad, void, Scheduler>;
};
using Gemm = BackwardMx<Col>::Gemm;

__aicore__ inline Catlass::GemmCoord WeightBlockCoord(const Catlass::GemmCoord& shape, uint32_t job)
{
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
    const auto coord = SwizzleWeightTile(job, (shape.m() + 255) / 256, (shape.n() + 255) / 256);
    return {coord.m, coord.n, 0};
#else
    return Scheduler(shape, Catlass::MatrixCoord{256U, 256U}).GetBlockCoord(job);
#endif
}

// All MMAD layouts share the kernel's TPipe and own its hard events in disjoint scopes.
template <class BLayout>
class FullKGemm {
    using Copy = typename BackwardMx<BLayout>::Copy;
    using Params = typename BackwardMx<BLayout>::Gemm::Params;
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
    Catlass::Gemm::Block::MegaMoeResource scratch_;
    using ActiveMmad = Catlass::Gemm::Block::MegaMoeBlockMmadMx<TunedMxPolicy, L1, L0, Data, Data, Output, void, Copy,
        Catlass::Gemm::Tile::TileMmadTla<Arch, Data, typename Copy::LayoutTagL1A>,
        true, TunedMxPolicy::kScaleStages, true, false>;
    ActiveMmad mm;
#else
    typename BackwardMx<BLayout>::Mmad mm;
#endif

public:
    __aicore__ inline explicit FullKGemm(Catlass::Arch::Resource<Arch>& resource)
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
        : mm(scratch_)
#else
        : mm(resource)
#endif
    {
    }
    __aicore__ inline void PrefetchNext(const Params& p, uint32_t nextJob,
                                        uint32_t explicitM = 0xffffffffU, uint32_t explicitN = 0,
                                        bool weightOrder = false, bool cacheScaleB = false,
                                        bool prefetchA = false)
    {
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
        Scheduler scheduler(p.problemShape, Catlass::MatrixCoord{256U, 256U});
        if (explicitM == 0xffffffffU && nextJob >= scheduler.GetCoreLoops()) return;
        const auto coord = explicitM == 0xffffffffU
            ? (weightOrder ? WeightBlockCoord(p.problemShape, nextJob) : scheduler.GetBlockCoord(nextJob))
            : Catlass::GemmCoord{explicitM, explicitN, 0};
        const auto shape = scheduler.GetActualBlockShape(coord);
        if (shape.n() != 256U || shape.k() < 64U || (shape.k() % 64U) != 0U) return;
        AscendC::GlobalTensor<Data> gb;
        AscendC::GlobalTensor<Scale> sb;
        gb.SetGlobalBuffer((__gm__ Data*)p.ptrB);
        sb.SetGlobalBuffer((__gm__ Scale*)p.ptrMxScaleB);
        gb.SetL2CacheHint(p.problemShape.m() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sb.SetL2CacheHint((cacheScaleB || p.problemShape.m() > 256) ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                                    : AscendC::CacheMode::CACHE_MODE_DISABLE);
        auto b = tla::MakeTensor(gb, p.layoutB, Catlass::Arch::PositionGM{});
        auto bs = tla::MakeTensor(sb, p.layoutMxScaleB, Catlass::Arch::PositionGM{});
        auto bv = tla::GetTile(b, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k(), shape.n()));
        auto bvs = tla::GetTile(bs, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k() / 32, shape.n()));
        if (prefetchA) {
            AscendC::GlobalTensor<Data> ga;
            AscendC::GlobalTensor<Scale> sa;
            ga.SetGlobalBuffer((__gm__ Data*)p.ptrA);
            sa.SetGlobalBuffer((__gm__ Scale*)p.ptrMxScaleA);
            ga.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                       : AscendC::CacheMode::CACHE_MODE_DISABLE);
            sa.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                       : AscendC::CacheMode::CACHE_MODE_DISABLE);
            auto a = tla::MakeTensor(ga, p.layoutA, Catlass::Arch::PositionGM{});
            auto as = tla::MakeTensor(sa, p.layoutMxScaleA, Catlass::Arch::PositionGM{});
            auto av = tla::GetTile(a, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k()));
            auto avs = tla::GetTile(as, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k() / 32));
            mm.PrefetchTile(av, avs, bv, bvs, shape.m(), shape.n(), shape.k());
        } else {
            mm.PrefetchWeight(bv, bvs, shape.n(), shape.k());
        }
#else
        (void)p; (void)nextJob; (void)explicitM; (void)explicitN; (void)weightOrder; (void)cacheScaleB; (void)prefetchA;
#endif
    }
    template <class Result = Output>
    __aicore__ inline void RunImpl(const Params& p, bool transposeWeightGrad, bool packedPartial,
                                   uint32_t singleJob = 0xffffffffU, uint32_t explicitM = 0xffffffffU,
                                   uint32_t explicitN = 0, uint32_t lastJob = 0xffffffffU,
                                   bool weightOrder = false, bool syncEnd = true, bool cacheScaleB = false,
                                   MxKSegment segment = MxKSegment::Complete, uint32_t firstSplit = 0xffffffffU)
    {
        AscendC::GlobalTensor<Data> ga, gb;
        AscendC::GlobalTensor<Scale> sa, sb;
        AscendC::GlobalTensor<Result> gc;
        ga.SetGlobalBuffer((__gm__ Data*)(transposeWeightGrad ? p.ptrB : p.ptrA));
        gb.SetGlobalBuffer((__gm__ Data*)(transposeWeightGrad ? p.ptrA : p.ptrB));
        sa.SetGlobalBuffer((__gm__ Scale*)(transposeWeightGrad ? p.ptrMxScaleB : p.ptrMxScaleA));
        sb.SetGlobalBuffer((__gm__ Scale*)(transposeWeightGrad ? p.ptrMxScaleA : p.ptrMxScaleB));
        gc.SetGlobalBuffer((__gm__ Result*)p.ptrC);
        // Cache inputs/scales in L2 whenever reused across multiple tiles (>256 along orthogonal dim).
        ga.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        gb.SetL2CacheHint(p.problemShape.m() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sa.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sb.SetL2CacheHint((cacheScaleB || p.problemShape.m() > 256) ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                                    : AscendC::CacheMode::CACHE_MODE_DISABLE);
        const uint32_t m = p.problemShape.m(), n = p.problemShape.n();
        // Transposing dW swaps the operands. MakeParams gives both the same
        // physical token pitch, which can exceed the logical reduction extent.
        const uint32_t pitch = tla::get<0>(p.layoutA.stride());
        const uint32_t sk = (pitch + 63U) / 64U * 2U;
        auto a = tla::MakeTensor(ga, transposeWeightGrad ? tla::MakeLayout<Data, Row>(n, pitch) : p.layoutA,
                                 Catlass::Arch::PositionGM{});
        auto b = tla::MakeTensor(gb, transposeWeightGrad ? tla::MakeLayout<Data, BLayout>(pitch, m) : p.layoutB,
                                 Catlass::Arch::PositionGM{});
        auto as = tla::MakeTensor(
            sa, transposeWeightGrad ? tla::MakeMxScaleLayout<Scale, Row, false>(n, sk) : p.layoutMxScaleA,
            Catlass::Arch::PositionGM{});
        auto bs = tla::MakeTensor(
            sb, transposeWeightGrad ? tla::MakeMxScaleLayout<Scale, BLayout, true>(sk, m) : p.layoutMxScaleB,
            Catlass::Arch::PositionGM{});
        auto c = tla::MakeTensor(gc,
                                 tla::MakeLayout<Result, Row>(packedPartial ? m * (n / 256) : (transposeWeightGrad ? n : m),
                                                              packedPartial ? 256U : (transposeWeightGrad ? m : n)),
                                 Catlass::Arch::PositionGM{});
        Scheduler scheduler(p.problemShape, Catlass::MatrixCoord{256U, 256U});
#if !defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
        if (singleJob == 0xffffffffU) mm.RestoreStatus();
#endif
        const uint32_t first = singleJob == 0xffffffffU ? AscendC::GetBlockIdx() : singleJob;
        const uint32_t end =
            lastJob != 0xffffffffU ? lastJob : (singleJob == 0xffffffffU ? scheduler.GetCoreLoops() : singleJob + 1);
        for (uint32_t job = first; job < end; job += AscendC::GetBlockNum()) {
            // A split weight-gradient tail gives two consecutive owners to each logical tile.
            const bool split = job >= firstSplit;
            const uint32_t logical = split ? firstSplit + (job - firstSplit) / 2U : job;
            auto coord = explicitM == 0xffffffffU
                             ? (weightOrder ? WeightBlockCoord(p.problemShape, logical) : scheduler.GetBlockCoord(logical))
                             : Catlass::GemmCoord{explicitM, explicitN, 0};
            auto shape = scheduler.GetActualBlockShape(coord);
            if (transposeWeightGrad) {
                // Keep the scheduler's tile ownership and readiness in (M, N) order.
                // Swapping the operands writes (N, M) directly and retains the K traversal.
                coord = Catlass::GemmCoord{coord.n(), coord.m(), coord.k()};
                shape = Catlass::GemmCoord{shape.n(), shape.m(), shape.k()};
            }
            // Split physical N after the optional operand swap. Both halves retain full K.
            const uint32_t col = coord.n() * 256U + (split ? ((job - firstSplit) & 1U) * 128U : 0U);
            if (split) shape = Catlass::GemmCoord{shape.m(), 128U, shape.k()};
            auto av = tla::GetTile(a, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k()));
            auto bv = tla::GetTile(b, tla::MakeCoord(0U, col), tla::MakeShape(shape.k(), shape.n()));
            auto avs = tla::GetTile(as, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k() / 32));
            auto bvs = tla::GetTile(bs, tla::MakeCoord(0U, col), tla::MakeShape(shape.k() / 32, shape.n()));
            const uint32_t packedCols = (transposeWeightGrad ? m : n) / 256U;
            const uint32_t outRow = packedPartial ? (coord.m() * packedCols + coord.n()) * 256 : coord.m() * 256;
            const uint32_t outCol = packedPartial ? 0U : col;
            auto cv = tla::GetTile(c, tla::MakeCoord(outRow, outCol), tla::MakeShape(shape.m(), shape.n()));
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
            if constexpr (std::is_same_v<Result, float>) {
                // Check physical M/N after transposition and any dW tail split.
                if (weightOrder && segment == MxKSegment::Complete &&
                    UseDualNWeightTile(shape.m(), shape.n(), shape.k())) {
                    mm.template operator()<true>(av, bv, cv, shape, avs, bvs, {}, segment);
                } else {
                    mm(av, bv, cv, shape, avs, bvs, {}, segment);
                }
            } else {
                mm(av, bv, cv, shape, avs, bvs, {}, segment);
            }
            const uint32_t nextJob = job + AscendC::GetBlockNum();
            if (explicitM == 0xffffffffU && nextJob < end && nextJob < firstSplit) {
                auto ncoord = weightOrder ? WeightBlockCoord(p.problemShape, nextJob)
                                          : scheduler.GetBlockCoord(nextJob);
                auto nshape = scheduler.GetActualBlockShape(ncoord);
                if (transposeWeightGrad) {
                    ncoord = Catlass::GemmCoord{ncoord.n(), ncoord.m(), ncoord.k()};
                    nshape = Catlass::GemmCoord{nshape.n(), nshape.m(), nshape.k()};
                }
                if (nshape.n() == 256U && nshape.k() >= 64U && (nshape.k() % 64U) == 0U) {
                    auto nav = tla::GetTile(a, tla::MakeCoord(ncoord.m() * 256, 0U),
                                            tla::MakeShape(nshape.m(), nshape.k()));
                    auto navs = tla::GetTile(as, tla::MakeCoord(ncoord.m() * 256, 0U),
                                             tla::MakeShape(nshape.m(), nshape.k() / 32));
                    auto nbv = tla::GetTile(b, tla::MakeCoord(0U, ncoord.n() * 256),
                                            tla::MakeShape(nshape.k(), nshape.n()));
                    auto nbvs = tla::GetTile(bs, tla::MakeCoord(0U, ncoord.n() * 256),
                                             tla::MakeShape(nshape.k() / 32, nshape.n()));
                    mm.PrefetchTile(nav, navs, nbv, nbvs, nshape.m(), nshape.n(), nshape.k());
                }
            }
#else
            mm(av, bv, cv, shape, avs, bvs);
#endif
        }
        if (singleJob == 0xffffffffU && syncEnd) AscendC::PipeBarrier<PIPE_ALL>();
    }
    template <bool TransposeWeightGrad = false, class Result = Output, bool PackedPartial = false>
    __aicore__ inline void Run(const Params& p, uint32_t singleJob = 0xffffffffU,
                               uint32_t explicitM = 0xffffffffU, uint32_t explicitN = 0,
                               uint32_t lastJob = 0xffffffffU, bool weightOrder = false,
                               bool syncEnd = true, bool cacheScaleB = false,
                               MxKSegment segment = MxKSegment::Complete)
    {
        RunImpl<Result>(p, TransposeWeightGrad, PackedPartial, singleJob, explicitM, explicitN, lastJob, weightOrder,
                        syncEnd, cacheScaleB, segment);
    }
    template <class WaitReplica, class PublishJob>
    __aicore__ inline void RunDxRange(const Gemm::Params& p, uint32_t firstJob, uint32_t dxBatch,
                                      bool replicaWeights, WaitReplica&& waitReplica, PublishJob&& publishJob,
                                      uint32_t retired = 0U)
    {
        AscendC::GlobalTensor<Data> ga, gb;
        AscendC::GlobalTensor<Scale> sa, sb;
        AscendC::GlobalTensor<Output> gc;
        ga.SetGlobalBuffer((__gm__ Data*)p.ptrA);
        gb.SetGlobalBuffer((__gm__ Data*)p.ptrB);
        sa.SetGlobalBuffer((__gm__ Scale*)p.ptrMxScaleA);
        sb.SetGlobalBuffer((__gm__ Scale*)p.ptrMxScaleB);
        gc.SetGlobalBuffer((__gm__ Output*)p.ptrC);
        gc.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        ga.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        gb.SetL2CacheHint(p.problemShape.m() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sa.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sb.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        auto a = tla::MakeTensor(ga, p.layoutA, Catlass::Arch::PositionGM{});
        auto b = tla::MakeTensor(gb, p.layoutB, Catlass::Arch::PositionGM{});
        auto as = tla::MakeTensor(sa, p.layoutMxScaleA, Catlass::Arch::PositionGM{});
        auto bs = tla::MakeTensor(sb, p.layoutMxScaleB, Catlass::Arch::PositionGM{});
        auto c = tla::MakeTensor(gc, tla::MakeLayout<Output, Row>(p.problemShape.m(), p.problemShape.n()),
                                 Catlass::Arch::PositionGM{});
        Scheduler scheduler(p.problemShape, Catlass::MatrixCoord{256U, 256U});
        const uint32_t totalJobs = scheduler.GetCoreLoops();
        uint32_t pendJobs[2][8];
        uint32_t pendCnt[2] = {0U, 0U};
        uint32_t dxSlot = 0U;
        const auto retireDxSlot = [&](uint32_t slot) __aicore__ {
            if (!pendCnt[slot]) return;
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(slot ? EVENT_ID7 : EVENT_ID6);
            for (uint32_t i = 0; i < pendCnt[slot]; ++i) {
                publishJob(scheduler, pendJobs[slot][i]);
            }
            pendCnt[slot] = 0U;
        };
        const uint32_t step = AscendC::GetBlockNum();
        PendingTiles live{retired};
        for (uint32_t job = live.Next(firstJob, step); job < totalJobs;) {
            const uint32_t nextJob = live.Next(job + step, step);
            const auto coord = scheduler.GetBlockCoord(job);
            if (replicaWeights) {
                retireDxSlot(dxSlot ^ 1U);
                waitReplica(coord.n() + 1U);
            }
            const auto shape = scheduler.GetActualBlockShape(coord);
            auto av = tla::GetTile(a, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k()));
            auto bv = tla::GetTile(b, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k(), shape.n()));
            auto avs = tla::GetTile(as, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k() / 32));
            auto bvs = tla::GetTile(bs, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k() / 32, shape.n()));
            auto cv =
                tla::GetTile(c, tla::MakeCoord(coord.m() * 256, coord.n() * 256), tla::MakeShape(shape.m(), shape.n()));
            mm(av, bv, cv, shape, avs, bvs);
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
            if (!replicaWeights && nextJob < totalJobs) {
                const auto ncoord = scheduler.GetBlockCoord(nextJob);
                const auto nshape = scheduler.GetActualBlockShape(ncoord);
                if (nshape.n() == 256U && nshape.k() >= 64U && (nshape.k() % 64U) == 0U) {
                    auto nav = tla::GetTile(a, tla::MakeCoord(ncoord.m() * 256, 0U),
                                            tla::MakeShape(nshape.m(), nshape.k()));
                    auto navs = tla::GetTile(as, tla::MakeCoord(ncoord.m() * 256, 0U),
                                             tla::MakeShape(nshape.m(), nshape.k() / 32));
                    auto nbv = tla::GetTile(b, tla::MakeCoord(0U, ncoord.n() * 256),
                                            tla::MakeShape(nshape.k(), nshape.n()));
                    auto nbvs = tla::GetTile(bs, tla::MakeCoord(0U, ncoord.n() * 256),
                                             tla::MakeShape(nshape.k() / 32, nshape.n()));
                    mm.PrefetchTile(nav, navs, nbv, nbvs, nshape.m(), nshape.n(), nshape.k());
                }
            }
#endif
            pendJobs[dxSlot][pendCnt[dxSlot]++] = job;
            if (pendCnt[dxSlot] >= dxBatch) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_S>(dxSlot ? EVENT_ID7 : EVENT_ID6);
                dxSlot ^= 1U;
                retireDxSlot(dxSlot);
            }
            job = nextJob;
        }
        retireDxSlot(dxSlot ^ 1U);
        if (pendCnt[dxSlot]) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(dxSlot ? EVENT_ID7 : EVENT_ID6);
            retireDxSlot(dxSlot);
        }
    }
    // Hoisted dW range loop for shared-home and replica experts: overlaps next-tile
    // PrefetchTile AND hides FIX_S publication via 1-tile ping-pong (EVENT_ID6/7).
    template <class Result, class PublishTile>
    __aicore__ inline void RunWeightPublishRangeImpl(const Gemm::Params& p, uint32_t first, bool transposeWeightGrad,
                                                     bool packedPartial, PublishTile&& publishTile, uint32_t retired)
    {
        AscendC::GlobalTensor<Data> ga, gb;
        AscendC::GlobalTensor<Scale> sa, sb;
        AscendC::GlobalTensor<Result> gc;
        ga.SetGlobalBuffer((__gm__ Data*)(transposeWeightGrad ? p.ptrB : p.ptrA));
        gb.SetGlobalBuffer((__gm__ Data*)(transposeWeightGrad ? p.ptrA : p.ptrB));
        sa.SetGlobalBuffer((__gm__ Scale*)(transposeWeightGrad ? p.ptrMxScaleB : p.ptrMxScaleA));
        sb.SetGlobalBuffer((__gm__ Scale*)(transposeWeightGrad ? p.ptrMxScaleA : p.ptrMxScaleB));
        gc.SetGlobalBuffer((__gm__ Result*)p.ptrC);
        ga.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        gb.SetL2CacheHint(p.problemShape.m() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sa.SetL2CacheHint(p.problemShape.n() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        sb.SetL2CacheHint(p.problemShape.m() > 256 ? AscendC::CacheMode::CACHE_MODE_NORMAL
                                                   : AscendC::CacheMode::CACHE_MODE_DISABLE);
        const uint32_t m = p.problemShape.m(), n = p.problemShape.n();
        // Transposing dW swaps the operands. MakeParams gives both the same
        // physical token pitch, which can exceed the logical reduction extent.
        const uint32_t pitch = tla::get<0>(p.layoutA.stride());
        const uint32_t sk = (pitch + 63U) / 64U * 2U;
        auto a = tla::MakeTensor(ga, transposeWeightGrad ? tla::MakeLayout<Data, Row>(n, pitch) : p.layoutA,
                                 Catlass::Arch::PositionGM{});
        auto b = tla::MakeTensor(gb, transposeWeightGrad ? tla::MakeLayout<Data, Col>(pitch, m) : p.layoutB,
                                 Catlass::Arch::PositionGM{});
        auto as = tla::MakeTensor(
            sa, transposeWeightGrad ? tla::MakeMxScaleLayout<Scale, Row, false>(n, sk) : p.layoutMxScaleA,
            Catlass::Arch::PositionGM{});
        auto bs = tla::MakeTensor(
            sb, transposeWeightGrad ? tla::MakeMxScaleLayout<Scale, Col, true>(sk, m) : p.layoutMxScaleB,
            Catlass::Arch::PositionGM{});
        auto c = tla::MakeTensor(gc,
                                 tla::MakeLayout<Result, Row>(packedPartial ? m * (n / 256) : (transposeWeightGrad ? n : m),
                                                              packedPartial ? 256U : (transposeWeightGrad ? m : n)),
                                 Catlass::Arch::PositionGM{});
        Scheduler scheduler(p.problemShape, Catlass::MatrixCoord{256U, 256U});
        const uint32_t end = scheduler.GetCoreLoops();
        bool hasPend[2] = {false, false};
        uint32_t pendRow[2] = {0U, 0U};
        uint32_t pendCol[2] = {0U, 0U};
        uint32_t slot = 0U;
        const auto retireSlot = [&](uint32_t s) __aicore__ {
            if (!hasPend[s]) return;
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(s ? EVENT_ID7 : EVENT_ID6);
            publishTile(pendRow[s], pendCol[s]);
            hasPend[s] = false;
        };
        const uint32_t step = AscendC::GetBlockNum();
        PendingTiles live{retired};
        for (uint32_t job = live.Next(first, step); job < end;) {
            const uint32_t nextJob = live.Next(job + step, step);
            const auto origCoord = WeightBlockCoord(p.problemShape, job);
            auto coord = origCoord;
            auto shape = scheduler.GetActualBlockShape(coord);
            if (transposeWeightGrad) {
                coord = Catlass::GemmCoord{coord.n(), coord.m(), coord.k()};
                shape = Catlass::GemmCoord{shape.n(), shape.m(), shape.k()};
            }
            auto av = tla::GetTile(a, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k()));
            auto bv = tla::GetTile(b, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k(), shape.n()));
            auto avs = tla::GetTile(as, tla::MakeCoord(coord.m() * 256, 0U), tla::MakeShape(shape.m(), shape.k() / 32));
            auto bvs = tla::GetTile(bs, tla::MakeCoord(0U, coord.n() * 256), tla::MakeShape(shape.k() / 32, shape.n()));
            const uint32_t packedCols = (transposeWeightGrad ? m : n) / 256U;
            const uint32_t outRow = packedPartial ? (coord.m() * packedCols + coord.n()) * 256 : coord.m() * 256;
            const uint32_t outCol = packedPartial ? 0U : coord.n() * 256;
            auto cv = tla::GetTile(c, tla::MakeCoord(outRow, outCol), tla::MakeShape(shape.m(), shape.n()));
            // Both N halves target the original packed or strided view. The
            // existing FIX_S ticket below publishes only after both stores.
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
            if constexpr (std::is_same_v<Result, float>) {
                if (UseDualNWeightTile(shape.m(), shape.n(), shape.k())) {
                    mm.template operator()<true>(av, bv, cv, shape, avs, bvs);
                } else {
                    mm(av, bv, cv, shape, avs, bvs);
                }
            } else
#endif
            {
                mm(av, bv, cv, shape, avs, bvs);
            }
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
            if (nextJob < end) {
                auto ncoord = WeightBlockCoord(p.problemShape, nextJob);
                auto nshape = scheduler.GetActualBlockShape(ncoord);
                if (transposeWeightGrad) {
                    ncoord = Catlass::GemmCoord{ncoord.n(), ncoord.m(), ncoord.k()};
                    nshape = Catlass::GemmCoord{nshape.n(), nshape.m(), nshape.k()};
                }
                if (nshape.n() == 256U && nshape.k() >= 64U && (nshape.k() % 64U) == 0U) {
                    auto nav = tla::GetTile(a, tla::MakeCoord(ncoord.m() * 256, 0U),
                                            tla::MakeShape(nshape.m(), nshape.k()));
                    auto navs = tla::GetTile(as, tla::MakeCoord(ncoord.m() * 256, 0U),
                                             tla::MakeShape(nshape.m(), nshape.k() / 32));
                    auto nbv = tla::GetTile(b, tla::MakeCoord(0U, ncoord.n() * 256),
                                            tla::MakeShape(nshape.k(), nshape.n()));
                    auto nbvs = tla::GetTile(bs, tla::MakeCoord(0U, ncoord.n() * 256),
                                             tla::MakeShape(nshape.k() / 32, nshape.n()));
                    mm.PrefetchTile(nav, navs, nbv, nbvs, nshape.m(), nshape.n(), nshape.k());
                }
            }
#endif
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(slot ? EVENT_ID7 : EVENT_ID6);
            // Ownership and input readiness stay logical. Publish the
            // physical tile actually written by FIX to the owner queue.
            pendRow[slot] = coord.m() * 256U;
            pendCol[slot] = coord.n() * 256U;
            hasPend[slot] = true;
            slot ^= 1U;
            retireSlot(slot);
            job = nextJob;
        }
        retireSlot(slot ^ 1U);
        retireSlot(slot);
    }
    template <class PublishTile>
    __aicore__ inline void RunWeightPublishRange(const Gemm::Params& p, uint32_t first, bool transposed, bool fp32,
                                                 bool packed, PublishTile&& publishTile, uint32_t retired = 0U)
    {
        if (fp32) {
            RunWeightPublishRangeImpl<float>(p, first, transposed, packed, static_cast<PublishTile&&>(publishTile),
                                             retired);
            return;
        }
        RunWeightPublishRangeImpl<Output>(p, first, transposed, packed, static_cast<PublishTile&&>(publishTile),
                                          retired);
    }
    template <class Result>
    __aicore__ __attribute__((noinline)) void RunWeightImpl(const Gemm::Params& p, bool transposed, bool packed,
                                                            uint32_t job, uint32_t lastJob,
                                                            uint32_t firstSplit = 0xffffffffU)
    {
        RunImpl<Result>(p, transposed, packed, job, 0xffffffffU, 0, lastJob, true, false, false,
                        MxKSegment::Complete, firstSplit);
    }
    __aicore__ inline void RunWeight(const Gemm::Params& p, bool transposed, bool fp32, uint32_t job = 0xffffffffU,
                                     uint32_t lastJob = 0xffffffffU, uint32_t firstSplit = 0xffffffffU)
    {
        if (fp32) {
            RunWeightImpl<float>(p, transposed, false, job, lastJob, firstSplit);
            return;
        }
        RunWeightImpl<Output>(p, transposed, false, job, lastJob);
    }
    __aicore__ inline void RunWeightTile(const Gemm::Params& p, uint32_t job, bool transposed, bool fp32, bool packed)
    {
        if (fp32) {
            RunWeightImpl<float>(p, transposed, packed, job, job + 1);
            return;
        }
        RunWeightImpl<Output>(p, transposed, packed, job, job + 1);
    }
    __aicore__ inline void RunWeightRange(const Gemm::Params& p, uint32_t first, bool transposed, bool fp32)
    {
        const uint32_t jobs = ((p.problemShape.m() + 255) / 256) * ((p.problemShape.n() + 255) / 256);
        RunWeight(p, transposed, fp32, first, jobs);
    }
};
struct VectorNoGemm {
    __aicore__ inline explicit VectorNoGemm(Catlass::Arch::Resource<Arch>&) {}
    template <class Params>
    __aicore__ inline void PrefetchNext(const Params&, uint32_t, uint32_t = 0xffffffffU, uint32_t = 0,
                                        bool = false, bool = false, bool = false) {}
    template <bool TransposeWeightGrad = false, class Result = Output, bool PackedPartial = false, class Params>
    __aicore__ inline void Run(const Params&, uint32_t = 0xffffffffU, uint32_t = 0xffffffffU, uint32_t = 0,
                               uint32_t = 0xffffffffU, bool = false, bool = true, bool = false,
                               MxKSegment = MxKSegment::Complete) {}
    template <class WaitReplica, class PublishJob>
    __aicore__ inline void RunDxRange(const Gemm::Params&, uint32_t, uint32_t, bool, WaitReplica&&, PublishJob&&,
                                      uint32_t = 0U) {}
    template <class PublishTile>
    __aicore__ inline void RunWeightPublishRange(const Gemm::Params&, uint32_t, bool, bool, bool, PublishTile&&,
                                                 uint32_t = 0U) {}
    __aicore__ inline void RunWeight(const Gemm::Params&, bool, bool, uint32_t = 0xffffffffU,
                                     uint32_t = 0xffffffffU, uint32_t = 0xffffffffU) {}
    __aicore__ inline void RunWeightTile(const Gemm::Params&, uint32_t, bool, bool, bool) {}
    __aicore__ inline void RunWeightRange(const Gemm::Params&, uint32_t, bool, bool) {}
};
template <class BLayout>
using KernelGemmFor = std::conditional_t<g_coreType == AscendC::AIC, FullKGemm<BLayout>, VectorNoGemm>;
using KernelGemm = KernelGemmFor<Col>;

// B is physically [N,K] row-major (logically [K,N] column-major).
// Both scale arrays are physically [..., ceil(K/64), 2].
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#elif defined(__CCE__)
__host__ __aicore__
#endif
    inline Gemm::Params
    MakeParams(GM_ADDR a, GM_ADDR b, GM_ADDR sa, GM_ADDR sb, GM_ADDR c, uint32_t m, uint32_t n, uint32_t k,
               uint32_t pitch = 0)
{
    // Strides can exceed the iteration extent. Prefetch and MMAD still use k.
    const uint32_t stride = pitch ? pitch : k;
    const uint32_t sk = (stride + 63) / 64 * 2;
    return {Catlass::GemmCoord(m, n, k),
            a,
            tla::MakeLayout<Data, Row>(m, stride),
            b,
            tla::MakeLayout<Data, Col>(stride, n),
            sa,
            tla::MakeMxScaleLayout<Scale, Row, false>(m, sk),
            sb,
            tla::MakeMxScaleLayout<Scale, Col, true>(sk, n),
            c,
            tla::MakeLayout<Output, Row>(m, n)};
}

// Interleaved receive buffers change only the activation and activation-scale pitches.
template <class BLayout = Col>
__aicore__ inline typename BackwardMx<BLayout>::Gemm::Params MakeReceivedParams(
    GM_ADDR a, GM_ADDR b, GM_ADDR sa, GM_ADDR sb, GM_ADDR c, uint32_t m, uint32_t n, uint32_t k,
    uint32_t rowBytes, uint32_t weightPitch = 0)
{
    // Gate and Up can be column slices of the same [K, 2F] matrix. Keep the
    // parent pitch for both the FP8 data and the paired E8M0 scales.
    const uint32_t parentN = weightPitch ? weightPitch : n;
    return {Catlass::GemmCoord(m, n, k),
            a,
            MegaMoeImpl::GmmKernel::MxRowLayout<Data>(m, k, rowBytes),
            b,
            tla::MakeLayout<Data, BLayout>(k, parentN),
            sa,
            MegaMoeImpl::GmmKernel::MxScaleRowLayout<Scale>(m, k / 32U, rowBytes),
            sb,
            tla::MakeMxScaleLayout<Scale, BLayout, true>(k / 32U, parentN),
            c,
            tla::MakeLayout<Output, Row>(m, n)};
}
}  // namespace MegaMoeTrainW8A8
