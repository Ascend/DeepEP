/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * W8A8 SwiGLU backward consumes saved or recomputed Gate/Up.
 * It reconstructs H in FP32 and rounds Hp and dZ to BF16 for quantization.
 * The route gradient reduces complete FP32 dHp*H rows in UB.
 *
 * The register instruction organisation (Exp / Div / Mul / Cast in
 * __VEC_SCOPE__) mirrors ComputeSwiglu() of the forward epilogue.
 *
 * Tile addressing convention (matches the forward GMM1 epilogue): the caller
 * passes a single flattened block offset `mLoc * F + nLoc` (rows * plane
 * width + tile column base) in Get<0>(blockCoord).  Row strides are handled
 * by DataCopyPad.
 */
#ifndef DEEPEP_BLOCK_SWIGLU_BACKWARD_TRAIN_W8A8_H
#define DEEPEP_BLOCK_SWIGLU_BACKWARD_TRAIN_W8A8_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "catlass/arch/arch.hpp"
#include "tla/layout.hpp"
#include "common/mega_moe_utils.hpp"
#include "common/mega_moe_w8a8_saved_layout.hpp"
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
#include "epilogue/quant/swiglu_fp32_mxfp8_quant.hpp"
#endif

namespace MegaMoeTrainW8A8Vec {

using AscendC::SyncFunc;
using MegaMoeImpl::Get;
using MegaMoeTrainW8A8::BACKWARD_DP_PARTIAL_TILE_N;
using MegaMoeTrainW8A8::kMegaMoeSwigluLimitDisabled;
using MegaMoeTrainW8A8::SWIGLU_N_HALF;

static constexpr AscendC::Reg::DivSpecificMode kBackwardDivMode = {AscendC::Reg::MaskMergeMode::ZEROING, true};
static constexpr AscendC::Reg::CastTrait kBackwardCastBF16ToFP32 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};
static constexpr AscendC::Reg::CastTrait kBackwardCastFP32ToBF16 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};

// Decode rows of E4M3FN with one E8M0 scale per 32 features. Short GM
// scale rows are padded to the 32-byte DMA alignment in UB.
__aicore__ inline void DecodeMxFp8Rows(AscendC::LocalTensor<int8_t> dataTile, AscendC::LocalTensor<int8_t> scaleTile,
                                      AscendC::LocalTensor<bfloat16_t> dst, uint16_t rows, uint32_t columns)
{
    constexpr uint32_t fp32PerReg = 256U / sizeof(float);
    constexpr uint32_t kMxScaleRowBytes = 32;
    const uint32_t groups = columns / 32;
    auto data = (__ubuf__ fp8_e4m3fn_t*)dataTile.GetPhyAddr();
    auto scales = (__ubuf__ fp8_e8m0_t*)scaleTile.GetPhyAddr();
    auto decoded = (__ubuf__ bfloat16_t*)dst.GetPhyAddr();
    __VEC_SCOPE__
    {
        static constexpr AscendC::Reg::CastTrait fp8ToWide = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::UNKNOWN};
        namespace V = AscendC::Reg;
        auto all = V::CreateMask<uint16_t, V::MaskPattern::ALL>();
        V::RegTensor<int16_t> lanes;
        V::RegTensor<uint16_t> groupInPair;
        V::Arange(lanes, int16_t(0));
        V::ShiftRights(groupInPair, reinterpret_cast<V::RegTensor<uint16_t>&>(lanes), int16_t(6), all);
        for (uint16_t row = 0; row < rows; ++row) {
            uint32_t groupCount = groups;
            auto validGroups = V::UpdateMask<bfloat16_t>(groupCount);
            V::RegTensor<fp8_e8m0_t> encoded;
            V::RegTensor<bfloat16_t> compact;
            V::DataCopy<fp8_e8m0_t, V::LoadDist::DIST_UNPACK_B8>(encoded, scales + row * kMxScaleRowBytes);
            V::Cast<bfloat16_t, fp8_e8m0_t, fp8ToWide>(compact, encoded, validGroups);
            uint32_t dataRemaining = columns;
            const uint16_t dataRepeats = static_cast<uint16_t>(Ops::Base::CeilDiv(columns, fp32PerReg));
            for (uint16_t i = 0; i < dataRepeats; ++i) {
                auto mask = AscendC::Reg::UpdateMask<float>(dataRemaining);
                AscendC::Reg::RegTensor<float> scale;
                AscendC::Reg::RegTensor<fp8_e4m3fn_t> src;
                AscendC::Reg::RegTensor<float> value;
                AscendC::Reg::RegTensor<float> result;
                AscendC::Reg::RegTensor<bfloat16_t> rounded;
                // BF16 -> FP32 selects even b16 lanes. Repeat each MX scale in 64 b16 lanes
                // so the FP32 product uses one scale for each consecutive group of 32 values.
                V::RegTensor<uint16_t> group;
                V::RegTensor<bfloat16_t> expanded;
                V::Adds(group, groupInPair, uint16_t(2U * i), all);
                V::Gather(expanded, compact, group);
                V::Cast<float, bfloat16_t, fp8ToWide>(scale, expanded, mask);
                AscendC::Reg::DataCopy<fp8_e4m3fn_t, AscendC::Reg::LoadDist::DIST_UNPACK4_B8>(
                    src, data + row * columns + i * fp32PerReg);
                AscendC::Reg::Cast<float, fp8_e4m3fn_t, fp8ToWide>(value, src, mask);
                AscendC::Reg::Mul(result, scale, value, mask);
                AscendC::Reg::Cast<bfloat16_t, float, kBackwardCastFP32ToBF16>(rounded, result, mask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                    decoded + row * columns + i * fp32PerReg, rounded, mask);
            }
        }
    }
}

template <typename L0TileShape_>
class TrainSwigluBackwardBF16 {
public:
    struct StoreHpInGm {
        static constexpr bool enabled = false;
    };
    struct Arguments {
        GM_ADDR gatePlaneGmAddr{nullptr};
        GM_ADDR upPlaneGmAddr{nullptr};
        GM_ADDR gateScaleGmAddr{nullptr};
        GM_ADDR upScaleGmAddr{nullptr};
        GM_ADDR gateHighGmAddr{nullptr};
        GM_ADDR upLowGmAddr{nullptr};
        GM_ADDR upHighGmAddr{nullptr};
        GM_ADDR gradZGmAddr{nullptr};
        GM_ADDR hpGmAddr{nullptr};
        GM_ADDR dpLow{nullptr};
        GM_ADDR packedTopkWeightsGmAddr{nullptr};
        uint32_t baseM{0};
        uint32_t baseN{0};
        // dsv4 swiglu_limit clamp; kMegaMoeSwigluLimitDisabled disables it.
        float swigluLimit{kMegaMoeSwigluLimitDisabled};
        uint32_t savedGateUpMode{MegaMoeTrainW8A8::kSaveNone};
        uint32_t topkWeightType{0};
        bool aggressivePipe{true};
        GM_ADDR hpTokenDataGmAddr{nullptr};
        GM_ADDR hpTokenScaleGmAddr{nullptr};
        uint32_t hpTokenPitch{0};
        uint32_t hpTokenLocalRow{0};
        uint32_t hpTokenCol{0};
    };

    using Params = Arguments;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;

    __aicore__ inline void Init(Params const& params)
    {
        if constexpr (g_coreType == AscendC::AIV) {
            // Store the whole parameter set: ComputeForwardAux /
            // ComputeSwigluGrad / ComputeSwigluRecompute read
            // params_.swigluLimit from it.  Without this copy the limit
            // stays at the default (disabled) value and the clamp is
            // silently skipped in the backward pass.
            params_ = params;
            gatePlaneGm_.SetGlobalBuffer((__gm__ bfloat16_t*)params.gatePlaneGmAddr);
            upPlaneGm_.SetGlobalBuffer((__gm__ bfloat16_t*)params.upPlaneGmAddr);
            gateMxFp8Gm_.SetGlobalBuffer((__gm__ int8_t*)params.gatePlaneGmAddr);
            upMxFp8Gm_.SetGlobalBuffer((__gm__ int8_t*)params.upPlaneGmAddr);
            gateScaleGm_.SetGlobalBuffer((__gm__ int8_t*)params.gateScaleGmAddr);
            upScaleGm_.SetGlobalBuffer((__gm__ int8_t*)params.upScaleGmAddr);
            gateHighGm_.SetGlobalBuffer((__gm__ int8_t*)params.gateHighGmAddr);
            upLowGm_.SetGlobalBuffer((__gm__ int8_t*)params.upLowGmAddr);
            upHighGm_.SetGlobalBuffer((__gm__ int8_t*)params.upHighGmAddr);
            gradZGm_.SetGlobalBuffer((__gm__ bfloat16_t*)params.gradZGmAddr);
            hpGm_.SetGlobalBuffer((__gm__ bfloat16_t*)params.hpGmAddr);
            packedTopkWeightsGm_.SetGlobalBuffer((__gm__ bfloat16_t*)params.packedTopkWeightsGmAddr);
            packedTopkWeightsFp32Gm_.SetGlobalBuffer((__gm__ float*)params.packedTopkWeightsGmAddr);
            gatePlaneGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            upPlaneGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            gateMxFp8Gm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            upMxFp8Gm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            gateScaleGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            upScaleGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            gateHighGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            upLowGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            upHighGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            gradZGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            hpGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            packedTopkWeightsGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            packedTopkWeightsFp32Gm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
    }

    // baseRows: cumulative expert row offset (M_OFFSET equivalent). All four
    // planes are addressed from this single row base: gate/up/H planes have
    // row width F, gradZ has row width N.
    __aicore__ inline void UpdateGlobalAddr(int64_t baseRows)
    {
        if constexpr (g_coreType == AscendC::AIV) {
            rowBase_ = baseRows;
        }
    }

    // problemShape = {0, N, K, 0}; F = N / 2.
    __aicore__ inline void UpdateNextProblem(const ProblemShape& problemShape)
    {
        outputN_ = Get<1>(problemShape);
        outputF_ = outputN_ / SWIGLU_N_HALF;
    }

    __aicore__ inline void LoadDpProducts(uint32_t row, uint32_t col, uint16_t rows, uint16_t columns,
                                          AscendC::LocalTensor<float> products)
    {
        const auto index = static_cast<uint64_t>(row) * outputF_ + col;
        CopyPlaneTileToUb(dhpGm_, index, rows, columns, outputF_, l0cOutUbFirst_);
#if defined(DEEPEP_MEGAMOE_TRAIN_ONLY) && DEEPEP_MEGAMOE_TRAIN_ONLY
        // Uncached dP only occurs for recompute with an N128 tail.
        LoadRecomputedGateUp(index, rows, columns);
#else
        LoadGateUpTiles(row, col, rows, columns, l0cOutUbSecond_, extraA_);
#endif
        ComputeForwardAux<true>(rows, columns, columns, products[col]);
        SyncFunc<AscendC::HardEvent::V_MTE2>();
    }

    __aicore__ inline void SetHpTokenRow(uint32_t localRow)
    {
        params_.hpTokenLocalRow = localRow;
    }

    __aicore__ inline void SetDpInput(GM_ADDR dhp)
    {
        dhpGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dhp));
        dhpGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }

    // ---- P1: early-topk backward epilogue. dHp is the GMM2 Grad fixpipe
    // output at UB offset 0. First produce Hp; either store Hp or pass
    // its exact BF16 tile to the token quantizer before reloading gate/up.
    // Then apply dH=p*dHp and produce dZ. Reloading is intentional:
    // three A5 UB tiles cannot simultaneously retain dHp/gate/up/Hp. ----
    template <bool StoreGradZ = true, class HpConsumer = StoreHpInGm>
    __aicore__ inline void SwiGLUGrad(const BlockShape& blockShape, const BlockCoord& blockCoord,
                                      HpConsumer consumeHp = {}, GM_ADDR deferredDhp = nullptr)
    {
        if constexpr (g_coreType != AscendC::AIV) {
            return;
        }
        const uint32_t singleM = Get<0>(blockShape);
        const uint32_t singleN = Get<1>(blockShape);
        if (singleM == 0 || singleN == 0) {
            return;
        }
        const int64_t flatOffset = Get<0>(blockCoord);
        const uint32_t mLoc = static_cast<uint32_t>(flatOffset / outputF_);
        const uint32_t nLoc = static_cast<uint32_t>(flatOffset % outputF_);
        const uint32_t rowStrideInPlane = Ops::Base::CeilAlign(
            static_cast<uint32_t>(singleN), static_cast<uint32_t>(AscendC::ONE_BLK_SIZE / sizeof(bfloat16_t)));

        // dHp, route weights and Gate/Up use disjoint UB storage. LoadGateUpTiles
        // waits on MTE2 before the first vector read (Up for BF16/recompute,
        // first decode chunk for MXFP8), covering dHp and both weight dtypes.
        if (!deferredDhp) {
            PrefetchPackedWeights(singleM, mLoc, false);
            SyncFunc<AscendC::HardEvent::V_MTE2>();
        }
        const bool fusedDp = HpConsumer::enabled && !StoreGradZ && params_.dpLow != nullptr &&
                             rowStrideInPlane == singleN && singleN % 64U == 0 &&
                             (params_.savedGateUpMode != MegaMoeTrainW8A8::kSaveNone || singleN == 256U);
        // dHp stays in tile 0. The streamed path loads the first Gate/Up stripe
        // here and fills the remaining (disjoint) rows during dP computation.
        const bool streamRaw = fusedDp && params_.aggressivePipe && singleM > kDecodeRows &&
                               params_.savedGateUpMode == MegaMoeTrainW8A8::kSaveBf16;
        LoadGateUpTiles(rowBase_ + mLoc, nLoc, streamRaw ? kDecodeRows : singleM, singleN,
                        l0cOutUbSecond_, extraA_, deferredDhp);

        if constexpr (HpConsumer::enabled && !StoreGradZ) {
            if (fusedDp) {
                if (params_.swigluLimit == kMegaMoeSwigluLimitDisabled) {
                    // Reuse the unweighted activation for dP even without a clip mask.
                    SaveDpProducts<true, false, false>(rowBase_ + mLoc, nLoc, singleM, singleN, rowStrideInPlane,
                                                       streamRaw);
                } else if (params_.savedGateUpMode == MegaMoeTrainW8A8::kSaveMxFp8) {
                    SaveDpProducts<true>(rowBase_ + mLoc, nLoc, singleM, singleN, rowStrideInPlane);
                    AscendC::PipeBarrier<PIPE_V>();
                    ApplySavedClipGradientMask(singleM, singleN, rowStrideInPlane);
                } else {
                    SaveDpProducts<true, true>(rowBase_ + mLoc, nLoc, singleM, singleN, rowStrideInPlane, streamRaw);
                }
                SyncFunc<AscendC::HardEvent::V_MTE2>();
                SyncFunc<AscendC::HardEvent::V_MTE3>();
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
                if (params_.hpTokenDataGmAddr == nullptr) {
                    consumeHp.template operator()<true>(extraA_, singleM, singleN, rowStrideInPlane);
                }
#else
                consumeHp.template operator()<true>(extraA_, singleM, singleN, rowStrideInPlane);
#endif
                return;
            }
#if !defined(DEEPEP_MEGAMOE_TRAIN_ONLY) || !DEEPEP_MEGAMOE_TRAIN_ONLY
            // Training always supplies dpLow for saved activations. Both N128
            // and N256 satisfy the contiguous, 64-column fused path above.
            if (params_.dpLow != nullptr && params_.savedGateUpMode != MegaMoeTrainW8A8::kSaveNone) {
                SaveDpProducts(rowBase_ + mLoc, nLoc, singleM, singleN, rowStrideInPlane);
            }

            if (MegaMoeTrainW8A8::HasSavedGateUp(params_.savedGateUpMode) && rowStrideInPlane == singleN &&
                singleN % 64U == 0) {
                // Keep Hp, dGate and dUp in separate UB planes until token quantization.
                if (params_.swigluLimit == kMegaMoeSwigluLimitDisabled) {
                    ComputeContiguousGrad<true>(singleM, singleN);
                } else if (params_.savedGateUpMode == MegaMoeTrainW8A8::kSaveMxFp8) {
                    ComputeSwigluGradImpl<true, true>(singleM, singleN, rowStrideInPlane);
                } else {
                    // Saved BF16 contains the raw projection. Derive the gradient
                    // mask from it before overwriting Gate/Up with dUp/Hp.
                    ComputeSwigluGradImpl<false, true>(singleM, singleN, rowStrideInPlane);
                }
                SyncFunc<AscendC::HardEvent::V_MTE2>();
                SyncFunc<AscendC::HardEvent::V_MTE3>();
                consumeHp.template operator()<true>(extraA_, singleM, singleN, rowStrideInPlane);
                return;
            }
#endif
        }

        ComputeForwardAux(singleM, singleN, rowStrideInPlane);
        AscendC::PipeBarrier<PIPE_V>();

        // Tile2 holds Hp until the token quantizer has read it.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        if constexpr (HpConsumer::enabled) {
            consumeHp(extraA_, singleM, singleN, rowStrideInPlane);
        } else {
            AscendC::DataCopyExtParams auxCopyParams{
                static_cast<uint16_t>(singleM), static_cast<uint32_t>(singleN * sizeof(bfloat16_t)), 0,
                static_cast<uint32_t>((outputF_ - singleN) * sizeof(bfloat16_t)), 0};
            AscendC::DataCopyPad(hpGm_[rowBase_ * outputF_ + flatOffset], extraA_, auxCopyParams);
        }

        // Both buffers are MTE3 sources and will be overwritten by MTE2.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
#if defined(DEEPEP_MEGAMOE_TRAIN_ONLY) && DEEPEP_MEGAMOE_TRAIN_ONLY
        LoadRecomputedGateUp(rowBase_ * outputF_ + flatOffset, singleM, singleN);
#else
        LoadGateUpTiles(rowBase_ + mLoc, nLoc, singleM, singleN, l0cOutUbSecond_, extraA_);
#endif

        // dB remains raw BF16 in tile0; multiply by p in FP32 inside the
        // derivative, without materializing an intermediate BF16 dH.
        ComputeSwigluGrad(singleM, singleN, rowStrideInPlane);

        // extraA_ holds the up tile.  PIPE_V reads it while computing dGate,
        // and the next loop iteration reuses the same UB through PIPE_MTE2.
        // Keep that loop-carried WAR dependency explicit; MTE2_V above only
        // orders the current load before V and does not protect the next load.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);

        // dGate/dUp are produced by PIPE_V and consumed by PIPE_MTE3.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

        if constexpr (StoreGradZ) {
            // dGate tile (UB offset 0) -> ptrGradZ rows at col nLoc.
            // dUp tile (UB offset kTileBytes) -> ptrGradZ rows at col F + nLoc.
            AscendC::DataCopyExtParams gradCopyParams{
                static_cast<uint16_t>(singleM), static_cast<uint32_t>(singleN * sizeof(bfloat16_t)), 0,
                static_cast<uint32_t>((outputN_ - singleN) * sizeof(bfloat16_t)), 0};
            AscendC::DataCopyPad(gradZGm_[rowBase_ * outputN_ + mLoc * outputN_ + nLoc], l0cOutUbFirst_,
                                 gradCopyParams);
            AscendC::DataCopyPad(gradZGm_[rowBase_ * outputN_ + mLoc * outputN_ + outputF_ + nLoc], l0cOutUbSecond_,
                                 gradCopyParams);
            // Both MTE3 sources become MTE2 destinations in the next tile.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        }
    }

private:
    static constexpr uint32_t kTileRows = tla::get<0>(L0TileShape_{});
    static constexpr uint32_t kTileColumns = tla::get<1>(L0TileShape_{});
    static constexpr uint32_t kTileElements = kTileRows * kTileColumns;
    static constexpr uint32_t kTileBytes = kTileElements * sizeof(bfloat16_t);
    static constexpr uint32_t kDecodeRows = 32;
    static constexpr uint32_t kMxDataElements = kDecodeRows * kTileColumns;
    static constexpr uint32_t kMxScaleRowBytes = 32;
    static constexpr uint32_t kMxScaleBytes = kDecodeRows * kMxScaleRowBytes;
    static constexpr uint32_t kMxDecodedElements = kDecodeRows * kTileColumns;
    static constexpr uint32_t kMxDecodedBytes = kMxDecodedElements * sizeof(float);
    static constexpr uint32_t kMxDataOffset = 3U * kTileBytes;
    static constexpr uint32_t kMxScaleOffset = kMxDataOffset + kMxDataElements;
    static constexpr uint32_t kMxDecodedOffset = kMxScaleOffset + kMxScaleBytes;
    // Retain every decoded row until the whole-tile gradient mask consumes it.
    static constexpr uint32_t kClipMaskBytes = kTileRows * kMxScaleRowBytes;
    static constexpr uint32_t kGateHighOffset = kMxDecodedOffset + kMxDecodedBytes;
    static constexpr uint32_t kUpLowOffset = kGateHighOffset + kClipMaskBytes;
    static constexpr uint32_t kUpHighOffset = kUpLowOffset + kClipMaskBytes;
    static constexpr uint32_t kMxScratchEnd = kUpHighOffset + kClipMaskBytes;
    static_assert(kMxScratchEnd <= Catlass::Arch::Ascend950::UB_SIZE,
                  "The backward SwiGLU work tiles and MXFP8 decoder must fit in A5 UB");

    static constexpr uint32_t kWeightBytes = kTileRows * sizeof(float);
    static constexpr uint32_t kWeightOffset = Catlass::Arch::Ascend950::UB_SIZE - kWeightBytes;
    static_assert(kWeightOffset >= kMxScratchEnd, "Route weights must not overlap decoder stores or clip-mask readers");
    __aicore__ inline void PrefetchPackedWeights(uint32_t rows, uint32_t mLoc, bool groupedLoad)
    {
        if (!groupedLoad) {
            SyncFunc<AscendC::HardEvent::V_MTE2>();
            SyncFunc<AscendC::HardEvent::MTE3_MTE2>();
        }
        if (params_.topkWeightType) {
            AscendC::DataCopyPad(packedWeightFp32Ub_, packedTopkWeightsFp32Gm_[rowBase_ + mLoc],
                                 AscendC::DataCopyExtParams{1, rows * 4, 0, 0, 0},
                                 AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0});
        } else {
            AscendC::DataCopyPad(packedWeightBf16Ub_, packedTopkWeightsGm_[rowBase_ + mLoc],
                                 AscendC::DataCopyExtParams{1, rows * 2, 0, 0, 0},
                                 AscendC::DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
        }
    }

#if defined(DEEPEP_MEGAMOE_TRAIN_ONLY) && DEEPEP_MEGAMOE_TRAIN_ONLY
    __aicore__ inline void LoadRecomputedGateUp(int64_t index, uint32_t rows, uint32_t cols)
    {
        CopyPlaneTileToUb<false>(gatePlaneGm_, index, rows, cols, outputF_, l0cOutUbSecond_);
        CopyPlaneTileToUb(upPlaneGm_, index, rows, cols, outputF_, extraA_);
    }
#endif

    __aicore__ inline void LoadGateUpTiles(uint32_t rowStart, uint32_t nLoc, uint32_t singleM, uint32_t singleN,
                                           AscendC::LocalTensor<bfloat16_t>& gateDst,
                                           AscendC::LocalTensor<bfloat16_t>& upDst, GM_ADDR deferredDhp = nullptr)
    {
        if (params_.savedGateUpMode == MegaMoeTrainW8A8::kSaveMxFp8 && !params_.aggressivePipe) {
            DecodeMxFp8Plane(gateMxFp8Gm_, gateScaleGm_, gateHighGm_, gateHighGm_, rowStart, nLoc, singleM, singleN,
                             gateDst, true);
            DecodeMxFp8Plane(upMxFp8Gm_, upScaleGm_, upLowGm_, upHighGm_, rowStart, nLoc, singleM, singleN, upDst,
                             false);
            return;
        }
        if (params_.savedGateUpMode == MegaMoeTrainW8A8::kSaveMxFp8) {
            // 2 x 64-row ping-pong inside [kMxDataOffset, kGateHighOffset) = 41 KiB (36 KiB used).
            // Overlaps MTE2 loads of chunk c+1 with PIPE_V DecodeMxFp8Rows of chunk c across Gate & Up!
            constexpr uint32_t kPpRows = 64U;
            constexpr uint32_t kPpDataBytes = kPpRows * kTileColumns;
            constexpr uint32_t kPpScaleBytes = kPpRows * kMxScaleRowBytes;
            constexpr uint32_t kPpSlotBytes = kPpDataBytes + kPpScaleBytes;
            static_assert(kMxDataOffset + 2U * kPpSlotBytes <= kGateHighOffset,
                          "2x64-row MXFP8 decode ping-pong must fit before clip masks");
            const uint32_t scaleWidth = outputF_ / 32U;
            const uint32_t groups = singleN / 32U;
            const bool hasLowMask = params_.gateHighGmAddr != nullptr;
            const uint32_t chunksPerPlane = (singleM + kPpRows - 1U) / kPpRows;
            const uint32_t totalChunks = 2U * chunksPerPlane;

            AscendC::SyncFunc<AscendC::HardEvent::V_MTE2>();
            if (hasLowMask) {
                const uint32_t maskWidthBytes = scaleWidth * sizeof(uint32_t);
                const int64_t maskIndex =
                    static_cast<int64_t>(rowStart) * maskWidthBytes + (nLoc / 32U) * sizeof(uint32_t);
                CopyMxRowsToUb(gateHighGm_, maskIndex, singleM, groups * sizeof(uint32_t), maskWidthBytes,
                               gateHighMask_);
                CopyMxRowsToUb(upLowGm_, maskIndex, singleM, groups * sizeof(uint32_t), maskWidthBytes, upLowMask_);
                CopyMxRowsToUb(upHighGm_, maskIndex, singleM, groups * sizeof(uint32_t), maskWidthBytes, upHighMask_);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            auto loadChunk = [&](uint32_t c) __aicore__ {
                const bool isGate = c < chunksPerPlane;
                const uint32_t chunkRow = (isGate ? c : c - chunksPerPlane) * kPpRows;
                const uint16_t rows =
                    static_cast<uint16_t>(singleM - chunkRow > kPpRows ? kPpRows : singleM - chunkRow);
                const uint32_t globalRow = rowStart + chunkRow;
                const int64_t dataIndex = static_cast<int64_t>(globalRow) * outputF_ + nLoc;
                const int64_t scaleIndex = static_cast<int64_t>(globalRow) * scaleWidth + nLoc / 32U;
                const uint32_t slot = c & 1U;
                const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
                const uint32_t base = kMxDataOffset + slot * kPpSlotBytes;
                AscendC::LocalTensor<int8_t> dBuf{AscendC::TPosition::VECIN, base, kPpDataBytes};
                AscendC::LocalTensor<int8_t> sBuf{AscendC::TPosition::VECIN, base + kPpDataBytes, kPpScaleBytes};
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev);
                CopyMxRowsToUb(isGate ? gateMxFp8Gm_ : upMxFp8Gm_, dataIndex, rows, singleN, outputF_, dBuf);
                CopyMxRowsToUb(isGate ? gateScaleGm_ : upScaleGm_, scaleIndex, rows, groups, scaleWidth, sBuf);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
            };
            if (totalChunks > 0U) loadChunk(0U);
            if (deferredDhp) {
                // Even a one-row tile has both Gate and Up. Decode of Gate0
                // reads neither input. MTE2_V/3 after chunk 1 covers both
                // transfers before SaveDpProducts can read dHp or P.
                AscendC::GlobalTensor<bfloat16_t> dhp;
                dhp.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(deferredDhp));
                dhp.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                AscendC::DataCopyPad(l0cOutUbFirst_, dhp,
                    AscendC::DataCopyExtParams{uint16_t(singleM), singleN * 2U, (uint32_t(outputF_) - singleN) * 2U, 0, 0},
                    AscendC::DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                PrefetchPackedWeights(singleM, rowStart - rowBase_, true);
            }
            for (uint32_t c = 0U; c < totalChunks; ++c) {
                if (c + 1U < totalChunks) loadChunk(c + 1U);
                const bool isGate = c < chunksPerPlane;
                const uint32_t chunkRow = (isGate ? c : c - chunksPerPlane) * kPpRows;
                const uint16_t rows =
                    static_cast<uint16_t>(singleM - chunkRow > kPpRows ? kPpRows : singleM - chunkRow);
                const uint32_t slot = c & 1U;
                const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
                const uint32_t base = kMxDataOffset + slot * kPpSlotBytes;
                AscendC::LocalTensor<int8_t> dBuf{AscendC::TPosition::VECIN, base, kPpDataBytes};
                AscendC::LocalTensor<int8_t> sBuf{AscendC::TPosition::VECIN, base + kPpDataBytes, kPpScaleBytes};
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
                DecodeMxFp8Rows(dBuf, sBuf, (isGate ? gateDst : upDst)[chunkRow * singleN], rows, singleN);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            if (hasLowMask) {
                AscendC::PipeBarrier<PIPE_V>();
                ApplyClipSentinels(gateDst, singleM, singleN, true);
                ApplyClipSentinels(upDst, singleM, singleN, false);
                AscendC::PipeBarrier<PIPE_V>();
            }
            return;
        }
        const int64_t index = static_cast<int64_t>(rowStart) * outputF_ + nLoc;
        // Gate and Up occupy disjoint tiles. Issue both on MTE2 before
        // waiting for the pair, keeping the caller's V -> MTE2 reuse fence.
        CopyPlaneTileToUb<false>(gatePlaneGm_, index, singleM, singleN, outputF_, gateDst);
        CopyPlaneTileToUb(upPlaneGm_, index, singleM, singleN, outputF_, upDst);
    }

    __aicore__ inline void CopyMxRowsToUb(const AscendC::GlobalTensor<int8_t>& src, int64_t index, uint16_t rows,
                                          uint32_t rowBytes, uint32_t srcRowBytes, AscendC::LocalTensor<int8_t> dst)
    {
        AscendC::DataCopyExtParams copyParams{rows, rowBytes, srcRowBytes - rowBytes, 0, 0};
        AscendC::DataCopyPadExtParams<int8_t> padParams{false, 0U, 0U, 0U};
        AscendC::DataCopyPad(dst, src[index], copyParams, padParams);
    }

    // Decode one E4M3FN plane in small row chunks. The E8M0 conversion and
    // group broadcast mirror the production MXFP8 combine path; no full
    // decompressed GM plane is materialized.
    __aicore__ inline void DecodeMxFp8Plane(const AscendC::GlobalTensor<int8_t>& dataGm,
                                            const AscendC::GlobalTensor<int8_t>& scaleGm,
                                            const AscendC::GlobalTensor<int8_t>& lowMaskGm,
                                            const AscendC::GlobalTensor<int8_t>& highMaskGm, uint32_t rowStart,
                                            uint32_t nLoc, uint32_t singleM, uint32_t singleN,
                                            AscendC::LocalTensor<bfloat16_t>& dst, bool gatePlane)
    {
        const uint32_t scaleWidth = outputF_ / 32;
        const uint32_t groups = singleN / 32;
        const bool hasLowMask = params_.gateHighGmAddr != nullptr;
        // Mask rows occupy dedicated UB for the lifetime of this tile.
        if (hasLowMask) {
            const uint32_t maskWidthBytes = scaleWidth * sizeof(uint32_t);
            const int64_t index = static_cast<int64_t>(rowStart) * maskWidthBytes + (nLoc / 32) * sizeof(uint32_t);
            AscendC::SyncFunc<AscendC::HardEvent::V_MTE2>();
            CopyMxRowsToUb(lowMaskGm, index, singleM, groups * sizeof(uint32_t), maskWidthBytes,
                           gatePlane ? gateHighMask_ : upLowMask_);
            if (!gatePlane) {
                CopyMxRowsToUb(highMaskGm, index, singleM, groups * sizeof(uint32_t), maskWidthBytes, upHighMask_);
            }
        }
        for (uint32_t chunkRow = 0; chunkRow < singleM; chunkRow += kDecodeRows) {
            const uint16_t rows =
                static_cast<uint16_t>(singleM - chunkRow > kDecodeRows ? kDecodeRows : singleM - chunkRow);
            const uint32_t globalRow = rowStart + chunkRow;
            const int64_t dataIndex = static_cast<int64_t>(globalRow) * outputF_ + nLoc;
            const int64_t scaleIndex = static_cast<int64_t>(globalRow) * scaleWidth + nLoc / 32;
            // The scratch regions are overwritten by MTE2 in the next chunk;
            // wait for all vector consumers from this chunk first.
            AscendC::SyncFunc<AscendC::HardEvent::V_MTE2>();
            CopyMxRowsToUb(dataGm, dataIndex, rows, singleN, outputF_, mxData_);
            CopyMxRowsToUb(scaleGm, scaleIndex, rows, groups, scaleWidth, mxScale_);
            AscendC::SyncFunc<AscendC::HardEvent::MTE2_V>();
            DecodeMxFp8Rows(mxData_, mxScale_, dst[chunkRow * singleN], rows, singleN);
        }
        if (hasLowMask) {
            AscendC::PipeBarrier<PIPE_V>();
            ApplyClipSentinels(dst, singleM, singleN, gatePlane);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }



    __aicore__ inline void SetClippedValues(AscendC::LocalTensor<bfloat16_t> dst, AscendC::LocalTensor<int8_t> clipMask,
                                            uint16_t rows, uint32_t columns, uint32_t rowStride, uint16_t replacement)
    {
        using namespace AscendC::Reg;
        constexpr uint32_t lanes = 256U / sizeof(uint16_t);
        const uint16_t repeats = static_cast<uint16_t>(Ops::Base::CeilDiv(columns, lanes));
        auto* dstBits = reinterpret_cast<__ubuf__ uint16_t*>(dst.GetPhyAddr());
        auto* maskBits = reinterpret_cast<__ubuf__ uint8_t*>(clipMask.GetPhyAddr());
        __VEC_SCOPE__
        {
            auto all = CreateMask<uint16_t, MaskPattern::ALL>();
            RegTensor<uint16_t> value;
            Duplicate(value, replacement, all);
            for (uint16_t row = 0; row < rows; ++row) {
                uint32_t remaining = columns;
                for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
                    const uint32_t column = repeat * lanes;
                    MaskReg clipped;
                    // Each packed bit selects one BF16 element (two predicate bits).
                    DataCopy<uint8_t, MaskDist::DIST_US>(clipped, maskBits + row * kMxScaleRowBytes + column / 8U);
                    auto valid = UpdateMask<uint16_t>(remaining);
                    And(clipped, clipped, valid, all);
                    DataCopy(dstBits + row * rowStride + column, value, clipped);
                }
            }
        }
    }

    __aicore__ inline void ApplyClipSentinels(AscendC::LocalTensor<bfloat16_t> dst, uint16_t rows, uint32_t columns,
                                              bool gatePlane)
    {
        constexpr uint16_t positiveInfinityBf16 = 0x7f80U;
        constexpr uint16_t negativeInfinityBf16 = 0xff80U;
        if (gatePlane) {
            SetClippedValues(dst, gateHighMask_, rows, columns, columns, positiveInfinityBf16);
        } else {
            SetClippedValues(dst, upHighMask_, rows, columns, columns, positiveInfinityBf16);
            AscendC::PipeBarrier<PIPE_V>();
            SetClippedValues(dst, upLowMask_, rows, columns, columns, negativeInfinityBf16);
        }
    }

    template <bool WaitForVector = true>
    __aicore__ inline void CopyPlaneTileToUb(const AscendC::GlobalTensor<bfloat16_t>& srcPlane, int64_t index,
                                             uint32_t singleM, uint32_t singleN, uint32_t planeWidth,
                                             AscendC::LocalTensor<bfloat16_t>& dstUb)
    {
        AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(singleM),
                                              static_cast<uint32_t>(singleN * sizeof(bfloat16_t)),
                                              static_cast<uint32_t>((planeWidth - singleN) * sizeof(bfloat16_t)), 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> padParams{false, 0U, 0U, 0U};
        AscendC::DataCopyPad(dstUb, srcPlane[index], copyParams, padParams);
        if constexpr (WaitForVector) {
            SyncFunc<AscendC::HardEvent::MTE2_V>();
        }
    }

    template <bool WithGrad = false, bool RawGateUp = false, bool Clip = true>
    __aicore__ inline void SaveDpProducts(uint32_t rowStart, uint32_t nLoc, uint32_t singleM, uint32_t singleN,
                                          uint32_t rowStrideInPlane, bool streamRaw = false)
    {
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
        if constexpr (WithGrad) {
            if (params_.hpTokenDataGmAddr != nullptr) {
                SaveDpProductsWithFp32Hp<RawGateUp, Clip>(rowStart, nLoc, singleM, singleN, streamRaw);
                return;
            }
        }
#endif
        AscendC::GlobalTensor<float> low, high;
        low.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params_.dpLow));
        high.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params_.hpGmAddr));
        low.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        high.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        const uint32_t half = singleN / 2U;
        if constexpr (WithGrad) {
            if (!params_.aggressivePipe) {
                for (uint32_t r = 0; r < singleM; r += kDecodeRows) {
                    const uint16_t take = singleM - r < kDecodeRows ? singleM - r : kDecodeRows;
                    ComputeContiguousGrad<true, true, RawGateUp, Clip>(take, singleN, r, 0);
                    SyncFunc<AscendC::HardEvent::V_MTE3>();
                    AscendC::DataCopyExtParams p{take, half * 4, half / 8, (outputF_ / 2 - half) * 4, 0};
                    const uint64_t off = ((uint64_t(rowStart + r) * outputF_) + nLoc) / 2;
                    AscendC::DataCopyPad(low[off], mxDecoded_, p);
                    AscendC::DataCopyPad(high[off], mxDecoded_[half], p);
                    SyncFunc<AscendC::HardEvent::MTE3_V>();
                }
                SyncFunc<AscendC::HardEvent::MTE3_MTE2>();
                return;
            }
            // Split 32 KiB mxDecoded_ into 2 x 16 KiB (16-row) ping-pong halves so PIPE_V overlaps MTE3!
            constexpr uint32_t kDpRows = kDecodeRows / 2U;
            constexpr uint32_t kDpSlotElems = kDpRows * kTileColumns;
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            uint32_t slot = 0U;
            for (uint32_t r = 0U; r < singleM; r += kDpRows, slot ^= 1U) {
                if (streamRaw && slot == 0U) {
                    // One 32-row load covers two 16-row dP slots. Wait only at
                    // the first consumer, then prefetch into untouched rows.
                    if (r != 0U) SyncFunc<AscendC::HardEvent::MTE2_V>();
                    const uint32_t next = r + kDecodeRows;
                    if (next < singleM) {
                        const uint32_t rows = singleM - next < kDecodeRows ? singleM - next : kDecodeRows;
                        const int64_t index = int64_t(rowStart + next) * outputF_ + nLoc;
                        auto gate = l0cOutUbSecond_[next * singleN];
                        auto up = extraA_[next * singleN];
                        CopyPlaneTileToUb<false>(gatePlaneGm_, index, rows, singleN, outputF_, gate);
                        CopyPlaneTileToUb<false>(upPlaneGm_, index, rows, singleN, outputF_, up);
                    }
                }
                const uint16_t take = static_cast<uint16_t>(singleM - r < kDpRows ? singleM - r : kDpRows);
                const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
                const uint32_t elemOff = slot * kDpSlotElems;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
                ComputeContiguousGrad<true, true, RawGateUp, Clip>(take, singleN, r, elemOff);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
                AscendC::DataCopyExtParams p{take, half * 4U, half / 8U, (outputF_ / 2U - half) * 4U, 0U};
                const uint64_t off = ((uint64_t(rowStart + r) * outputF_) + nLoc) / 2U;
                AscendC::DataCopyPad(low[off], mxDecoded_[elemOff], p);
                AscendC::DataCopyPad(high[off], mxDecoded_[elemOff + half], p);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            SyncFunc<AscendC::HardEvent::MTE3_MTE2>();
            return;
        }
        for (uint32_t r = 0; r < singleM; r += kDecodeRows) {
            const uint16_t take = singleM - r < kDecodeRows ? singleM - r : kDecodeRows;
            ComputeForwardAux<true>(take, singleN, rowStrideInPlane, mxDecoded_, r, singleN);
            SyncFunc<AscendC::HardEvent::V_MTE3>();
            AscendC::DataCopyExtParams p{take, half * 4, half / 8, (outputF_ / 2 - half) * 4, 0};
            const uint64_t off = ((uint64_t(rowStart + r) * outputF_) + nLoc) / 2;
            AscendC::DataCopyPad(low[off], mxDecoded_, p);
            AscendC::DataCopyPad(high[off], mxDecoded_[half], p);
            SyncFunc<AscendC::HardEvent::MTE3_V>();
        }
        SyncFunc<AscendC::HardEvent::MTE3_MTE2>();
    }

    template <bool ForDp = false>
    __aicore__ inline void ComputeForwardAux(uint16_t mSize, uint16_t nSize, uint32_t rowStride,
                                             AscendC::LocalTensor<float> products = {}, uint32_t inputRow = 0,
                                             uint32_t productStride = 0)
    {
        constexpr uint16_t lanes = 256U / sizeof(float);
        const float limit = params_.swigluLimit;
        const bool limitEnabled = limit != kMegaMoeSwigluLimitDisabled;
        auto* dHp = (__ubuf__ bfloat16_t*)l0cOutUbFirst_.GetPhyAddr();
        auto* gate = (__ubuf__ bfloat16_t*)l0cOutUbSecond_.GetPhyAddr();
        auto* up = (__ubuf__ bfloat16_t*)extraA_.GetPhyAddr();
        auto* weights16 = (__ubuf__ bfloat16_t*)packedWeightBf16Ub_.GetPhyAddr();
        auto* weights32 = (__ubuf__ float*)packedWeightFp32Ub_.GetPhyAddr();
        auto* productPtr = (__ubuf__ float*)products.GetPhyAddr();
        const uint32_t ffn = productStride ? productStride : outputF_;

        __VEC_SCOPE__
        {
            for (uint16_t row = 0; row < mSize; ++row) {
                auto all = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
                AscendC::Reg::RegTensor<float> pFp, limitFp, negLimitFp;
                AscendC::Reg::RegTensor<bfloat16_t> pBf;
                if constexpr (!ForDp) {
                    if (!params_.topkWeightType) {
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_BRC_B16>(pBf, weights16 + row);
                        AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(pFp, pBf, all);
                    } else {
                        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(pFp, weights32 + row);
                    }
                }
                if (limitEnabled) {
                    AscendC::Reg::Duplicate(limitFp, limit, all);
                    AscendC::Reg::Duplicate(negLimitFp, -limit, all);
                }
                uint32_t remaining = nSize;
                for (uint16_t col = 0; col < nSize; col += lanes) {
                    auto mask = AscendC::Reg::UpdateMask<float>(remaining);
                    const uint32_t offset = (inputRow + row) * rowStride + col;
                    AscendC::Reg::RegTensor<bfloat16_t> gateBf, upBf, dHpBf, hpBf;
                    AscendC::Reg::RegTensor<float> gateFp, upFp, dHpFp, neg, exp, denom, silu;
                    AscendC::Reg::RegTensor<float> hFp, hpFp, productFp;
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(gateBf, gate + offset);
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(upBf, up + offset);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(gateFp, gateBf, mask);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(upFp, upBf, mask);
                    if (limitEnabled) {
                        AscendC::Reg::Min(gateFp, gateFp, limitFp, mask);
                        AscendC::Reg::Max(upFp, upFp, negLimitFp, mask);
                        AscendC::Reg::Min(upFp, upFp, limitFp, mask);
                    }
                    AscendC::Reg::Muls(neg, gateFp, -1.0F, mask);
                    AscendC::Reg::Exp(exp, neg, mask);
                    AscendC::Reg::Adds(denom, exp, 1.0F, mask);
                    AscendC::Reg::Div(silu, gateFp, denom, mask);
                    AscendC::Reg::Mul(hFp, silu, upFp, mask);
                    if constexpr (ForDp) {
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(dHpBf,
                                                                                                    dHp + offset);
                        AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(dHpFp, dHpBf, mask);
                        AscendC::Reg::Mul(productFp, dHpFp, hFp, mask);
                        AscendC::Reg::DataCopy(productPtr + static_cast<uint32_t>(row) * ffn + col, productFp, mask);
                    } else {
                        AscendC::Reg::Mul(hpFp, hFp, pFp, mask);
                        AscendC::Reg::Cast<bfloat16_t, float, kBackwardCastFP32ToBF16>(hpBf, hpFp, mask);
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(up + offset, hpBf,
                                                                                                   mask);
                    }
                }
            }
        }
    }

    // Fused 64-column slice: computes dGate/dUp, FP32 dP products, and column-axis
    // FP32 -> MXFP8 Hp in a single register pass (accumulating column amax on the fly
    // so Pass 1 UB re-read is eliminated).
    template <bool RawGateUp = false, bool Clip = false>
    __aicore__ inline void ComputeContiguousGradAndQuantHp64(uint16_t mSize, uint16_t nSize, uint32_t firstRow,
                                                             uint32_t band, __ubuf__ float* dpOut,
                                                             __ubuf__ float* hpFp32Out, __ubuf__ uint16_t* pairedTmp,
                                                             __ubuf__ uint8_t* outData, __ubuf__ uint8_t* outScale)
    {
        namespace V = AscendC::Reg;
        static constexpr V::CastTrait kCastFp32ToFp8Zero = {
            V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        static constexpr V::CastTrait kCastFp32ToFp8One = {
            V::RegLayout::ONE, V::SatMode::SAT, V::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

        if (mSize == 0U) {
            __VEC_SCOPE__
            {
                auto allU32 = V::CreateMask<uint32_t, V::MaskPattern::ALL>();
                V::RegTensor<uint32_t> zeroU32;
                V::Duplicate(zeroU32, uint32_t(0u), allU32);
                for (uint16_t w = 0U; w < 512U; w += 64U) {
                    V::DataCopy(reinterpret_cast<__ubuf__ uint32_t*>(outData) + w, zeroU32, allU32);
                }
                V::DataCopy<uint8_t, V::StoreDist::DIST_PACK4_B32>(
                    outScale, reinterpret_cast<V::RegTensor<uint8_t>&>(zeroU32), allU32);
            }
            return;
        }

        constexpr float kOne = 1.0F;
        __ubuf__ bfloat16_t* dH = (__ubuf__ bfloat16_t*)l0cOutUbFirst_.GetPhyAddr();
        __ubuf__ bfloat16_t* gate = (__ubuf__ bfloat16_t*)l0cOutUbSecond_.GetPhyAddr();
        __ubuf__ bfloat16_t* up = (__ubuf__ bfloat16_t*)extraA_.GetPhyAddr();
        __ubuf__ bfloat16_t* dGate = dH;
        __ubuf__ bfloat16_t* dUp = gate;
        auto* weights16 = (__ubuf__ bfloat16_t*)packedWeightBf16Ub_.GetPhyAddr();
        auto* weights32 = (__ubuf__ float*)packedWeightFp32Ub_.GetPhyAddr();
        const float limit = params_.swigluLimit;
        __VEC_SCOPE__
        {
            auto mask = V::CreateMask<float, V::MaskPattern::ALL>();
            auto allU32 = V::CreateMask<uint32_t, V::MaskPattern::ALL>();
            V::RegTensor<float> oneFp, zeroFp, upper, lower;
            V::RegTensor<uint32_t> absMask, amax;
            V::Duplicate(oneFp, kOne, mask);
            V::Duplicate(zeroFp, 0.0F, mask);
            V::Duplicate(absMask, uint32_t(0x7fffffffu), allU32);
            V::Duplicate(amax, uint32_t(0u), allU32);
            if constexpr (Clip) {
                V::Duplicate(upper, limit, mask);
                V::Duplicate(lower, -limit, mask);
            }

            for (uint16_t row = 0; row < mSize; ++row) {
                V::RegTensor<float> pFp;
                if (params_.topkWeightType) {
                    V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(pFp, weights32 + firstRow + row);
                } else {
                    V::RegTensor<bfloat16_t> pBf;
                    V::DataCopy<bfloat16_t, V::LoadDist::DIST_BRC_B16>(pBf, weights16 + firstRow + row);
                    V::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(pFp, pBf, mask);
                }
                const uint32_t offset = (firstRow + row) * nSize + band;
                const uint32_t sliceOff = uint32_t(row) * 64U;
                V::RegTensor<bfloat16_t> dhBf, gateBf, upBf;
                V::RegTensor<float> dHpRaw, dHFp, gateFp, upFp;
                V::DataCopy<bfloat16_t, V::LoadDist::DIST_UNPACK_B16>(dhBf, dH + offset);
                V::DataCopy<bfloat16_t, V::LoadDist::DIST_UNPACK_B16>(gateBf, gate + offset);
                V::DataCopy<bfloat16_t, V::LoadDist::DIST_UNPACK_B16>(upBf, up + offset);
                V::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(dHpRaw, dhBf, mask);
                V::Mul(dHFp, dHpRaw, pFp, mask);
                V::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(gateFp, gateBf, mask);
                V::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(upFp, upBf, mask);
                V::RegTensor<float> neg, exp, denom, sig, silu, h, hp, product;
                V::RegTensor<float> oneMinusS, inner, term, dUpFp, dGateFp, gateC, upC;
                V::RegTensor<bfloat16_t> dUpOut, dGateOut;
                V::MaskReg gateInside, upInside;
                if constexpr (Clip) {
                    V::Min(gateC, gateFp, upper, mask);
                    V::Max(upC, upFp, lower, mask);
                    V::Min(upC, upC, upper, mask);
                    if constexpr (RawGateUp) {
                        V::Compare<float, AscendC::CMPMODE::EQ>(gateInside, gateFp, gateC, mask);
                        V::Compare<float, AscendC::CMPMODE::EQ>(upInside, upFp, upC, mask);
                    }
                } else {
                    gateC = gateFp;
                    upC = upFp;
                }
                V::Muls(neg, gateC, -kOne, mask);
                V::Exp(exp, neg, mask);
                V::Adds(denom, exp, kOne, mask);
                V::Div(sig, oneFp, denom, mask);
                V::Mul(silu, gateC, sig, mask);
                V::Mul(h, silu, upC, mask);
                V::Mul(product, dHpRaw, h, mask);
                V::DataCopy(dpOut + sliceOff, product, mask);
                V::Mul(hp, h, pFp, mask);
                V::DataCopy(hpFp32Out + sliceOff, hp, mask);
                // Accumulate column-wise |hp| max in-register so Pass 1 UB re-read is eliminated.
                V::RegTensor<uint32_t> hpAbs;
                V::And(hpAbs, reinterpret_cast<V::RegTensor<uint32_t>&>(hp), absMask, allU32);
                V::Max(amax, amax, hpAbs, allU32);

                // Match FP32 SwiGLU reference gradient order:
                //   dUp   = dH * silu
                //   dGate = ((dH * up) * sig) * (1 + gate * (1 - sig))
                V::Mul(dUpFp, dHFp, silu, mask);
                V::Sub(oneMinusS, oneFp, sig, mask);
                V::Mul(inner, gateC, oneMinusS, mask);
                V::Adds(inner, inner, kOne, mask);
                V::Mul(term, dHFp, upC, mask);
                V::Mul(term, term, sig, mask);
                V::Mul(dGateFp, term, inner, mask);
                if constexpr (RawGateUp) {
                    V::Select(dGateFp, dGateFp, zeroFp, gateInside);
                    V::Select(dUpFp, dUpFp, zeroFp, upInside);
                }
                V::Cast<bfloat16_t, float, kBackwardCastFP32ToBF16>(dUpOut, dUpFp, mask);
                V::Cast<bfloat16_t, float, kBackwardCastFP32ToBF16>(dGateOut, dGateFp, mask);
                V::DataCopy<bfloat16_t, V::StoreDist::DIST_PACK_B32>(dUp + offset, dUpOut, mask);
                V::DataCopy<bfloat16_t, V::StoreDist::DIST_PACK_B32>(dGate + offset, dGateOut, mask);
            }

            // Ensure hpFp32Out stores are visible before Pass 2 vector loads.
            V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

            // Exact scale_alg=1 E8M0 and inverse scale per column from in-register amax.
            V::RegTensor<uint32_t> expMask, maxFp8Exp, invBias, nanU32, zeroU32;
            V::Duplicate(expMask, uint32_t(0x7f800000u), allU32);
            V::Duplicate(maxFp8Exp, uint32_t(0x04000000u), allU32);
            V::Duplicate(invBias, uint32_t(0x7f000000u), allU32);
            V::Duplicate(nanU32, uint32_t(0x000000ffu), allU32);
            V::Duplicate(zeroU32, uint32_t(0u), allU32);

            V::MaskReg finite, below;
            V::RegTensor<uint32_t> rounded, shared, invBits, e8m0;
            V::Compare<uint32_t, AscendC::CMPMODE::LT>(finite, amax, expMask, allU32);
            V::Adds(rounded, amax, uint32_t(0x001fffffu), allU32);
            V::And(rounded, rounded, expMask, allU32);
            V::Compare<uint32_t, AscendC::CMPMODE::LE>(below, rounded, maxFp8Exp, allU32);
            V::Select<uint32_t>(rounded, maxFp8Exp, rounded, below);
            V::Sub(shared, rounded, maxFp8Exp, allU32);

            V::Sub(invBits, invBias, shared, allU32);
            V::Select<uint32_t>(invBits, invBits, zeroU32, finite);

            V::ShiftRights(e8m0, shared, int16_t(23), allU32);
            V::Select<uint32_t>(e8m0, e8m0, nanU32, finite);
            V::DataCopy<uint8_t, V::StoreDist::DIST_PACK4_B32>(
                outScale, reinterpret_cast<V::RegTensor<uint8_t>&>(e8m0), allU32);

            auto& invFp = reinterpret_cast<V::RegTensor<float>&>(invBits);

            if (mSize == 32U) {
                for (uint16_t k = 0U; k < 16U; k += 2U) {
                    const uint32_t r0 = 2U * uint32_t(k);
                    V::RegTensor<float> v0, v1, v2, v3;
                    V::RegTensor<fp8_e4m3fn_t> q0, q1, q2, q3;
                    V::RegTensor<uint32_t> pair0, pair1;
                    V::DataCopy(v0, hpFp32Out + r0 * 64U);
                    V::DataCopy(v1, hpFp32Out + (r0 + 1U) * 64U);
                    V::DataCopy(v2, hpFp32Out + (r0 + 2U) * 64U);
                    V::DataCopy(v3, hpFp32Out + (r0 + 3U) * 64U);
                    V::Select<float>(v0, v0, zeroFp, finite);
                    V::Select<float>(v1, v1, zeroFp, finite);
                    V::Select<float>(v2, v2, zeroFp, finite);
                    V::Select<float>(v3, v3, zeroFp, finite);
                    V::Mul(v0, v0, invFp, mask);
                    V::Mul(v1, v1, invFp, mask);
                    V::Mul(v2, v2, invFp, mask);
                    V::Mul(v3, v3, invFp, mask);
                    V::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8Zero>(q0, v0, mask);
                    V::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8One>(q1, v1, mask);
                    V::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8Zero>(q2, v2, mask);
                    V::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8One>(q3, v3, mask);
                    V::Or(pair0, reinterpret_cast<V::RegTensor<uint32_t>&>(q0),
                          reinterpret_cast<V::RegTensor<uint32_t>&>(q1), allU32);
                    V::Or(pair1, reinterpret_cast<V::RegTensor<uint32_t>&>(q2),
                          reinterpret_cast<V::RegTensor<uint32_t>&>(q3), allU32);
                    V::DataCopy<uint16_t, V::StoreDist::DIST_PACK_B32>(
                        pairedTmp + uint32_t(k) * 64U, reinterpret_cast<V::RegTensor<uint16_t>&>(pair0), allU32);
                    V::DataCopy<uint16_t, V::StoreDist::DIST_PACK_B32>(
                        pairedTmp + uint32_t(k + 1U) * 64U, reinterpret_cast<V::RegTensor<uint16_t>&>(pair1), allU32);
                }
            } else {
                for (uint16_t k = 0U; k < 16U; ++k) {
                    const uint32_t r0 = 2U * uint32_t(k);
                    const uint32_t r1 = r0 + 1U;
                    V::RegTensor<uint32_t> q0u, q1u, pairU;
                    if (r0 < mSize) {
                        V::RegTensor<float> v0;
                        V::RegTensor<fp8_e4m3fn_t> q0;
                        V::DataCopy(v0, hpFp32Out + r0 * 64U);
                        V::Select<float>(v0, v0, zeroFp, finite);
                        V::Mul(v0, v0, invFp, mask);
                        V::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8Zero>(q0, v0, mask);
                        q0u = reinterpret_cast<V::RegTensor<uint32_t>&>(q0);
                    } else {
                        q0u = zeroU32;
                    }
                    if (r1 < mSize) {
                        V::RegTensor<float> v1;
                        V::RegTensor<fp8_e4m3fn_t> q1;
                        V::DataCopy(v1, hpFp32Out + r1 * 64U);
                        V::Select<float>(v1, v1, zeroFp, finite);
                        V::Mul(v1, v1, invFp, mask);
                        V::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8One>(q1, v1, mask);
                        q1u = reinterpret_cast<V::RegTensor<uint32_t>&>(q1);
                        V::Or(pairU, q0u, q1u, allU32);
                    } else {
                        pairU = q0u;
                    }
                    V::DataCopy<uint16_t, V::StoreDist::DIST_PACK_B32>(
                        pairedTmp + uint32_t(k) * 64U, reinterpret_cast<V::RegTensor<uint16_t>&>(pairU), allU32);
                }
            }
        }

        AscendC::PipeBarrier<PIPE_V>();
        // Single 16 x 64 uint16_t transpose -> 64 x 16 uint16_t == 64 x 32 uint8_t.
        uint64_t srcList[16], dstList[16];
        const uint64_t srcBase = reinterpret_cast<uint64_t>(pairedTmp);
        const uint64_t dstBase = reinterpret_cast<uint64_t>(outData);
        for (uint32_t i = 0U; i < 16U; ++i) {
            srcList[i] = srcBase + uint64_t(i) * 64U * sizeof(uint16_t);
            dstList[i] = dstBase + uint64_t(i) * 16U * sizeof(uint16_t);
        }
        AscendC::TransDataTo5HD<uint16_t>(
            dstList, srcList, AscendC::TransDataTo5HDParams{false, false, 4, 16, 1});
        AscendC::PipeBarrier<PIPE_V>();
    }

#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
    template <bool RawGateUp = false, bool Clip = true>
    __aicore__ inline void SaveDpProductsWithFp32Hp(uint32_t rowStart, uint32_t nLoc, uint32_t singleM,
                                                    uint32_t singleN, bool streamRaw)
    {
        // Two 12 KiB MTE3 ping-pong slots (24 KiB) + 10.625 KiB PIPE_V scratch = 34.625 KiB
        // inside [kMxDataOffset (192 KiB), kGateHighOffset (233 KiB)), strictly below clip masks
        // [233, 245 KiB) and route weights [247.5, 248 KiB).
        constexpr uint32_t kDpSlotBytes = 32U * 64U * sizeof(float);         // 8 KiB
        constexpr uint32_t kHpDataSlotBytes = 64U * 32U;                     // 2 KiB
        constexpr uint32_t kPadScaleSlotBytes = 64U * 32U;                   // 2 KiB
        constexpr uint32_t kSlotBytes = kDpSlotBytes + kHpDataSlotBytes + kPadScaleSlotBytes;  // 12 KiB

        constexpr uint32_t kSlot0Off = kMxDataOffset;                        // 192 KiB
        constexpr uint32_t kSlot1Off = kSlot0Off + kSlotBytes;               // 204 KiB
        constexpr uint32_t kHpFp32Off = kSlot1Off + kSlotBytes;              // 216 KiB, 8 KiB (32 x 64 FP32)
        constexpr uint32_t kHpPairedOff = kHpFp32Off + 8U * 1024U;           // 224 KiB, 2 KiB (16 x 64 u16)
        constexpr uint32_t kHpScale0Off = kHpPairedOff + 2U * 1024U;         // 226 KiB, 256 B (4 strips x 64 B)
        constexpr uint32_t kHpScale1Off = kHpScale0Off + 256U;               // 226.25 KiB, 256 B
        constexpr uint32_t kHpPairScrOff = kHpScale1Off + 256U;              // 226.5 KiB, 128 B
        static_assert(kHpPairScrOff + 128U <= kGateHighOffset);

        AscendC::SetCtrlSpr<60, 60>(0);

        AscendC::GlobalTensor<float> low, high;
        low.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params_.dpLow));
        high.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params_.hpGmAddr));
        low.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        high.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        AscendC::GlobalTensor<int8_t> hpDataGm, hpScaleGm;
        hpDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params_.hpTokenDataGmAddr));
        hpScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params_.hpTokenScaleGmAddr));
        hpDataGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        hpScaleGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);

        AscendC::LocalTensor<float> dpUb0{AscendC::TPosition::VECOUT, kSlot0Off, 32U * 64U};
        AscendC::LocalTensor<int8_t> hpDataUb0{AscendC::TPosition::VECOUT, kSlot0Off + kDpSlotBytes, 64U * 32U};
        AscendC::LocalTensor<int8_t> padScaleUb0{AscendC::TPosition::VECOUT,
                                                 kSlot0Off + kDpSlotBytes + kHpDataSlotBytes, 64U * 32U};

        AscendC::LocalTensor<float> dpUb1{AscendC::TPosition::VECOUT, kSlot1Off, 32U * 64U};
        AscendC::LocalTensor<int8_t> hpDataUb1{AscendC::TPosition::VECOUT, kSlot1Off + kDpSlotBytes, 64U * 32U};
        AscendC::LocalTensor<int8_t> padScaleUb1{AscendC::TPosition::VECOUT,
                                                 kSlot1Off + kDpSlotBytes + kHpDataSlotBytes, 64U * 32U};

        AscendC::LocalTensor<float> hpFp32Ub{AscendC::TPosition::VECCALC, kHpFp32Off, 32U * 64U};
        AscendC::LocalTensor<uint16_t> pairedUb{AscendC::TPosition::VECCALC, kHpPairedOff, 16U * 64U};
        AscendC::LocalTensor<uint8_t> scale0Ub{AscendC::TPosition::VECCALC, kHpScale0Off, 256U};
        AscendC::LocalTensor<uint8_t> scale1Ub{AscendC::TPosition::VECCALC, kHpScale1Off, 256U};
        AscendC::LocalTensor<uint16_t> pairScrUb{AscendC::TPosition::VECCALC, kHpPairScrOff, 64U};

        auto* hpFp32Ptr = reinterpret_cast<__ubuf__ float*>(hpFp32Ub.GetPhyAddr());
        auto* pairedPtr = reinterpret_cast<__ubuf__ uint16_t*>(pairedUb.GetPhyAddr());
        auto* s0Base = reinterpret_cast<__ubuf__ uint8_t*>(scale0Ub.GetPhyAddr());
        auto* s1Base = reinterpret_cast<__ubuf__ uint8_t*>(scale1Ub.GetPhyAddr());
        auto* pairScrPtr = reinterpret_cast<__ubuf__ uint16_t*>(pairScrUb.GetPhyAddr());

        const uint32_t pitch = params_.hpTokenPitch;
        const uint32_t localRow = params_.hpTokenLocalRow;
        const uint32_t hpCol = params_.hpTokenCol;
        const uint32_t alignedM = (singleM + 63U) / 64U * 64U;
        const uint32_t half = singleN / 2U;

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        uint32_t slot = 0U;

        for (uint32_t r = 0U; r < alignedM; r += 32U) {
            const uint32_t halfIdx = (r >> 5U) & 1U;
            const uint16_t take = r < singleM ? static_cast<uint16_t>(singleM - r < 32U ? singleM - r : 32U) : 0U;
            if (streamRaw && take > 0U) {
                if (r != 0U) SyncFunc<AscendC::HardEvent::MTE2_V>();
                const uint32_t next = r + 32U;
                if (next < singleM) {
                    const uint32_t rows = singleM - next < 32U ? singleM - next : 32U;
                    const int64_t index = int64_t(rowStart + next) * outputF_ + nLoc;
                    auto gate = l0cOutUbSecond_[next * singleN];
                    auto up = extraA_[next * singleN];
                    CopyPlaneTileToUb<false>(gatePlaneGm_, index, rows, singleN, outputF_, gate);
                    CopyPlaneTileToUb<false>(upPlaneGm_, index, rows, singleN, outputF_, up);
                }
            }
            const uint64_t dpOff = ((uint64_t(rowStart + r) * outputF_) + nLoc) / 2U;
            for (uint32_t bIdx = 0U, band = 0U; band < singleN; ++bIdx, band += 64U, slot ^= 1U) {
                const auto ev = slot ? EVENT_ID3 : EVENT_ID2;
                auto& dpUb = slot ? dpUb1 : dpUb0;
                auto& hpDataUb = slot ? hpDataUb1 : hpDataUb0;
                auto& padScaleUb = slot ? padScaleUb1 : padScaleUb0;
                auto* dpPtr = reinterpret_cast<__ubuf__ float*>(dpUb.GetPhyAddr());
                auto* hpDataPtr = reinterpret_cast<__ubuf__ uint8_t*>(hpDataUb.GetPhyAddr());
                auto* padScalePtr = reinterpret_cast<__ubuf__ uint16_t*>(padScaleUb.GetPhyAddr());
                auto* scaleDst = (halfIdx == 0U ? s0Base : s1Base) + bIdx * 64U;

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
                ComputeContiguousGradAndQuantHp64<RawGateUp, Clip>(take, singleN, r, band, dpPtr, hpFp32Ptr,
                                                                   pairedPtr, hpDataPtr, scaleDst);
                if (halfIdx == 1U) {
                    MegaMoeImpl::MxQuant::PackAndExpandColScalePair(padScalePtr, s0Base + bIdx * 64U,
                                                                    s1Base + bIdx * 64U, pairScrPtr, 64U);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);

                if (take > 0U) {
                    if (band + 64U <= half) {
                        AscendC::DataCopyExtParams p{take, 64U * 4U, 0U, (uint32_t(outputF_) / 2U - 64U) * 4U, 0U};
                        AscendC::DataCopyPad(low[dpOff + band], dpUb, p);
                    } else if (band >= half) {
                        AscendC::DataCopyExtParams p{take, 64U * 4U, 0U, (uint32_t(outputF_) / 2U - 64U) * 4U, 0U};
                        AscendC::DataCopyPad(high[dpOff + (band - half)], dpUb, p);
                    } else {
                        // Split strip when half is 32 (singleN == 64) or 96 (singleN == 192).
                        const uint32_t loCols = half - band;
                        const uint32_t hiCols = 64U - loCols;
                        AscendC::DataCopyExtParams pLo{take, loCols * 4U, hiCols / 8U,
                                                       (uint32_t(outputF_) / 2U - loCols) * 4U, 0U};
                        AscendC::DataCopyExtParams pHi{take, hiCols * 4U, loCols / 8U,
                                                       (uint32_t(outputF_) / 2U - hiCols) * 4U, 0U};
                        AscendC::DataCopyPad(low[dpOff + band], dpUb, pLo);
                        AscendC::DataCopyPad(high[dpOff], dpUb[loCols], pHi);
                    }
                }
                const uint64_t hpDataOff = uint64_t(hpCol + band) * pitch + localRow + r;
                AscendC::DataCopyPad(hpDataGm[hpDataOff], hpDataUb,
                                     AscendC::DataCopyExtParams{64U, 32U, 0U, pitch - 32U, 0U});
                if (halfIdx == 1U) {
                    const uint64_t hpScaleOff = uint64_t(hpCol + band) * (pitch / 32U) + (localRow + r - 32U) / 32U;
                    AscendC::DataCopyPad(hpScaleGm[hpScaleOff], padScaleUb,
                                         AscendC::DataCopyExtParams{64U, 2U, 0U, pitch / 32U - 2U, 0U});
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        SyncFunc<AscendC::HardEvent::MTE3_MTE2>();
    }
#endif

    // Each register covers 64 consecutive columns. Saved tiles can also
    // emit dP products in their original column order, before multiplying by p.
    template <bool ComputeHp = false, bool EmitDp = false, bool RawGateUp = false, bool Clip = false>
    __aicore__ inline void ComputeContiguousGrad(uint16_t mSize, uint16_t nSize, uint32_t firstRow = 0,
                                                 uint32_t dpOffset = 0)
    {
        constexpr float kOne = 1.0F;
        __ubuf__ bfloat16_t* dH = (__ubuf__ bfloat16_t*)l0cOutUbFirst_.GetPhyAddr();
        __ubuf__ bfloat16_t* gate = (__ubuf__ bfloat16_t*)l0cOutUbSecond_.GetPhyAddr();
        __ubuf__ bfloat16_t* up = (__ubuf__ bfloat16_t*)extraA_.GetPhyAddr();
        __ubuf__ bfloat16_t* dGate = dH;
        __ubuf__ bfloat16_t* dUp = gate;
        auto* weights16 = (__ubuf__ bfloat16_t*)packedWeightBf16Ub_.GetPhyAddr();
        auto* weights32 = (__ubuf__ float*)packedWeightFp32Ub_.GetPhyAddr();
        auto* products = (__ubuf__ float*)mxDecoded_.GetPhyAddr() + dpOffset;
        const float limit = params_.swigluLimit;
        __VEC_SCOPE__
        {
            for (uint16_t row = 0; row < mSize; ++row) {
                auto pMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
                AscendC::Reg::RegTensor<float> pFp;
                if (params_.topkWeightType) {
                    AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(pFp, weights32 + firstRow + row);
                } else {
                    AscendC::Reg::RegTensor<bfloat16_t> pBf;
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_BRC_B16>(pBf, weights16 + firstRow + row);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(pFp, pBf, pMask);
                }
                for (uint16_t column = 0; column < nSize; column += 64U) {
                    const uint32_t offset = (firstRow + row) * nSize + column;
                    auto mask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
                    AscendC::Reg::RegTensor<bfloat16_t> dhBf, gateBf, upBf;
                    AscendC::Reg::RegTensor<float> dHpRaw, dHFp, gateFp, upFp;
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(dhBf, dH + offset);
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(gateBf, gate + offset);
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(upBf, up + offset);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(dHpRaw, dhBf, mask);
                    AscendC::Reg::Mul(dHFp, dHpRaw, pFp, mask);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(gateFp, gateBf, mask);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(upFp, upBf, mask);
                    AscendC::Reg::RegTensor<float> oneFp, neg, exp, denom, sig, silu;
                    AscendC::Reg::RegTensor<float> oneMinusS, inner, term;
                    AscendC::Reg::RegTensor<float> dUpFp, dGateFp;
                    AscendC::Reg::RegTensor<float> gateC, upC;
                    AscendC::Reg::RegTensor<bfloat16_t> dUpOut, dGateOut;
                    // sigmoid(gate) = 1 / (1 + exp(-gate)).  Reg::Div only
                    // takes tensor operands, so materialize a constant 1.
                    AscendC::Reg::Duplicate(oneFp, kOne, mask);
                    AscendC::Reg::MaskReg gateInside, upInside;
                    if constexpr (Clip) {
                        AscendC::Reg::RegTensor<float> upper, lower;
                        AscendC::Reg::Duplicate(upper, limit, mask);
                        AscendC::Reg::Duplicate(lower, -limit, mask);
                        AscendC::Reg::Min(gateC, gateFp, upper, mask);
                        AscendC::Reg::Max(upC, upFp, lower, mask);
                        AscendC::Reg::Min(upC, upC, upper, mask);
                        if constexpr (RawGateUp) {
                            // Retain just predicates across exp/div, not the raw FP32 registers.
                            AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(gateInside, gateFp, gateC, mask);
                            AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(upInside, upFp, upC, mask);
                        }
                    } else {
                        gateC = gateFp;
                        upC = upFp;
                    }
                    // Use the same sigmoid and fused FP32 SiLU derivative.
                    AscendC::Reg::Muls(neg, gateC, -kOne, mask);
                    AscendC::Reg::Exp(exp, neg, mask);
                    AscendC::Reg::Adds(denom, exp, kOne, mask);
                    AscendC::Reg::Div(sig, oneFp, denom, mask);
                    AscendC::Reg::Mul(silu, gateC, sig, mask);
                    if constexpr (ComputeHp) {
                        AscendC::Reg::RegTensor<float> h, hp;
                        AscendC::Reg::RegTensor<bfloat16_t> result;
                        AscendC::Reg::Mul(h, silu, upC, mask);
                        if constexpr (EmitDp) {
                            AscendC::Reg::RegTensor<float> product;
                            AscendC::Reg::Mul(product, dHpRaw, h, mask);
                            AscendC::Reg::DataCopy(products + uint32_t(row) * nSize + column, product, mask);
                        }
                        AscendC::Reg::Mul(hp, h, pFp, mask);
                        AscendC::Reg::Cast<bfloat16_t, float, kBackwardCastFP32ToBF16>(result, hp, mask);
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(up + offset, result,
                                                                                                   mask);
                    }
                    // Match FP32 SwiGLU reference gradient order:
                    //   dUp   = dH * silu
                    //   dGate = ((dH * up) * sig) * (1 + gate * (1 - sig))
                    AscendC::Reg::Mul(dUpFp, dHFp, silu, mask);
                    AscendC::Reg::Sub(oneMinusS, oneFp, sig, mask);
                    AscendC::Reg::Mul(inner, gateC, oneMinusS, mask);
                    AscendC::Reg::Adds(inner, inner, kOne, mask);
                    AscendC::Reg::Mul(term, dHFp, upC, mask);
                    AscendC::Reg::Mul(term, term, sig, mask);
                    AscendC::Reg::Mul(dGateFp, term, inner, mask);

                    if constexpr (RawGateUp) {
                        // Test the pre-clamp values before reusing their UB tiles.
                        // Exact boundary values keep their gradients. dP and Hp
                        // above use the clipped activation, never the gradient mask.
                        AscendC::Reg::RegTensor<float> zero;
                        AscendC::Reg::Duplicate(zero, 0.0F, mask);
                        AscendC::Reg::Select(dGateFp, dGateFp, zero, gateInside);
                        AscendC::Reg::Select(dUpFp, dUpFp, zero, upInside);
                    }
                    AscendC::Reg::Cast<bfloat16_t, float, kBackwardCastFP32ToBF16>(dUpOut, dUpFp, mask);
                    AscendC::Reg::Cast<bfloat16_t, float, kBackwardCastFP32ToBF16>(dGateOut, dGateFp, mask);
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(dUp + offset, dUpOut,
                                                                                               mask);
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(dGate + offset, dGateOut,
                                                                                               mask);
                }
            }
        }
    }

    // Per-row / per-repeat computation of:
    //   s     = sigmoid(gate)
    //   dUp   = dH * gate * s
    //   dGate = dH * up * s * (1 + gate * (1 - s))
    // dGate accumulates into l0cOutUbFirst_ (overwriting dH), dUp into
    // l0cOutUbSecond_ (overwriting gate). gate/up row-chunks are read before
    // the same offset is overwritten.
    __aicore__ inline void ComputeSwigluGrad(uint16_t mSize, uint16_t nSize, uint32_t rowStride)
    {
        if (params_.swigluLimit == kMegaMoeSwigluLimitDisabled && rowStride == nSize && nSize % 64U == 0) {
            ComputeContiguousGrad(mSize, nSize);
            return;
        }
#if !defined(DEEPEP_MEGAMOE_TRAIN_ONLY) || !DEEPEP_MEGAMOE_TRAIN_ONLY
        if (params_.savedGateUpMode == MegaMoeTrainW8A8::kSaveMxFp8 && params_.gateHighGmAddr != nullptr) {
            // MXFP8 can move an untruncated value across the clipping
            // boundary. Clamp the reconstructed value, but derive the
            // derivative switch exclusively from the forward bit planes.
            ComputeSwigluGradImpl<true>(mSize, nSize, rowStride);
        } else
#endif
        {
            ComputeSwigluGradImpl<false>(mSize, nSize, rowStride);
        }
    }

    template <bool UseSavedClipMask, bool ComputeHp = false>
    __aicore__ inline void ComputeSwigluGradImpl(uint16_t mSize, uint16_t nSize, uint32_t rowStride)
    {
        constexpr uint16_t kElementsPerRepeat = 256U / sizeof(bfloat16_t);
        const uint16_t repeatsPerRow = static_cast<uint16_t>(
            Ops::Base::CeilDiv(static_cast<uint64_t>(nSize), static_cast<uint64_t>(kElementsPerRepeat)));
        constexpr float kOne = 1.0F;
        const float limit = params_.swigluLimit;
        // The disabled limit (FLT_MAX) makes the clamps numerical no-ops;
        // skip them (and the range indicators) entirely so the unlimited
        // path pays nothing extra.
        const bool limitEnabled = limit != kMegaMoeSwigluLimitDisabled;
        __ubuf__ bfloat16_t* dH = (__ubuf__ bfloat16_t*)l0cOutUbFirst_.GetPhyAddr();
        __ubuf__ bfloat16_t* gate = (__ubuf__ bfloat16_t*)l0cOutUbSecond_.GetPhyAddr();
        __ubuf__ bfloat16_t* up = (__ubuf__ bfloat16_t*)extraA_.GetPhyAddr();
        __ubuf__ bfloat16_t* dGate = dH;  // reuse dH tile
        __ubuf__ bfloat16_t* dUp = gate;  // reuse gate tile
        auto* weights16 = (__ubuf__ bfloat16_t*)packedWeightBf16Ub_.GetPhyAddr();
        auto* weights32 = (__ubuf__ float*)packedWeightFp32Ub_.GetPhyAddr();

        __VEC_SCOPE__
        {
            for (uint16_t row = 0; row < mSize; ++row) {
                AscendC::Reg::RegTensor<float> pFp;
                if (params_.topkWeightType) {
                    AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(pFp,
                                                                                        weights32 + row);
                } else {
                    AscendC::Reg::RegTensor<bfloat16_t> pBf;
                    auto all = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_BRC_B16>(
                        pBf, weights16 + row);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(pFp, pBf, all);
                }
                uint32_t remaining = nSize;
                for (uint16_t repeat = 0; repeat < repeatsPerRow; ++repeat) {
                    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
                    AscendC::Reg::RegTensor<bfloat16_t> dH0, dH1, gate0, gate1, up0, up1;
                    AscendC::Reg::RegTensor<float> dHFp0, dHFp1, gateFp0, gateFp1, upFp0, upFp1;
                    const uint32_t offset = (row) * rowStride + repeat * kElementsPerRepeat;
                    AscendC::Reg::DataCopy(dH0, dH + offset);
                    AscendC::Reg::DataCopy(gate0, gate + offset);
                    AscendC::Reg::DataCopy(up0, up + offset);
                    AscendC::Reg::Interleave(dH0, dH1, dH0, dH1);
                    AscendC::Reg::Interleave(gate0, gate1, gate0, gate1);
                    AscendC::Reg::Interleave(up0, up1, up0, up1);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(dHFp0, dH0, mask);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(dHFp1, dH1, mask);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(gateFp0, gate0, mask);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(gateFp1, gate1, mask);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(upFp0, up0, mask);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(upFp1, up1, mask);

                    constexpr uint16_t kParts = sizeof(float) / sizeof(bfloat16_t);
                    constexpr uint16_t kPartSize = kElementsPerRepeat / kParts;
                    for (uint16_t part = 0; part < kParts; ++part) {
                        // Float lanes, not BF16 byte lanes, govern each 64-value part.
                        const uint32_t consumed = repeat * kElementsPerRepeat + part * kPartSize;
                        uint32_t partRemaining = consumed < nSize ? nSize - consumed : 0;
                        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(partRemaining);
                        auto dHpRaw = part == 0 ? dHFp0 : dHFp1;
                        AscendC::Reg::RegTensor<float> dHFp;
                        AscendC::Reg::Mul(dHFp, dHpRaw, pFp, mask);
                        auto gateFp = part == 0 ? gateFp0 : gateFp1;
                        auto upFp = part == 0 ? upFp0 : upFp1;
                        AscendC::Reg::RegTensor<float> oneFp, neg, exp, denom, sig, silu;
                        AscendC::Reg::RegTensor<float> oneMinusS, inner, term;
                        AscendC::Reg::RegTensor<float> dUpFp, dGateFp;
                        AscendC::Reg::RegTensor<float> gateC, upC, gateInd, upInd;
                        AscendC::Reg::RegTensor<float> limitReg, negLimitReg;
                        AscendC::Reg::RegTensor<bfloat16_t> dUpOut, dGateOut;
                        // sigmoid(gate) = 1 / (1 + exp(-gate)).  Reg::Div only
                        // takes tensor operands, so materialize a constant 1.
                        AscendC::Reg::Duplicate(oneFp, kOne, mask);
                        // dsv4 swiglu_limit clamp, mirroring the eager path:
                        // gateC = min(gate, L); upC = clamp(up, -L, L).
                        if (limitEnabled) {
                            AscendC::Reg::Muls(limitReg, oneFp, limit, mask);
                            AscendC::Reg::Muls(negLimitReg, oneFp, -limit, mask);
                            AscendC::Reg::Min(gateC, gateFp, limitReg, mask);
                            AscendC::Reg::Max(upC, upFp, negLimitReg, mask);
                            AscendC::Reg::Min(upC, upC, limitReg, mask);
                            if constexpr (UseSavedClipMask) {
                                // The scalar post-pass below applies the exact
                                // forward mask. Keep all lanes enabled here so
                                // an unmasked decoded value crossing L cannot
                                // invent a new zero-gradient branch.
                                gateInd = oneFp;
                                upInd = oneFp;
                            } else {
                                // Range indicators (1 = inside, 0 = clamped):
                                // BF16/none use the exact raw GMM1 value.
                                AscendC::Reg::MaskReg active;
                                AscendC::Reg::RegTensor<float> zeroInd;
                                AscendC::Reg::Duplicate(zeroInd, 0.0F, mask);
                                AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(active, gateFp, gateC, mask);
                                AscendC::Reg::Select(gateInd, oneFp, zeroInd, active);
                                AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(active, upFp, upC, mask);
                                AscendC::Reg::Select(upInd, oneFp, zeroInd, active);
                            }
                        } else {
                            // No limit: the clamp is the identity, so alias
                            // the raw registers (no instruction) and let the
                            // gradients flow through unmodified.
                            gateC = gateFp;
                            upC = upFp;
                        }
                        // sigmoid / silu / silu' use the CLAMPED gate.
                        AscendC::Reg::Muls(neg, gateC, -kOne, mask);
                        AscendC::Reg::Exp(exp, neg, mask);
                        AscendC::Reg::Adds(denom, exp, kOne, mask);
                        AscendC::Reg::Div(sig, oneFp, denom, mask);
                        AscendC::Reg::Mul(silu, gateC, sig, mask);
                        if constexpr (ComputeHp) {
                            AscendC::Reg::RegTensor<float> hp;
                            AscendC::Reg::RegTensor<bfloat16_t> hpBf;
                            AscendC::Reg::Mul(hp, silu, upC, mask);
                            AscendC::Reg::Mul(hp, hp, pFp, mask);
                            AscendC::Reg::Cast<bfloat16_t, float, kBackwardCastFP32ToBF16>(hpBf, hp, mask);
                            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                                up + offset + part * kPartSize, hpBf, mask);
                        }
                        // Match FP32 SwiGLU reference gradient order:
                        //   dUp   = dH * silu
                        //   dGate = ((dH * up) * sig) * (1 + gate * (1 - sig))
                        AscendC::Reg::Mul(dUpFp, dHFp, silu, mask);
                        if (limitEnabled) {
                            AscendC::Reg::Mul(dUpFp, dUpFp, upInd, mask);
                        }
                        AscendC::Reg::Sub(oneMinusS, oneFp, sig, mask);
                        AscendC::Reg::Mul(inner, gateC, oneMinusS, mask);
                        AscendC::Reg::Adds(inner, inner, kOne, mask);
                        AscendC::Reg::Mul(term, dHFp, upC, mask);
                        AscendC::Reg::Mul(term, term, sig, mask);
                        AscendC::Reg::Mul(dGateFp, term, inner, mask);
                        if (limitEnabled) {
                            AscendC::Reg::Mul(dGateFp, dGateFp, gateInd, mask);
                        }
                        AscendC::Reg::Cast<bfloat16_t, float, kBackwardCastFP32ToBF16>(dUpOut, dUpFp, mask);
                        AscendC::Reg::Cast<bfloat16_t, float, kBackwardCastFP32ToBF16>(dGateOut, dGateFp, mask);
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                            dUp + offset + part * kPartSize, dUpOut, mask);
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                            dGate + offset + part * kPartSize, dGateOut, mask);
                    }
                }
            }
        }
        if constexpr (UseSavedClipMask) {
            AscendC::PipeBarrier<PIPE_V>();
            ApplySavedClipGradientMask(mSize, nSize, rowStride);
        }
    }

    __aicore__ inline void ApplySavedClipGradientMask(uint16_t rows, uint32_t columns, uint32_t rowStride)
    {
        SetClippedValues(l0cOutUbFirst_, gateHighMask_, rows, columns, rowStride, 0U);
        SetClippedValues(l0cOutUbSecond_, upHighMask_, rows, columns, rowStride, 0U);
        AscendC::PipeBarrier<PIPE_V>();
        SetClippedValues(l0cOutUbSecond_, upLowMask_, rows, columns, rowStride, 0U);
    }

    // H = SiLU(gate) * up, written to extraA_ (UB offset 2*kTileBytes).
    __aicore__ inline void ComputeSwigluRecompute(uint16_t mSize, uint16_t nSize, uint32_t rowStride)
    {
        constexpr uint16_t kElementsPerRepeat = 256U / sizeof(bfloat16_t);
        const uint16_t repeatsPerRow = static_cast<uint16_t>(
            Ops::Base::CeilDiv(static_cast<uint64_t>(nSize), static_cast<uint64_t>(kElementsPerRepeat)));
        constexpr float kOne = 1.0F;
        const float limit = params_.swigluLimit;
        // The disabled limit (FLT_MAX) makes the clamps numerical no-ops;
        // skip them entirely so the unlimited path pays nothing extra.
        const bool limitEnabled = limit != kMegaMoeSwigluLimitDisabled;
        __ubuf__ bfloat16_t* gate = (__ubuf__ bfloat16_t*)l0cOutUbFirst_.GetPhyAddr();
        __ubuf__ bfloat16_t* up = (__ubuf__ bfloat16_t*)l0cOutUbSecond_.GetPhyAddr();
        __ubuf__ bfloat16_t* h = (__ubuf__ bfloat16_t*)extraA_.GetPhyAddr();

        __VEC_SCOPE__
        {
            for (uint16_t row = 0; row < mSize; ++row) {
                uint32_t remaining = nSize;
                for (uint16_t repeat = 0; repeat < repeatsPerRow; ++repeat) {
                    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
                    AscendC::Reg::RegTensor<float> oneReg, limitReg, negLimitReg;
                    AscendC::Reg::Duplicate(oneReg, kOne, mask);
                    if (limitEnabled) {
                        AscendC::Reg::Muls(limitReg, oneReg, limit, mask);
                        AscendC::Reg::Muls(negLimitReg, oneReg, -limit, mask);
                    }
                    AscendC::Reg::RegTensor<bfloat16_t> gate0, gate1, up0, up1;
                    AscendC::Reg::RegTensor<float> gateFp0, gateFp1, upFp0, upFp1;
                    const uint32_t offset = row * rowStride + repeat * kElementsPerRepeat;
                    AscendC::Reg::DataCopy(gate0, gate + offset);
                    AscendC::Reg::DataCopy(up0, up + offset);
                    AscendC::Reg::Interleave(gate0, gate1, gate0, gate1);
                    AscendC::Reg::Interleave(up0, up1, up0, up1);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(gateFp0, gate0, mask);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(gateFp1, gate1, mask);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(upFp0, up0, mask);
                    AscendC::Reg::Cast<float, bfloat16_t, kBackwardCastBF16ToFP32>(upFp1, up1, mask);

                    constexpr uint16_t kParts = sizeof(float) / sizeof(bfloat16_t);
                    constexpr uint16_t kPartSize = kElementsPerRepeat / kParts;
                    for (uint16_t part = 0; part < kParts; ++part) {
                        // Float lanes, not BF16 byte lanes, govern each 64-value part.
                        const uint32_t consumed = repeat * kElementsPerRepeat + part * kPartSize;
                        uint32_t partRemaining = consumed < nSize ? nSize - consumed : 0;
                        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(partRemaining);
                        auto gateFp = part == 0 ? gateFp0 : gateFp1;
                        auto upFp = part == 0 ? upFp0 : upFp1;
                        AscendC::Reg::RegTensor<float> neg, exp, denom, sig, silu, result;
                        AscendC::Reg::RegTensor<bfloat16_t> output;
                        // Apply the dsv4 swiglu_limit clamp first so the
                        // recomputed H matches the forward epilogue.
                        // Skipped entirely when the limit is disabled.
                        if (limitEnabled) {
                            AscendC::Reg::Min(gateFp, gateFp, limitReg, mask);
                            AscendC::Reg::Max(upFp, upFp, negLimitReg, mask);
                            AscendC::Reg::Min(upFp, upFp, limitReg, mask);
                        }
                        AscendC::Reg::Muls(neg, gateFp, -kOne, mask);
                        AscendC::Reg::Exp(exp, neg, mask);
                        AscendC::Reg::Adds(denom, exp, kOne, mask);
                        AscendC::Reg::Div(sig, oneReg, denom, mask);
                        AscendC::Reg::Mul(silu, gateFp, sig, mask);
                        AscendC::Reg::Mul(result, silu, upFp, mask);
                        AscendC::Reg::Cast<bfloat16_t, float, kBackwardCastFP32ToBF16>(output, result, mask);
                        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                            h + offset + part * kPartSize, output, mask);
                    }
                }
            }
        }
    }

    AscendC::LocalTensor<bfloat16_t> l0cOutUbFirst_{AscendC::TPosition::VECIN, 0, kTileElements};
    AscendC::LocalTensor<bfloat16_t> l0cOutUbSecond_{AscendC::TPosition::VECIN, kTileBytes, kTileElements};
    AscendC::LocalTensor<bfloat16_t> extraA_{AscendC::TPosition::VECIN, 2 * kTileBytes, kTileElements};
    AscendC::LocalTensor<int8_t> mxData_{AscendC::TPosition::VECIN, kMxDataOffset, kMxDataElements};
    AscendC::LocalTensor<int8_t> mxScale_{AscendC::TPosition::VECIN, kMxScaleOffset, kMxScaleBytes};
    AscendC::LocalTensor<float> mxDecoded_{AscendC::TPosition::VECCALC, kMxDecodedOffset, kMxDecodedElements};
    AscendC::LocalTensor<int8_t> gateHighMask_{AscendC::TPosition::VECIN, kGateHighOffset, kClipMaskBytes};
    AscendC::LocalTensor<int8_t> upLowMask_{AscendC::TPosition::VECIN, kUpLowOffset, kClipMaskBytes};
    AscendC::LocalTensor<int8_t> upHighMask_{AscendC::TPosition::VECIN, kUpHighOffset, kClipMaskBytes};

    AscendC::LocalTensor<bfloat16_t> packedWeightBf16Ub_{AscendC::TPosition::VECIN, kWeightOffset, kTileRows};
    AscendC::LocalTensor<float> packedWeightFp32Ub_{AscendC::TPosition::VECIN, kWeightOffset, kTileRows};
    AscendC::GlobalTensor<bfloat16_t> gatePlaneGm_;
    AscendC::GlobalTensor<bfloat16_t> upPlaneGm_;
    AscendC::GlobalTensor<int8_t> gateMxFp8Gm_;
    AscendC::GlobalTensor<int8_t> upMxFp8Gm_;
    AscendC::GlobalTensor<int8_t> gateScaleGm_;
    AscendC::GlobalTensor<int8_t> upScaleGm_;
    AscendC::GlobalTensor<int8_t> gateHighGm_;
    AscendC::GlobalTensor<int8_t> upLowGm_;
    AscendC::GlobalTensor<int8_t> upHighGm_;
    AscendC::GlobalTensor<bfloat16_t> gradZGm_;
    AscendC::GlobalTensor<bfloat16_t> hpGm_;
    AscendC::GlobalTensor<bfloat16_t> dhpGm_;
    AscendC::GlobalTensor<bfloat16_t> packedTopkWeightsGm_;
    AscendC::GlobalTensor<float> packedTopkWeightsFp32Gm_;
    int64_t rowBase_{0};
    Params params_{};
    int64_t outputN_{0};
    int64_t outputF_{0};
};

}  // namespace MegaMoeTrainW8A8Vec

#endif  // DEEPEP_BLOCK_SWIGLU_BACKWARD_TRAIN_W8A8_H
