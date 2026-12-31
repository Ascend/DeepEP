// Copyright (c) 2026, Lu Lu

#pragma once
#include <cstdint>
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#include <kernel_operator.h>
#endif

namespace MegaMoeTrainW8A8 {
// Frozen W8A8 saved-state and UB contract. No BF16 operator dependency.
constexpr uint32_t kSaveNone = 1, kSaveBf16 = 2, kSaveMxFp8 = 3;
#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
__host_aicore__
#elif defined(__CCE__)
__host__ __aicore__
#endif
constexpr bool HasSavedGateUp(uint32_t mode)
{
    return mode == kSaveBf16 || mode == kSaveMxFp8;
}

constexpr uint32_t BACKWARD_DP_PARTIAL_TILE_N = 256U;
constexpr uint32_t SWIGLU_N_HALF = 2U;
constexpr float kMegaMoeSwigluLimitDisabled = 3.402823466e+38F;
constexpr uint32_t kBf16Bytes = 2;
template <uint32_t RawRows, uint32_t ChunkRows = RawRows, uint32_t ChunkColumns = 256>
struct SavedGateUpQuantUbLayoutFor {
    static constexpr uint32_t kRows = ChunkRows;
    static constexpr uint32_t kColumns = ChunkColumns;
    static constexpr uint32_t kElements = kRows * kColumns;
    static constexpr uint32_t kGroups = kElements / 32;
    // Both source planes reserve the original 256-feature pitch.
    static constexpr uint32_t gateData = 2 * RawRows * 256 * kBf16Bytes;
    static constexpr uint32_t upData = gateData + kElements;
    static constexpr uint32_t compactScale = upData + kElements;
    static constexpr uint32_t gateScale = compactScale + kGroups * 2;
    static constexpr uint32_t upScale = gateScale + kRows * 32;
    static constexpr uint32_t maxExp = upScale + kRows * 32;
    static constexpr uint32_t halfScale = maxExp + kGroups * 2;
    static constexpr uint32_t totalBytes = halfScale + kGroups * 2;
    static constexpr uint32_t maskPlaneBytes = kRows * 32;
    static constexpr uint32_t gateHigh = totalBytes;
    static constexpr uint32_t upLow = gateHigh + maskPlaneBytes;
    static constexpr uint32_t upHigh = upLow + maskPlaneBytes;
    static constexpr uint32_t totalBytesWithClipMasks = upHigh + maskPlaneBytes;
};

using SavedGateUpQuantUbLayout = SavedGateUpQuantUbLayoutFor<128>;

// Feature dY [128,256] -> token dY [256,128]. The two GM stores
// (data + padded scales) of a slot never alias any vector scratch.
// Decode and quantize are serial V phases separated by a transpose
// and V barriers. Their temporary space is reused, never sent by MTE3.
struct DyPipeUbLayout {
    static constexpr uint32_t kRows = 256, kColumns = 128;
    static constexpr uint32_t kElements = kRows * kColumns, kGroups = kElements / 32;
    static constexpr uint32_t decoded = kElements + kColumns * 32;
    static constexpr uint32_t transpose = decoded + kElements * kBf16Bytes;
    static constexpr uint32_t compactScale = decoded;
    static constexpr uint32_t maxExp = compactScale + kGroups * 2;
    static constexpr uint32_t halfScale = maxExp + kGroups * 2;
    static_assert(halfScale + kGroups * 2 <= transpose);
    static constexpr uint32_t gateData = transpose + kElements * kBf16Bytes;
    static constexpr uint32_t upData = gateData + kElements;
    static constexpr uint32_t gateScale = upData + kElements;
    static constexpr uint32_t upScale = gateScale + kRows * 32;
    static constexpr uint32_t totalBytes = upScale + kRows * 32;
    static_assert(totalBytes <= 248U * 1024U);
    // TrainMxQuantWithLayout<..., false> disables Save and clip masks.
    static constexpr uint32_t maskPlaneBytes = kRows * 32;
    static constexpr uint32_t gateHigh = gateScale, upLow = gateScale, upHigh = gateScale;
};

template <uint32_t Rows, uint32_t Columns, uint32_t ScratchOffset>
struct SinglePlaneQuantUbLayout {
    static constexpr uint32_t kRows = Rows, kColumns = Columns;
    static constexpr uint32_t kElements = kRows * kColumns;
    static constexpr uint32_t kGroups = kElements / 32;
    static constexpr uint32_t gateData = ScratchOffset;
    static constexpr uint32_t gateScale = gateData + kElements;
    static constexpr uint32_t compactScale = gateScale + kRows * 32;
    static constexpr uint32_t maxExp = compactScale + kGroups * 2;
    static constexpr uint32_t halfScale = maxExp + kGroups * 2;
    static constexpr uint32_t totalBytes = halfScale + kGroups * 2;
    // The single-plane quantizer cannot call Save, so these paired views
    // reserve no additional storage.
    static constexpr uint32_t upData = gateData, upScale = gateScale;
    static constexpr uint32_t maskPlaneBytes = kRows * 32;
    static constexpr uint32_t gateHigh = gateScale, upLow = gateScale, upHigh = gateScale;
};

// Hp occupies the third 64 KiB UB tile. The fused gradient path also keeps
// dUp in the second tile, so it transposes Hp above all three work tiles.
template <uint32_t TransposeOffset = 65536>
struct HpTokenQuantUbLayoutFor {
    static constexpr uint32_t transpose = TransposeOffset;
    static constexpr uint32_t kRows = 128, kColumns = 64;
    static constexpr uint32_t kElements = kRows * kColumns;
    static constexpr uint32_t kGroups = kElements / 32;
    static constexpr uint32_t gateData = transpose + kElements * 2;
    static constexpr uint32_t upData = gateData + kElements;
    static constexpr uint32_t compactScale = upData + kElements;
    static constexpr uint32_t gateScale = compactScale + kGroups * 2;
    static constexpr uint32_t upScale = gateScale + kRows * 32;
    static constexpr uint32_t maxExp = upScale + kRows * 32;
    static constexpr uint32_t halfScale = maxExp + kGroups * 2;
    static constexpr uint32_t totalBytes = halfScale + kGroups * 2;
    static constexpr uint32_t maskPlaneBytes = kRows * 32;
    static constexpr uint32_t gateHigh = totalBytes;
    static constexpr uint32_t upLow = gateHigh + maskPlaneBytes;
    static constexpr uint32_t upHigh = upLow + maskPlaneBytes;
    static constexpr uint32_t totalBytesWithClipMasks = upHigh + maskPlaneBytes;
};
using HpTokenQuantUbLayout = HpTokenQuantUbLayoutFor<>;
static_assert(HpTokenQuantUbLayout::totalBytesWithClipMasks <= 131072,
              "Hp transpose/quant scratch must not overwrite live dHp or Hp");
using HpTokenQuantPreserveGradUbLayout = HpTokenQuantUbLayoutFor<196608>;

// Only for the fused full tile. dGate and dUp stay live below 128 KiB.
// The first band uses storage entirely above Hp. The second band reuses
// the upper half of Hp only after the last transpose has retired on V.
struct HpPipeUbLayout : SinglePlaneQuantUbLayout<128, 128, 224U * 1024U> {
    using Dz = SavedGateUpQuantUbLayout;
    static constexpr uint32_t transpose = HpTokenQuantPreserveGradUbLayout::transpose;
    static constexpr uint32_t upData = Dz::upData;
    static constexpr uint32_t upScale = upData + kElements;
    static_assert(transpose == Dz::gateData + 128U * 256U * kBf16Bytes);
    static_assert(transpose + kElements * kBf16Bytes <= gateData);
    static_assert(totalBytes <= 248U * 1024U);
    // dZ slot 0 can start as soon as Hp slot 0 retires. Its output and
    // shared scratch must leave the outstanding Hp slot 1 untouched.
    static_assert(Dz::gateData + Dz::kElements <= upData);
    static_assert(upScale + kRows * 32U <= Dz::compactScale);
    static_assert(upScale + kRows * 32U <= transpose);
};

}  // namespace MegaMoeTrainW8A8
