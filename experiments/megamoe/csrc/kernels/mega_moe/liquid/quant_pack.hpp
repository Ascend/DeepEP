// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>

#ifdef __DAV_C310_VEC__
namespace MegaMoeLiquid::QuantPack {
using namespace AscendC;
using namespace AscendC::Reg;
constexpr CastTrait toHalf = {RegLayout::ZERO,SatMode::NO_SAT,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};
constexpr CastTrait toInt8 = {RegLayout::ZERO,SatMode::SAT,MaskMergeMode::ZEROING,RoundMode::CAST_TRUNC};
constexpr CastTrait toInt32 = {RegLayout::ZERO,SatMode::SAT,MaskMergeMode::ZEROING,RoundMode::CAST_RINT};

template<bool Pack32>
__simd_callee__ inline void Store(__ubuf__ int8_t* dst, RegTensor<float>& ratio, MaskReg& mask) {
    if constexpr (Pack32) {
        // The caller clamps to [-127, 127], so each rounded INT32 fits in its low byte.
        RegTensor<int32_t> rounded;
        Cast<int32_t,float,toInt32>(rounded,ratio,mask);
        StoreAlign<int8_t,StoreDist::DIST_PACK4_B32>(dst,reinterpret_cast<RegTensor<int8_t>&>(rounded),mask);
    } else {
        RegTensor<half> halfCodes;
        RegTensor<int8_t> packed;
        Truncate<float,RoundMode::CAST_RINT>(ratio,ratio,mask);
        Cast<half,float,toHalf>(halfCodes,ratio,mask);
        Cast<int8_t,half,toInt8>(packed,halfCodes,mask);
        StoreAlign<int8_t,StoreDist::DIST_PACK4_B32>(dst,packed,mask);
    }
}
}  // namespace MegaMoeLiquid::QuantPack
#endif
