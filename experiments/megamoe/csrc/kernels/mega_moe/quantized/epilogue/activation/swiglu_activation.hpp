// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

/*!
 * \file swiglu_activation.h
 * \brief SwiGLU 和 SwiGLU-Step 门控激活实现。
 */

#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_ARCH35_SWIGLU_ACTIVATION_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_ARCH35_SWIGLU_ACTIVATION_H

#if defined(__DAV_C310__)
#include "../../../epilogue/activation/activation_common.hpp"
#include "../../common/mega_moe_constants.hpp"

namespace MegaMoeOptimizedImpl {
namespace Activation {
// The scalar caller selects a specialization before entering the vector loop.
// Clamp the exp argument so neither half of the quotient can overflow.
__simd_callee__ inline void SmoothBound(AscendC::Reg::RegTensor<float>& x, float limit,
                                      AscendC::Reg::MaskReg mask)
{
    constexpr float cut = 1.0F / 128.0F;
    AscendC::Reg::RegTensor<float> z, magnitude, cubic, numerator;
    AscendC::Reg::MaskReg regular;
    // tanh has saturated at |z|=10. Bound the ratio before doubling it.
    AscendC::Reg::Abs(magnitude, x, mask);
    AscendC::Reg::Muls(magnitude, magnitude, 0.1F, mask);
    AscendC::Reg::Maxs(magnitude, magnitude, limit, mask);
    AscendC::Reg::Div(z, x, magnitude, mask);
    AscendC::Reg::Abs(magnitude, z, mask);
    AscendC::Reg::CompareScalar<float, AscendC::CMPMODE::GE>(regular, magnitude, cut, mask);

    // Form x*(1-z^2/3) without subtracting nearly equal exponentials.
    // Bound the polynomial even in lanes whose result will be discarded.
    AscendC::Reg::Mins(magnitude, magnitude, cut, mask);
    AscendC::Reg::Mul(cubic, magnitude, magnitude, mask);
    AscendC::Reg::Muls(cubic, cubic, -1.0F / 3.0F, mask);
    AscendC::Reg::Adds(cubic, cubic, 1.0F, mask);
    AscendC::Reg::Mul(cubic, cubic, x, mask);

    AscendC::Reg::Muls(z, z, 2.0F, mask);
    AscendC::Reg::Exp(z, z, mask);
    AscendC::Reg::Adds(numerator, z, -1.0F, mask);
    AscendC::Reg::Adds(z, z, 1.0F, mask);
    AscendC::Reg::Div(magnitude, numerator, z, mask);
    AscendC::Reg::Muls(magnitude, magnitude, limit, mask);
    AscendC::Reg::Select(x, magnitude, cubic, regular);
}

using MegaMoeImpl::Activation::CAST_FP32_TO_BF16;
using MegaMoeImpl::Activation::CAST_INPUT_TO_FP32;
using MegaMoeImpl::Activation::GatedActivationTileContext;
using MegaMoeImpl::Activation::VECTOR_LENGTH_FP32;

// SwiGLU 直接调用接口使用的最小参数集。
struct SwiGluParams {
    float clampLimit = 0.0F;
};

template <typename InputType, bool FuseTopkWeight, bool IsStep, bool Smooth = false>
__aicore__ inline void RunSwiGLU(const GatedActivationTileContext<InputType>& context, const SwiGluParams& params)
{
    const float scalarOne = 1.0F;
    const float negScalarOne = -1.0F;
    bfloat16_t zeroValue = 0;
    const uint16_t rowLoopCount = context.rowLoopCount;
    const uint16_t fullVectorLoopCount = context.fullVectorLoopCount;
    const uint16_t needTailVectorCompute = context.needTailVectorCompute;
    const uint16_t needAdditionalPaddingStore = context.needAdditionalPaddingStore;
    uint32_t tailComputeMaskElementCount = context.tailComputeMaskElementCount;
    uint32_t tailStoreMaskElementCount = context.tailStoreMaskElementCount;
    uint32_t additionalPaddingStoreMaskElementCount = context.additionalPaddingStoreMaskElementCount;

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<InputType> gateReg;
        AscendC::Reg::RegTensor<InputType> upReg;
        AscendC::Reg::RegTensor<float> gateFp32Reg;
        AscendC::Reg::RegTensor<float> upFp32Reg;
        AscendC::Reg::RegTensor<float> negReg;
        AscendC::Reg::RegTensor<float> expReg;
        AscendC::Reg::RegTensor<float> denominatorReg;
        AscendC::Reg::RegTensor<float> sigmoidReg;
        AscendC::Reg::RegTensor<float> outputFp32Reg;
        AscendC::Reg::RegTensor<float> weightReg;
        AscendC::Reg::RegTensor<bfloat16_t> outputReg;
        AscendC::Reg::RegTensor<bfloat16_t> zeroReg;
        AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg tailComputeMask = AscendC::Reg::UpdateMask<float>(tailComputeMaskElementCount);
        AscendC::Reg::MaskReg tailStoreMask = AscendC::Reg::UpdateMask<float>(tailStoreMaskElementCount);
        AscendC::Reg::MaskReg additionalPaddingStoreMask =
            AscendC::Reg::UpdateMask<bfloat16_t>(additionalPaddingStoreMaskElementCount);

        for (uint16_t rowIndex = 0; rowIndex < rowLoopCount; rowIndex++) {
            if constexpr (FuseTopkWeight) {
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                    weightReg, context.topkWeights + rowIndex * INT32_PER_256B + WEIGHT_INDEX);
            }
            for (uint16_t vectorIndex = 0; vectorIndex < fullVectorLoopCount; vectorIndex++) {
                AscendC::Reg::AddrReg inputOffset = AscendC::Reg::CreateAddrReg<InputType>(
                    rowIndex, context.inputRowStrideElements, vectorIndex, VECTOR_LENGTH_FP32);
                AscendC::Reg::DataCopy<InputType, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(gateReg, context.gate,
                                                                                           inputOffset);
                AscendC::Reg::DataCopy<InputType, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(upReg, context.up,
                                                                                           inputOffset);
                AscendC::Reg::Cast<float, InputType, CAST_INPUT_TO_FP32>(gateFp32Reg, gateReg, fullMask);
                AscendC::Reg::Cast<float, InputType, CAST_INPUT_TO_FP32>(upFp32Reg, upReg, fullMask);

                if constexpr (Smooth) {
                    SmoothBound(gateFp32Reg, params.clampLimit, fullMask);
                    SmoothBound(upFp32Reg, params.clampLimit, fullMask);
                } else {
                    if constexpr (!IsStep) {
                        AscendC::Reg::Mins(gateFp32Reg, gateFp32Reg, params.clampLimit, fullMask);
                    }
                    AscendC::Reg::Mins(upFp32Reg, upFp32Reg, params.clampLimit, fullMask);
                    AscendC::Reg::Maxs(upFp32Reg, upFp32Reg, -params.clampLimit, fullMask);
                }

                AscendC::Reg::Muls(negReg, gateFp32Reg, negScalarOne, fullMask);
                AscendC::Reg::Exp(expReg, negReg, fullMask);
                AscendC::Reg::Adds(denominatorReg, expReg, scalarOne, fullMask);
                AscendC::Reg::Div(sigmoidReg, gateFp32Reg, denominatorReg, fullMask);
                if constexpr (IsStep) {
                    AscendC::Reg::Mins(sigmoidReg, sigmoidReg, params.clampLimit, fullMask);
                }
                AscendC::Reg::Mul(outputFp32Reg, sigmoidReg, upFp32Reg, fullMask);
                if constexpr (FuseTopkWeight) {
                    AscendC::Reg::Mul(outputFp32Reg, outputFp32Reg, weightReg, fullMask);
                }

                AscendC::Reg::Cast<bfloat16_t, float, CAST_FP32_TO_BF16>(outputReg, outputFp32Reg, fullMask);
                AscendC::Reg::AddrReg outputOffset = AscendC::Reg::CreateAddrReg<bfloat16_t>(
                    rowIndex, context.outputRowStrideElements, vectorIndex, VECTOR_LENGTH_FP32);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(context.output, outputReg,
                                                                                           outputOffset, fullMask);
            }

            AscendC::Reg::AddrReg tailInputOffset =
                AscendC::Reg::CreateAddrReg<InputType>(rowIndex, context.inputRowStrideElements);
            AscendC::Reg::AddrReg tailOutputOffset =
                AscendC::Reg::CreateAddrReg<bfloat16_t>(rowIndex, context.outputRowStrideElements);
            for (uint16_t tailIndex = 0; tailIndex < needTailVectorCompute; tailIndex++) {
                AscendC::Reg::DataCopy<InputType, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(gateReg, context.gateTail,
                                                                                           tailInputOffset);
                AscendC::Reg::DataCopy<InputType, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(upReg, context.upTail,
                                                                                           tailInputOffset);
                AscendC::Reg::Cast<float, InputType, CAST_INPUT_TO_FP32>(gateFp32Reg, gateReg, tailComputeMask);
                AscendC::Reg::Cast<float, InputType, CAST_INPUT_TO_FP32>(upFp32Reg, upReg, tailComputeMask);

                if constexpr (Smooth) {
                    SmoothBound(gateFp32Reg, params.clampLimit, tailComputeMask);
                    SmoothBound(upFp32Reg, params.clampLimit, tailComputeMask);
                } else {
                    if constexpr (!IsStep) {
                        AscendC::Reg::Mins(gateFp32Reg, gateFp32Reg, params.clampLimit, tailComputeMask);
                    }
                    AscendC::Reg::Mins(upFp32Reg, upFp32Reg, params.clampLimit, tailComputeMask);
                    AscendC::Reg::Maxs(upFp32Reg, upFp32Reg, -params.clampLimit, tailComputeMask);
                }

                AscendC::Reg::Muls(negReg, gateFp32Reg, negScalarOne, tailComputeMask);
                AscendC::Reg::Exp(expReg, negReg, tailComputeMask);
                AscendC::Reg::Adds(denominatorReg, expReg, scalarOne, tailComputeMask);
                AscendC::Reg::Div(sigmoidReg, gateFp32Reg, denominatorReg, tailComputeMask);
                if constexpr (IsStep) {
                    AscendC::Reg::Mins(sigmoidReg, sigmoidReg, params.clampLimit, tailComputeMask);
                }
                AscendC::Reg::Mul(outputFp32Reg, sigmoidReg, upFp32Reg, tailComputeMask);
                if constexpr (FuseTopkWeight) {
                    AscendC::Reg::Mul(outputFp32Reg, outputFp32Reg, weightReg, tailComputeMask);
                }

                AscendC::Reg::Cast<bfloat16_t, float, CAST_FP32_TO_BF16>(outputReg, outputFp32Reg, tailComputeMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                    context.outputTail, outputReg, tailOutputOffset, tailStoreMask);
            }
            for (uint16_t additionalPaddingIndex = 0; additionalPaddingIndex < needAdditionalPaddingStore;
                 additionalPaddingIndex++) {
                AscendC::Reg::Duplicate(zeroReg, zeroValue);
                AscendC::Reg::DataCopy<bfloat16_t>(context.additionalPaddingOutput, zeroReg, tailOutputOffset,
                                                   additionalPaddingStoreMask);
            }
        }
    }
}

}  // namespace Activation
}  // namespace MegaMoeOptimizedImpl

#endif  // defined(__DAV_C310__)
#endif  // DEEPEP_OPTIMIZED_MEGA_MOE_ARCH35_SWIGLU_ACTIVATION_H
