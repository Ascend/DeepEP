// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

// The development build fixes the fused pipeline, not its per-launch dtypes.
namespace MegaMoeFlexTrain {
#if defined(DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY) && DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
constexpr bool kOnly = true;
#else
constexpr bool kOnly = false;
#endif
}  // namespace MegaMoeFlexTrain

// Share repeated stage bodies in every W8A8 training entry. Do not
// change the inline policy of BF16, inference, or inner vector functions.
#if defined(DEEPEP_MEGAMOE_W8A8_TRAINING)
#define DEEPEP_MEGAMOE_FLEX_STAGE __attribute__((noinline))
#else
#define DEEPEP_MEGAMOE_FLEX_STAGE
#endif

namespace MegaMoeFlexTrain {
// Host launch checks cover both routed and shared gradient planes. Their
// stride/transpose choices are independent of the stored element type.
template <class Params>
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr bool Fp32WeightGrad(const Params& args)
{
    return args.fp32WeightGrad;
}

template <class Params>
#if defined(__NPU_DEVICE__)
__aicore__
#endif
constexpr bool Fp32Topk(const Params& args)
{
    return args.topkWeightType;
}
}  // namespace MegaMoeFlexTrain
