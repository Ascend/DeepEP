// Copyright (c) 2026, Lu Lu
// BF16 forward variant: FP32 TopK weights, save=mxfp8.

#include "mega_moe_bf16_forward_impl.hpp"

DEFINE_MEGA_MOE_BF16_FORWARD_VARIANT(mega_moe_bf16_forward_fp32_mxfp8_do, float, MegaMoeBF16Impl::kSaveMxFp8)
