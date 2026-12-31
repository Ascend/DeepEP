// Copyright (c) 2026, Lu Lu
// BF16 forward variant: BF16 TopK weights, save=mxfp8.

#include "mega_moe_bf16_forward_impl.hpp"

DEFINE_MEGA_MOE_BF16_FORWARD_VARIANT(mega_moe_bf16_forward_bf16_mxfp8_do, bfloat16_t, MegaMoeBF16Impl::kSaveMxFp8)
