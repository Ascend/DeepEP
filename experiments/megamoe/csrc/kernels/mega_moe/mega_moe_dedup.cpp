// Copyright (c) 2026, Lu Lu
// Dedicated compilation unit for MTE Dedup + EP4 S0 Turbo (order=0, lossless BF16 and opt-in MXFP8 Combine).

#include "mega_moe_dedup_entry.hpp"

DEFINE_MEGA_MOE_DEDUP_ENTRY(mega_moe_dedup_kernel, mega_moe_dedup_kernel_do, false)
