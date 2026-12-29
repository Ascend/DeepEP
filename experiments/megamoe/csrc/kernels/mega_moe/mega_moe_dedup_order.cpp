// Copyright (c) 2026, Lu Lu
// Dedicated compilation unit for EP4 S0 Expert-Order Reordering (DEEPEP_MEGAMOE_EP4_EXPERT_ORDER=1..6).
// Compiled in parallel with mega_moe_dedup.cpp so ExpertOrder=false (order=0) remains bit-for-bit unchanged.

#include "mega_moe_dedup_entry.hpp"

DEFINE_MEGA_MOE_DEDUP_ENTRY(mega_moe_dedup_order_kernel, mega_moe_dedup_order_kernel_do, true)
