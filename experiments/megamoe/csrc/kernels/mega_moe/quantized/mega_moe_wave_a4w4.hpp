// Copyright (c) 2026, Lu Lu
// A4W4 entry point for the shared MX Wave implementation.
#pragma once

#include "mega_moe_wave_mx.hpp"

namespace MegaMoeOptimizedImpl {

// A4W4 keeps the common MX Wave scheduler, workspace and Combine protocol.
// This alias makes the precision-specific entry explicit without copying the
// 1K-line Wave implementation or allowing the two paths to drift apart.
template <bool Preweight = true>
using MegaMoeA4W4Wave = MegaMoeMxWave<E2M1_QUANT, Preweight>;

}  // namespace MegaMoeOptimizedImpl
