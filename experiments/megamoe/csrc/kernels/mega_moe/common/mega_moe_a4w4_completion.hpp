// Copyright (c) 2026, Lu Lu
// Public A4W4 name for the packed-wave GMM2 completion protocol.
#pragma once

#include "gmm2_aiv_completion_quant.hpp"

namespace MegaMoeOptimizedImpl {

// The implementation remains in gmm2_aiv_completion_quant.hpp because the generic
// channel primitive is shared with the ordinary MX Wave. This alias gives
// A4W4 its own named interface without duplicating the event protocol.
using MegaMoeA4W4Gmm2Completion = A4Gmm2Completion;

}  // namespace MegaMoeOptimizedImpl
