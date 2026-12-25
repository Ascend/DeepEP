// Copyright (c) 2026, Lu Lu
// Compatibility entry point for the ordinary MXFP8 Wave.
#pragma once

#include "mega_moe_wave_mx.hpp"

namespace MegaMoeOptimizedImpl {

// Keep the historical class name available to downstream launchers. The
// implementation now lives in MegaMoeMxWave, which also owns the A4W4 path.
template <typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type,
          int32_t QuantMode>
class MegaMoeA8W8Wave : public MegaMoeMxWave<QuantMode, false> {
    using Base = MegaMoeMxWave<QuantMode, false>;

public:
    __aicore__ inline MegaMoeA8W8Wave() {}
    using Base::Init;
    using Base::Process;
};

}  // namespace MegaMoeOptimizedImpl
