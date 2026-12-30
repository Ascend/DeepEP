// Copyright (c) 2026, Lu Lu
#pragma once

#include "host_utils.hpp"
#include "shared_bf16_mx.hpp"

namespace deepep::megamoe {

struct SharedW8A8Policy {
    static constexpr bool kNative = false;
    using Args = MegaMoeImpl::SharedBF16Args;
    using Allocations = StreamAllocations;
    static int64_t BackwardCounters(const Args& args, bool)
    {
        return static_cast<int64_t>(MegaMoeImpl::SharedBackwardWaveCounters(args));
    }
};

using SharedW8A8Launch = shared::W8A8Launch<SharedW8A8Policy>;

}  // namespace deepep::megamoe
