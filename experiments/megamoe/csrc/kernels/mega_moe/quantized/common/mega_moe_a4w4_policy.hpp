// Copyright (c) 2026, Lu Lu
// A4W4-specific scheduling policy shared by the MX Wave entry points.
#pragma once

#include "kernel_operator.h"

namespace MegaMoeOptimizedImpl {

// A4W4 uses a few extra scheduling modes because its packed routed rows share
// UB and FIX completion credits with the down projection. Keep these bits in
// one policy type so the generic MX Wave remains the single execution core.
struct MegaMoeA4W4Policy {
    enum Option : unsigned {
        ASYNC_DOWN = 1U,
        WHOLE_ROWS = 2U,
        OVERLAP_SHARED = 4U,
        SPLIT_ROWS = 8U,
    };

    __aicore__ static inline bool Enabled(bool isA4W4, unsigned schedule, Option option)
    {
        if (option == SPLIT_ROWS && !isA4W4) {
            return false;
        }
        return (schedule & static_cast<unsigned>(option)) != 0U;
    }
};

}  // namespace MegaMoeOptimizedImpl
