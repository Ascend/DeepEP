// Copyright (c) 2026, Lu Lu

#pragma once

#include <cstdlib>
#include <string_view>
#include "shmem.h"

namespace deepep::megamoe::bench {
inline void AlignLaunch(aclrtStream stream, bool training = true)
{
    if (!training) return;
    const char* value = std::getenv("DEEPEP_MEGAMOE_LAUNCH_BARRIER");
    if (value && (std::string_view(value) == "1" || std::string_view(value) == "ON")) {
        aclshmemx_barrier_all_on_stream(stream);
    }
}
}  // namespace deepep::megamoe::bench
