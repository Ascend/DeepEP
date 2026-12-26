// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
#pragma once
#include <cstdint>

namespace MegaMoeImpl {
struct RouteExpertRange {
    int32_t begin;
    int32_t count;
};

__aicore__ inline RouteExpertRange SplitRouteExperts(int32_t experts, int32_t job, int32_t jobs)
{
    const int32_t base = experts / jobs;
    const int32_t extra = experts % jobs;
    return {job * base + (job < extra ? job : extra), base + (job < extra ? 1 : 0)};
}

}  // namespace MegaMoeImpl
