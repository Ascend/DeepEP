// Copyright (c) 2026, Lu Lu

#pragma once
#include <cstdint>

namespace MegaMoeImpl {
constexpr uint32_t kStagePlanes = 8;
constexpr uint32_t kStageChunk = 32768;
struct StageMxArgs {
    uint64_t sources[kStagePlanes];
    uint64_t destinations[kStagePlanes];
    uint64_t bytes[kStagePlanes];
    uint32_t count;
};
}  // namespace MegaMoeImpl
