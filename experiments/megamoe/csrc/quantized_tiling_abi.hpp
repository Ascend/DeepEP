// Copyright (c) 2026, Lu Lu

#pragma once

#include <cstddef>

// Include after the tiling declaration(s) used in the current translation unit.
// Pin the contract independently for Bisheng and the host C++ compiler. The two
// layouts have distinct fields even within the first 224 bytes.
#ifdef ASCENDC_MEGA_MOE_QUANTIZED_TILING_HPP
static_assert(sizeof(MegaMoeTilingData) == 224 && alignof(MegaMoeTilingData) == 8);
static_assert(offsetof(MegaMoeTilingData, dispatchBufferConfig) == 80);
static_assert(offsetof(MegaMoeTilingData, scratchWaveSlots) == 194);
static_assert(offsetof(MegaMoeTilingData, mGroupsPerWave) == 204);
static_assert(offsetof(MegaMoeTilingData, sharedWeightList) == 209);
static_assert(offsetof(MegaMoeTilingData, dispatchRanksPerNode) == 216);
#endif

#ifdef DEEPEP_OPTIMIZED_ASCENDC_MEGA_MOE_TILING
static_assert(sizeof(MegaMoeOptimizedTilingData) == 256 && alignof(MegaMoeOptimizedTilingData) == 8);
static_assert(offsetof(MegaMoeOptimizedTilingData, dispatchBufferConfig) == 80);
static_assert(offsetof(MegaMoeOptimizedTilingData, mGroupsPerWave) == 204);
static_assert(offsetof(MegaMoeOptimizedTilingData, panelPipeline) == 210);
static_assert(offsetof(MegaMoeOptimizedTilingData, softClamp) == 211);
static_assert(offsetof(MegaMoeOptimizedTilingData, variableTokenCounts) == 220);
static_assert(offsetof(MegaMoeOptimizedTilingData, a4Schedule) == 224);
static_assert(offsetof(MegaMoeOptimizedTilingData, peerChannels) == 232);
static_assert(offsetof(MegaMoeOptimizedTilingData, rmsWeight) == 240);
static_assert(offsetof(MegaMoeOptimizedTilingData, protocolBs) == 248);
#endif
