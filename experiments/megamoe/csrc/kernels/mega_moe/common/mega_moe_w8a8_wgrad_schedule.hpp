// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#include <cstdint>

namespace MegaMoeTrainW8A8 {

// A 256x256 FP32 accumulator holds two N128 halves. An already-split
// tail job owns only one half. Use the logical MX reduction length, not
// the row pitch, so a short last K tile never consumes padding as data.
__aicore__ inline bool UseDualNWeightTile(uint32_t m, uint32_t n, uint32_t k)
{
    return m == 256U && (n == 128U || n == 256U) && k != 0U && k % 64U == 0U;
}

// A full round lets dW1 start at core zero without adding another tail to
// dW2's low-index cores. Keep partial rounds staggered, even with empty experts.
__aicore__ inline uint32_t Dw1RotationPhase(uint32_t jobs, uint32_t active, uint32_t cores)
{
    return (active * jobs) % cores == 0U ? 0U : cores / 2U;
}

// Shared dW1 continues the dW2 rotation. Only split whole N tiles from
// the final dW1 round when all of their halves can run in one round.
__aicore__ inline uint32_t SharedDw1SplitTail(uint32_t dw2, uint32_t dw1, uint32_t cores)
{
    const uint32_t tail = (dw2 + dw1) % cores;
    return tail <= dw1 && 2U * tail <= cores ? tail : 0U;
}

// Split only the last physical expert's share of the final cross-expert round.
// k is the padded reduction length, independent of the physical MX pitch.
template <class Rows>
__aicore__ inline uint32_t Dw2SplitTail(uint32_t jobs, uint32_t cores, uint32_t active, uint32_t k,
                                        uint32_t expert, const Rows& rows)
{
    const uint32_t tail = (active * jobs) % cores;
    // Halves must fit one round and must not add a half tile to a lane
    // already carrying ceil(jobs / cores) full tiles of this expert.
    if (!tail || tail > jobs || 2U * tail > cores || jobs % cores + tail > cores) return 0;
    // A donated half tile should cost at most one whole tile of any
    // participating expert. Empty experts do not advance the rotation.
    for (uint32_t i = 0; i < expert; ++i) {
        const uint32_t m = rows(i);
        if (m && k / 2U > (m + 63U) / 64U * 64U) return 0;
    }
    return tail;
}
}  // namespace MegaMoeTrainW8A8
