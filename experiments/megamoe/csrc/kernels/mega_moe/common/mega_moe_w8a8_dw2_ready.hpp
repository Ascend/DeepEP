// Copyright (c) 2026, FlexBal contributors
#pragma once

#include "mega_moe_w8a8_backward_params.hpp"
#include "mega_moe_w8a8_dz_ready.hpp"

#ifndef DEEPEP_MEGAMOE_W8A8_SPLIT_DW2_READY
#define DEEPEP_MEGAMOE_W8A8_SPLIT_DW2_READY 1
#endif

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define MEGAMOE_DW2_READY_HD __host_aicore__
#else
#define MEGAMOE_DW2_READY_HD
#endif

namespace MegaMoeTrainW8A8 {

// Linearize [H / 256, ceil(K / 128)] in that order. Short contiguous
// runs amortize the MTE3 publication while distributing even long stripes
// across multiple lanes. A run crossing a stripe publishes each part.
struct DyStripePlan {
    uint32_t depth;
    uint32_t run;
    MEGAMOE_DW2_READY_HD constexpr explicit DyStripePlan(uint32_t rows)
        : depth((rows + 127U) / 128U), run(depth >= 32U ? 4U : depth >= 16U ? 2U : 1U) {}
    MEGAMOE_DW2_READY_HD constexpr uint32_t Next(uint32_t t, uint32_t workers) const
    {
        return t + 1U + (((t + 1U) & (run - 1U)) ? 0U : (workers - 1U) * run);
    }
    MEGAMOE_DW2_READY_HD constexpr uint32_t PublishCount(uint32_t t) const
    {
        const uint32_t inRun = (t & (run - 1U)) + 1U;
        const uint32_t inStripe = t % depth + 1U;
        return inRun == run || inStripe == depth ? (inRun < inStripe ? inRun : inStripe) : 0U;
    }
};

// Continue the round-robin assignment across experts in canonical slot
// order, even when some AIVs transpose dY early. Only whole existing runs
// move. Small experts keep the original 128-column path and use no runs.
struct DyPipeRotation {
    uint32_t prefix = 0;

    MEGAMOE_DW2_READY_HD constexpr void Advance(uint32_t rows, bool stripes, uint32_t columns)
    {
        const DyStripePlan plan(rows);
        const uint32_t tasks = columns * plan.depth;
        if (tasks < 32U) return;
        const uint32_t run = stripes ? plan.run : 1U;
        prefix += (tasks + run - 1U) / run;
    }

    MEGAMOE_DW2_READY_HD constexpr uint32_t Lane(uint32_t worker) const
    {
        return (worker + 32U - prefix % 32U) % 32U;
    }
};

// dY counts full or short 128-row transposes. Hp counts valid rows,
// not padded K and not the number of participating vector lanes.
struct Dw2StripeInputs {
    uint32_t rows;
    MEGAMOE_DW2_READY_HD constexpr bool DyReady(int32_t tiles) const
    {
        return tiles >= static_cast<int32_t>((rows + 127U) / 128U);
    }
    MEGAMOE_DW2_READY_HD constexpr bool HpReady(int32_t validRows) const
    {
        return validRows >= static_cast<int32_t>(rows);
    }
};

// Only a Cube with no work left on either projection may defer the
// slot fence to dW1. A prefix of dX never proves that dY is disposable.
MEGAMOE_DW2_READY_HD constexpr bool CanDeferGradFence(bool separateDy, uint32_t dw2Done, uint32_t dw2Owned,
                                                       uint32_t dxDone, uint32_t dxOwned)
{
    return separateDy && dw2Done == dw2Owned && dxDone == dxOwned;
}

// One policy for the dY producer and both dW2 consumers. Zero lines mean
// that D_WGRAD_READY must already imply DZ_DONE for this nonempty slot.
MEGAMOE_DW2_READY_HD constexpr ProducerReadyLines Dw2CubeDzLines(const TrainParams& a, uint32_t expert,
                                                                uint32_t vectors, bool flexVectorPath, bool aggregate)
{
    // A single aggregate is produced for every physical slot, regardless
    // of the number of source ranks or the weight gradient output dtype.
    if (DEEPEP_MEGAMOE_W8A8_SPLIT_DW2_READY && flexVectorPath && aggregate &&
        vectors == 2U * kFlexWorkers && expert < a.experts)
        return DzDoneLines(true, vectors);
    return Dw2DzDoneLines(expert, aggregate, vectors);
}

}  // namespace MegaMoeTrainW8A8

#undef MEGAMOE_DW2_READY_HD
