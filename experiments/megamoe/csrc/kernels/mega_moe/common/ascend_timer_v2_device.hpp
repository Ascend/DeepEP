// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
// Modified by xixing 2026

#ifndef ASCEND_DEEPEP_MEGA_MOE_ASCEND_TIMER_V2_DEVICE_H
#define ASCEND_DEEPEP_MEGA_MOE_ASCEND_TIMER_V2_DEVICE_H

#include "ascend_timer_v2.hpp"
#include "csrc/kernels/common/timer/ascend_timer_device.hpp"

struct MegaMoeTimerSchema {
    using FixedTiming = AscendTimer::FixedTiming;
    using DynamicTimingType = AscendTimer::DynamicTimingType;
    static constexpr int FIXED_TIMING_COUNT = AscendTimer::FIXED_TIMING_COUNT;
    static constexpr int DYNAMIC_TYPE_COUNT = AscendTimer::DYNAMIC_TYPE_COUNT;
    static constexpr int MAX_DYNAMIC_ITER = AscendTimer::MAX_DYNAMIC_ITER;
    static constexpr int N_CORE_COUNT = AscendTimer::N_CORE_COUNT;
    static constexpr int NO_WAVE = AscendTimer::NO_WAVE;
    static constexpr int kHeaderWords = 0, kMetadataWords = 2;
    static constexpr bool kWaveIds = true, kPairWaitSlots = true, kStandaloneWait = false;
    static constexpr bool kIndependentSpans = false;
    __aicore__ static inline bool DrainTile(int type)
    {
        return type == AscendTimer::AIV_COMBINE;
    }
};
class AscendTimerDevice : public BasicAscendTimerDevice<MegaMoeTimerSchema> {
    using Base = BasicAscendTimerDevice<MegaMoeTimerSchema>;

public:
    __aicore__ inline void Init(GM_ADDR address)
    {
        Base::Init(address);
#ifdef DEEPEP_MEGAMOE_TIMER
        if (!Enabled()) return;
        if ASCEND_IS_AIV {
            const int core = 3 * (AscendC::GetBlockIdx() / AscendC::GetTaskRation()) + AscendC::GetSubBlockIdx() + 1;
            const int offset =
                AscendTimer::TASK_METADATA_OFFSET +
                2 * (core * AscendTimer::DYNAMIC_TYPE_COUNT + AscendTimer::AIV_COMBINE) * AscendTimer::MAX_DYNAMIC_ITER;
            laneData_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(address) + offset);
        } else {
            laneData_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(address));
        }
#endif
    }

#ifdef DEEPEP_MEGAMOE_TIMER
    __aicore__ inline void RecordCombineRemoteRows(int index, uint32_t remoteRows, uint32_t contiguousRows)
    {
        if (index < 0) return;
        const uint64_t high = AscendTimer::COMBINE_REMOTE_ROWS_TAG | remoteRows;
        laneData_(2 * index + 1) = static_cast<int64_t>((high << 32U) | contiguousRows);
    }

private:
    // AIC uses the timer base, AIV uses its Combine metadata slice.
    AscendC::GlobalTensor<int64_t> laneData_;
#endif
};
using AscendTimerTileScope = BasicAscendTimerTileScope<AscendTimerDevice>;
using AscendTimerSpanScope = BasicAscendTimerSpanScope<AscendTimerDevice>;
using AscendTimerWaitScope = BasicAscendTimerWaitScope<AscendTimerDevice>;

#endif  // ASCEND_DEEPEP_MEGA_MOE_ASCEND_TIMER_V2_DEVICE_H
