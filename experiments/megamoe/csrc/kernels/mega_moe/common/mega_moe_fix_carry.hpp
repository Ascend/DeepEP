// Copyright (c) 2026, FlexBal contributors
#pragma once
#include <cstdint>

namespace MegaMoeImpl {
using namespace AscendC;

// One AIC, one outstanding FIX_S. The caller has already armed this slot.
// Save the original GM target and its offsets, never the mutable wave views.
// Only scalar setup and independent prefetches may overlap it. A/SA require a visible input flag.
struct ForwardFixCarry {
    __gm__ int32_t* base = nullptr;
    uint32_t offsets[4];
    uint32_t count = 0;
    uint32_t slot;
    int32_t tag;  // G1 writes expert+1, G2 increments a row counter (tag 0).
    uint32_t currentWave = 0;
    bool allowGuest = false;
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    MegaMoeTrainTimerDevice* timer = nullptr;
    MegaMoeTrainTimerDevice::MetadataContext source;
    uint32_t sourceWave = 0;
#endif

    __aicore__ inline void Save(__gm__ int32_t* target, int32_t value, uint32_t eventSlot,
                               const uint32_t* indices, uint32_t size)
    {
        base = target;
        slot = eventSlot;
        tag = value;
        for (uint32_t i = 0; i < size; ++i) offsets[i] = indices[i];
        count = size;
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
        if (timer) {
            source = timer->SaveMetadataContext();
            sourceWave = currentWave;
        }
#endif
    }

    __aicore__ inline void Retire()
    {
        if constexpr (g_coreType == AscendC::AIC) {
            if (!count) return;
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
            // This is real elapsed time inside the next issue interval. Keep
            // the producer's wave and slice on the nested publication itself.
            MegaMoeTrainTimerRestoreTask restore(timer);
            if (timer) {
                timer->SetWave(sourceWave);
                timer->RestoreMetadataContext(source);
            }
#endif
            {
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
                MegaMoeTrainTimerFlagScope fix(timer, true, tag ? 0x82 : 0x83, 0, GetBlockIdx(), count, true);
#endif
                AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(slot ? EVENT_ID7 : EVENT_ID6);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                for (uint32_t i = 0; i < count; ++i) {
                    auto* addr = base + uint64_t(offsets[i]) * INT_CACHELINE;
                    if (tag) AscendC::WriteGmByPassDCache(addr, tag);
                    else AscendC::AtomicAdd(addr, int32_t(1));
                }
                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();
                count = 0;
            }
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
            if (timer) timer->SetWave(currentWave);
#endif
        }
    }
};
}  // namespace MegaMoeImpl
