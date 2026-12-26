// Copyright (c) 2026, Lu Lu
// Modified by xixing 2026

#pragma once

#include "kernel_operator.h"

namespace MegaMoeImpl {

// One FIX completion credit per AIC/AIV1 pair. AIV0 uses a different
// physical flag bank. Shared writeback uses a separate pair of events.
template <unsigned Full, unsigned Empty>
struct Gmm2AivCompletionChannel {
    static constexpr unsigned MODE = 4U;
    static constexpr unsigned FULL = Full;
    static constexpr unsigned EMPTY = Empty;
    static constexpr unsigned AIV1 = 16U;
    static_assert(FULL != EMPTY && FULL < AIV1 && EMPTY < AIV1);

    __aicore__ static inline void InitConsumer()
    {
        if constexpr (g_coreType == AscendC::AIV) {
            if (AscendC::GetSubBlockIdx() == 1U) AscendC::CrossCoreSetFlag<MODE, PIPE_S>(EMPTY);
        }
    }
    __aicore__ static inline void WaitProducerSlot()
    {
        if constexpr (g_coreType == AscendC::AIC) {
            AscendC::CrossCoreWaitFlag<MODE, PIPE_FIX>(AIV1 | EMPTY);
        }
    }
    __aicore__ static inline void PublishProducerSlot()
    {
        if constexpr (g_coreType == AscendC::AIC) {
            AscendC::CrossCoreSetFlag<MODE, PIPE_FIX>(AIV1 | FULL);
        }
    }
    // Direct GM tiles do not share a staging slot. Only the FULL event
    // needs a credit. Both operations enqueue on FIX after the GM store.
    __aicore__ static inline void PublishTile()
    {
        WaitProducerSlot();
        PublishProducerSlot();
    }

    __aicore__ static inline void PublishCompleted(__gm__ int32_t* issued, int32_t sequence)
    {
        if constexpr (g_coreType == AscendC::AIC) {
            PublishTile();
            // Scalar 只通知本核下一个有效 slice 的写回/事件已提交；它不是数据完成标记。
            AscendC::WriteGmByPassDCache(issued, sequence);
        }
    }
    __aicore__ static inline bool IsIssued(__gm__ int32_t* issued, int32_t sequence)
    {
        return AscendC::ReadGmByPassDCache(issued) >= sequence;
    }
    __aicore__ static inline void WaitConsumer()
    {
        if constexpr (g_coreType == AscendC::AIV) {
            // The priority scheduler checks issued first. Ordered tile consumers wait directly.
            if (AscendC::GetSubBlockIdx() == 1U) AscendC::CrossCoreWaitFlag<MODE, PIPE_S>(FULL);
        }
    }
    __aicore__ static inline void ReleaseConsumer()
    {
        if constexpr (g_coreType == AscendC::AIV) {
            if (AscendC::GetSubBlockIdx() == 1U) AscendC::CrossCoreSetFlag<MODE, PIPE_S>(EMPTY);
        }
    }
    // Ordered GM consumers have matching tile ownership. Release the
    // event immediately: the current tile is not overwritten by the next.
    __aicore__ static inline void ConsumeTile()
    {
        WaitConsumer();
        ReleaseConsumer();
    }

    __aicore__ static inline void DrainProducer(AscendC::TEventID fenceEvent = 0)
    {
        if constexpr (g_coreType == AscendC::AIC) {
            // 退出时回收最后一份 credit；无任务的生产核也消耗配对的初始化 credit。
            WaitProducerSlot();
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(fenceEvent);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(fenceEvent);
        }
    }
};

// Existing token/slice consumers also need a GM submission cursor and
// count all producers before permitting Combine.
struct Gmm2AivCompletion : Gmm2AivCompletionChannel<0U, 1U> {
    __aicore__ static inline void Submit(__gm__ int32_t* submitted, int32_t sequence)
    {
        PublishCompleted(submitted, sequence);
    }

    __aicore__ static inline bool HasPending(__gm__ int32_t* submitted, int32_t completed)
    {
        return AscendC::ReadGmByPassDCache(submitted) > completed;
    }

    __aicore__ static inline void Acknowledge(__gm__ int32_t* sliceReady, int32_t& completed)
    {
        WaitConsumer();
        AscendC::AtomicAdd(sliceReady, int32_t(1));
        ReleaseConsumer();
        ++completed;
    }

    __aicore__ static inline void Drain(AscendC::TEventID fenceEvent)
    {
        DrainProducer(fenceEvent);
    }
};

}  // namespace MegaMoeImpl
