// Copyright (c) 2026, Lu Lu
#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_GMM2_AIV_COMPLETION_HPP
#define DEEPEP_OPTIMIZED_MEGA_MOE_GMM2_AIV_COMPLETION_HPP
#include "../../common/gmm2_aiv_completion.hpp"
#include "../catlass_gmm/a8w4_k_plan.hpp"

namespace MegaMoeOptimizedImpl {
template <unsigned Full, unsigned Empty>
using Gmm2AivCompletionChannel = MegaMoeImpl::Gmm2AivCompletionChannel<Full, Empty>;
using Gmm2AivCompletion = MegaMoeImpl::Gmm2AivCompletionChannel<0U, 1U>;
using SharedGmm2AivCompletion = MegaMoeImpl::Gmm2AivCompletionChannel<2U, 3U>;
static_assert(Gmm2AivCompletion::EMPTY < SharedGmm2AivCompletion::FULL);
static_assert(SharedGmm2AivCompletion::EMPTY < GmmKernel::A8W4BufferPlan::BFull);
// The native FP4 wave has no concurrent shared GMM2. Alternate the two
// FIX event pairs across all experts, without restarting at a wave boundary.
struct A4Gmm2Completion {
    using First = Gmm2AivCompletionChannel<0U, 1U>;
    using Second = Gmm2AivCompletionChannel<2U, 3U>;
    __aicore__ static inline void Init()
    {
        First::InitConsumer();
        Second::InitConsumer();
    }
    __aicore__ static inline void Publish(int32_t index)
    {
        if ((index & 1) == 0) {
            First::WaitProducerSlot();
            First::PublishProducerSlot();
        } else {
            Second::WaitProducerSlot();
            Second::PublishProducerSlot();
        }
    }
    __aicore__ static inline void Consume(int32_t index)
    {
        // Credits protect only the event. Each GM slice has its own storage.
        if ((index & 1) == 0) {
            First::WaitConsumer();
            First::ReleaseConsumer();
        } else {
            Second::WaitConsumer();
            Second::ReleaseConsumer();
        }
    }
    __aicore__ static inline void Drain()
    {
        First::DrainProducer();
        Second::DrainProducer();
    }
};
}  // namespace MegaMoeOptimizedImpl
#endif
