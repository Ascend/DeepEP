// Copyright (c) 2026, Lu Lu
#pragma once

// Included in MegaMoeOptimizedImpl with the wave template parameters in scope.
template <TemplateMegaMoeTypeClass>
__aicore__ inline bool MegaMoe<TemplateMegaMoeTypeFunc>::HasStripedProjection() const
{
#if defined(__DAV_C310__)
    const auto* p = params_.projection;
    return routesPrepared_ && Latent::CanStripe(p, commonConfig_.topK) && p->shared &&
           p->latent == commonConfig_.tokenHiddenDim && commonConfig_.sharedExpertNum == 0U;
#else
    return false;
#endif
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::PrepareProjection(const ProjectionArgs& projection)
{
    const bool prefetch = params_.tilingData->topkWeightsPrefetch != 0U;
    // CountEpoch publishes readiness without the post-projection rank barrier.
    // Keep that protocol, ragged inputs and shared-GMM scheduling unchanged.
    const bool direct = projection.input && !computeReplay_ && !sharedExpertNum_ &&
                        !params_.tilingData->variableTokenCounts &&
                        inputMode_ == InputPreparationMode::AllAivRankBarrier;
    routesPrepared_ = Latent::CanOverlapRoutes(direct, CalcSendMaskExpertCapacity(params_.tilingData, blockNum_));
    Latent::PrepareRoutedInput<false>(
        projection, params_, quantProcessConfig_, prefetch, routesPrepared_, [&]() __aicore__ {
            SendAndQuantBuffInit();
            sendMaskScratch_.sendCntAccTensor = quantScratch_.mxTempTensor.template ReinterpretCast<int32_t>();
            const AivJobContext routeJob{blockIdx_, blockNum_};
            timer_.Start(OptimizedAscendTimer::AIV_ROUTE_MASK);
            GatherAndSendExpertCompactRoutesDirect(routeJob, commonConfig_, params_, g_winRankAddr_, sendMaskConfig_,
                                                   sendMaskScratch_);
            timer_.End(OptimizedAscendTimer::AIV_ROUTE_MASK);
        });
}

// Bind the full-width branch only after routed input preparation. The
// original AIV1 schedule can now dispatch while AIC/AIV0 run shared GMM1.
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::PrepareLatentShared()
{
    const auto& p = *params_.projection;
    const auto& mx = p.mx;
    sharedExpertNum_ = mx.experts;
    sharedWeightTensorListAddrs_ = {.weight1 = reinterpret_cast<GM_ADDR>(mx.w1),
                                    .weightScales1 = reinterpret_cast<GM_ADDR>(mx.s1),
                                    .weight2 = reinterpret_cast<GM_ADDR>(mx.w2),
                                    .weightScales2 = reinterpret_cast<GM_ADDR>(mx.s2)};
    gmmExecutionConfig_.isSharedPerExpertWeightTensor = mx.weightList;
    auto& ws = params_.workspaceInfo;
    const uint64_t active = static_cast<uint64_t>(p.rows) * sharedExpertNum_ * mx.intermediate;
    auto scratch = reinterpret_cast<GM_ADDR>(mx.scratch);
    ws.sharedExpertGmm1OutPtr = scratch;
    ws.sharedExpertActivationDataPtr = scratch + 4 * active;
    ws.sharedExpertInputDataPtr = reinterpret_cast<GM_ADDR>(p.quant);
    ws.sharedExpertInputScalePtr = reinterpret_cast<GM_ADDR>(p.quantScale);
    ws.sharedExpertActivationScalePtr = scratch + 5 * active;
    ws.sharedExpertResultPtr = reinterpret_cast<GM_ADDR>(p.shared);

    const uint32_t stride = blockNum_ * INT_CACHELINE * sizeof(int32_t);
    ws.flagTopkValidIndexSyncPtr = reinterpret_cast<GM_ADDR>(mx.flags);
    ws.flagSharedGmm1DonePtr = ws.flagTopkValidIndexSyncPtr + stride;
    ws.flagSharedActivationDonePtr = ws.flagSharedGmm1DonePtr + stride;
    ws.sharedExpertGmm2TileCounterPtr = ws.flagSharedActivationDonePtr + stride;
    if (Latent::CanDispatchEarly(routesPrepared_, sharedExpertNum_))
        inputMode_ = InputPreparationMode::Aiv1RouteOverlap;
    if constexpr (g_coreType == AIV) {
        // Retire the workspace reset before reusing the low UB for H-wide rows.
        PipeBarrier<PIPE_ALL>();
        const uint32_t groups = sharedExpertNum_ * Ops::Base::CeilDiv(p.rows, GMM1_TILE_M);
        auto* flags = reinterpret_cast<__gm__ int32_t*>(mx.flags);
        for (uint32_t i = aivCoreIdx_; i < 3 * blockNum_ + groups; i += blockAivNum_) {
            WriteGmByPassDCache(flags + i * INT_CACHELINE, 0);
        }
    }
}

#if defined(__DAV_C310__)
// The two FIX slots and a single shared-input tile occupy the UB prefix.
// Interleave reduction of the next stripe with each MMAD of the current one.
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::RunStripedProjection()
{
    ProjectReducedStripes<GMM1_TILE_M>(*params_.projection, commonConfig_, params_, tokenUnpermuteScratch_);
}
#endif
