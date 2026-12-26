// Full-width shared FFN for callers whose routed input has a different width.
#pragma once

namespace MegaMoeImpl {
template <typename W>
class SharedOnly : public MegaMoe<bfloat16_t, bfloat16_t, float, fp4x2_e2m1_t, 4, COMBINE_NO_QUANT, false, W> {
public:
    __aicore__ inline void InitShared(GM_ADDR w1, GM_ADDR w2, GM_ADDR s1, GM_ADDR s2, GM_ADDR y, GM_ADDR scratch,
                                      GM_ADDR flags, MegaMoeTilingData& t, GM_ADDR q = nullptr, GM_ADDR sf = nullptr)
    {
        this->timer_.Init(nullptr);
        this->sharedExpertNum_ = t.sharedExpertNum;
        this->params_.tilingData = &t;
        this->sharedWeightTensorListAddrs_ = {.weight1 = w1, .weightScales1 = s1, .weight2 = w2, .weightScales2 = s2};
        this->commonConfig_ = {.sharedExpertNum = t.sharedExpertNum,
                               .tokenNum = t.bs,
                               .tokenHiddenDim = t.h,
                               .gmm1OutputDim = t.hiddenDim};
        this->gmmExecutionConfig_ = {.blockJob = {.jobIndex = this->blockIdx_, .totalJobs = this->blockNum_},
                                     .groupedMatmulMode = t.groupedMatmulMode,
                                     .isSharedPerExpertWeightTensor = t.sharedWeightList};
        const uint64_t input = static_cast<uint64_t>(t.bs) * t.h;
        const uint64_t active = static_cast<uint64_t>(t.bs) * t.sharedExpertNum * (t.hiddenDim / 2);
        auto& ws = this->params_.workspaceInfo;
        ws.sharedExpertGmm1OutPtr = scratch;
        ws.sharedExpertActivationDataPtr = scratch + 4 * active;
        ws.sharedExpertInputDataPtr = q ? q : scratch + 5 * active;
        ws.sharedExpertInputScalePtr = sf ? sf : scratch + 5 * active + input;
        ws.sharedExpertActivationScalePtr =
            q ? scratch + 5 * active : ws.sharedExpertInputScalePtr + ((input / 32 + 511) / 512) * 512;
        ws.sharedExpertResultPtr = y;
        ws.flagSharedGmm1DonePtr = flags;
        ws.sharedExpertGmm2TileCounterPtr = flags + this->blockNum_ * INT_CACHELINE * sizeof(int32_t);
    }

    __aicore__ inline void ProjectGate(bool earlyDispatch = false)
    {
        int32_t seq = 0;
        this->ProcessSharedExpertGmm1(seq);
        PipeBarrier<PIPE_ALL>();
        if (!earlyDispatch) {
            SyncAll<false>();
        } else if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 0U) {
                // Shared activation consumes tiles from every cube. The
                // projection producers publish only after FIX has retired.
                WaitForAllCoreFlags(this->params_.workspaceInfo.flagSharedGmm1DonePtr, this->blockNum_);
            }
        }
    }

    // ProjectGate has joined all gate producers before AIV0 can overwrite
    // its paired slot. A late gate reader accepts both phases (>= 1).
    template <bool Publish = false>
    __aicore__ inline void Activate()
    {
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 0U) {
                this->ProcessSharedExpertActivation();
                if constexpr (Publish) {
                    auto* flags = reinterpret_cast<__gm__ int32_t*>(this->params_.workspaceInfo.flagSharedGmm1DonePtr);
                    MegaMoeTail::PublishActivation(flags + this->blockIdx_ * INT_CACHELINE,
                                                   MegaMoeTail::kActivationAfterGate);
                } else {
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }

    __aicore__ inline void RunTail()
    {
        MegaMoeTail::Run(
            [&]() __aicore__ {
                WaitForAllCoreFlags(this->params_.workspaceInfo.flagSharedGmm1DonePtr, this->blockNum_,
                                    MegaMoeTail::kActivationAfterGate);
            },
            [&]() __aicore__ { this->ProcessSharedExpertGmm2(); });
    }

    __aicore__ inline void Gate()
    {
        ProjectGate();
        Activate();
        PipeBarrier<PIPE_ALL>();
        SyncAll<false>();
    }

    __aicore__ inline void Down()
    {
        if (g_coreType == AIC || GetSubBlockIdx() == 0U) {
            this->ProcessSharedExpertGmm2();
        }
    }
};
}  // namespace MegaMoeImpl
