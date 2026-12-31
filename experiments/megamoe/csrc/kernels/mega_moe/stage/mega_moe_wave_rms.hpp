#pragma once
#include "../common/mega_moe_utils_quant.hpp"

namespace MegaMoeOptimizedImpl {
using namespace AscendC;

__simd_vf__ inline void RowSquareMean(__ubuf__ float* data, __ubuf__ float* value, uint32_t width, float epsilon)
{
    using namespace AscendC::Reg;
    auto all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> x, columns, total;
    Duplicate(columns, 0.0F, all);
    for (uint32_t offset = 0; offset < width; offset += 64U) {
        AscendC::Reg::DataCopy(x, data + offset);
        AscendC::Reg::Mul(x, x, x, all);
        AscendC::Reg::Add(columns, columns, x, all);
    }
    AscendC::Reg::ReduceSum(total, columns, all);
    AscendC::Reg::Muls(total, total, 1.0F / width, all);
    AscendC::Reg::Adds(total, total, epsilon, all);
    AscendC::Reg::DataCopy(value, total, all);
}

// Reuse the unpermute allocation only after its final store. Each AIV
// reads back its own rows in the same kernel, preserving BF16 rounding.
#if DEEPEP_MEGAMOE_WAVE_28
__aicore__ inline void FinishWaveRms(const AivJobContext& job, const MoeStageCommonConfig& common, const Params& params)
#else
__aicore__ inline void FinishWaveRms(const TokenUnpermuteConfig& config, const MoeStageCommonConfig& common,
                                     const Params& params)
#endif
{
    const auto& t = *params.tilingData;
    if (!t.rmsWeight) return;
#if DEEPEP_MEGAMOE_WAVE_28
    const auto range = TilingByJobContext(common.tokenNum, job.jobIndex, job.totalJobs, 1U);
#else
    const auto range = TilingByJobContext(common.tokenNum, config.job.jobIndex, config.job.totalJobs, 1U);
#endif
    if (!range.count) return;
    PipeBarrier<PIPE_ALL>();
    const uint32_t h = common.tokenHiddenDim;
    GlobalTensor<bfloat16_t> y;
    GlobalTensor<float> gamma;
    y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.y2GmAddr));
    gamma.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(t.rmsWeight));
    LocalTensor<float> weight(TPosition::VECCALC, 0U, h);
    LocalTensor<float> wide(TPosition::VECCALC, h * 4U, h);
    LocalTensor<float> sum(TPosition::VECCALC, h * 8U, 64U);
    LocalTensor<float> root(TPosition::VECCALC, h * 8U + 256U, 64U);
    LocalTensor<bfloat16_t> row(TPosition::VECCALC, h * 8U + 512U, h);
    DataCopy(weight, gamma, h);
    for (uint32_t i = 0; i < range.count; ++i) {
        const uint32_t start = (range.start + i) * h;
        DataCopy(row, y[start], h);
        SyncFuncStatic<HardEvent::MTE2_V, SYNC_EVENT_ID0>();
        Cast(wide, row, RoundMode::CAST_NONE, h);
        PipeBarrier<PIPE_V>();
        asc_vf_call<RowSquareMean>(reinterpret_cast<__ubuf__ float*>(wide.GetPhyAddr()),
                                   reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()), h, t.rmsEps);
        PipeBarrier<PIPE_V>();
        Sqrt(root, sum, 1U);
        SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID0>();
        const float factor = 1.0F / root.GetValue(0);
        Muls(wide, wide, factor, h);
        PipeBarrier<PIPE_V>();
        Mul(wide, wide, weight, h);
        PipeBarrier<PIPE_V>();
        Cast(row, wide, RoundMode::CAST_RINT, h);
        SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID0>();
        DataCopy(y[start], row, h);
        SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID0>();
    }
    PipeBarrier<PIPE_ALL>();
}
}  // namespace MegaMoeOptimizedImpl
