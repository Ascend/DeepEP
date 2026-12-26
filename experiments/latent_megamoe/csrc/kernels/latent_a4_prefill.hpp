#pragma once

#include "quantized/stage/mega_moe_unpermute_fused.hpp"

namespace MegaMoeImpl {
#if defined(__DAV_C310__)
using MegaMoeOptimizedImpl::WeightedUnpermuteVf;
__aicore__ inline bool LatentRagged(const Params&)
{
    return false;
}
#include "latent_unpermute.hpp"
#endif

template <class Wave>
__aicore__ inline void RunLatentA4Shared(Wave& wave, const ProjectionArgs& p, float clamp)
{
    const auto& mx = p.mx;
    MegaMoeTilingData t{};
    t.bs = p.rows;
    t.h = p.hidden;
    t.hiddenDim = 2 * mx.intermediate;
    t.sharedExpertNum = mx.experts;
    t.sharedWeightList = mx.weightList;
    t.groupedMatmulMode = GROUPED_MATMUL_MODE_A8W4;
    t.clampLimit = clamp;
    t.actMode = static_cast<uint8_t>(MegaMoeActMode::SWIGLU);
    t.actSubMode = static_cast<uint8_t>(MegaMoeActSubMode::DEFAULT);
    t.activationAlpha = t.activationBeta = 1.0F;
    const auto saved = GetCtrlSpr<60, 60>();
    SetCtrlSpr<60, 60>(0);
    SharedOnly<fp8_e4m3fn_t> shared;
    shared.InitShared((GM_ADDR)mx.w1, (GM_ADDR)mx.w2, (GM_ADDR)mx.s1, (GM_ADDR)mx.s2, (GM_ADDR)p.shared,
                      (GM_ADDR)mx.scratch, (GM_ADDR)mx.flags + 2U * GetBlockNum() * INT_CACHELINE * sizeof(int32_t), t,
                      (GM_ADDR)p.quant, (GM_ADDR)p.quantScale);
    shared.ProjectGate(wave.EarlyDispatch());
    wave.Process(&shared);
#if defined(__DAV_C310__)
    if (Latent::CanStripe(&p, wave.ProjectionConfig().topK)) {
        TokenUnpermuteScratch scratch{};
        ProjectReducedStripes<256>(p, wave.ProjectionConfig(), wave.ProjectionParams(), scratch);
    } else
#endif
    {
        Latent::Finish(p, wave.ProjectionParams().y2GmAddr);
    }
    SetCtrlSpr<60, 60>(saved);
}
}  // namespace MegaMoeImpl
