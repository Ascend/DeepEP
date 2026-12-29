// Full-width shared FFN for callers whose routed input has a different width.
#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "kernel_launch.hpp"
#include "mega_moe_quantized_tiling.hpp"
#include "common/mega_moe_constants.hpp"
#if defined(__NPU_DEVICE__)
#include "common/shared_input_mx.hpp"
#include "mega_moe_wave_a8w8.hpp"
#include "mega_moe_wave_a8w4.hpp"
#endif

using namespace AscendC;

#if defined(__NPU_DEVICE__)
#include "common/shared_ffn_stages.hpp"
#endif

template <bool Fp8>
__schedmode__(1) __global__
    __mix__(1, 2) void mega_moe_shared_only(GM_ADDR x, GM_ADDR w1, GM_ADDR w2, GM_ADDR s1, GM_ADDR s2, GM_ADDR y,
                                            GM_ADDR scratch, GM_ADDR flags, MegaMoeTilingData t, uint64_t ffts)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    util_set_ffts_config(ffts);
    MegaMoeImpl::SharedOnly<std::conditional_t<Fp8, fp8_e4m3fn_t, fp4x2_e2m1_t>> op;
    const auto overflow = GetCtrlSpr<60, 60>();
    SetCtrlSpr<60, 60>(0);
    op.InitShared(w1, w2, s1, s2, y, scratch, flags, t);
    if constexpr (g_coreType == AIV) {
        const uint64_t active = static_cast<uint64_t>(t.bs) * t.sharedExpertNum * (t.hiddenDim / 2);
        auto q = scratch + 5 * active;
        MegaMoeImpl::QuantSharedRows(x, q, q + static_cast<uint64_t>(t.bs) * t.h, t.bs, t.h);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
    op.Gate();
    op.Down();
    SetCtrlSpr<60, 60>(overflow);
#endif
}

extern "C" __attribute__((visibility("default"))) void launch_mega_moe_shared_only(
    uint32_t blocks, uint32_t ub, void* stream, uint64_t ffts, uint8_t* x, uint8_t* w1, uint8_t* w2, uint8_t* s1,
    uint8_t* s2, uint8_t* y, uint8_t* scratch, uint8_t* flags, uint32_t bs, uint32_t h, uint32_t intermediate,
    uint32_t experts, bool fp8, bool list, float clamp)
{
    MegaMoeTilingData t{};
    t.bs = bs;
    t.h = h;
    t.hiddenDim = 2 * intermediate;
    t.sharedExpertNum = experts;
    t.sharedWeightList = list;
    t.groupedMatmulMode = MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4;
    t.clampLimit = clamp;
    t.actMode = static_cast<uint8_t>(MegaMoeImpl::MegaMoeActMode::SWIGLU);
    t.actSubMode = static_cast<uint8_t>(MegaMoeImpl::MegaMoeActSubMode::DEFAULT);
    t.activationAlpha = t.activationBeta = 1.0F;
    if (fp8) {
        mega_moe_shared_only<true><<<blocks, ub, stream>>>(x, w1, w2, s1, s2, y, scratch, flags, t, ffts);
    } else {
        mega_moe_shared_only<false><<<blocks, ub, stream>>>(x, w1, w2, s1, s2, y, scratch, flags, t, ffts);
    }
}
