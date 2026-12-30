// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
// Modified by xixing 2026
// Modified by guofanfeng 2026

// This entry owns post-GMM2 W8A8 inference. Pre-GMM2 W8A8 inference shares
// the training forward binary for bit-exact train-infer unity.
#define MegaMoeSharedBF16 MegaMoeBaseSharedBF16
#define DEEPEP_MEGAMOE_W8A8_CANONICAL_WEIGHTS 1

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#include "basic_api/kernel_basic_intf.h"
#include "kernel_launch.hpp"
#include "mega_moe_quantized_tiling.hpp"
#include "common/mega_moe_constants.hpp"
#if defined(__NPU_DEVICE__)
#include "mega_moe_wave_a8w8.hpp"
#include "stage/mega_moe_shared_w8a8.hpp"
#endif

using namespace AscendC;

__schedmode__(1) __global__
    __mix__(1, 2) void mega_moe_w8a8_inference(GM_ADDR context, GM_ADDR x, GM_ADDR x_scales, GM_ADDR ids,
                                               GM_ADDR p, GM_ADDR w1, GM_ADDR w2, GM_ADDR s1, GM_ADDR s2,
                                               GM_ADDR y, GM_ADDR counts, GM_ADDR workspace, GM_ADDR staging,
                                               MegaMoeTilingData tiling, uint64_t ffts_addr,
                                               MegaMoeImpl::SharedBF16Args shared)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    util_set_ffts_config(ffts_addr);
    constexpr int32_t kDispatchE4M3 = 4;
    MegaMoeImpl::MegaMoeA8W8Wave<bfloat16_t, bfloat16_t, float, fp8_e4m3fn_t, kDispatchE4M3,
                                 MegaMoeImpl::COMBINE_NO_QUANT, false, false> op;
    op.Init(context, x, ids, p, w1, w2, nullptr, s1, s2, x_scales, nullptr, nullptr, nullptr, nullptr,
            y, counts, workspace, &tiling, nullptr);
    op.BindForwardStaging(staging);
    op.ProcessWithSharedExpert(shared);
#endif
}

extern "C" __attribute__((visibility("default"))) void mega_moe_w8a8_inference_do(
    uint32_t block_dim, uint32_t ub_bytes, void* stream, uint8_t* context, uint8_t* x, uint8_t* x_scales,
    uint8_t* ids, uint8_t* p, uint8_t* w1, uint8_t* w2, uint8_t* s1, uint8_t* s2, uint8_t* y, uint8_t* counts,
    uint8_t* workspace, uint8_t* staging, const uint8_t* tiling_host, uint64_t ffts_addr,
    const MegaMoeImpl::SharedBF16Args* shared)
{
    const auto& tiling = *reinterpret_cast<const MegaMoeTilingData*>(tiling_host);
    static_assert(sizeof(MegaMoeTilingData) == 272, "MegaMoE tiling ABI changed");
    mega_moe_w8a8_inference<<<block_dim, ub_bytes, stream>>>(context, x, x_scales, ids, p, w1, w2, s1, s2, y,
                                                             counts, workspace, staging, tiling, ffts_addr, *shared);
}
