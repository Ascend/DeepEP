// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
#pragma once
#include <cstdint>

#if defined(__NPU_DEVICE__)
#define MEGAMOE_SHARED_POLICY_INLINE __aicore__ inline
#else
#define MEGAMOE_SHARED_POLICY_INLINE inline
#endif

namespace MegaMoeImpl {
// bs is the actual local input size, never receive capacity or a routed slice's M.
constexpr uint32_t SHARED_DECODE_MAX_BS = 256U;
MEGAMOE_SHARED_POLICY_INLINE constexpr bool UseDecodeInputReady(bool isA8W4, uint32_t bs)
{
    return isA8W4 && bs <= SHARED_DECODE_MAX_BS;
}
struct SharedExpertPolicy {
    bool decode;
    bool routeAiv1Only;
    uint32_t gmm1TileN;
    uint32_t gmm2TileN;
};
MEGAMOE_SHARED_POLICY_INLINE constexpr SharedExpertPolicy SelectSharedExpertPolicy(bool isA8W4, uint32_t sharedExperts,
                                                                                   uint32_t bs)
{
    const bool shared = isA8W4 && sharedExperts > 0U;
    const bool decode = shared && bs <= SHARED_DECODE_MAX_BS;
    return {decode, shared && !decode, decode ? 192U : 256U, decode ? 224U : 256U};
}
}  // namespace MegaMoeImpl

namespace MegaMoeOptimizedImpl {
using MegaMoeImpl::SHARED_DECODE_MAX_BS;
MEGAMOE_SHARED_POLICY_INLINE constexpr bool UsesCountEpochInputReady(bool isA8W4, uint32_t bs)
{
    return MegaMoeImpl::UseDecodeInputReady(isA8W4, bs);
}

// 输入协议与路由分工只有这三种有效组合；不是随执行进度变化的 ready 状态。
enum class InputPreparationMode {
    CountEpoch,  // 双 AIV 先准备输入/路由；由逐槽 count/epoch 到达检查代替输入跨卡握手。
    AllAivRankBarrier,  // 双 AIV 先准备输入/路由，再做输入跨卡握手。
    Aiv1RouteOverlap,   // 路由延后交给 AIV1，与 AIC/AIV0 的共享专家 GMM1 重叠。
};

MEGAMOE_SHARED_POLICY_INLINE constexpr InputPreparationMode SelectInputPreparationMode(bool isA8W4,
                                                                                       uint32_t sharedExperts,
                                                                                       uint32_t protocolBs)
{
    // protocolBs 是全卡一致的协议上界：跨越 decode 阈值的 ragged 调用也会选同一握手，
    // 共享GEMM分块仍可各卡独立。
    if (UsesCountEpochInputReady(isA8W4, protocolBs)) {
        return InputPreparationMode::CountEpoch;
    }
    return isA8W4 && sharedExperts > 0U ? InputPreparationMode::Aiv1RouteOverlap
                                        : InputPreparationMode::AllAivRankBarrier;
}

// 共享专家的 GEMM 分块策略；不再混入路由执行核/同步协议。
struct SharedExpertPolicy {
    bool useSmallBatchTiles;
    uint32_t gmm1TileN;
    uint32_t gmm2TileN;
};
MEGAMOE_SHARED_POLICY_INLINE constexpr SharedExpertPolicy SelectSharedExpertPolicy(bool isA8W4, uint32_t sharedExperts,
                                                                                   uint32_t bs)
{
    const auto tiles = MegaMoeImpl::SelectSharedExpertPolicy(isA8W4, sharedExperts, bs);
    return {tiles.decode, tiles.gmm1TileN, tiles.gmm2TileN};
}
}  // namespace MegaMoeOptimizedImpl
#undef MEGAMOE_SHARED_POLICY_INLINE
