#pragma once

#include "kernels/mega_moe_urma/mega_moe_int4_tiling.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_int4_gmm.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_int4_reduce.hpp"
#if DEEPEP_LIQUID_GROUP_K == 64
#include "kernels/mega_moe_urma/stage/mega_moe_int4_short_gmm.hpp"
#endif

namespace MegaMoeInt4Entry {
using namespace liquid256;

// 每个 DeepJIT 目标只实例化一个阶段。整条流水使用相同的参数布局，按阶段选取所需地址。
enum class Stage {
    LiquidQuantRow, LiquidRouteShortPeerFold, LiquidRoutePack, LiquidSend, LiquidMap, LiquidMove,
    LiquidGmm, LiquidProjection, LiquidShortMix, LiquidGmmActivation, LiquidReturn, LiquidCombineReturn, LiquidCombine
};

template <Stage stage, int variant>
__aicore__ inline void Run(const MegaMoeUrma::Int4Arguments& a)
{
    const auto& ws = a.workspace;
    const int width = a.local == 24 ? 3840 : 4096;
    const int intermediate = a.local == 24 ? 1280 : 1536;
    const Wire w{a.rank, a.bs * 8, width, a.local, a.capacity * 8, a.merged, a.splitReads};
    auto* output = static_cast<__gm__ bfloat16_t*>(a.output);
    auto* packed = ws.packed;
    if (a.merged) {
        // 融合路径直接把量化行排入对称区，远端按专家读取，省去中间复制。
        packed = reinterpret_cast<__gm__ int8_t*>(a.base + w.Inbox() + a.rank * w.slots * width);
    }
    auto* localQ = reinterpret_cast<__gm__ uint32_t*>(packed);
    auto* rx = reinterpret_cast<__gm__ uint32_t*>(ws.rx);
    auto* activationScale = jointMode ? ws.rxScale + maxRoutes : ws.activationScale;
#ifdef DEEPEP_LIQUID_TRACE
    auto* trace = a.trace;
#endif
#if DEEPEP_LIQUID_GROUP_K == 64
    if constexpr (stage == Stage::LiquidQuantRow) {
        // 浮点短包先量化输入，直接传入 INT8 时省去此阶段。
        LiquidQuantRow<3840, true>(static_cast<__gm__ bfloat16_t*>(a.input), a.smooth1, packed,
                                   ws.packedScale, a.bs LIQUID_TRACE_ARG);
    } else if constexpr (stage == Stage::LiquidRouteShortPeerFold) {
        // 按真实行数编译短包，分发、两层计算、卡内加权和跨卡归并在一个任务中执行。
        auto* input = a.inputScale ? static_cast<__gm__ int8_t*>(a.input) : packed;
        auto* scale = a.inputScale ? a.inputScale : ws.packedScale;
        gmm::LiquidRouteShortPeerFold<variant>(ws.rx, a.w1, a.params1, ws.groups, ws.dot, a.channels1, ws.rxScale,
            ws.expertIds, a.smooth2, ws.activation, ws.activationScale, ws.completion, a.base, input, scale,
            a.stats, ws.index, a.w2, a.params2, a.channels2, a.ids, a.weights, output, w LIQUID_TRACE_ARG);
    } else
#endif
    if constexpr (stage == Stage::LiquidRoutePack) {
        // 两种输入共用路由和打包逻辑，浮点输入同时完成平滑与量化。
        if constexpr (variant == 1) {
            row_quant::LiquidRoutePack<int8_t>(a.ids, ws.inverse, ws.ends, static_cast<__gm__ int8_t*>(a.input),
                a.inputScale, packed, ws.packedScale, w.Experts(), w.slots, width, a.merged ? a.base : nullptr,
                a.rank, reinterpret_cast<__gm__ int32_t*>(a.weights) LIQUID_TRACE_ARG);
        } else {
            row_quant::LiquidRoutePack<bfloat16_t>(a.ids, ws.inverse, ws.ends, static_cast<__gm__ bfloat16_t*>(a.input),
                a.smooth1, packed, ws.packedScale, w.Experts(), w.slots, width, nullptr, 0, nullptr LIQUID_TRACE_ARG);
        }
    } else if constexpr (stage == Stage::LiquidSend) {
        // 独立发送阶段第一次发输入，第二次发专家输出。
        auto* codes = variant ? ws.tx : packed;
        auto* scales = variant ? ws.txScale : ws.packedScale;
        LiquidSend(a.base, ws.ends, reinterpret_cast<__gm__ uint8_t*>(codes),
                   reinterpret_cast<__gm__ uint8_t*>(scales), w, variant LIQUID_TRACE_ARG);
    } else if constexpr (stage == Stage::LiquidMap) {
        // 最小的分批路径在建表时直接收齐输入，其余路径按表分段搬运。
        LiquidMap(a.base, ws.ends, ws.groups, ws.index, ws.expertIds, a.stats, localQ, ws.packedScale,
                  a.bs <= 8 ? rx : nullptr, a.bs <= 8 ? ws.rxScale : nullptr, w LIQUID_TRACE_ARG);
    } else if constexpr (stage == Stage::LiquidMove) {
        LiquidMove(a.base, localQ, ws.packedScale, rx, ws.rxScale, ws.ends, ws.groups, ws.index, w LIQUID_TRACE_ARG);
    } else if constexpr (stage == Stage::LiquidGmm) {
        // 独立矩阵乘按层选择输入、压缩权重和分组参数。
        constexpr bool up = variant == 1;
        auto* x = up ? ws.rx : ws.activation;
        auto* weight = up ? a.w1 : a.w2;
        auto* params = up ? a.params1 : a.params2;
        const int n = up ? 2 * intermediate : width;
        const int k = up ? width : intermediate;
        if (a.local == 24) {
            gmm::LiquidGmm<3>(x, weight, params, ws.groups, ws.dot, a.local, n, k LIQUID_TRACE_ARG);
        } else {
            gmm::LiquidGmm<4>(x, weight, params, ws.groups, ws.dot, a.local, n, k LIQUID_TRACE_ARG);
        }
    } else if constexpr (stage == Stage::LiquidProjection) {
        // 第一层后处理负责激活和中间量化，第二层后处理将结果写入回传位置。
        if constexpr (variant == 1) {
            row_quant::LiquidProjection<Activation>(ws.dot, a.channels1, ws.rxScale, ws.expertIds, ws.groups,
                a.smooth2, ws.activation, ws.activationScale, nullptr, a.local, intermediate LIQUID_TRACE_ARG);
        } else {
            row_quant::LiquidProjection<Return>(ws.dot, a.channels2, ws.activationScale, ws.expertIds, ws.groups,
                nullptr, ws.tx, ws.txScale, ws.index, a.local, width LIQUID_TRACE_ARG);
        }
    } else if constexpr (stage == Stage::LiquidShortMix) {
        // 建表时已取齐输入，两层计算和回传量化直接使用同一组核。
        gmm::LiquidShortMix<variant == 24 ? 3840 : 4096, variant == 24 ? 1280 : 1536, variant == 24 ? 3 : 4>(
            ws.rx, a.w1, a.params1, ws.groups, ws.dot, a.channels1, ws.rxScale, ws.expertIds, a.smooth2,
            ws.activation, ws.activationScale, ws.completion, a.w2, a.params2, a.channels2,
            ws.tx, ws.txScale, ws.index, a.local LIQUID_TRACE_ARG);
    } else if constexpr (stage == Stage::LiquidGmmActivation) {
        // 分批预取后续专家的输入，穿插执行两层矩阵乘、激活和提前回传。
        gmm::LiquidGmmActivation<variant>(ws.rx, a.w1, a.params1, ws.groups, ws.dot, a.channels1, ws.rxScale,
            ws.expertIds, a.smooth2, ws.activation, activationScale, a.base, ws.ends, localQ, ws.packedScale,
            ws.tx, ws.txScale, ws.index, a.w2, a.params2, a.channels2, a.stats, w LIQUID_TRACE_ARG);
    } else if constexpr (stage == Stage::LiquidReturn) {
        LiquidReturn(a.base, ws.dot, a.channels2, activationScale, ws.expertIds, ws.groups, ws.index,
                     ws.tx, ws.txScale, w LIQUID_TRACE_ARG);
    } else if constexpr (stage == Stage::LiquidCombineReturn) {
        // 一边发出剩余行，一边合并本卡已经收到的结果。
        LiquidCombineReturn(a.base, ws.dot, a.channels2, activationScale, ws.expertIds, ws.groups, ws.index,
                            ws.tx, ws.txScale, ws.inverse, ws.ends, a.weights, output, a.ids, w LIQUID_TRACE_ARG);
    } else if constexpr (stage == Stage::LiquidCombine) {
        LiquidCombine(a.base, ws.tx, ws.txScale, ws.inverse, ws.ends, a.weights, output, w LIQUID_TRACE_ARG);
    }
}
}  // namespace MegaMoeInt4Entry
