#pragma once

#include "kernels/mega_moe_urma/common/mega_moe_int4_transport.hpp"

// DeepJIT 每次只编译一个入口，只加载该阶段实际依赖的设备实现。
#if defined(DEEPEP_INT4_LiquidQuantRow)
#include "kernels/mega_moe_urma/stage/mega_moe_int4_input_quant.hpp"
#elif defined(DEEPEP_INT4_LiquidRouteShortPeerFold) || defined(DEEPEP_INT4_LiquidShortMix)
#include "kernels/mega_moe_urma/stage/mega_moe_int4_short_gmm.hpp"
#elif defined(DEEPEP_INT4_LiquidRoutePack)
#include "kernels/mega_moe_urma/stage/mega_moe_int4_pack.hpp"
#elif defined(DEEPEP_INT4_LiquidSend)
#include "kernels/mega_moe_urma/stage/mega_moe_int4_dispatch.hpp"
#elif defined(DEEPEP_INT4_LiquidMap) || defined(DEEPEP_INT4_LiquidMove)
#include "kernels/mega_moe_urma/stage/mega_moe_int4_reorder.hpp"
#elif defined(DEEPEP_INT4_LiquidGmm)
#include "kernels/mega_moe_urma/catlass_gmm/mega_moe_int4_grouped_matmul.hpp"
#elif defined(DEEPEP_INT4_LiquidProjection)
#include "kernels/mega_moe_urma/epilogue/block_epilogue_activation_int4.hpp"
#elif defined(DEEPEP_INT4_LiquidGmmActivation)
#include "kernels/mega_moe_urma/stage/mega_moe_int4_gmm.hpp"
#elif defined(DEEPEP_INT4_LiquidReturn)
#include "kernels/mega_moe_urma/stage/mega_moe_int4_return.hpp"
#elif defined(DEEPEP_INT4_LiquidCombineReturn) || defined(DEEPEP_INT4_LiquidCombine)
#include "kernels/mega_moe_urma/stage/mega_moe_int4_reduce.hpp"
#else
#error "Missing INT4 stage"
#endif

namespace MegaMoeInt4Entry {
using namespace MegaMoeInt4;

template <int variant>
__aicore__ inline void Run(const MegaMoeUrma::Int4Arguments& a)
{
    const auto& ws = a.workspace;
    const bool case3 = a.local == case3Local;
    const int width = case3 ? case3Width : MegaMoeUrma::kInt4Case4.hidden;
    const int intermediate = case3 ? MegaMoeUrma::kInt4Case3.intermediate : MegaMoeUrma::kInt4Case4.intermediate;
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
#if defined(DEEPEP_INT4_LiquidQuantRow)
    // 浮点短包先量化输入，直接传入 INT8 时省去此阶段。
    LiquidQuantRow<case3Width, true>(static_cast<__gm__ bfloat16_t*>(a.input), a.smooth1, packed,
                               ws.packedScale, a.bs LIQUID_TRACE_ARG);
#elif defined(DEEPEP_INT4_LiquidRouteShortPeerFold)
    // 按真实行数编译短包，分发、两层计算、卡内加权和跨卡归并在一个任务中执行。
    auto* input = a.inputScale ? static_cast<__gm__ int8_t*>(a.input) : packed;
    auto* scale = a.inputScale ? a.inputScale : ws.packedScale;
    gmm::LiquidRouteShortPeerFold<variant>(ws.rx, a.w1, a.params1, ws.groups, ws.dot, a.channels1, ws.rxScale,
        ws.expertIds, a.smooth2, ws.activation, ws.activationScale, ws.completion, a.base, input, scale,
        a.stats, ws.index, a.w2, a.params2, a.channels2, a.ids, a.weights, output, w LIQUID_TRACE_ARG);
#elif defined(DEEPEP_INT4_LiquidRoutePack)
    // 两种输入共用路由和打包逻辑，浮点输入同时完成平滑与量化。
    if constexpr (variant == 1) {
        row_quant::LiquidRoutePack<int8_t>(a.ids, ws.inverse, ws.ends, static_cast<__gm__ int8_t*>(a.input),
            a.inputScale, packed, ws.packedScale, w.Experts(), w.slots, width, a.merged ? a.base : nullptr,
            a.rank, reinterpret_cast<__gm__ int32_t*>(a.weights) LIQUID_TRACE_ARG);
    } else {
        row_quant::LiquidRoutePack<bfloat16_t>(a.ids, ws.inverse, ws.ends, static_cast<__gm__ bfloat16_t*>(a.input),
            a.smooth1, packed, ws.packedScale, w.Experts(), w.slots, width, nullptr, 0, nullptr LIQUID_TRACE_ARG);
    }
#elif defined(DEEPEP_INT4_LiquidSend)
    // 独立发送阶段第一次发输入，第二次发专家输出。
    auto* codes = variant ? ws.tx : packed;
    auto* scales = variant ? ws.txScale : ws.packedScale;
    LiquidSend(a.base, ws.ends, reinterpret_cast<__gm__ uint8_t*>(codes),
               reinterpret_cast<__gm__ uint8_t*>(scales), w, variant LIQUID_TRACE_ARG);
#elif defined(DEEPEP_INT4_LiquidMap)
    // 最小的分批路径在建表时直接收齐输入，其余路径按表分段搬运。
    LiquidMap(a.base, ws.ends, ws.groups, ws.index, ws.expertIds, a.stats, localQ, ws.packedScale,
              a.bs <= 8 ? rx : nullptr, a.bs <= 8 ? ws.rxScale : nullptr, w LIQUID_TRACE_ARG);
#elif defined(DEEPEP_INT4_LiquidMove)
    LiquidMove(a.base, localQ, ws.packedScale, rx, ws.rxScale, ws.ends, ws.groups, ws.index, w LIQUID_TRACE_ARG);
#elif defined(DEEPEP_INT4_LiquidGmm)
    // 独立矩阵乘按层选择输入、压缩权重和分组参数。
    constexpr bool up = variant == 1;
    auto* x = up ? ws.rx : ws.activation;
    auto* weight = up ? a.w1 : a.w2;
    auto* params = up ? a.params1 : a.params2;
    const int n = up ? 2 * intermediate : width;
    const int k = up ? width : intermediate;
    if (a.local == case3Local) {
        gmm::LiquidGmm<3>(x, weight, params, ws.groups, ws.dot, a.local, n, k LIQUID_TRACE_ARG);
    } else {
        gmm::LiquidGmm<4>(x, weight, params, ws.groups, ws.dot, a.local, n, k LIQUID_TRACE_ARG);
    }
#elif defined(DEEPEP_INT4_LiquidProjection)
    // 第一层后处理负责激活和中间量化，第二层后处理将结果写入回传位置。
    if constexpr (variant == 1) {
        row_quant::LiquidProjection<Activation>(ws.dot, a.channels1, ws.rxScale, ws.expertIds, ws.groups,
            a.smooth2, ws.activation, ws.activationScale, nullptr, a.local, intermediate LIQUID_TRACE_ARG);
    } else {
        row_quant::LiquidProjection<Return>(ws.dot, a.channels2, ws.activationScale, ws.expertIds, ws.groups,
            nullptr, ws.tx, ws.txScale, ws.index, a.local, width LIQUID_TRACE_ARG);
    }
#elif defined(DEEPEP_INT4_LiquidShortMix)
    // 建表时已取齐输入，两层计算和回传量化直接使用同一组核。
    constexpr auto shape = MegaMoeUrma::Int4Model(variant);
    gmm::LiquidShortMix<shape.hidden, shape.intermediate, variant == case3Local ? 3 : 4>(
        ws.rx, a.w1, a.params1, ws.groups, ws.dot, a.channels1, ws.rxScale, ws.expertIds, a.smooth2,
        ws.activation, ws.activationScale, ws.completion, a.w2, a.params2, a.channels2,
        ws.tx, ws.txScale, ws.index, a.local LIQUID_TRACE_ARG);
#elif defined(DEEPEP_INT4_LiquidGmmActivation)
    // 分批预取后续专家的输入，穿插执行两层矩阵乘、激活和提前回传。
    gmm::LiquidGmmActivation<variant>(ws.rx, a.w1, a.params1, ws.groups, ws.dot, a.channels1, ws.rxScale,
        ws.expertIds, a.smooth2, ws.activation, activationScale, a.base, ws.ends, localQ, ws.packedScale,
        ws.tx, ws.txScale, ws.index, a.w2, a.params2, a.channels2, a.stats, w LIQUID_TRACE_ARG);
#elif defined(DEEPEP_INT4_LiquidReturn)
    LiquidReturn(a.base, ws.dot, a.channels2, activationScale, ws.expertIds, ws.groups, ws.index,
                 ws.tx, ws.txScale, w LIQUID_TRACE_ARG);
#elif defined(DEEPEP_INT4_LiquidCombineReturn)
    // 一边发出剩余行，一边合并本卡已经收到的结果。
    LiquidCombineReturn(a.base, ws.dot, a.channels2, activationScale, ws.expertIds, ws.groups, ws.index,
                        ws.tx, ws.txScale, ws.inverse, ws.ends, a.weights, output, a.ids, w LIQUID_TRACE_ARG);
#elif defined(DEEPEP_INT4_LiquidCombine)
    LiquidCombine(a.base, ws.tx, ws.txScale, ws.inverse, ws.ends, a.weights, output, w LIQUID_TRACE_ARG);
#endif
}
}  // namespace MegaMoeInt4Entry
