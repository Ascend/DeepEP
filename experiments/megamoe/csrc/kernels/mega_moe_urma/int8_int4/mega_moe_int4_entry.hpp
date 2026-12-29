#pragma once

#include "mega_moe_int4_tiling.hpp"
#include "liquid.hpp"
#include "liquid_gmm.hpp"
#include "exchange.hpp"

namespace liquid256 {
// C++ Plan 只提交一次前向。短包、分组读取和独立收发都在当前流上按原顺序提交。
extern "C" void liquid_forward(void* stream, const MegaMoeUrma::Int4Arguments& args)
{
    const auto& ws = args.workspace;
    auto* base = args.base;
    auto* inputScale = args.inputScale;
    auto* ids = args.ids;
    auto* weights = args.weights;
    auto* output = static_cast<bfloat16_t*>(args.output);
    const int rank = args.rank;
    const int bs = args.bs;
    const int capacity = args.capacity;
    const int local = args.local;
    const bool merged = args.merged;
#ifdef DEEPEP_LIQUID_TRACE
    auto* trace = args.trace;
#endif
    const int slots = bs * 8;
    const int capacitySlots = capacity * 8;
    const int width = local == 24 ? 3840 : 4096;
    const int experts = 16 * local;
    auto* codes = static_cast<int8_t*>(args.input);
#if DEEPEP_LIQUID_GROUP_K == 64
    if (local == 24 && slots <= StandaloneSlots(local)) {
        // 浮点输入先在本地压缩。短包随后一次完成输入分发、两层计算和回传规约。
        if (!inputScale) {
            codes = ws.packed;
            inputScale = ws.packedScale;
            liquid_short_input_quant(stream, static_cast<bfloat16_t*>(args.input), args.smooth1, codes, inputScale,
                                     bs, width LIQUID_TRACE_ARG);
        }
        gmm::liquid_short_forward(stream, ws.rx, args.w1, args.params1, ws.groups, ws.dot, args.channels1, ws.rxScale,
                                  ws.expertIds, args.smooth2, ws.activation, ws.activationScale, ws.completion,
                                  base, codes, inputScale, args.stats, ws.index, args.w2, args.params2, args.channels2, ids, weights,
                                  output, rank, slots, capacitySlots LIQUID_TRACE_ARG);
        return;
    }
#endif
    // 分组 GET 直接从对称区取数。其余路径将本地打包的数据作为独立发送任务的输入。
    auto* packed = ws.packed;
    if (merged) {
        packed = reinterpret_cast<int8_t*>(base + 4096 + 16 * experts * sizeof(int32_t) + rank * slots * width);
    }
    if (inputScale) {
        row_quant::liquid_route_pack_int8(stream, ids, ws.inverse, ws.ends, codes, inputScale, packed,
                                          ws.packedScale, experts, slots, width, merged ? base : nullptr, rank,
                                          reinterpret_cast<int32_t*>(weights) LIQUID_TRACE_ARG);
    } else {
        row_quant::liquid_route_pack(stream, ids, ws.inverse, ws.ends, static_cast<bfloat16_t*>(args.input), args.smooth1,
                                     packed, ws.packedScale, experts, slots, width LIQUID_TRACE_ARG);
    }

    const bool gatherInMap = bs <= 8;
    auto* localQ = reinterpret_cast<uint32_t*>(packed);
    auto* rx = reinterpret_cast<uint32_t*>(ws.rx);
    if (!merged) {
        // 先发送本卡数据，再建立回传位置表。小批量在建表时直接取齐输入。
        liquid_send(stream, base, ws.ends, reinterpret_cast<uint8_t*>(packed), reinterpret_cast<uint8_t*>(ws.packedScale),
                    rank, slots, width, local, capacitySlots, false LIQUID_TRACE_ARG);
        liquid_map(stream, base, ws.ends, ws.groups, ws.index, ws.expertIds, args.stats, localQ, ws.packedScale,
                   gatherInMap ? rx : nullptr, gatherInMap ? ws.rxScale : nullptr,
                   rank, slots, width, local, capacitySlots, false LIQUID_TRACE_ARG);
    }

    const bool gatherInMix = slots > StandaloneSlots(local);
    if (gatherInMix || gatherInMap) {
        // 联合加权按固定的 16 位路由编号定位输入比例、激活比例和权重。
        auto* sa = jointMode ? ws.rxScale + maxRoutes : ws.activationScale;
        liquid_gmm_activation(stream, ws.rx, args.w1, args.params1, ws.groups, ws.dot, args.channels1, ws.rxScale,
                              ws.expertIds, args.smooth2, ws.activation, sa, gatherInMap ? ws.completion : args.stats,
                              base, ws.ends, localQ, ws.packedScale, ws.tx, ws.txScale, ws.index,
                              args.w2, args.params2, args.channels2, rank, slots, width, local, capacitySlots, merged LIQUID_TRACE_ARG);
        if (merged) {
            // 计算过程中已经发送的结果可以提前归并，收尾阶段只需补齐剩余行。
            liquid_combine_return(stream, base, ws.dot, args.channels2, sa, ws.expertIds, ws.groups, ws.index,
                                  ws.tx, ws.txScale, ws.inverse, ws.ends, weights, output, ids,
                                  rank, slots, width, local, capacitySlots, true LIQUID_TRACE_ARG);
            return;
        }
        if (gatherInMix) {
            // 大批量独立分发路径在这里完成最后一批结果的量化和发送。
            liquid_return(stream, base, ws.dot, args.channels2, sa, ws.expertIds, ws.groups, ws.index,
                          ws.tx, ws.txScale, rank, slots, width, local, capacitySlots, false LIQUID_TRACE_ARG);
        }
    } else {
        // case4 和 G256 的中小批量先按专家收集输入，再复用同一块点积空间执行两层矩阵乘。
        const int intermediate = local == 24 ? 1280 : 1536;
        liquid_move(stream, base, localQ, ws.packedScale, rx, ws.rxScale, ws.ends, ws.groups, ws.index,
                    rank, slots, width, local, capacitySlots LIQUID_TRACE_ARG);
        liquid_gmm(stream, ws.rx, args.w1, args.params1, ws.groups, ws.dot, local, 2 * intermediate, width LIQUID_TRACE_ARG);
        liquid_static_epilogue(stream, ws.dot, args.channels1, ws.rxScale, ws.expertIds, ws.groups, args.smooth2,
                               ws.activation, ws.activationScale, nullptr, local, intermediate LIQUID_TRACE_ARG);
        liquid_gmm(stream, ws.activation, args.w2, args.params2, ws.groups, ws.dot, local, width, intermediate LIQUID_TRACE_ARG);
        liquid_static_epilogue(stream, ws.dot, args.channels2, ws.activationScale, ws.expertIds, ws.groups, nullptr,
                               ws.tx, ws.txScale, ws.index, local, width LIQUID_TRACE_ARG);
    }
    if (!gatherInMix) {
        // 小批量计算已把量化结果写到发送顺序对应的位置，直接按卡回传。
        liquid_send(stream, base, ws.ends, reinterpret_cast<uint8_t*>(ws.tx), reinterpret_cast<uint8_t*>(ws.txScale),
                    rank, slots, width, local, capacitySlots, true LIQUID_TRACE_ARG);
    }
    // 按原始 TopK 位置加权，依次累加得到 BF16 输出。
    liquid_combine(stream, base, ws.tx, ws.txScale, ws.inverse, ws.ends, weights, output,
                   rank, slots, width, local, capacitySlots LIQUID_TRACE_ARG);
}
}  // namespace liquid256
