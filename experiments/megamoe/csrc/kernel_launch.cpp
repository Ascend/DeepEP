// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#include "kernel_launch.hpp"
#include "jit/mega_moe_jit.hpp"
#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"
#include "kernels/mega_moe_urma/mega_moe_int4_tiling.hpp"
#include <stdexcept>

namespace deepep::megamoe {
// 根据真实批量和路由协议安排分发、两层计算、回传和归并，所有任务使用同一条流。
void launch_int4(void* stream, const MegaMoeUrma::Int4Arguments& args,
                 int fixpipe, int trace_stages)
{
    constexpr uint32_t cube = MegaMoeUrma::kAic;
    constexpr uint32_t vector = MegaMoeUrma::kLocalWorkers;
    constexpr uint32_t peers = MegaMoeUrma::kCommunicationWorkers;
    const bool quantized = args.inputScale != nullptr;
    std::vector<Int4Stage> tasks;
    if (args.local == MegaMoeUrma::kInt4Case3.local && args.bs <= MegaMoeUrma::kInt4Case3.standalone) {
        // 短包只需一个混合核任务。浮点输入额外提交一次逐行量化。
        if (!quantized) tasks.push_back({"LiquidQuantRow", vector});
        tasks.push_back({"LiquidRouteShortPeerFold", cube, args.bs, true});
    } else {
        tasks.push_back({"LiquidRoutePack", vector, quantized, true});
        if (!args.merged) {
            tasks.push_back({"LiquidSend", peers});
            tasks.push_back({"LiquidMap", vector});
        }
        const int standalone = MegaMoeUrma::Int4StandaloneRows(args.local);
        if (args.bs > standalone) {
            // 大批量轮换三块输入空间，其余分批路径使用双缓冲。
            const int banks = args.local == MegaMoeUrma::kInt4Case4.local || args.bs >= 256 ? 3 : 2;
            tasks.push_back({"LiquidGmmActivation", cube, banks, true});
            if (args.merged) tasks.push_back({"LiquidCombineReturn", vector, 0, true});
            else tasks.push_back({"LiquidReturn", vector, 0, true});
        } else {
            if (args.bs <= 8) {
                // 输入已在建表时取齐，两层矩阵乘交给同一组混合核。
                tasks.push_back({"LiquidShortMix", cube, args.local, true});
            } else {
                tasks.push_back({"LiquidMove", vector});
                for (int layer : {1, 2}) {
                    tasks.push_back({"LiquidGmm", cube, layer});
                    tasks.push_back({"LiquidProjection", vector, layer});
                }
            }
            tasks.push_back({"LiquidSend", peers, 1});
        }
        if (!args.merged) tasks.push_back({"LiquidCombine", vector});
    }
    launch_mega_moe_int4_jit(stream, args, tasks, fixpipe, trace_stages);
}

void launch_kernel(Backend backend, uint32_t block_dim, uint32_t ub_bytes, void* stream, const MteLaunchArgs& p,
                   const MegaMoeUrma::Arguments* urma)
{
    // Both backends compile their device code at runtime; no prebuilt MegaMoE
    // device library is packaged any more.
    if (backend == Backend::Urma) {
        launch_mega_moe_urma_jit(block_dim, ub_bytes, stream, urma);
        return;
    }
    launch_mega_moe_jit(block_dim, ub_bytes, stream, p);
}
}  // namespace deepep::megamoe
