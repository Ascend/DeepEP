// Copyright (c) 2026, Lu Lu
#pragma once
#include <algorithm>
#include <format>
#include <string>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include "kernels/ep/dispatch.hpp"
#include "v2.hpp"
#include "kernels/combine_ep16_layout.h"

namespace deep_ep {
inline void launch_combine_put(void* stream, uint32_t cores, uint32_t world, uint32_t bs, uint32_t ub_bytes, int h,
                               int k, int e, bool bf16, const deepep::ubx::PutLaunchPlan& plan, void* comm,
                               void* expert, void* destination, void* counts, void* weights, void* types, void* relay,
                               void* mask, void* output, void* tiling, uint32_t pitch, void* deviceLengths, bool ep32)
{
    std::string source;
    const bool ep16 = world == 16U;
    if (ep16) {
        // Capacity determines which kernels must be present. Live device
        // lengths select the same transport on every rank at replay time.
        const uint32_t waves = pitch <= 16U ? 1U : pitch <= 384U ? 12U : 16U;
        std::string defines;
        if (bf16 && k == 8 && ub_bytes >= 192U * 1024U) {
            defines += "#define EP16_STRIPED 1\n";
            if (pitch > UbxCombine::Ep16::Layout::maxStripedTokens) defines += "#define EP16_PACKED 1\n";
            if (pitch > 384U) defines += "#define EP16_NETWORK 1\n";
        }
        source = std::format(R"(
{}#define EP16_HIDDEN {}
#define EP16_MAX_WAVES {}
#define EP16_FP16 {}
#define EP16_TOPK {}
#define EP16_EXPERTS {}
#include <ubx/kernels/combine_ep16.h>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_put_jit(
    GM_ADDR comm, GM_ADDR expert, GM_ADDR destination, GM_ADDR counts, GM_ADDR ids, GM_ADDR weights, GM_ADDR output,
    uint32_t bs, uint32_t rowLimit, uint32_t pitch, GM_ADDR lengths)
{{
    UbxCombine::Ep16::Run(comm, expert, destination, counts, ids, weights, output, bs, rowLimit, pitch, lengths);
}}
static void __instantiate_kernel() {{ (void)&combine_put_jit; }}
)",
                             defines, h, waves, int(!bf16), k, e);
    } else if (ep32) {
        // Vector encoding uses full 256-element blocks. Tail padding lives only in UB.
        const int tile = std::clamp((h + 255) & ~255, 1024, 4096);
        source = std::format(R"(
#define DEEPEP_EP32_ROW_HIDDEN {}
#include <ubx/kernels/combine_ep32.h>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_put_jit(
    GM_ADDR comm, GM_ADDR expert, GM_ADDR triples, GM_ADDR counts, GM_ADDR folds, GM_ADDR output, uint32_t capacity)
{{
    UbxCombine::Ep32::Run<{}, {}, {}>(comm, expert, triples, counts, folds, output, capacity);
}}
static void __instantiate_kernel() {{ (void)&combine_put_jit; }}
)",
                             tile, e, ub_bytes, h);
    } else {
        const auto group = LlGroupForWorld(world);
        source = std::format(R"(
#include <ubx/kernels/combine_entry.h>
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void combine_put_jit(
    GM_ADDR comm, GM_ADDR expert, GM_ADDR destination, GM_ADDR counts, GM_ADDR weights,
    GM_ADDR types, GM_ADDR relay, GM_ADDR mask, GM_ADDR output, GM_ADDR tiling, uint32_t rowLimit)
{{
    CombinePut<{}, {}, {}, {}, {}, {}, {}>(comm, expert, destination, counts, weights, types, relay, mask,
                                            output, tiling, rowLimit);
}}
static void __instantiate_kernel() {{ (void)&combine_put_jit; }}
)",
                             group, h, k, e, ub_bytes, plan.wholeTable, plan.remoteFirst);
    }
    deep_jit::ascend::CompilerOptions options;
    options.extra_bisheng_flags = dispatch_flags();
    options.extra_bisheng_flags.emplace_back("-ffp-contract=off");
    options.extra_bisheng_flags.emplace_back("-I" + jit->backend.toolkit.asc_devkit_include.parent_path().string());
    const auto kernel = jit->compile("combine_put", source, options);
    auto launch = jit->default_launch_options;
    launch.stream = static_cast<aclrtStream>(stream);
    launch.num_blocks = cores;
    launch.num_ubuf_bytes = ub_bytes;
    if (ep16) {
        jit->launch(kernel, launch, comm, expert, destination, counts, relay, weights, output, bs, plan.capacityRows,
                    pitch, deviceLengths);
        return;
    }
    if (ep32) {
        jit->launch(kernel, launch, comm, expert, destination, counts, relay, output, pitch);
        return;
    }
    jit->launch(kernel, launch, comm, expert, destination, counts, weights, types, relay, mask, output, tiling,
                plan.capacityRows);
}
}  // namespace deep_ep
