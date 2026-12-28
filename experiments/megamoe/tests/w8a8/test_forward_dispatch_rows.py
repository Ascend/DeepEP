"""Host-only regression tests for the W8A8 training forward row layout."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_dispatch_receive_layout(tmp_path):
    """Exercise actual tiling, workspace sizing and wire-byte formulas without an NPU."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("a C++17 compiler is required")
    for name in ("kernel_tiling/kernel_tiling.h", "op_common/op_host/util/math_util.h"):
        stub = tmp_path / name
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.touch()
    stub.write_text(
        "namespace Ops::Base {\n"
        "template <class T> T CeilDiv(T x, T y) { return (x+y-1)/y; }\n"
        "template <class T> T CeilAlign(T x, T y) { return CeilDiv(x,y)*y; }\n"
        "}\n"
    )
    cpp = tmp_path / "layout.cpp"
    cpp.write_text(
        r'''
#include <algorithm>
#include <cassert>
#include <vector>
#include "kernels/mega_moe/common/mega_moe_workspace.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp"
#include "kernels/mega_moe/common/moonep_rank_layout.hpp"
#include <cstdio>
#if defined(__linux__)
#include <sys/mman.h>
#endif

using namespace MegaMoeImpl;

void checkTrainingWindows()
{
    using namespace MegaMoeBalance;
    for (uint32_t world : {2, 4, 8, 16, 32, 64, 128}) for (bool large : {false, true}) {
        const uint32_t home = 256 / world, slots = 2 * home;
        const uint32_t h = large ? 7168 : 3584, f = large ? 2560 : 1792;
        const auto rows = std::min(78080U, 4096U * world * std::min(8U, slots));
        const PeermemSizeParams params{4096, 8, h, slots, world, 2, 1, true, false, TOPO_TYPE_MTE, true};
        const uint64_t forward = Align(EXCEPTION_DUMP_REGION_SIZE + CalcPeermemLeastSize(params) + 4096 * 8 * 4, 2 << 20);
        const MegaMoeTrainW8A8::PeerLayout backward(world, 4096, h, 8, slots, 1, true);
        const WindowLayout balance(world, h, f, home, home);
        const auto symmetric = Align(forward + backward.total + balance.totalBytes + RankWindow(world, home).bytes, 2 << 20);
        const uint64_t data = uint64_t(home) * h * f;
        const uint64_t registered = data * 6 * 33 / 32;
        assert(balance.grad1Offset + data * 4 <= balance.grad2Offset);
        assert(balance.grad2Offset + data * 2 <= balance.totalBytes);
        assert(backward.replayX + 2ULL * 4096 * h <= backward.total);
        assert(world * slots == 512 && (!balance.listStride || balance.listStride >= world * home * sizeof(int32_t)));
        if (world == 2 && large) assert(data * 2 > UINT32_MAX && registered > UINT32_MAX);
#if defined(__linux__)
        // Reserve only virtual address space, never initialize a multi-GiB tensor.
        constexpr size_t bytes = 4ULL << 30;
        auto* base = static_cast<uint8_t*>(mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        assert(base != MAP_FAILED);
        MegaMoeTilingData t{};
        t.bs = t.numMaxTokensPerRank = 4096;
        t.h = h; t.hiddenDim = 2 * f; t.topK = 8; t.topkWeightsPrefetch = 1;
        t.aicNum = 32; t.blockAivNum = 64; t.mGroupsPerWave = large ? 4 : 6;
        t.epWorldSize = world; t.moeExpertPerRank = slots; t.maxOutputSize = rows;
        t.maxTilesPerExpert = ((rows + 255) / 256) * (f / 256);
        t.groupedMatmulMode = GROUPED_MATMUL_MODE_GENERAL;
        t.topoType = TOPO_TYPE_MTE;
        t.combineQuantMode = COMBINE_NO_QUANT;
        const WorkspaceInfo ws(base, &t);
        assert(ws.workspaceSize > 0 && uint64_t(ws.workspaceSize) <= bytes);
        assert(ws.gmm2MmadResPtr + uint64_t(rows) * h * 2 <= ws.gmm1TileStatusPtr);
        assert(ws.gmm1TileStatusPtr + ws.gmm1TileStatusElementCount * 4 <= base + ws.workspaceSize);
        std::printf("EP%u H%u rows=%u symmetric=%llu registered=%llu workspace=%llu\n",
                    world, h, rows, (unsigned long long)symmetric, (unsigned long long)registered,
                    (unsigned long long)ws.workspaceSize);
        assert(!munmap(base, bytes));
#endif
    }
}

int main()
{
    checkTrainingWindows();
    // Avoid forming non-zero pointers relative to nullptr under host sanitizers.
    std::vector<uint8_t> arena(32U * 1024U * 1024U);
    MegaMoeTilingData t{};
    t.bs = 4096;
    t.aicNum = 32;
    t.moeExpertPerRank = 8;
    t.epWorldSize = 32;
    t.hiddenDim = 3584;
    t.mGroupsPerWave = 6;
    t.topkWeightsPrefetch = 1;
    t.topK = 8;
    t.h = 3584;
    assert(CalcQuantTokenScaleBytes(t.h, 1, t.topK, true) == 3744);
    assert(W8A8DispatchRowPitch(t) == 3840);
    t.h = 7168;
    t.topK = 6;
    assert(W8A8DispatchRowPitch(t) == 7424);
    t.topkWeightsPrefetch = 0;
    assert(!W8A8DispatchRowPitch(t));  // inference
    t.topkWeightsPrefetch = 1;
    t.groupedMatmulMode = GROUPED_MATMUL_MODE_A8W4;
    assert(!W8A8DispatchRowPitch(t));
    t.groupedMatmulMode = GROUPED_MATMUL_MODE_GENERAL;
    t.scratchWaveSlots = 3;
    assert(!W8A8DispatchRowPitch(t));
    t.scratchWaveSlots = 0;
    t.topoType = TOPO_TYPE_URMA;
    assert(!W8A8DispatchRowPitch(t));
    t.topoType = TOPO_TYPE_MTE;
    for (uint32_t h : {320U, 3584U, 3648U, 7168U, 8192U}) {
        for (uint32_t k : {1U, 6U, 8U, 9U, 32U}) {
            t.h = h;
            t.topK = k;
            const auto wire = CalcQuantTokenScaleBytes(h, 1, k, true);
            const auto pitch = W8A8DispatchRowPitch(t);
            assert(pitch >= wire && pitch % 128 == 0 && pitch - wire < 128);
            for (uint32_t rows : {1U, 255U, 256U, 257U, 513U}) {
                t.maxOutputSize = rows;
                const WorkspaceInfo plan(arena.data(), &t);
                assert(plan.workspaceSize <= arena.size());
                std::vector<uint8_t> mem(plan.workspaceSize);
                const WorkspaceInfo ws(mem.data(), &t);
                const auto recv = ws.activationQuantDataPtr - ws.dispatchRevDataPtr;
                const auto compact = int64_t((rows*h+511)/512 + (rows*(h/32)+511)/512) * 512;
                assert(recv == std::max<int64_t>(compact, ((int64_t(rows)*pitch+511)/512)*512));
                assert(ws.dispatchRowPitch == 0 && ws.dispatchRevScalePtr >= ws.dispatchRevDataPtr + rows*h);
                assert(ws.dispatchRevScalePtr + rows*(h/32) <= ws.activationQuantDataPtr);
                assert(ws.dispatchRevDataPtr + (rows-1)*pitch + wire <= ws.activationQuantDataPtr);
                // Transport and saved-X modes can change without rebuilding the plan.
                auto saved = t;
                saved.bf16Dispatch = 1;
                saved.udmaStages = 0xff;
                const WorkspaceInfo old(mem.data(), &saved);
                assert(old.workspaceSize == plan.workspaceSize && old.metaInfoPtr == ws.metaInfoPtr);
            }
        }
    }
}
'''
    )
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    out = tmp_path / ("layout.exe" if os.name == "nt" else "layout")
    driver = [compiler] if compiler else [zig, "c++"]
    subprocess.run(
        [*driver, "-std=c++17", f"-I{tmp_path}", f"-I{csrc}", str(cpp), "-o", str(out)],
        cwd=tmp_path, check=True, timeout=90,
    )
    subprocess.run([str(out)], cwd=tmp_path, check=True, timeout=30)
