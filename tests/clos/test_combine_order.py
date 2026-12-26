"""Exercise the device contributor selection with ordinary host memory."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("index_bits", [32, 64])
def test_direct_combine_order(tmp_path, index_bits):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler required")
    direct = Path(__file__).resolve().parents[2] / "csrc/direct"
    (tmp_path / "kernel_operator.h").write_text(r"""
#define __aicore__
#define __gm__
namespace AscendC {
template <typename T> struct GlobalTensor {
    T* data;
    void SetGlobalBuffer(T* p) { data = p; }
    T GetValue(uint32_t index) const { return data[index]; }
};
}
""")
    source = tmp_path / "order.cpp"
    source.write_text(r"""
#include <cassert>
#include <initializer_list>
#include "kernels/combine/combine_order.h"
using namespace ascend_deepep;

int main() {
    CombineTilingData td{};
    CombineOrder<false> order;
    CombineOrder<true> fused;
    topk_idx_t rows[2 * kCombineRouteLimit];
    td.routing_topk_idx = reinterpret_cast<uintptr_t>(rows);
    td.experts_per_rank = 4;
    order.Prepare(td, 0);
    assert(order.count < 0 && order.Contributor(1) == 1);
    for (uint32_t world : {2U, 8U, 64U, 65U, 128U, 256U, 512U, 1024U}) {
        td.world_size = world;
        for (uint32_t k : {1U, 3U, 8U, 32U, 128U}) {
            td.routing_topk = k;
            for (uint32_t i = 0; i < k; ++i) {
                rows[i] = -1;
                rows[k + i] = ((world - 1 + i * 67) % world) * 4 + i % 4;
            }
            if (k >= 3) {
                rows[k] = 0;
                rows[k + 1] = (world - 1) * 4;
                rows[k + 2] = 1;
            }
            if (k >= 8) rows[k + 4] = -1;
            if (k >= 8) rows[k + 5] = world * 4;
            order.Prepare(td, 1);
            assert(order.Contributor(-2) == -2 && order.Contributor(-1) == -1);
            // Independent forward reference: skip a lane when a later one has the same rank.
            int count = 0;
            for (uint32_t i = k; i < 2 * k; ++i) {
                const auto id = rows[i];
                if (id < 0 || id >= world * 4) continue;
                bool later = false;
                for (uint32_t j = i + 1; j < 2 * k; ++j)
                    later |= rows[j] >= 0 && rows[j] / 4 == id / 4;
                if (!later) {
                    assert(count < order.count && order.Contributor(count) == id / 4);
                    ++count;
                }
            }
            assert(count == order.count);
            order.Prepare(td, 0);
            assert(order.count == 0);
            fused.Prepare(td, 1);
            assert(fused.count < 0 && fused.Contributor(1) == 1);
        }
    }
    td.world_size = kCombineRankLimit;
    td.routing_topk = kCombineRouteLimit;
    for (uint32_t i = 0; i < kCombineRouteLimit; ++i) rows[i] = (td.world_size - 1 - i) * 4;
    order.Prepare(td, 0);
    assert(order.count == kCombineRouteLimit);
    for (int i = 0; i < order.count; ++i) assert(order.Contributor(i) == td.world_size - 1 - i);
}
""")
    binary = tmp_path / "order"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-DEP_NUM_TOPK_IDX_BITS={index_bits}",
            f"-I{direct}",
            f"-I{tmp_path}",
            source,
            "-o",
            binary,
        ],
        check=True,
    )
    try:
        subprocess.run([binary], check=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 4551:
            pytest.skip("compiled, but Windows application control blocked execution (4551)")
        raise
