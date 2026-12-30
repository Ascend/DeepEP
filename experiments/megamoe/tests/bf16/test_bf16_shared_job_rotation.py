# Copyright (c) 2026, FlexBal contributors
from pathlib import Path
import shutil
import subprocess

import pytest


def test_native_shared_dw_job_rotation_exact_tile_coverage(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    root = Path(__file__).resolve().parents[4]
    source = tmp_path / "shared.cpp"
    binary = tmp_path / "shared"
    source.write_text(r"""
#include <algorithm>
#include <cassert>
#include <vector>
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_shared_bf16_job_rotation.hpp"
int main()
{
    using namespace MegaMoeImpl;
    assert(SharedWeightFirstJob(11, 24, 119) == 11);
    assert(SharedWideTileCount(3584, 1792) == 98);
    assert(SharedWideTileCount(2 * 1792, 3584) == 196);
    for (unsigned workers : {32U, 36U}) {
        for (unsigned m : {1U,127U,128U,129U,255U,256U,257U,4096U,8192U}) {
            for (unsigned h : {256U,3584U,5120U,7168U}) {
                for (unsigned f : {256U,1536U,1792U,2304U,3072U}) {
                    std::vector<unsigned> totals(workers);
                    const uint64_t groups[] = {SharedWideTileCount(m,f), SharedWideTileCount(h,f),
                                               SharedWideTileCount(2*f,h)};
                    uint64_t previous = 0;
                    for (uint64_t tiles : groups) {
                        std::vector<unsigned> visits(tiles);
                        for (unsigned core = 0; core < workers; ++core) {
                            for (uint64_t tile = SharedWeightFirstJob(core, workers, previous); tile < tiles; tile += workers) {
                                ++visits[tile];
                                ++totals[core];
                            }
                        }
                        assert(std::all_of(visits.begin(), visits.end(), [](unsigned count) { return count == 1; }));
                        previous += tiles;
                    }
                    const auto bounds = std::minmax_element(totals.begin(), totals.end());
                    assert(*bounds.second - *bounds.first <= 1);
                }
            }
        }
    }
}
""")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            f"-I{root}",
            f"-I{root}/experiments/megamoe/csrc",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=90)
