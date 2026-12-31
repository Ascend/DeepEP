# Copyright (c) 2026, Lu Lu

"""Check explicit cross-core acquisition on the routed W8A8 backward paths."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


HERE = Path(__file__).resolve().parent
CSRC = HERE.parents[1] / "csrc"
SCHEDULE = (CSRC / "kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
FENCE = "DataSyncBarrier<MemDsbT::ALL>();"


def _method(name):
    start = SCHEDULE.index("FusedTrain::" + name + "(")
    return SCHEDULE[start : SCHEDULE.index("\n}", start) + 2]


def test_backward_ready_consumers(tmp_path):
    """Execute the production success and miss branches, with no implicit fence in a mock load."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler and not os.environ.get("ZIG_EXE"):
        pytest.skip("Need a C++17 compiler")
    command = [compiler] if compiler else [os.environ["ZIG_EXE"], "c++"]
    dy = _method("ConsumeGradientTiles")
    start = dy.index("bool dyReady = true;")
    end = dy.index("\n                }", dy.index("preparedD = true;", start))
    (tmp_path / "early_dy.inc").write_text(dy[start:end], encoding="utf-8")
    for name in ("SendNextDxRowGroup", "WaitDw2InputsWithDw1"):
        (tmp_path / f"{name}.inc").write_text("bool " + _method(name), encoding="utf-8")
    exe = tmp_path / ("acquire.exe" if os.name == "nt" else "acquire")
    subprocess.run(
        [
            *command,
            "-std=c++17",
            "-O2",
            "-UNDEBUG",
            "-I" + str(tmp_path),
            "-I" + str(CSRC),
            "-I" + str(HERE.parents[3]),
            str(HERE / "backward_acquire_test.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
        timeout=120,
    )
    subprocess.run([str(exe)], check=True, timeout=15)


@pytest.mark.parametrize(
    "name, after, before",
    [
        ("SendNextDxTile", "static_cast<int32_t>(sequence))", "SendTile("),
        ("WaitDhpInput", "const uint32_t donor =", "RunGradientJob("),
        ("RunSharedGradient", "PipeBarrier<PIPE_ALL>();", "MegaMoeSharedBF16::BackwardMxProjection("),
        ("TryRunLocalDw1", "poll.Stop();", "RunGradientJob("),
        ("RunReadyDw1Tile", "const auto dw1Params =", "RunGradientJob("),
        ("RunReadyDw1Tile", "nextReady = ReadGmByPassDCache(", "cubeGemm->PrefetchNext("),
    ],
    ids=["dx-tile", "borrowed-dw2", "borrowed-shared", "local-dw1", "legacy-dw1", "dw1-prefetch"],
)
def test_direct_consumer_acquire(name, after, before):
    """Keep the barrier after the final probe but before the first payload use."""
    method = _method(name)
    start = method.index(after)
    region = method[start : method.index(before, start)]
    assert FENCE in region
    if name == "RunReadyDw1Tile" and before == "RunGradientJob(":
        assert "if (readyGrad_)" not in region
