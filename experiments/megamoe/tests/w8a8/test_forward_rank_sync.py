# Copyright (c) 2026, Lu Lu

"""Exercise the production forward rank handshake on CPU with bounded polling."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

from experiments.megamoe.tests.w8a8._sources import read_source


HERE = Path(__file__).resolve().parent
CSRC = HERE.parents[1] / "csrc"
DEVICE = CSRC / "kernels/mega_moe"


def test_count_tags_use_physical_input_epoch():
    send = (DEVICE / "stage/mega_moe_send_mask.hpp").read_text(encoding="utf-8")
    for lane in ("GetBlockIdx()", "targetServerIdx", "aivCoreIdx"):
        assert f"ForwardCountTag<true>(params.peermemInfo.rankSyncInWorldPtr, {lane})" in send
    dispatch = read_source(DEVICE / "stage/mega_moe_token_dispatch.hpp")
    assert "ForwardCountTag<false>(params.peermemInfo.rankSyncInWorldPtr, 0U)" in dispatch


@pytest.mark.parametrize("variant", ["core", "w8a8"])
def test_forward_rank_sync(tmp_path, variant):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("Need a C++17 compiler")
    command = [compiler] if compiler else [zig, "c++"]
    kernels = DEVICE
    if variant != "core":
        entry = (kernels / "mega_moe_w8a8_forward.cpp").read_text(encoding="utf-8")
        assert "#define DEEPEP_MEGAMOE_W8A8_TRAINING 1" in entry
        command.append("-DDEEPEP_MEGAMOE_W8A8_TRAINING=1")

    source = read_source(kernels / "common/mega_moe_utils.hpp")
    wait = source.index("__aicore__ inline void GmSignalWaitBarrier(")
    start = source.index("__aicore__ inline void Bf16CrossRankSyncInWorldSize(")
    end = source.index("template <AscendC::HardEvent event, int32_t eventId>", start)
    (tmp_path / "rank_sync_device.hpp").write_text(
        source[wait : source.index("\n}", wait) + 2] + "\n" + source[start:end], encoding="utf-8"
    )
    exe = tmp_path / ("rank_sync.exe" if os.name == "nt" else "rank_sync")
    subprocess.run(
        [
            *command,
            "-std=c++17",
            "-O2",
            "-UNDEBUG",
            "-I" + str(tmp_path),
            "-I" + str(DEVICE),
            str(HERE / "forward_rank_sync_test.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
        timeout=120,
    )
    subprocess.run([str(exe)], check=True, timeout=15)
