# Copyright (c) 2026, Lu Lu

"""Host checks for the production FlexBal W8A8 scheduler, independent of CANN."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

from experiments.megamoe.tests.w8a8._sources import read_source


HERE = Path(__file__).resolve().parent
MEGAMOE = HERE.parents[1]
FLEX = MEGAMOE / "csrc"


@pytest.fixture
def run_fixture(w8a8_includes, tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("Need a C++17 compiler")
    command = [compiler] if compiler else [zig, "c++"]
    exe = tmp_path / ("pipeline.exe" if os.name == "nt" else "pipeline")

    def run(fixture, product=False):
        flags = []
        if fixture == "owner_sum":
            # The fixture implements the hardware operations and timer interfaces.
            for name in ("kernel_operator.h", "mc2_common/mc2_kernel_utils.hpp", "timer/ascend_timer_device.hpp"):
                (tmp_path / name).parent.mkdir(exist_ok=True)
                (tmp_path / name).touch()
        # Some compilers set NDEBUG with -O2. These fixtures use assert for device invariants.
        subprocess.run(
            [
                *command,
                "-std=c++17",
                "-O2",
                "-UNDEBUG",
                *flags,
                "-I" + str(tmp_path),
                *[f"-I{d}" for d in w8a8_includes["flexbal"]],
                "-iquote",
                str(MEGAMOE.parents[1]),
                str(HERE / f"{fixture}_test.cpp"),
                "-o",
                str(exe),
            ],
            cwd=tmp_path,
            check=True,
            timeout=120,
        )
        subprocess.run([str(exe)], cwd=tmp_path, check=True, timeout=45)

    return run


@pytest.mark.parametrize(
    "fixture",
    [
        "flex_backward_pipeline",
        "cube_schedule",
        "dz_done_readiness",
        "owner_sum",
        "route_split",
        "replica_window",
        "balance_layout",
    ],
)
def test_device_schedules(run_fixture, fixture):
    run_fixture(fixture)


def test_fused_owner_drain(run_fixture):
    run_fixture("owner_sum", product=True)
