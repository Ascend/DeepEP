# Copyright (c) 2026, Lu Lu

"""Run the rank planner's logical-column and V4 fallback regressions on CPU."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_rank_planner_uses_logical_columns():
    kernel = Path(__file__).resolve().parents[2] / "csrc/kernels/mega_moe/moonep_rank.cpp"
    source = kernel.read_text(encoding="utf-8")
    assert "SourceQuotaSlice(logicalExperts, quota_workers, quota_lane)" in source


def test_rank_planner_guards(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("C++17 compiler required")
    source = Path(__file__).with_name("rank_planner_guards_test.cpp")
    csrc = source.parents[2] / "csrc"
    exe = tmp_path / ("planner.exe" if os.name == "nt" else "planner")
    cmd = [compiler] if compiler else [zig, "c++"]
    subprocess.run(
        [*cmd, "-std=c++17", "-O2", "-UNDEBUG", f"-I{csrc}", str(source), "-o", str(exe)],
        check=True,
        timeout=120,
    )
    subprocess.run([str(exe)], check=True, timeout=30)
