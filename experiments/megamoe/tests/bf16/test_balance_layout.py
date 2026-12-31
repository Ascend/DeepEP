# Copyright (c) 2026, Lu Lu

"""Compile the real host/device window layout without Torch or a CANN SDK."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_balance_window_regions_and_descriptor_abi(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    root = Path(__file__).resolve().parents[4]
    executable = tmp_path / "balance_layout"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-iquote{root}",
            str(Path(__file__).with_name("balance_layout_test.cpp")),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    result = subprocess.run([str(executable)], check=True, capture_output=True, text=True, timeout=60)
    assert result.stdout.strip() == "PASS balance layout: 674 configurations"
