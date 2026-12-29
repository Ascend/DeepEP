# Copyright (c) 2026, Lu Lu
# Modified by SimpleBrightMan 2026

from pathlib import Path
import shutil
import subprocess

import pytest


def test_urma_tiling(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    tests = Path(__file__).resolve().parent
    output = tmp_path / "urma_tiling"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-iquote{tests.parents[1] / 'common/csrc'}",
            str(tests / "urma_tiling_test.cpp"),
            "-o",
            str(output),
        ],
        check=True,
        timeout=90,
    )
    subprocess.run([str(output)], check=True, timeout=30)
