"""Compile the real launch adapters against recording C functions without Torch or an NPU."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_quantized_launch_abi(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++ compiler is required")
    tests = Path(__file__).resolve().parent
    # The two tiling declarations include a CANN header but use only standard types.
    (tmp_path / "kernel_tiling").mkdir()
    (tmp_path / "kernel_tiling" / "kernel_tiling.h").touch()
    executable = tmp_path / "launch"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-iquote{tests.parent / 'csrc'}",
            f"-iquote{tmp_path}",
            str(tests / "quantized_launch_test.cpp"),
            "-o",
            str(executable),
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([str(executable)], check=True, timeout=10)
