"""Check barrier ordering under asynchronous rank/AIV interleavings on CPU."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_balance_barrier_overwrite_and_wrap(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    root = Path(__file__).resolve().parents[4]
    executable = tmp_path / "balance_barrier"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-iquote{root}",
            str(Path(__file__).with_name("balance_barrier_test.cpp")),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    result = subprocess.run([str(executable)], check=True, capture_output=True, text=True, timeout=60)
    assert result.stdout.strip() == "PASS balance barrier: overwritten arrival and 1734 asynchronous schedules"
