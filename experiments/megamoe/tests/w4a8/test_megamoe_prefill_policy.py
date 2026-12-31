# Copyright (c) 2026, Lu Lu

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def _cann_include_flags():
    home = os.environ.get("ASCEND_HOME_PATH", "")
    if not home:
        return []
    candidates = [
        Path(home) / "include",
        Path(home) / "pkg_inc",
        Path(home) / "aarch64-linux/include",
        Path(home) / "aarch64-linux/pkg_inc",
        Path(home) / "compiler/tikcpp/tikcfw",
    ]
    return [f"-I{p}" for p in candidates if p.is_dir()]


def test_megamoe_prefill_policy_cpp(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++20 compiler is required")
    root = Path(__file__).resolve().parents[4]
    output = tmp_path / "megamoe_prefill_policy_test"
    cmd = [
        compiler,
        "-std=c++20",
        "-O2",
        f"-I{root}",
        f"-I{root / 'experiments/megamoe'}",
        f"-I{root / 'experiments/megamoe/csrc'}",
        f"-I{root / 'experiments/megamoe/csrc/kernels/mega_moe'}",
        f"-I{root / 'experiments/megamoe/csrc/kernels/mega_moe/common'}",
        *_cann_include_flags(),
        str(Path(__file__).with_name("megamoe_prefill_policy_test.cpp")),
        "-o",
        str(output),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=90)
    result = subprocess.run([str(output)], check=True, capture_output=True, text=True, timeout=90)
    assert "ALL PASSED" in result.stdout
