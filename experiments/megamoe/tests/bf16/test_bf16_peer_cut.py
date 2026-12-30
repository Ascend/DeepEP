# Copyright (c) 2026, FlexBal contributors
from pathlib import Path
import shutil
import subprocess

import pytest


def test_bf16_fast_peer_cut_matches_generic_cuts(tmp_path):
    cc = shutil.which("g++") or shutil.which("clang++")
    if cc is None:
        pytest.skip("C++17 compiler is required")
    root = Path(__file__).resolve().parents[4]
    binary = tmp_path / "peer_cut"
    subprocess.run(
        [
            cc,
            "-std=c++17",
            "-O2",
            f"-I{root}",
            str(Path(__file__).with_name("bf16_peer_cut_test.cpp")),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=120,
    )
    out = subprocess.run([str(binary)], check=True, timeout=60, capture_output=True, text=True)
    assert "PASS BF16 fast 32-peer skew cut matches generic cuts" in out.stdout
