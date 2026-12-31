# Copyright (c) 2026, Lu Lu

"""CPU checks for the cursor and UB budget used by the native AIV1 service."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_replica_copy_protocol(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    root = Path(__file__).resolve().parents[4]
    output = tmp_path / "replica_forward_protocol"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            f"-iquote{root}",
            f"-iquote{root / 'csrc'}",
            str(Path(__file__).with_name("replica_forward_protocol_test.cpp")),
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    result = subprocess.run([str(output)], check=True, capture_output=True, text=True, timeout=30)
    assert "PASS replica copy:" in result.stdout
