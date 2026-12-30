"""Fault-inject the actual device poll loop from the locked release build."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[4]
HEADER = "src/device/gm2gm/engine/shmem_device_udma.hpp"


@pytest.fixture(scope="module")
def poll(tmp_path_factory):
    sdk = Path(os.environ.get("SHMEM_SOURCE_PATH", ROOT / "third-party/shmem"))
    if not (sdk / ".git").exists():
        pytest.skip("initialize the pinned SHMEM submodule")
    tmp = tmp_path_factory.mktemp("cq")
    lock = json.loads((ROOT / "dependencies.lock.json").read_text())["shmem"]
    release = lock["release_patch"]
    patch = (ROOT / release["path"]).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(patch).hexdigest() == release["sha256"]
    path = tmp / HEADER
    path.parent.mkdir(parents=True)
    path.write_bytes(subprocess.check_output(["git", "-C", sdk, "show", lock["revision"] + ":" + HEADER]))
    subprocess.run(["git", "apply", "--include=" + HEADER, "-"], cwd=tmp, input=patch, check=True)
    source = path.read_text()
    start = source.index("ACLSHMEM_DEVICE uint32_t aclshmemi_udma_poll_cq(")
    code = source[start : source.index("\n}", start) + 2]
    cpp = tmp / "poll.cpp"
    cpp.write_text((Path(__file__).with_name("cq_fixture.cpp.in")).read_text().replace("@POLL@", code))
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("C++17 compiler is required")
    command = [compiler] if compiler else [zig, "c++"]
    exe = tmp / ("poll.exe" if os.name == "nt" else "poll")
    subprocess.run([*command, "-std=c++17", "-O2", cpp, "-o", exe], check=True, timeout=120)
    return exe


@pytest.mark.parametrize(
    "case", ["early", "last", "absent", "bad_status", "bad_substatus", "empty", "wrap", "wrap_absent"]
)
def test_completion(poll, case):
    subprocess.run([poll, case], check=True, timeout=5)
