# Copyright (c) 2026, Lu Lu

"""CPU-only checks of the MegaMoE device dependency and object cache contract."""

import hashlib
import os
from pathlib import Path
import subprocess

import pytest

from experiments.megamoe.scripts import compile_device as device


@pytest.fixture
def entries(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEPEP_MEGAMOE_OBJECT_CACHE", raising=False)
    for name in ("bisheng", "f.cpp", "b.cpp", "shared.h", "host.hpp", "cube.h", "private b.h"):
        Path(name).write_bytes(name.encode())
    builds = []

    def invoke(cmd, check):
        assert check
        if "-M" in cmd:
            files = ["shared.h"]
            if "--cce-host-only" in cmd:
                files += ["host.hpp"]
            elif "-D__DAV_C310_CUBE__=1" in cmd:
                files += ["cube.h"]
            elif Path(cmd[-1]).name == "b.cpp":
                files += ["private b.h"]
            files = [device.make_path(str(Path(cmd[-1]).parent / name)) for name in files]
            Path(cmd[cmd.index("-MF") + 1]).write_text("entry: " + " \\\n ".join(files) + "\n")
        else:
            assert cmd[-4] == "-c"
            builds.append(cmd)
            Path(cmd[-1]).write_bytes(b"binary")

    monkeypatch.setattr(device.subprocess, "run", invoke)
    return builds


def test_device_passes_and_unchanged_compiler_command(entries):
    for name in ("f", "b"):
        command = ["bisheng", "-O2", "-xasc"]
        device.compile_entry(name + ".o", name + ".cpp", command)
        assert entries[-1] == command + ["-c", name + ".cpp", "-o", name + ".o"]
        text = Path(name + ".o.d").read_text()
        assert text.startswith(name + ".o:")
        assert all(path in text for path in ("host.hpp", "shared.h", "cube.h", name + ".cpp"))
        assert ("private\\ b.h" in text) == (name == "b")


@pytest.mark.skipif(os.name != "posix", reason="Linux object-cache directory permissions")
def test_device_cache_invalidation(entries, tmp_path, monkeypatch):
    root = tmp_path / "objects"
    monkeypatch.setenv("DEEPEP_MEGAMOE_OBJECT_CACHE", str(root))

    def build(name="b", flags=()):
        device.compile_entry(name + ".o", name + ".cpp", ["bisheng", *flags])

    build()
    (saved,) = root.iterdir()
    for file in ("b.o", "b.o.d"):
        Path(file).unlink()
    build()
    assert len(entries) == 1 and Path("b.o").read_bytes() == b"binary"
    assert "cube.h" in Path("b.o.d").read_text()
    saved.write_bytes(hashlib.sha256(b"binary").digest() + b"broken")
    build()
    assert len(entries) == 2
    build("f")
    for header in ("private b.h", "shared.h", "cube.h", "host.hpp", "bisheng"):
        before = len(entries)
        path = Path(header)
        stat = path.stat()
        path.write_bytes(b"modified")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        build()
        build("f")
        assert len(entries) - before == (1 if header == "private b.h" else 2)
    before = len(entries)
    build(flags=["-DTIMER=1"])
    build(flags=["-DTIMER=1"])
    assert len(entries) == before + 1


@pytest.mark.skipif(os.name != "posix", reason="Linux object-cache directory permissions")
def test_absolute_device_cache_across_build_dirs(entries, tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_OBJECT_CACHE", str(tmp_path / "objects"))
    for key in ("ASCEND_HOME_PATH", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "COMPILER_PATH"):
        monkeypatch.delenv(key, raising=False)
    command = [
        str(tmp_path / "bisheng"),
        "-O2",
        "-std=c++17",
        "-fPIC",
        "-xasc",
        "--npu-arch=dav-3510",
        "--cce-auto-infer-kernel-type=false",
        "--cce-auto-sync=off",
        "-DFLAG=1",
        "-I" + str(tmp_path),
    ]
    source = str(tmp_path / "b.cpp")
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()

    def build(directory, *extra):
        monkeypatch.chdir(directory)
        output = str(directory / "b.o")
        device.compile_entry(output, source, command + list(extra))
        assert Path(output).read_bytes() == b"binary"
        dep = Path(output + ".d").read_text()
        assert dep.startswith(device.make_path(output) + ":")
        for name in ("private b.h", "cube.h", "host.hpp"):
            assert device.make_path(str(tmp_path / name)) in dep

    build(first)
    build(second)
    assert len(entries) == 1
    for name in ("private b.h", "cube.h", "host.hpp"):
        (tmp_path / name).write_bytes(b"changed")
        before = len(entries)
        build(second)
        build(first)
        assert len(entries) == before + 1
    build(first, "-DTIMER=1")
    build(second, "-DTIMER=1")
    assert len(entries) == 5
    for flag in ("-g", "-Ilocal", "@options", "-fprofile-generate"):
        before = len(entries)
        build(first, flag)
        build(second, flag)
        assert len(entries) == before + 2
    monkeypatch.setenv("CPATH", str(tmp_path) + os.pathsep)
    before = len(entries)
    build(first)
    build(second)
    assert len(entries) == before + 2


def test_relative_compiler_source_or_dependency_scopes_cache_to_cwd(tmp_path):
    absolute = str(tmp_path / "absolute")
    assert device.cache_working_directory(["bisheng"], absolute, [absolute]) == os.getcwd()
    assert device.cache_working_directory([absolute], "source", [absolute]) == os.getcwd()
    assert device.cache_working_directory([absolute], absolute, ["header"]) == os.getcwd()


def test_no_publication_on_scan_failure(entries, monkeypatch):
    def fail(*args, **kw):
        raise subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(device.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        device.compile_entry("b.o", "b.cpp", ["bisheng"])
    assert not Path("b.o.d").exists() and not Path("b.o").exists()
