# Copyright (c) 2026, Lu Lu

"""Compile a self-contained host harness with assertions enabled."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


def compile_harness(tmp_path, name, text, include, defines=()):
    includes = include if isinstance(include, list) else [include]
    root = Path(__file__).resolve().parents[4]
    source = tmp_path / f"{name}.cpp"
    source.write_text(text, encoding="utf-8")
    output = source.with_suffix(".exe" if os.name == "nt" else "")
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if compiler or zig:
        driver = [compiler] if compiler else [zig, "c++"]
        command = [
            *driver,
            "-std=c++17",
            "-O2",
            "-UNDEBUG",
            *(f"-D{d}" for d in defines),
            "-I.",
            *(f"-I{d}" for d in includes),
            "-iquote",
            str(root),
            source.name,
            "-o",
            output.name,
        ]
    elif os.name == "nt":
        tools = sorted(
            Path(os.environ["ProgramFiles"]).glob("Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat")
        )
        if not tools and not shutil.which("cl"):
            pytest.skip("C++17 compiler is required")
        init = "" if shutil.which("cl") else f'call "{tools[-1]}" >nul || exit /b 1\n'
        macros = " ".join("/D" + d for d in defines)
        roots = " ".join(f'/I"{d}"' for d in includes)
        (tmp_path / "build.cmd").write_text(
            init + f'cl /nologo /std:c++17 /utf-8 /O2 /EHsc /UNDEBUG {macros} /I. {roots} /I"{root}" '
            f"{source.name} /Fe:{output.name}\n",
            encoding="utf-8",
        )
        command = ["cmd.exe", "/d", "/c", "build.cmd"]
    else:
        pytest.skip("C++17 compiler is required")
    subprocess.run(command, cwd=tmp_path, check=True, timeout=120)
    return output
