# Copyright (c) 2026, Lu Lu

"""Build one Ascend MegaMoE entry and report its real includes to CMake."""

import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


def dependencies(command, source, path):
    # With -xasc a single -M reports the Vector pass only. Include the host
    # wrapper and the Cube branch as well. Never pass these switches to -c.
    files = {source}
    for mode in ([], ["-U__DAV_C310_VEC__", "-D__DAV_C310_CUBE__=1"], ["--cce-host-only"]):
        subprocess.run(
            [*command, *mode, "-Wno-unused-command-line-argument", "-M", "-MF", str(path), "-MT", "entry", source],
            check=True,
        )
        rule = path.read_text().replace("\\\n", " ")
        if not rule.startswith("entry:") or "\n" in rule.strip():
            raise ValueError(f"Unexpected bisheng dependency rule for {source}")
        files.update(shlex.split(rule[6:].replace("$$", "$")))
        path.unlink()
    return sorted(files)


def make_path(name):
    return name.replace("$", "$$").replace("#", "\\#").replace(" ", "\\ ")


def cache_working_directory(command, source, inputs):
    # Only the release switches used by megamoe_device_object are known to
    # be independent of the caller's directory. Keep debug, profile, response
    # file and unfamiliar options scoped to the original build directory.
    if not all(os.path.isabs(path) for path in (command[0], source, *inputs)):
        return os.getcwd()
    for arg in command[1:]:
        if arg in (
            "-O2",
            "-std=c++17",
            "-fPIC",
            "-xasc",
            "--npu-arch=dav-3510",
            "--cce-auto-infer-kernel-type=false",
            "--cce-auto-sync=off",
        ):
            continue
        if (arg.startswith("-D") and len(arg) > 2) or (arg.startswith("-I") and os.path.isabs(arg[2:])):
            continue
        return os.getcwd()
    # Empty search path entries also refer to the current directory.
    for key in ("ASCEND_HOME_PATH", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "COMPILER_PATH"):
        if key in os.environ and not all(map(os.path.isabs, os.environ[key].split(os.pathsep))):
            return os.getcwd()
    return ""


def cache_key(command, source, inputs):
    # Exact paths matter for __FILE__, debugging, and include search order.
    digest = hashlib.sha256()
    cwd = cache_working_directory(command, source, inputs)
    for value in [
        cwd,
        *command,
        source,
        os.environ.get("ASCEND_HOME_PATH", ""),
        os.environ.get("SOURCE_DATE_EPOCH", ""),
    ]:
        digest.update(os.fsencode(value) + b"\0")
    for name in [__file__, command[0], *inputs]:
        digest.update(os.fsencode(name) + b"\0")
        digest.update(hashlib.sha256(Path(name).read_bytes()).digest())
    return digest.hexdigest()


def compile_entry(output, source, command):
    obj = Path(output)
    root = os.environ.get("DEEPEP_MEGAMOE_OBJECT_CACHE")
    with tempfile.TemporaryDirectory(dir=obj.parent) as temp:
        dep = Path(temp) / "deps"
        inputs = dependencies(command, source, dep)
        dep.write_text(make_path(output) + ": " + " \\\n  ".join(map(make_path, inputs)) + "\n")
        cached = None
        if root:
            directory = Path(root)
            if not directory.is_absolute():
                raise ValueError("DEEPEP_MEGAMOE_OBJECT_CACHE must be an absolute path")
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if directory.stat().st_mode & 0o022:
                raise ValueError(f"Object cache must not be group/world writable: {directory}")
            cached = directory / cache_key(command, source, inputs)
            if cached.is_file():
                data = cached.read_bytes()
                if len(data) > 32 and hashlib.sha256(data[32:]).digest() == data[:32]:
                    print(f"[MegaMoE] hit {obj.name}", flush=True)
                    restored = Path(temp) / obj.name
                    restored.write_bytes(data[32:])
                    restored.replace(obj)
                    dep.replace(output + ".d")
                    return
        print(f"[MegaMoE] compile {obj.name}", flush=True)
        subprocess.run([*command, "-c", source, "-o", output], check=True)
        if cached:
            data = obj.read_bytes()
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
                f.write(hashlib.sha256(data).digest())
                f.write(data)
            os.replace(f.name, cached)
        dep.replace(output + ".d")


if __name__ == "__main__":
    compile_entry(sys.argv[1], sys.argv[2], sys.argv[3:])
