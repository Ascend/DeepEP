# Copyright (c) 2026, Lu Lu
# Modified by ryan_li 2026

"""Build an isolated A5 vector recorder fix for the pinned msSanitizer 26.2 tool."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

REVISION = "ec8b9896111f569580115f7b435774f31cb3acff"
LIBRARY_SHA256 = "2dba6f139f37f473051117ffc1b56d6de24c1ec28e327651538c005a583d9404"
SECTION = ".dav-c310-vec"
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def section_range(data, name):
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError("Expected a little-endian ELF64 library")
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", data)
    offset, entry_bytes, count, names_index = header[6], header[11], header[12], header[13]
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, offset + i * entry_bytes) for i in range(count)]
    names_header = headers[names_index]
    names = data[names_header[4] : names_header[4] + names_header[5]]
    selected = [row for row in headers if names[row[0] :].split(b"\0", 1)[0].decode() == name]
    if len(selected) != 1 or selected[0][1] != 1:
        raise ValueError(f"Expected exactly one embedded {name} section")
    return selected[0][4], selected[0][5]


def symbols(path):
    rows = [line.split() for line in subprocess.check_output(["readelf", "-Ws", str(path)], text=True).splitlines()]
    return {
        row[-1]
        for row in rows
        if len(row) >= 8 and row[3] == "FUNC" and row[4] in ("GLOBAL", "WEAK") and row[6] != "UND"
    }


def build(source, tool_root, output):
    source, tool_root, output = (Path(path).resolve() for path in (source, tool_root, output))
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "diff", "HEAD", "--", "csrc"], text=True)
    library = tool_root / "lib64/libsanplugin_boundscheck.so"
    if revision != REVISION or dirty:
        raise ValueError(f"Use a clean msSanitizer checkout at {REVISION}")
    if sha(library) != LIBRARY_SHA256:
        raise ValueError("Installed tool differs from the validated 26.2 library; use its matching official build")
    if output.exists() or output.is_relative_to(source) or output.is_relative_to(tool_root):
        raise ValueError("Output must be a new directory outside the input source and installed tool")
    compiler = Path(os.environ["ASCEND_HOME_PATH"]) / "bin/bisheng"
    linker = compiler.with_name("ld.lld")
    output.mkdir(parents=True)
    copied = output / "source"
    shutil.copytree(source, copied, ignore=shutil.ignore_patterns(".git", "build", "__pycache__"))
    patch = ROOT / "third-party/patches/mssanitizer-recorder-bounds.patch"
    subprocess.run(["git", "apply", str(patch)], cwd=copied, check=True)
    objects = output / "objects"
    objects.mkdir()
    flags = [
        "-xcce",
        "-std=c++17",
        "-O2",
        "--cce-aicore-only",
        "-fno-jump-tables",
        "--cce-aicore-arch=dav-c310-vec",
        "-mllvm",
        "-cce-aicore-record-overflow=false",
        "-mllvm",
        "-cce-aicore-record-stack-size=false",
        "-mllvm",
        "-cce-aicore-merge-function=false",
        "-mllvm",
        "-cce-aicore-addr-transform",
        "-fPIC",
        "-pthread",
        "-DBUILD_DYNAMIC_PROBE",
        "-I" + str(copied / "csrc"),
        "-I" + str(copied / "csrc/include"),
        "-I" + str(copied / "csrc/include/thirdparty"),  # codespell:ignore thirdparty
    ]
    inputs = sorted((copied / "csrc/plugin/ccec/dbi/probes").glob("*.cpp"))
    if len(inputs) != 19:
        raise ValueError("Pinned tool requires 19 vector probe sources")

    def compile_one(path):
        target = objects / (path.stem + ".o")
        command = [str(compiler), *flags, "-c", str(path), "-o", str(target)]
        with (objects / (path.stem + ".log")).open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        return {"command": command, "path": str(target), "sha256": sha(target)}

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(compile_one, inputs))
    merged = objects / "probe-dav-c310-vec.o"
    command = [str(linker), "-r", *[row["path"] for row in results], "-o", str(merged)]
    with (objects / "link.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    original = library.read_bytes()
    start, size = section_range(original, SECTION)
    old_probe = objects / "original-probe.o"
    old_probe.write_bytes(original[start : start + size])
    replacement = merged.read_bytes()
    if len(replacement) > size or replacement[48:52] != old_probe.read_bytes()[48:52]:
        raise ValueError("Replacement does not fit the original embedded device ELF")
    old_symbols, new_symbols = symbols(old_probe), symbols(merged)
    if not old_symbols or old_symbols != new_symbols:
        raise ValueError("Replacement changes the tool's exported vector probe symbols")
    repaired = original[:start] + replacement + bytes(size - len(replacement)) + original[start + size :]
    if (
        len(repaired) != len(original)
        or repaired[:start] != original[:start]
        or repaired[start + size :] != original[start + size :]
    ):
        raise ValueError("The repair must preserve every byte outside the embedded vector ELF")
    target = output / "mssanitizer"
    shutil.copytree(tool_root, target, symlinks=False)
    (target / "lib64/libsanplugin_boundscheck.so").write_bytes(repaired)
    identity = {
        "source_revision": revision,
        "patch_sha256": sha(patch),
        "original_library_sha256": sha(library),
        "candidate_library_sha256": sha(target / "lib64/libsanplugin_boundscheck.so"),
        "changed_section": SECTION,
        "unchanged_function_symbols": len(old_symbols),
        "unchanged_bytes_outside_section": True,
        "objects": results,
        "link_command": command,
    }
    (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    subprocess.run([str(target / "bin/mssanitizer"), "--version"], check=True)
    print(target / "bin/mssanitizer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tool-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.source, args.tool_root, args.output)
