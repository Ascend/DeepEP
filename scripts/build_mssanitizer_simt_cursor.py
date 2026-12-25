# Copyright (c) 2026, Lu Lu
# Modified by ryan_li 2026

"""Replace the pinned SIMT-end recorder with a local offset accumulator."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import tarfile

from build_mssanitizer_recorder import REVISION, ROOT, section_range

LIBRARY_SHA256 = "d656ef68ef1037c998119b5ee6a2e20377112ccfcd1b8bd4bab79952aad2ad68"
FUNCTION_SHA256 = "ebe7697e4cbeeaad8ff006dffb97f66335707b600f84ecc9aec893c0c3d5a913"
SYMBOL = "_Z27__sanitizer_report_simt_endPU3AS1hlj"
SECTION = ".dav-c310-vec"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def text_section(data):
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", data)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, header[6] + index * header[11]) for index in range(header[12])]
    names_section = sections[header[13]]
    names = data[names_section[4] : names_section[4] + names_section[5]]
    matches = [row for row in sections if names[row[0] :].split(b"\0", 1)[0] == b".text"]
    if len(matches) != 1:
        raise ValueError("Expected one recorder text section")
    return matches[0]


def function_symbols(path):
    lines = subprocess.check_output(["readelf", "-Ws", str(path)], text=True).splitlines()
    return {
        row[-1]: (int(row[1], 16), int(row[2]))
        for line in lines
        if len(row := line.split()) >= 8 and row[3] == "FUNC" and row[6] != "UND"
    }


def code(path, name=SYMBOL):
    data = path.read_bytes()
    text = text_section(data)
    value, size = function_symbols(path)[name]
    offset = text[4] + value - text[3]
    return data[offset : offset + size]


def build(source, tool_root, output, compiler):
    source, tool_root, output, compiler = [Path(path).resolve() for path in (source, tool_root, output, compiler)]
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("Run the pinned build on Linux x86_64")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip() != REVISION:
        raise ValueError(f"Use msSanitizer source at {REVISION}")
    if output.exists() or output.is_relative_to(source) or output.is_relative_to(tool_root):
        raise ValueError("Output must be new and outside both inputs")
    library = tool_root / "lib64/libsanplugin_boundscheck.so"
    original_library = library.read_bytes()
    if sha(original_library) != LIBRARY_SHA256:
        raise ValueError("Use the pinned isolated recorder-bounds tool")
    start, size = section_range(original_library, SECTION)
    output.mkdir(parents=True)
    archive = output / "source.tar"
    # Always use committed source; existing local edits cannot enter the build.
    archive.write_bytes(subprocess.check_output(["git", "archive", "HEAD", "csrc"], cwd=source))
    copied = output / "source"
    copied.mkdir()
    with tarfile.open(archive) as stream:
        if any(Path(row.name).is_absolute() or ".." in Path(row.name).parts for row in stream.getmembers()):
            raise ValueError("Source archive contains an invalid path")
        stream.extractall(copied)
    bounds_patch = ROOT / "third-party/patches/mssanitizer-recorder-bounds.patch"
    cursor_patch = ROOT / "third-party/patches/mssanitizer-simt-cursor.patch"
    subprocess.run(["git", "apply", str(bounds_patch)], cwd=copied, check=True)
    header = copied / "csrc/plugin/shadow_memory_online.h"
    baseline_header_sha = sha(header.read_bytes())
    input_path = copied / "csrc/plugin/ccec/dbi/probes/simt_start_end_instructions.cpp"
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
    commands = []

    def compile_one(name):
        path = output / (name + ".o")
        command = [str(compiler), *flags, "-c", str(input_path), "-o", str(path)]
        commands.append(command)
        with (output / (name + "-build.log")).open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        return path

    original = output / "original-probe.o"
    original.write_bytes(original_library[start : start + size])
    baseline = compile_one("baseline")
    if code(baseline) != code(original) or sha(code(original)) != FUNCTION_SHA256:
        raise ValueError("Baseline compilation must match the actual installed SIMT-end function exactly")
    subprocess.run(["git", "apply", str(cursor_patch)], cwd=copied, check=True)
    candidate = compile_one("candidate")
    relocations = subprocess.check_output(["readelf", "-Wr", str(original)], text=True)
    if SYMBOL in relocations:
        raise ValueError("The replaced function has incoming ELF relocations")
    for path in (original, candidate):
        value, length = function_symbols(path)[SYMBOL]
        current_section = ""
        for line in subprocess.check_output(["readelf", "-Wr", str(path)], text=True).splitlines():
            if line.startswith("Relocation section"):
                current_section = line
            if "'.rela.text'" in current_section or "'.rel.text'" in current_section:
                match = re.match(r"^([0-9a-fA-F]{8,})\s", line)
                if match and value <= int(match[1], 16) < value + length:
                    raise ValueError("SIMT-end instructions contain an ELF relocation")
    stripped, merged = output / "original-without-simt-symbol.o", output / "cursor-probe.o"
    commands.extend(
        [
            [str(compiler.with_name("llvm-objcopy")), "--strip-symbol=" + SYMBOL, str(original), str(stripped)],
            [str(compiler.with_name("ld.lld")), "-r", str(stripped), str(candidate), "-o", str(merged)],
        ]
    )
    with (output / "replacement-build.log").open("w") as log:
        for command in commands[-2:]:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    old_symbols, new_symbols = function_symbols(original), function_symbols(merged)
    old_data, new_data = original.read_bytes(), merged.read_bytes()
    old_text, new_text = text_section(old_data), text_section(new_data)
    old_code = old_data[old_text[4] : old_text[4] + old_text[5]]
    new_code = new_data[new_text[4] : new_text[4] + new_text[5]]
    if set(old_symbols) != set(new_symbols) or new_code[: len(old_code)] != old_code:
        raise ValueError("Replacement must preserve every original instruction and function name")
    if any(new_symbols[name] != value for name, value in old_symbols.items() if name != SYMBOL):
        raise ValueError("A non-target recorder function moved or changed size")
    if code(merged) != code(candidate) or len(new_data) > size:
        raise ValueError("The candidate must remain intact and fit the existing reserved ELF section")
    repaired = original_library[:start] + new_data + bytes(size - len(new_data)) + original_library[start + size :]
    if len(repaired) != len(original_library):
        raise RuntimeError("Replacement changed the containing library size")
    target = output / "mssanitizer"
    shutil.copytree(tool_root, target)
    (target / library.relative_to(tool_root)).write_bytes(repaired)
    for path in tool_root.rglob("*"):
        if (
            path.is_file()
            and path != library
            and path.read_bytes() != (target / path.relative_to(tool_root)).read_bytes()
        ):
            raise RuntimeError(f"Non-target tool file changed: {path.relative_to(tool_root)}")
    identity = {
        "source_revision": REVISION,
        "baseline_matches_actual_native": True,
        "baseline_function_sha256": sha(code(baseline)),
        "baseline_header_sha256": baseline_header_sha,
        "candidate_header_sha256": sha(header.read_bytes()),
        "cursor_patch_sha256": sha(cursor_patch.read_bytes()),
        "only_replaced_symbol": SYMBOL,
        "unchanged_other_function_count": len(old_symbols) - 1,
        "all_original_probe_instruction_bytes_unchanged": True,
        "other_sections_unchanged": True,
        "other_tool_files_unchanged": True,
        "source_library_sha256": sha(original_library),
        "candidate_library_sha256": sha(repaired),
        "candidate_probe_sha256": sha(new_data),
        "candidate_function_sha256": sha(code(candidate)),
        "commands": commands,
    }
    (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(target / "bin/mssanitizer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tool-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--compiler", required=True, type=Path)
    args = parser.parse_args()
    build(args.source, args.tool_root, args.output, args.compiler)
