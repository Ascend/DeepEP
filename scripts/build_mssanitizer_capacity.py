# Copyright (c) 2026, Lu Lu
# Modified by ryan_li 2026

"""Raise the pinned injection library's recording limit in an isolated tool copy."""

import argparse
import ctypes
import hashlib
import json
import mmap
from pathlib import Path
import platform
import shutil
import struct

LIBRARY_SHA256 = "5f00d6943db9a49c7d634999c4724e2a1d076fa688a1e57836c596f364f5f550"
ORIGINAL_LIMIT_MB = 24 * 1024
LIMIT_MB = 96 * 1024
# SanitizerLaunchInit::AssignGlobalHead(), installed x86_64 library.
COMPARE_ADDRESS = 0x208FDB
DIAGNOSTIC_ADDRESS = 0x209822
PER_BLOCK_ADDRESS = 0x208FCD


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_offset(data, address, size):
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError("Expected the pinned little-endian ELF64 library")
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", data)
    if header[2] != 62:
        raise ValueError("Expected the pinned x86_64 injection library")
    segments = [struct.unpack_from("<IIQQQQQQ", data, header[5] + i * header[9]) for i in range(header[10])]
    matches = [
        row[2] + address - row[3]
        for row in segments
        if row[0] == 1 and row[1] & 1 and row[3] <= address and address + size <= row[3] + row[5]
    ]
    if len(matches) != 1:
        raise ValueError("The capacity instruction must belong to one executable load segment")
    return matches[0]


def repair(data):
    if sha(data) != LIBRARY_SHA256:
        raise ValueError("Injection library differs from the validated build; use its matching official tool")
    patches = [
        (
            COMPARE_ADDRESS,
            bytes.fromhex("48 81 fe 00 60 00 00"),
            bytes.fromhex("48 81 fe") + struct.pack("<I", LIMIT_MB),
        ),
        (DIAGNOSTIC_ADDRESS, bytes.fromhex("68 00 60 00 00"), bytes.fromhex("68") + struct.pack("<I", LIMIT_MB)),
    ]
    per_block = file_offset(data, PER_BLOCK_ADDRESS, 6)
    if data[per_block : per_block + 6] != bytes.fromhex("48 3d ff 1f 00 00"):
        raise ValueError("The independent 1..8192 MB per-block admission check has changed")
    result = bytearray(data)
    allowed = set()
    for address, old, new in patches:
        offset = file_offset(data, address, len(old))
        if data[offset : offset + len(old)] != old:
            raise ValueError("The installed capacity instructions have changed")
        result[offset : offset + len(old)] = new
        allowed.update(offset + i for i, (left, right) in enumerate(zip(old, new)) if left != right)
    changed = {i for i, (left, right) in enumerate(zip(data, result)) if left != right}
    if len(result) != len(data) or changed != allowed or len(changed) != 4:
        raise RuntimeError("Only the four bytes in the two capacity constants may change")
    return bytes(result), sorted(changed)


def guard_controls(original, candidate):
    """Execute the actual admission instructions without initializing an NPU."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("Run the pinned instruction controls on the Linux x86_64 host")

    def function(data):
        compare = file_offset(data, COMPARE_ADDRESS, 7)
        per_block = file_offset(data, PER_BLOCK_ADDRESS, 6)
        # SysV inputs: rdi=singleBlockSize, rsi=totalCacheSize. The installed
        # subtraction/compare checks 1..8192 before comparing the total limit.
        code = (
            bytes.fromhex("48 89 f8 48 83 e8 01")
            + data[per_block : per_block + 6]
            + bytes.fromhex("77 0e")
            + data[compare : compare + 7]
            + bytes.fromhex("0f 96 c0 0f b6 c0 c3 31 c0 c3")
        )
        memory = mmap.mmap(-1, len(code), prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
        memory.write(code)
        pointer = ctypes.addressof(ctypes.c_char.from_buffer(memory))
        return memory, ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64)(pointer)

    old_memory, old = function(original)
    new_memory, new = function(candidate)
    cases = [
        (100, 16800, 1, 1),
        (146, 24528, 1, 1),
        (147, 24696, 0, 1),
        (224, 37632, 0, 1),
        (256, 43008, 0, 1),
        (512, 86016, 0, 1),
        (1, ORIGINAL_LIMIT_MB, 1, 1),
        (1, LIMIT_MB, 0, 1),
        (1, LIMIT_MB + 1, 0, 0),
        (0, 0, 0, 0),
        (8192, 8192, 1, 1),
        (8193, 8193, 0, 0),
    ]
    results = []
    try:
        for block, total, expected_old, expected_new in cases:
            observed = old(block, total), new(block, total)
            if observed != (expected_old, expected_new):
                raise RuntimeError(f"Installed instruction control failed: {(block, total, observed)}")
            results.append(dict(single_block_mb=block, total_mb=total, original=observed[0], candidate=observed[1]))
    finally:
        old_memory.close()
        new_memory.close()
    return results


def build(tool_root, output):
    tool_root, output = (Path(path).resolve() for path in (tool_root, output))
    if output.exists() or output.is_relative_to(tool_root):
        raise ValueError("Output must be new and outside the installed or input tool")
    library = tool_root / "lib64/libmssanitizer_injection.so"
    original = library.read_bytes()
    candidate, changed = repair(original)
    controls = guard_controls(original, candidate)
    output.mkdir(parents=True)
    target = output / "mssanitizer"
    shutil.copytree(tool_root, target, symlinks=False)
    (target / "lib64/libmssanitizer_injection.so").write_bytes(candidate)
    identity = dict(
        original_library_sha256=sha(original),
        candidate_library_sha256=sha(candidate),
        original_limit_mb=ORIGINAL_LIMIT_MB,
        record_limit_mb=LIMIT_MB,
        changed_file_offsets=changed,
        unchanged_bytes_outside_constants=True,
        unchanged_record_layout=True,
        controls=controls,
        source_sha256=sha(Path(__file__).read_bytes()),
    )
    (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(target / "bin/mssanitizer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.tool_root, args.output)
