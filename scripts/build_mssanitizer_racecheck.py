# Copyright (c) 2026, Lu Lu
# Modified by ryan_li 2026

"""Build an isolated private-UB scanline optimization for the pinned CANN host checker."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

CONTROL_SOURCE = r"""// Copyright (c) 2026, Lu Lu
// Modified by ryan_li 2026
#include "race_sanitizer/alg_framework/mem_event_checker.h"
#include <dlfcn.h>
#include <cassert>
#include <cstddef>
#include <iostream>
#include <string>

using namespace Sanitizer;
using Scanline = void (*)(const MemEventChecker*, MemEventChecker::RaceMemEventsIdx&,
                          MemEventChecker::RaceMemEventsIdx&);
constexpr const char* SYMBOL =
    "_ZNK9Sanitizer15MemEventChecker17ScanlineAlgorithmERSt6vectorISt4pairINS0_12EventIdxInfoES3_ESaIS4_EES7_";

MemEvent Event(MemType memory, uint32_t core, BlockType block, PipeType pipe, AccessType access, uint64_t address,
               uint64_t serial)
{
    SanEvent wire{};
    wire.type = EventType::MEM_EVENT;
    wire.loc.coreId = core;
    wire.loc.blockType = block;
    wire.pipe = pipe;
    wire.serialNo = serial;
    wire.eventInfo.memInfo.memType = memory;
    wire.eventInfo.memInfo.opType = access;
    wire.eventInfo.memInfo.addr = address;
    wire.eventInfo.memInfo.blockNum = 1;
    wire.eventInfo.memInfo.blockSize = 32;
    wire.eventInfo.memInfo.repeatTimes = 1;
    wire.eventInfo.memInfo.maskMode = MaskMode::MASK_NORM;
    MemEvent event(wire);
    event.vt.resize(8 * static_cast<uint32_t>(PipeType::SIZE), 1);
    event.pipeSerialNo = serial;
    return event;
}

bool Same(const MemEventChecker::RaceMemEventsIdx& lhs, const MemEventChecker::RaceMemEventsIdx& rhs)
{
    if (lhs.size() != rhs.size()) return false;
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (lhs[i].first.eventIdx != rhs[i].first.eventIdx || lhs[i].second.eventIdx != rhs[i].second.eventIdx ||
            lhs[i].first.dynamicErrorIdx != rhs[i].first.dynamicErrorIdx ||
            lhs[i].second.dynamicErrorIdx != rhs[i].second.dynamicErrorIdx)
            return false;
    }
    return true;
}

int main(int argc, char** argv)
{
    assert(argc == 2);
    static_assert(sizeof(MemEvent) == 224, "Installed CANN MemEvent ABI differs");
    static_assert(offsetof(MemEvent, loc) == 168, "Installed CANN location ABI differs");
    void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) throw std::runtime_error(dlerror());
    auto original = reinterpret_cast<Scanline>(dlsym(library, SYMBOL));
    if (!original) throw std::runtime_error(dlerror());
    for (const std::string mode : {"cross_gm", "cross_ub", "inner_ub", "single_pipe_ub", "mixed_ub", "a2_ub",
                                   "gm_nonoverlap", "gm_with_ub", "dynamic_ub"}) {
        MemEventChecker checker;
        auto kind = mode == "mixed_ub" ? KernelType::MIX : KernelType::AIVEC;
        auto device = mode == "a2_ub" ? DeviceType::ASCEND_910B1 : DeviceType::ASCEND_950PR_950z;
        auto check = mode == "inner_ub"         ? RaceCheckType::SINGLE_BLOCK_CHECK
                     : mode == "single_pipe_ub" ? RaceCheckType::SINGLE_PIPE_CHECK
                                                : RaceCheckType::CROSS_BLOCK_CHECK;
        checker.Init(kind, device, check);
        auto memory = mode.find("gm") != std::string::npos ? MemType::GM : MemType::UB;
        auto reader_core = (mode == "inner_ub" || mode == "single_pipe_ub" || mode == "mixed_ub") ? 0U : 1U;
        auto writer_block = mode == "mixed_ub" ? BlockType::AICUBE : BlockType::AIVEC;
        auto reader_pipe = mode == "single_pipe_ub" ? PipeType::PIPE_MTE2 : PipeType::PIPE_V;
        auto writer = Event(memory, 0, writer_block, PipeType::PIPE_MTE2, AccessType::WRITE, 1024, 1);
        auto reader = Event(memory, reader_core, BlockType::AIVEC, reader_pipe, AccessType::READ,
                            mode == "gm_nonoverlap" ? 2048 : 1024, 2);
        if (mode == "dynamic_ub") {
            writer.isDynamic = true;
            writer.dynamicMemInfo.memType = MemType::UB;
            writer.dynamicMemInfo.minAddr = 1024;
            writer.dynamicMemInfo.maxAddr = 1056;
        }
        if (mode == "gm_with_ub") {
            checker.PushEvent(Event(MemType::UB, 0, BlockType::AIVEC, PipeType::PIPE_MTE2, AccessType::WRITE, 0, 3));
        }
        uint32_t writer_pipe = GetPipeIdxByMemEvent<RaceCheckType::CROSS_BLOCK_CHECK>(writer, kind, device);
        uint32_t read_pipe = GetPipeIdxByMemEvent<RaceCheckType::CROSS_BLOCK_CHECK>(reader, kind, device);
        if (check == RaceCheckType::SINGLE_BLOCK_CHECK || check == RaceCheckType::SINGLE_PIPE_CHECK) {
            writer_pipe = static_cast<uint32_t>(writer.pipe);
            read_pipe = static_cast<uint32_t>(reader.pipe);
        }
        writer.vt.at(writer_pipe) = 2;
        reader.vt.at(read_pipe) = 2;
        checker.PushEvent(writer);
        checker.PushEvent(reader);
        MemEventChecker::RaceMemEventsIdx before, after, dcci_before, dcci_after;
        original(&checker, before, dcci_before);
        checker.ScanlineAlgorithm(after, dcci_after);
        assert(Same(before, after) && Same(dcci_before, dcci_after));
        if (mode == "cross_gm" || mode == "inner_ub" || mode == "mixed_ub" || mode == "a2_ub" || mode == "gm_with_ub")
            assert(!before.empty());
        if (mode == "cross_ub" || mode == "gm_nonoverlap" || mode == "dynamic_ub") assert(before.empty());
        std::cout << mode << " baseline_pairs=" << before.size() << " candidate_pairs=" << after.size()
                  << " event_count=" << checker.events_.size() << '\n';
    }
}
"""

ROOT = Path(__file__).resolve().parent
LIBRARY_SHA256 = "5c1e45540913d1f430e5d52a364a982b250971cce270d03069a611a965770014"
HEADERS = {
    "race_sanitizer/alg_framework/mem_event_checker.h": "bd0c50efbee998464f6ca24ed04d73969bf78dba22a4632f8f364ce16404d859",
    "core/framework/event_def.h": "6671ab5805b1d50929008b0ee880eaecdfb76a4aaa5ede579fab2ec47b66edc0",
    "core/framework/arch_def.h": "13d4141934575d51beb975758c0dd05e41625311ff27ce2618b044b2b3f4f3f0",
    "core/framework/record_defs.h": "61fdeeed854c872c9f2a09012275df35602c166f84ae135e65c7f5ef3fe1220b",
    "core/framework/platform_config.h": "256d14ee580ed8034ca2afddc1b77ed7874c05a16dbb447462c54fa7e66dd78c",
    "core/framework/vector_clock.h": "6fb4b881e6c97a90e23fd9819acf98be977a5617de77f47d17fcd11b9b97ffdc",
    "core/framework/pipeline_replayer.h": "3c10c66d757afae81816505b913c17d84534b4638c27169e51023679d9d30043",
    "include/sanitizer_report.h": "8ce293b45573c6f418cc00c7b549ad401962cd5f2b2b29b75c37ed5a3a492abc",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(source, tool_root, output, cann_include):
    source, tool_root, output, cann_include = (
        Path(path).resolve() for path in (source, tool_root, output, cann_include)
    )
    headers = source / "csrc"
    library = tool_root / "lib64/libascend_san.so"
    if sha(library) != LIBRARY_SHA256:
        raise ValueError("Host checker differs from the validated library; use its matching official build")
    if any(sha(headers / name) != digest for name, digest in HEADERS.items()):
        raise ValueError("Checker ABI headers differ from the validated source")
    if not (cann_include / "securec.h").is_file():
        raise ValueError("cann-include must contain the installed securec.h")
    if output.exists() or output.is_relative_to(source) or output.is_relative_to(tool_root):
        raise ValueError("Output must be new and outside the input source and installed tool")
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("Install the host g++ compiler before building this tool copy")
    output.mkdir(parents=True)
    control_source = output / "racecheck_controls.cpp"
    control_source.write_text(CONTROL_SOURCE)
    flags = [
        compiler,
        "-std=c++17",
        "-O2",
        "-g",
        "-D__FILENAME__=__FILE__",
        "-I" + str(headers),
        "-I" + str(headers / "include"),
        "-I" + str(cann_include),
    ]
    candidate = output / "libep16_racecheck_host.so"
    controls = output / "racecheck_controls"
    commands = [
        [*flags, "-shared", "-fPIC", str(ROOT / "sanitizer/racecheck_private_ub.cpp"), "-ldl", "-o", str(candidate)],
        [
            *flags,
            str(control_source),
            "-L" + str(library.parent),
            "-lascend_san",
            "-ldl",
            "-Wl,-rpath," + str(library.parent),
            "-o",
            str(controls),
        ],
    ]
    with (output / "build.log").open("w") as log:
        for command in commands:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    environment = dict(
        os.environ,
        LD_LIBRARY_PATH=str(library.parent) + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
        LD_PRELOAD=str(candidate),
    )
    with (output / "controls.log").open("w") as log:
        subprocess.run([str(controls), str(library)], env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    control_log = (output / "controls.log").read_text()
    if control_log.count("baseline_pairs=") != 9 or control_log.count("[EP16 RACECHECK HOST]") != 5:
        raise RuntimeError("All nine original/candidate controls must complete")
    target = output / "mssanitizer"
    shutil.copytree(tool_root, target, symlinks=False)
    shutil.copyfile(candidate, target / "lib64" / candidate.name)
    wrapper = target / "bin/mssanitizer"
    body = wrapper.read_text()
    command = '${BIN_PATH}/mssanitizer.bin "$@"'
    if body.count(command) != 1:
        raise ValueError("The installed launcher differs from the validated tool")
    wrapper.write_text(
        body.replace(
            command,
            'export LD_PRELOAD="${LIB_PATH}/libep16_racecheck_host.so${LD_PRELOAD:+:${LD_PRELOAD}}"\nexec ' + command,
        )
    )
    if sha(target / "lib64/libascend_san.so") != sha(library):
        raise RuntimeError("The original checker library must remain unchanged")
    identity = {
        "original_library_sha256": sha(library),
        "candidate_library_sha256": sha(candidate),
        "source_sha256": sha(ROOT / "sanitizer/racecheck_private_ub.cpp"),
        "controls_source_sha256": sha(control_source),
        "headers_sha256": HEADERS,
        "controls": 9,
        "commands": commands,
    }
    (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(target / "bin/mssanitizer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tool-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cann-include", required=True, type=Path)
    args = parser.parse_args()
    build(args.source, args.tool_root, args.output, args.cann_include)
