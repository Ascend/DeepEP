"""Build and validate the fix against the pinned Linux msSanitizer ABI."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


CONTROL_SOURCE = r"""#include "core/framework/pipeline_replayer.h"
#include <map>
#include <vector>
#define private public
#include "sync_sanitizer/sync_sanitizer.h"
#undef private
#include <cassert>
#include <dlfcn.h>
#include <iostream>
#include <string>

using namespace Sanitizer;

SanEvent Sync(SyncType operation, bool generated = false)
{
    SanEvent event{};
    event.type = EventType::SYNC_EVENT;
    event.loc.coreId = 0;
    event.loc.blockType = BlockType::AIVEC;
    auto& sync = event.eventInfo.syncInfo;
    sync.opType = operation;
    sync.srcPipe = PipeType::PIPE_V;
    sync.dstPipe = PipeType::PIPE_S;
    sync.eventId = 0;
    sync.isGenerated = generated;
    return event;
}

SanEvent Work(PipeType pipe, AccessType operation = AccessType::READ, uint32_t core = 0,
              BlockType block = BlockType::AIVEC, bool timing = false)
{
    SanEvent event{};
    event.type = timing ? EventType::TIME_EVENT : EventType::MEM_EVENT;
    event.pipe = pipe;
    event.loc.coreId = core;
    event.loc.blockType = block;
    auto& memory = event.eventInfo.memInfo;
    memory.memType = MemType::UB;
    memory.opType = operation;
    memory.addr = 0;
    memory.blockNum = memory.repeatTimes = 1;
    memory.blockSize = 4;
    memory.blockStride = memory.repeatStride = 1;
    memory.dataBits = 8;
    memory.vectorMask = {~uint64_t{0}, ~uint64_t{0}};
    memory.maskMode = MaskMode::MASK_NORM;
    return event;
}

int main(int argc, char** argv)
{
    assert(argc == 2);
    const bool candidate = std::string(argv[1]) == "candidate";
    assert(candidate || std::string(argv[1]) == "baseline");
    void* implementation = dlsym(RTLD_DEFAULT, "_ZN9Sanitizer13SyncSanitizer17DoRedundancyCheckERKNS_8SanEventE");
    Dl_info library{};
    assert(implementation && dladdr(implementation, &library));
    const bool replacement = std::string(library.dli_fname).find("libep16_synccheck_scalar") != std::string::npos;
    assert(replacement == candidate);
    std::cout << "implementation=" << library.dli_fname << '\n';
    auto wait = Sync(SyncType::WAIT_FLAG);
    for (const std::string name : {"no_work", "scalar_load", "scalar_store", "scalar_time", "other_pipe", "other_core",
                                   "other_block", "direct_s"}) {
        SyncSanitizer checker;
        checker.DoRedundancyCheck(wait);
        if (name == "scalar_load") checker.DoRedundancyCheck(Work(PipeType::PIPE_S_CAL));
        if (name == "scalar_store") checker.DoRedundancyCheck(Work(PipeType::PIPE_S_CAL, AccessType::WRITE));
        if (name == "scalar_time")
            checker.DoRedundancyCheck(Work(PipeType::PIPE_S_CAL, AccessType::READ, 0, BlockType::AIVEC, true));
        if (name == "other_pipe") checker.DoRedundancyCheck(Work(PipeType::PIPE_V));
        if (name == "other_core") checker.DoRedundancyCheck(Work(PipeType::PIPE_S_CAL, AccessType::READ, 1));
        if (name == "other_block")
            checker.DoRedundancyCheck(Work(PipeType::PIPE_S_CAL, AccessType::READ, 0, BlockType::AICUBE));
        if (name == "direct_s") checker.DoRedundancyCheck(Work(PipeType::PIPE_S));
        checker.DoRedundancyCheck(wait);
        const bool consumed = name == "direct_s" || (candidate && name.rfind("scalar_", 0) == 0);
        assert(checker.redundancyInfo_.size() == (consumed ? 0U : 2U));
        std::cout << name << " reports=" << checker.redundancyInfo_.size() << '\n';
    }
    SyncSanitizer matching;
    matching.DoMatchCheck(Sync(SyncType::SET_FLAG));
    matching.DoMatchCheck(wait);
    assert(matching.syncEvents_.empty());
    matching.DoMatchCheck(wait);
    assert(matching.syncEvents_.size() == 1);
    std::cout << "unpaired_wait reports=" << matching.syncEvents_.size() << '\n';

    SyncSanitizer full;
    DeviceInfoSummary device{};
    device.device = DeviceType::ASCEND_950PR_950z;
    Config config{};
    config.checkBlockId = CHECK_ALL_BLOCK;
    full.SetDeviceInfo(device, config);
    KernelSummary kernel{};
    kernel.blockDim = 1;
    kernel.kernelType = KernelType::AIVEC;
    assert(full.SetKernelInfo(kernel));
    SanitizerRecord record{};
    record.version = RecordVersion::KERNEL_RECORD;
    for (int round = 0; round < 2; ++round) {
        for (auto event :
             {Work(PipeType::PIPE_V, AccessType::WRITE), Sync(SyncType::SET_FLAG), wait, Work(PipeType::PIPE_S_CAL)}) {
            full.Do(record, {event});
        }
    }
    assert(full.syncEvents_.empty());
    assert(full.redundancyInfo_.size() == (candidate ? 0U : 2U));
    std::cout << "native_Do_roundtrip reports=" << full.redundancyInfo_.size() << '\n';
    std::cout << "CONTROLS_PASSED 10\n";
}
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csrc", type=Path, required=True)
    parser.add_argument("--libdir", type=Path, required=True)
    parser.add_argument("--securec-include", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, libdir = args.csrc.resolve(), args.libdir.resolve()
    out = args.output.resolve()
    native = libdir / "libascend_san.so"
    expected = "5c1e45540913d1f430e5d52a364a982b250971cce270d03069a611a965770014"
    if digest(native) != expected:
        raise RuntimeError("Unsupported msSanitizer ABI; revalidate against its matching headers first")
    headers = {
        "sync_sanitizer/sync_sanitizer.h": "4ac994917d8f95678dcd6a9390b639ae91cc1b529fed6548e526d7d4ce997a30",
        "core/framework/event_def.h": "6671ab5805b1d50929008b0ee880eaecdfb76a4aaa5ede579fab2ec47b66edc0",
        "core/framework/arch_def.h": "13d4141934575d51beb975758c0dd05e41625311ff27ce2618b044b2b3f4f3f0",
    }
    for relative, expected_header in headers.items():
        if digest(source / relative) != expected_header:
            raise RuntimeError(f"Unsupported msSanitizer header ABI: {relative}")
    out.mkdir(parents=True, exist_ok=False)
    control_source = out / "synccheck_scalar_controls.cpp"
    control_source.write_text(CONTROL_SOURCE)
    symbols = subprocess.check_output(["nm", "-D", str(native)], text=True)
    (out / "native-symbols.txt").write_text(symbols)
    target = "_ZN9Sanitizer13SyncSanitizer17DoRedundancyCheckERKNS_8SanEventE"
    assert target in symbols
    (do_symbol,) = [line.split()[-1] for line in symbols.splitlines() if " T " in line and "SyncSanitizer2DoE" in line]
    assembly = subprocess.check_output(["objdump", "-d", "--disassemble=" + do_symbol, str(native)], text=True)
    (out / "native-do.asm").write_text(assembly)
    assert target + "@plt" in assembly, "Native Do does not permit this interposition"
    compiler = shutil.which("g++")
    assert compiler
    flags = [
        compiler,
        "-std=c++17",
        "-O2",
        "-g",
        "-D__FILENAME__=__FILE__",
        "-I" + str(source),
        "-I" + str(source / "include"),
        "-I" + str(source / "core/framework"),
        "-I" + str(args.securec_include.resolve()),
    ]
    here = Path(__file__).resolve().parent
    shim = out / "libep16_synccheck_scalar.so"
    control = out / "synccheck_scalar_controls"
    commands = [
        [*flags, "-fPIC", "-shared", str(here / "synccheck_scalar.cpp"), "-ldl", "-o", str(shim)],
        [
            *flags,
            str(control_source),
            "-L" + str(libdir),
            "-lascend_san",
            "-Wl,-rpath," + str(libdir),
            "-ldl",
            "-o",
            str(control),
        ],
    ]
    with (out / "build.log").open("w") as log:
        for command in commands:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    base = dict(
        os.environ,
        LD_LIBRARY_PATH=os.pathsep.join(path for path in (str(libdir), os.environ.get("LD_LIBRARY_PATH", "")) if path),
    )
    base.pop("LD_PRELOAD", None)
    results = {}
    for mode in ("baseline", "candidate"):
        environment = dict(base)
        if mode == "candidate":
            environment["LD_PRELOAD"] = str(shim)
        with (out / f"{mode}.log").open("w") as log:
            result = subprocess.run([str(control), mode], env=environment, stdout=log, stderr=subprocess.STDOUT)
        results[mode] = {"returncode": result.returncode}
        if result.returncode:
            raise RuntimeError(f"Control failed: {out / (mode + '.log')}")
        print((out / f"{mode}.log").read_text(), end="", flush=True)
    identity = dict(
        native_sha256=digest(native),
        shim_sha256=digest(shim),
        commands=commands,
        results=results,
        sources={str(path): digest(path) for path in (here / "synccheck_scalar.cpp", control_source)},
        headers={str(path.relative_to(source)): digest(path) for path in source.rglob("*.h")},
    )
    (out / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(json.dumps(dict(output=str(out), controls=20, native_plt_verified=True)), flush=True)


if __name__ == "__main__":
    main()
