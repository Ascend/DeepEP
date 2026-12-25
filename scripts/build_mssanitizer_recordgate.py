# Copyright (c) 2026, Lu Lu
# Modified by ryan_li 2026

"""Build an opt-in, all-rank recording-header gate for the pinned isolated tool."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

CONTROL_SOURCES = {
    "recordgate_fixture.cpp": r"""// Copyright (c) 2026, Lu Lu
// Modified by ryan_li 2026
// Synthetic CPU fixture only; no assumptions about native object layout.
#include <cstdlib>
#include <unistd.h>
#include <chrono>
#include <string>
struct Fixture {
    unsigned long dim;
    unsigned char memory;
};
extern "C" void fixture_init(void*, unsigned long) asm("_ZN19SanitizerLaunchInit4InitEm");
extern "C" bool fixture_headers(const void*, unsigned char*) asm("_ZNK19SanitizerLaunchInit13BlockHeadsH2DEPh");
extern "C" unsigned char* fixture_process(void*) asm("_ZN19SanitizerLaunchInit7ProcessEv");
extern "C" void fixture_init(void* self, unsigned long dim)
{
    static_cast<Fixture*>(self)->dim = dim;
}
extern "C" bool fixture_headers(const void*, unsigned char* memory)
{
    const char* delay = getenv("FIXTURE_DELAY_US");
    if (delay) usleep(strtoul(delay, nullptr, 10));
    *memory = 0xa5;
    return !getenv("FIXTURE_HEADER_FALSE");
}
extern "C" unsigned char* fixture_process(void* self)
{
    auto object = static_cast<Fixture*>(self);
    if (object->dim == 0) return nullptr;
    return fixture_headers(object, &object->memory) ? &object->memory : nullptr;
}
extern "C" int fixture_entry(unsigned long dim)
{
    Fixture object{};
    fixture_init(&object, dim);
    auto result = fixture_process(&object);
    return (dim == 0 || getenv("FIXTURE_HEADER_FALSE")) ? result == nullptr
                                                        : result == &object.memory && *result == 0xa5;
}

using FixtureClock = std::chrono::steady_clock;
thread_local FixtureClock::time_point response_ready;
thread_local std::string response_payload;
thread_local unsigned response_calls;
extern "C" long fixture_wait(const void*, std::string&, unsigned) asm(
    "_ZNK12LocalProcess4WaitERNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEj");
extern "C" bool fixture_interact(unsigned, const std::string&, void*) asm(
    "_ZN14InteractHelper8InteractINSt7__cxx1112basic_stringIcSt11char_"
    "traitsIcESaIcEEE20KernelRecordResponseLj600EEEb10PacketTypeRKT_RT0_");
extern "C" long fixture_wait(const void*, std::string& output, unsigned)
{
    ++response_calls;
    output.clear();
    if (getenv("FIXTURE_RESPONSE_NEVER") || FixtureClock::now() < response_ready) return 0;
    output = response_payload;
    return static_cast<long>(output.size());
}
extern "C" bool fixture_interact(unsigned, const std::string&, void* response)
{
    const char* value = getenv("FIXTURE_WAIT_TIMEOUT");
    return fixture_wait(nullptr, *static_cast<std::string*>(response), value ? strtoul(value, nullptr, 10) : 600) > 0;
}
extern "C" int fixture_response_entry(unsigned packet, unsigned bytes, std::string* output)
{
    const char* delay = getenv("FIXTURE_RESPONSE_DELAY_MS");
    response_ready = FixtureClock::now() + std::chrono::milliseconds(delay ? strtoul(delay, nullptr, 10) : 40);
    response_payload.assign(bytes, 'x');
    if (bytes > 4) response_payload[3] = '\0';
    response_calls = 0;
    bool result = fixture_interact(packet, "unchanged-record", output);
    if (result && *output != response_payload) return -1;
    // The scoped override must not escape the Interact call.
    response_ready = FixtureClock::now() + std::chrono::milliseconds(40);
    std::string outside;
    if (fixture_wait(nullptr, outside, 600) != 0) return -2;
    return result ? 1 : 0;
}
""",
    "recordgate_driver.cpp": r"""// Copyright (c) 2026, Lu Lu
// Modified by ryan_li 2026
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <chrono>
#include <unistd.h>
int main(int argc, char** argv)
{
    if (argc != 5) return 2;
    if (strcmp(argv[1], "launch") == 0) {
        const char* previous = getenv("LD_PRELOAD");
        std::string value = std::string(argv[2]) + ":" + (previous ? previous : "");
        if (setenv("LD_PRELOAD", value.c_str(), 1)) return 3;
        if (setenv("FIXTURE_UNRELATED", "preserved", 1)) return 4;
        execl(argv[0], argv[0], "worker", argv[2], argv[3], argv[4], nullptr);
        return 5;
    }
    if (strcmp(argv[1], "response") != 0 &&
        strcmp(getenv("FIXTURE_UNRELATED") ? getenv("FIXTURE_UNRELATED") : "", "preserved"))
        return 6;
    void* library = dlopen(argv[2], RTLD_NOW | RTLD_GLOBAL);
    if (!library) {
        fprintf(stderr, "%s\n", dlerror());
        return 7;
    }
    if (strcmp(argv[1], "response") == 0) {
        auto response =
            reinterpret_cast<int (*)(unsigned, unsigned, std::string*)>(dlsym(library, "fixture_response_entry"));
        if (!response) return 8;
        std::string output;
        auto start = std::chrono::steady_clock::now();
        int result = response(strtoul(argv[3], nullptr, 10), strtoul(argv[4], nullptr, 10), &output);
        double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        bool expected = getenv("FIXTURE_EXPECT_FAILURE") ? result == 0 && output.empty() : result == 1;
        printf("FIXTURE_RESPONSE result=%d bytes=%zu elapsed_ms=%.6f passed=%d\n", result, output.size(), elapsed_ms,
               expected);
        return expected ? 0 : 9;
    }
    auto call = reinterpret_cast<int (*)(unsigned long)>(dlsym(library, "fixture_entry"));
    if (!call) return 8;
    unsigned long dim = strtoul(argv[3], nullptr, 10);
    int repeats = atoi(argv[4]);
    for (int i = 0; i < repeats; ++i)
        if (call(dim) != 1) return 9;
    printf("FIXTURE_OK rank=%s dim=%lu repeats=%d preload=%s\n", getenv("RANK"), dim, repeats, getenv("LD_PRELOAD"));
    return 0;
}
""",
}

ROOT = Path(__file__).resolve().parent / "sanitizer"
INJECTION_SHA256 = "ee257369c1c0747217e5f6aae10871dc472f12381dbaa8257b59a31729312e50"
SYMBOLS = (
    "_ZN19SanitizerLaunchInit4InitEm",
    "_ZNK19SanitizerLaunchInit13BlockHeadsH2DEPh",
    "_ZN19SanitizerLaunchInit7ProcessEv",
)
RESPONSE_SYMBOLS = (
    "_ZN14InteractHelper8InteractINSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE20KernelRecordResponseLj600EEEb10PacketTypeRKT_RT0_",
    "_ZNK12LocalProcess4WaitERNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEj",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(directory):
    return {str(path.relative_to(directory)): sha(path) for path in directory.rglob("*") if path.is_file()}


def controls(build, shim, fixture, driver):
    base = dict(
        os.environ,
        LD_PRELOAD=str(shim),
        EP16_RECORD_GATE_ENABLE="1",
        EP16_RECORD_GATE_TIMEOUT="5",
        WORLD_SIZE="16",
    )
    results = []
    processes = []
    with (build / "controls.log").open("w") as log:
        try:
            gate = build / "cpu-gate"
            for rank in range(16):
                environment = dict(
                    base,
                    RANK=str(rank),
                    EP16_RECORD_GATE_ROOT=str(gate),
                    FIXTURE_DELAY_US=str(rank * 10000),
                )
                processes.append(
                    subprocess.Popen(
                        [str(driver), "launch", str(fixture), "56", "3"],
                        env=environment,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                )
            outputs = []
            for rank, process in enumerate(processes):
                output, _ = process.communicate(timeout=20)
                log.write(output)
                log.flush()
                if process.returncode or f"preload={shim}:" not in output:
                    raise RuntimeError(f"Rank {rank} failed the native delegation control")
                if output.count("phase=headers_ready") != 3 or output.count("phase=released") != 3:
                    raise RuntimeError(f"Rank {rank} must complete three header epochs")
                outputs.append(output)
            for epoch in range(1, 4):
                ready, release = [], []
                for output in outputs:
                    ready.append(int(re.search(rf"phase=headers_ready .*epoch={epoch} .*mono_ns=(\d+)", output)[1]))
                    release.append(int(re.search(rf"phase=released .*epoch={epoch} .*mono_ns=(\d+)", output)[1]))
                if min(release) < max(ready) or len(list((gate / f"epoch_{epoch}").glob("ready_*"))) != 16:
                    raise RuntimeError("A rank was released before all native headers completed")
                results.append(
                    dict(
                        name=f"all16_epoch{epoch}",
                        passed=True,
                        ready_skew_ms=(max(ready) - min(ready)) / 1e6,
                        release_skew_ms=(max(release) - min(release)) / 1e6,
                    )
                )
            for name, dimension, changes in (
                ("disabled", "56", {"EP16_RECORD_GATE_ENABLE": "0"}),
                ("other_dimension", "8", {}),
                ("skipped_process", "0", {}),
                ("original_header_false", "56", {"FIXTURE_HEADER_FALSE": "1"}),
            ):
                environment = dict(base, RANK="0", EP16_RECORD_GATE_ROOT=str(build / name), **changes)
                result = subprocess.run(
                    [str(driver), "launch", str(fixture), dimension, "1"],
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                log.write(result.stdout + result.stderr)
                log.flush()
                if result.returncode or "phase=headers_ready" in result.stderr or (build / name).exists():
                    raise RuntimeError(f"Unchanged delegation failed: {name}")
                if name == "disabled" and f"preload={fixture}:{shim}" not in result.stdout:
                    raise RuntimeError("Disabled mode must preserve preload ordering")
                results.append(dict(name=name, passed=True))
            for name, changes, expected in (
                ("missing_peers", {}, "all_rank_header_timeout"),
                ("invalid_rank", {"RANK": "16"}, "invalid_numeric_environment"),
                ("invalid_world", {"WORLD_SIZE": "15"}, "invalid_numeric_environment"),
                ("stale_duplicate", {}, "duplicate_or_unwritable_marker"),
            ):
                directory = build / name
                if name == "stale_duplicate":
                    (directory / "epoch_1").mkdir(parents=True)
                    (directory / "epoch_1/ready_0").touch()
                environment = dict(
                    base,
                    RANK="0",
                    EP16_RECORD_GATE_TIMEOUT="1",
                    EP16_RECORD_GATE_ROOT=str(directory),
                )
                environment.update(changes)
                result = subprocess.run(
                    [str(driver), "launch", str(fixture), "56", "1"],
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                log.write(result.stdout + result.stderr)
                log.flush()
                if result.returncode != 86 or f"failed={expected}" not in result.stderr:
                    raise RuntimeError(f"Invalid gate input was not rejected: {name}")
                results.append(dict(name=name, passed=True))
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait()
    return results


def response_controls(build, shim, fixture, driver):
    base = dict(os.environ, LD_PRELOAD=str(shim), EP16_RECORD_GATE_ENABLE="1")
    checked = []
    with (build / "response-controls.log").open("w") as log:
        for name, packet, size, changes, marker in (
            ("delayed_response", "1001", "23", {}, True),
            ("binary_large_response", "1001", "65536", {}, True),
            (
                "deadline",
                "1001",
                "23",
                {"EP16_RECORD_RESPONSE_TIMEOUT": "1", "FIXTURE_RESPONSE_NEVER": "1", "FIXTURE_EXPECT_FAILURE": "1"},
                True,
            ),
            ("disabled", "1001", "23", {"EP16_RECORD_GATE_ENABLE": "0", "FIXTURE_EXPECT_FAILURE": "1"}, False),
            ("other_packet", "1002", "23", {"FIXTURE_EXPECT_FAILURE": "1"}, False),
            ("other_wait_timeout", "1001", "23", {"FIXTURE_WAIT_TIMEOUT": "30", "FIXTURE_EXPECT_FAILURE": "1"}, False),
        ):
            result = subprocess.run(
                [str(driver), "response", str(fixture), packet, size],
                env=dict(base, **changes),
                capture_output=True,
                text=True,
                timeout=5,
            )
            log.write(result.stdout + result.stderr)
            log.flush()
            elapsed = re.search(r"elapsed_ms=([0-9.]+)", result.stdout)
            if result.returncode or not elapsed:
                raise RuntimeError(f"Native response delegation failed: {name}")
            if ("[EP16 RECORD RESPONSE]" in result.stderr) != marker:
                raise RuntimeError(f"Unexpected response override scope: {name}")
            ms = float(elapsed[1])
            if name == "deadline" and not 1000 <= ms < 2500:
                raise RuntimeError("The response deadline must measure elapsed time")
            if name in ("delayed_response", "binary_large_response") and ms < 40:
                raise RuntimeError("The response must not complete before its actual delivery")
            checked.append(dict(name=name, passed=True, elapsed_ms=ms))
    return checked


def build(tool_root, output):
    tool_root, output = (Path(path).resolve() for path in (tool_root, output))
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("Run the pinned ABI controls on Linux x86_64")
    if output.exists() or output.is_relative_to(tool_root):
        raise ValueError("Output must be new and outside the input tool")
    injection = tool_root / "lib64/libmssanitizer_injection.so"
    if sha(injection) != INJECTION_SHA256:
        raise ValueError("Use the validated 96-GiB isolated capacity tool; unsupported injection ABI")
    prefix = 'export LD_PRELOAD="${LIB_PATH}/libep16_racecheck_host.so'
    wrapper = (tool_root / "bin/mssanitizer").read_text()
    if wrapper.count(prefix) != 1:
        raise ValueError("Expected the isolated private-UB tool wrapper")
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("Install the host g++ compiler before building this tool copy")
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(injection)], text=True)
    if not all(symbol in symbols for symbol in SYMBOLS + RESPONSE_SYMBOLS):
        raise ValueError("The native Init/Process/header ABI is not exported")
    init_assembly = subprocess.check_output(
        ["objdump", "-d", "--disassemble=__sanitizer_init", str(injection)], text=True
    )
    process_assembly = subprocess.check_output(
        ["objdump", "-d", f"--disassemble={SYMBOLS[2]}", str(injection)], text=True
    )
    if f"<{SYMBOLS[0]}@plt>" not in init_assembly or f"<{SYMBOLS[1]}@plt>" not in process_assembly:
        raise ValueError("The native ABI calls must remain interposable PLT calls")
    response_assembly = subprocess.check_output(
        ["objdump", "-d", f"--disassemble={RESPONSE_SYMBOLS[0]}", str(injection)], text=True
    )
    if f"<{RESPONSE_SYMBOLS[1]}@plt>" not in response_assembly:
        raise ValueError("The native response Wait must remain an interposable PLT call")
    original = hashes(tool_root)
    output.mkdir(parents=True)
    for name, text in CONTROL_SOURCES.items():
        (output / name).write_text(text)
    (output / "native-init-plt.asm").write_text(init_assembly)
    (output / "native-process-plt.asm").write_text(process_assembly)
    (output / "native-response-wait-plt.asm").write_text(response_assembly)
    shim = output / "libep16_recordgate.so"
    fixture = output / "libmssanitizer_injection.so"
    driver = output / "recordgate_driver"
    flags = [compiler, "-std=c++17", "-O2", "-g", "-Wall", "-Wextra", "-Werror"]
    commands = [
        [*flags, "-fPIC", "-shared", str(ROOT / "recordgate_probe.cpp"), "-ldl", "-o", str(shim)],
        [*flags, "-fPIC", "-shared", str(output / "recordgate_fixture.cpp"), "-o", str(fixture)],
        [*flags, str(output / "recordgate_driver.cpp"), "-ldl", "-o", str(driver)],
    ]
    with (output / "build.log").open("w") as log:
        for command in commands:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    fixture_assembly = subprocess.check_output(["objdump", "-d", str(fixture)], text=True)
    if not all(f"<{symbol}@plt>" in fixture_assembly for symbol in SYMBOLS[:2] + RESPONSE_SYMBOLS):
        raise RuntimeError("CPU fixture must exercise all four native PLT entry points")
    (output / "fixture-plt.asm").write_text(fixture_assembly)
    checked = controls(output, shim, fixture, driver)
    checked_response = response_controls(output, shim, fixture, driver)
    target = output / "mssanitizer"
    shutil.copytree(tool_root, target, symlinks=False)
    shutil.copyfile(shim, target / "lib64/libep16_recordgate.so")
    (target / "bin/mssanitizer").write_text(
        wrapper.replace(
            prefix, 'export LD_PRELOAD="${LIB_PATH}/libep16_recordgate.so:${LIB_PATH}/libep16_racecheck_host.so'
        )
    )
    candidate = hashes(target)
    if set(candidate) - set(original) != {"lib64/libep16_recordgate.so"}:
        raise RuntimeError("Only the recording gate library may be added")
    if [name for name in original if candidate.get(name) != original[name]] != ["bin/mssanitizer"]:
        raise RuntimeError("Every input tool library must remain unchanged")
    identity = dict(
        controls=checked,
        response_controls=checked_response,
        native_libraries_unchanged=True,
        added_files=["lib64/libep16_recordgate.so"],
        changed_files=["bin/mssanitizer"],
        files_sha256=candidate,
        probe_sha256=sha(shim),
        sources_sha256={
            name: sha(ROOT / name if name == "recordgate_probe.cpp" else output / name)
            for name in ("recordgate_probe.cpp", "recordgate_fixture.cpp", "recordgate_driver.cpp")
        },
        builder_sha256=sha(Path(__file__)),
        commands=commands,
    )
    (output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(target / "bin/mssanitizer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.tool_root, args.output)
