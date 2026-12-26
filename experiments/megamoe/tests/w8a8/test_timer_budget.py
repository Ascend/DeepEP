"""Exercise native timer sizing and validation without allocating device memory."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("mode", ["product", "detail", "train"])
def test_timer_budget(tmp_path, mode):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("C++17 compiler required")
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    utils = (csrc / "host_utils.hpp").read_text(encoding="utf8")
    ops = utils[utils.index("template <typename T, typename U>\nconstexpr auto CeilDiv"):utils.index("inline PlatformInfo GetPlatformInfo")]
    native = (csrc / "forward.cpp").read_text(encoding="utf8")
    start = native.index("torch::Tensor AllocateW8A8Timer(")
    body = native[start:native.index("    auto timer = torch::zeros", start)]
    body = body.replace("torch::Tensor AllocateW8A8Timer(", "Size AllocateW8A8Timer(")
    source = tmp_path / "timer.cpp"
    source.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp"
#include "kernels/mega_moe/timer/ascend_timer.hpp"

namespace torch {
struct Tensor {
    int64_t m, h;
    int64_t size(int i) const { return i ? h : m; }
};
}
template<class... Args> void check(bool ok, Args... args)
{
    if (ok) return;
    std::ostringstream message;
    (message << ... << args);
    throw std::runtime_error(message.str());
}
#define TORCH_CHECK check
struct Size { int64_t required, limit, capacity; };
""" + ops + body + r"""
    return {requiredBytes, limitBytes, capacity};
}

Size measure(int groups, bool backward, int rows=78080, bool large=true, int slots=16, bool fp32Topk=false)
{
    const int f = large ? 2560 : 1792;
    auto plan = AllocateW8A8Timer({4096, large ? 7168 : 3584}, groups, rows, f, slots, 8,
                                  fp32Topk, backward, false, 4096 * f, true);
    std::printf("AIC=%d F=%d backward=%d slots=%lld required=%lld limit=%lld\n", groups, f, backward,
                (long long)plan.capacity, (long long)plan.required, (long long)plan.limit);
    return plan;
}

template<class F> void rejects(F operation, const char* reason)
{
    try { operation(); }
    catch (const std::runtime_error& error) {
        assert(std::string(error.what()).find(reason) != std::string::npos);
        return;
    }
    assert(false);
}

int main()
{
    rejects([] { measure(0, false); }, "unsupported W8A8 Timer AIC count");
    rejects([] { measure(65, false); }, "unsupported W8A8 Timer AIC count");
    rejects([] { measure(32, false, 2000000); }, "records per type, limit 16384");
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    assert(measure(32, false).capacity == 2048);
    assert(measure(32, true).capacity == 4096);
    assert(measure(36, false).limit == 1536LL * 1024 * 1024);
#else
    assert(measure(32, false, 78080, false).required == 289124480);
    assert(measure(32, true, 78080, false).required == 123973760);
    assert(measure(32, true, 78080, false).limit == 640LL * 1024 * 1024);
    for (int groups : {32, 36}) {
        auto f = measure(groups, false), b = measure(groups, true);
        assert(measure(groups, false, 78080, true, 16, true).required == f.required);
        assert(measure(groups, true, 78080, true, 16, true).required == b.required);
        assert(f.limit == 640LL * 1024 * 1024 && b.limit == f.limit);
        assert(f.capacity == 960 && b.capacity == (groups == 32 ? 576 : 512));
        assert(f.required == (groups == 32 ? 309768320 : 348489344));
        assert(b.required == (groups == 32 ? 185905280 : 185919104));
    }
    assert(measure(32, false, 156160, false).required <= 640LL * 1024 * 1024);
    rejects([] { measure(32, false, 200000); }, "bytes, limit 671088640 bytes");
    rejects([] { measure(32, false, 180000, true, 64); }, "bytes, limit 671088640 bytes");
#endif
}
""", encoding="utf8")
    exe = tmp_path / ("timer.exe" if os.name == "nt" else "timer")
    flags = ["-DDEEPEP_MEGAMOE_TIMER"]
    if mode != "train":
        flags.append("-DDEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY=1")
    if mode == "detail":
        flags.append("-DDEEPEP_MEGAMOE_TIMER_DETAIL")
    cmd = [compiler] if compiler else [zig, "c++"]
    subprocess.run([*cmd, "-std=c++17", "-UNDEBUG", *flags, "-I" + str(csrc), str(source), "-o", str(exe)],
                   check=True, timeout=120)
    subprocess.run([str(exe)], check=True, timeout=20)
