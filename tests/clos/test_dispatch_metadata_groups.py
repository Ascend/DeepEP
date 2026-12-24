"""Compile the device metadata submission loop against a checked host WQE sink."""

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("bits", [32, 64])
def test_dispatch_metadata_groups(tmp_path, bits):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("a C++17 compiler is required")
    direct = Path(__file__).resolve().parents[2] / "csrc/direct"
    source = (direct / "kernels/dispatch/udma_dispatch_schedule.h").read_text(encoding="utf-8")
    prefix = source[source.index("struct DispatchPrefixCache {") :].split("\n};", 1)[0] + "\n};\n"
    begin = source.index("template <class Sender, class Trace>\nstruct SubmitDispatchChannelMetadata")
    submit = source[begin:].split("\n};", 1)[0] + "\n};\n"
    program = tmp_path / "dispatch_metadata_groups.cpp"
    program.write_text(
        r"""
#include "common/dispatch_channel_metadata.h"
#include "common/types.h"
using namespace ascend_deepep;
using namespace ascend_deepep::udma;
using GM_ADDR = uint64_t;
#define __aicore__ constexpr
namespace AscendC {
template<class T> struct LocalTensor {
    const T* data;
    constexpr T GetValue(unsigned i) const { return data[i]; }
};
}
"""
        + prefix
        + submit
        + r"""
constexpr uint64_t plan = 1ULL << 36, workspace = 2 * plan;
constexpr uint64_t src = 0x1000, idx = 0x2000, weight = 0x10000;
struct Trace { constexpr uint64_t Now() const { return 0; } };
struct Write { unsigned p, field; uint64_t dst, source; unsigned count; };
struct Sender {
    Write writes[6]{};
    unsigned n = 0, flushes = 0;
    constexpr unsigned Count() const { return 2; }
    constexpr unsigned Rank(unsigned p) const { return p ? 1 : 511; }
    constexpr void FlushMetadata() { ++flushes; }
    constexpr void PutChannelOutput(unsigned p, unsigned field, uint64_t row, uint64_t from, unsigned rows) {
        writes[n++] = {p, field, row, from, rows};
    }
    constexpr void PutChannelField(unsigned p, GM_ADDR base, uint64_t offset, uint64_t from, unsigned bytes) {
        writes[n++] = {p, 0, base + offset, from, bytes};
    }
    constexpr bool match(unsigned p, unsigned field, bool direct, uint64_t offset, unsigned width,
                         uint64_t row, uint64_t from, unsigned count) const {
        unsigned found = 0;
        for (unsigned i = 0; i < n; ++i) {
            const auto& w = writes[i];
            if (w.p == p && w.field == (direct ? field : 0) && w.source == from &&
                w.dst == (direct ? row : workspace + offset + row * width) &&
                w.count == (direct ? count : count * width)) ++found;
        }
        return found == 1;
    }
};
// The first group ends on an empty channel, the second is entirely empty.
// An 18-channel launch ends with a partial group. Longer runs also cover dense groups.
constexpr unsigned rows(unsigned p, unsigned ch) {
    if (ch >= 24) return p + 1;
    if (ch >= 7) return ch == 16 && !p ? 3 : 0;
    return (ch + p) % 4;
}
constexpr bool check(unsigned channels, unsigned workers, bool cached, bool weights, bool direct, bool omit, bool compact = true) {
    DispatchTilingData t{};
    t.num_channels = channels; t.num_topk = 8; t.udma_workers_per_peer = workers;
    t.cached_mode = cached; t.has_topk_weights = weights; t.metadata_direct_output = direct;
    t.combine_plan = compact && !cached ? 5 * plan : 0;
    t.omit_topk_output = omit; t.packed_channel_indices = 3 * plan; t.packed_channel_weights = 4 * plan;
    t.src_idx_buffer_offset = src; t.topk_idx_buffer_offset = idx; t.topk_weights_buffer_offset = weight;
    constexpr unsigned stride = 16, index_bytes = 8 * sizeof(topk_idx_t), weight_bytes = 8 * sizeof(float);
    int32_t bases[512]{}, ends[2 * 64]{};
    bases[1] = 19; bases[511] = 37;
    for (unsigned p = 0; p < 2; ++p)
        for (unsigned c = 0, end = 0; c < channels; ++c)
            ends[p * 64 + c] = end += rows(p, c);
    DispatchPrefixCache prefixes{{bases}, {ends}, 64, false};
    Trace trace;
    for (unsigned w = 0; w < workers; ++w) {
        Sender sender;
        SubmitDispatchChannelMetadata<Sender, Trace> post{sender, trace, t, plan, prefixes, workspace, stride};
        for (unsigned c = w; c < channels; c += workers) {
            sender.n = sender.flushes = 0;
            post(c, rows(0, c) + rows(1, c) != 0);
            const bool boundary = c % 8 == 7 || c + 1 == channels;
            if (sender.flushes != unsigned(workers == 1 && boundary)) return false;
            unsigned expected = 0;
            for (unsigned p = 0; p < 2; ++p) {
                const unsigned peer = sender.Rank(p), base = bases[peer], slab = peer * channels * stride;
                unsigned before = 0;
                for (unsigned i = 0; i < c; ++i) before += rows(p, i);
                if (!compact && !cached && rows(p, c)) {
                    ++expected;
                    if (!sender.match(p, kOutputSrcWord, direct, src, 4, base + before,
                                      plan + (slab + c * stride) * 4, rows(p, c))) return false;
                }
                if (workers == 1 && !boundary) continue;
                unsigned count = 0;
                for (unsigned i = workers == 1 ? c / 8 * 8 : c; i <= c; ++i) count += rows(p, i);
                if (!count) continue;
                const unsigned first = before + rows(p, c) - count;
                const uint64_t pos = slab + (workers == 1 ? first : c * stride);
                expected += 1 + weights;
                if (!sender.match(p, kOutputTopkWord, direct && !omit, idx, index_bytes, base + first,
                                  t.packed_channel_indices + pos * index_bytes, count)) return false;
                if (weights && !sender.match(p, kOutputWeightWord, direct, weight, weight_bytes, base + first,
                                             t.packed_channel_weights + pos * weight_bytes, count)) return false;
            }
            if (sender.n != expected) return false;
        }
    }
    return true;
}
// Indexed Fresh still writes one source list per nonempty channel in either publication mode.
static_assert(check(32, 1, false, true, false, false, false));
static_assert(check(18, 2, false, false, true, false, false));
static_assert(check(2, 1, false, true, false, false));
static_assert(check(8, 1, false, false, true, false));
static_assert(check(18, 1, false, true, true, false));
static_assert(check(18, 1, true, true, true, true));
static_assert(check(32, 1, false, true, true, false));
static_assert(check(32, 1, true, true, false, false));
static_assert(check(64, 1, false, true, false, false));
static_assert(check(18, 2, false, true, true, false));
static_assert(check(32, 2, true, true, false, false));

constexpr bool split_span() {
    Trace trace;
    Sender sender;
    DispatchTilingData t{};
    t.num_topk = 128; t.metadata_direct_output = 1; t.has_topk_weights = 1;
    DispatchPrefixCache prefixes{};
    SubmitDispatchChannelMetadata<Sender, Trace> post{sender, trace, t, plan, prefixes, workspace, 8};
    const unsigned width = 128 * sizeof(topk_idx_t), limit = UINT32_MAX / width;
    post.PutTopk(1, 9, 17, limit + 3);
    return sender.n == 4 && sender.writes[0].count == limit && sender.writes[1].count == limit &&
        sender.match(1, kOutputTopkWord, true, 0, width, 17 + limit, (9ULL + limit) * width, 3) &&
        sender.match(1, kOutputWeightWord, true, 0, 512, 17 + limit, (9ULL + limit) * 512, 3);
}
static_assert(split_span());
""",
        encoding="utf-8",
    )
    subprocess.run(
        [compiler, f"-DEP_NUM_TOPK_IDX_BITS={bits}", "-std=c++17", "-fsyntax-only", "-I", direct, program],
        check=True,
        timeout=60,
    )
