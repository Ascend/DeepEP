"""Compile the device metadata submission loop against a checked host WQE sink."""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.utils.cpp import cpp_functions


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
#define __gm__
#define __ubuf__
#define DEEPEP_TRAP_LOG(...) ((void)0)
#define trap() throw "invalid scale prefix"
#define EVENT_ID5 5
constexpr unsigned kDispatchScalePackThreads = 128;
constexpr unsigned dim3(unsigned n) { return n; }
struct PackDispatchScaleBatchVf {};
constexpr void WaitPackedScaleReady(const DispatchTilingData& td, uint32_t, uint32_t first, uint64_t mask) {
    if (!mask || first != 16 * td.udma_workers_per_peer || mask != td.packed_scale_ready)
        throw "unexpected scale producer set";
}
template<class VF>
constexpr void asc_vf_call(unsigned threads, const uint32_t*, uint32_t* packed, const int32_t*, const int32_t*,
                           const uint32_t* batch, unsigned count, unsigned, unsigned channels, unsigned, unsigned,
                           unsigned, uint64_t, uint64_t, unsigned first, unsigned end, unsigned pairs) {
    if (!pairs) throw "missing scale gather selection";
    if (threads != 128 || !count || first >= end || packed[0]++) throw "invalid scale batch";
    for (unsigned i = 0; i < count; ++i) {
        const unsigned peer = batch[2 * i];
        if (packed[2 * peer] || batch[2 * i + 1] != (peer == 511 ? 0 : 64)) throw "wrong peer slot";
        packed[2 * peer] = peer * channels + first;
        packed[2 * peer + 1] = peer * channels + end;
    }
}
namespace AscendC {
enum class HardEvent { S_V, V_S };
template<HardEvent> constexpr void SetFlag(int) {}
template<HardEvent> constexpr void WaitFlag(int) {}
template<class T> struct LocalTensor {
    const T* data;
    constexpr T GetValue(unsigned i) const { return data[i]; }
};
}
"""
        + prefix
        + submit
        + cpp_functions(source, "PackedScaleProducerMask", "DispatchPeerScales")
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
    constexpr void PutPackedScales(unsigned p, unsigned first, unsigned count, unsigned base) {
        if (!count) throw "empty scale WQE";
        writes[n++] = {p, 0, base + first, first, count};
    }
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
        const auto range = DispatchWorkerChannels(channels, workers, 3 * workers + w);
        if (range.begin != w * (channels / workers) || range.end != (w + 1) * (channels / workers)) return false;
        for (unsigned c = range.begin; c < range.end; ++c) {
            sender.n = sender.flushes = 0;
            post(c, rows(0, c) + rows(1, c) != 0, range);
            const bool boundary = c + 1 == range.end || (workers == 1 && c % 8 == 7);
            if (sender.flushes != unsigned(boundary)) return false;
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
                if (!boundary) continue;
                unsigned count = 0;
                for (unsigned i = workers == 1 ? c / 8 * 8 : range.begin; i <= c; ++i) count += rows(p, i);
                if (!count) continue;
                const unsigned first = before + rows(p, c) - count;
                const uint64_t pos = slab + first;
                expected += unsigned(!omit) + weights;
                if (!omit && !sender.match(p, kOutputTopkWord, direct, idx, index_bytes, base + first,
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
static_assert(check(32, 1, true, true, false, true));
static_assert(check(18, 2, true, true, false, true));
static_assert(check(32, 2, true, true, true, true));
static_assert(check(32, 1, false, true, true, false));
static_assert(check(32, 1, true, true, false, false));
static_assert(check(64, 1, false, true, false, false));
static_assert(check(64, 2, false, true, false, false));
static_assert(check(8, 2, true, true, true, true));
static_assert(check(18, 2, false, true, true, false));
static_assert(check(32, 2, true, true, false, false));

constexpr bool split_span() {
    Trace trace;
    Sender sender;
    DispatchTilingData t{};
    t.num_topk = 128; t.metadata_direct_output = 1; t.has_topk_weights = 1;
    DispatchPrefixCache prefixes{};
    SubmitDispatchChannelMetadata<Sender, Trace> post{sender, trace, t, plan, prefixes, workspace, 8};
    const unsigned width = 128 * sizeof(topk_idx_t), limit = (256U << 20) / width;
    post.PutTopk(1, 9, 17, limit + 3);
    return sender.n == 4 && sender.writes[0].count == limit && sender.writes[1].count == limit &&
        sender.match(1, kOutputTopkWord, true, 0, width, 17 + limit, (9ULL + limit) * width, 3) &&
        sender.match(1, kOutputWeightWord, true, 0, 512, 17 + limit, (9ULL + limit) * 512, 3);
}
static_assert(split_span());

// Check the actual sender's VF task range and submitted interval independently.
// Local peer slots and remote ranks deliberately have different indices.
constexpr bool scale_ranges(unsigned channels, unsigned workers, bool helpers) {
    DispatchTilingData t{};
    t.num_channels = channels; t.udma_workers_per_peer = workers;
    t.world_size = 512; t.udma_peers_per_worker = 32; t.block_dim = workers * 16 + 26;
    t.num_tokens = 16384; t.num_scales = 22; t.scale_element_bytes = 4; t.scale_gather_uint2 = 1;
    int32_t bases[512]{}, ends[2 * 64]{};
    bases[511] = 101; bases[1] = 23;
    for (unsigned p = 0; p < 2; ++p)
        for (unsigned ch = 0, sum = 0; ch < channels; ++ch)
            ends[p * 64 + ch] = sum += rows(p, ch);
    DispatchPrefixCache prefixes{{bases}, {ends}, 64, false};
    for (unsigned lane = 0; lane < workers; ++lane) {
        Sender sender;
        uint32_t packed[1024]{};
        const unsigned begin = lane ? channels / 2 : 0;
        const unsigned end = workers == 2 && !lane ? channels / 2 : channels;
        uint64_t expected_mask = 0;
        for (unsigned p = 0; p < 2; ++p)
            for (unsigned c = begin; c < end; ++c)
                if (rows(p, c)) expected_mask |= 1ULL << ((sender.Rank(p) * channels + c) % 26);
        if (PackedScaleProducerMask(sender, prefixes, channels, begin, end, 26) != expected_mask) return false;
        t.packed_scale_ready = helpers ? expected_mask : 0;
        uint32_t batch[4]{};
        DispatchPeerScales(sender, prefixes, t, 3 * workers + lane, nullptr, packed, nullptr, ends, batch, 8);
        if (packed[0] != unsigned(!helpers && expected_mask != 0)) return false;
        unsigned n = 0;
        for (unsigned p = 0; p < 2; ++p) {
            const unsigned peer = sender.Rank(p);
            unsigned first = 0, count = 0;
            for (unsigned c = 0; c < begin; ++c) first += rows(p, c);
            for (unsigned c = begin; c < end; ++c) count += rows(p, c);
            const bool packs = !helpers && count;
            if (packed[2 * peer] != (packs ? peer * channels + begin : 0) ||
                packed[2 * peer + 1] != (packs ? peer * channels + end : 0)) return false;
            if (!count) continue;
            const auto& w = sender.writes[n++];
            if (w.p != p || w.source != first || w.dst != bases[peer] + first || w.count != count) return false;
        }
        if (sender.n != n) return false;
    }
    return true;
}
static_assert(scale_ranges(16, 2, false)); // empty second half for both peers
static_assert(scale_ranges(32, 1, true) && scale_ranges(8, 1, false));
static_assert(scale_ranges(18, 2, false) && scale_ranges(18, 2, true)); // empty second half for peer 1
static_assert(scale_ranges(64, 2, true) && scale_ranges(32, 2, false));

constexpr bool scale_helpers() {
    struct OnePeer {
        constexpr unsigned Count() const { return 1; }
        constexpr unsigned Rank(unsigned) const { return 3; }
    } sender;
    int32_t ends[64]{};
    DispatchPrefixCache prefixes{{nullptr}, {ends}, 64, true};
    if (PackedScaleProducerMask(sender, prefixes, 32, 0, 16, 26)) return false;
    for (int i = 0; i < 64; ++i) ends[i] = i + 1;
    // EP4 / 32 AIVs: 6 senders and 26 producers. Each half needs only 16,
    // including wraparound from producer 25 to 0.
    const auto lo = PackedScaleProducerMask(sender, prefixes, 32, 0, 16, 26);
    const auto hi = PackedScaleProducerMask(sender, prefixes, 32, 16, 32, 26);
    return lo == ((0xffULL << 18) | 0xffU) && hi == (0xffffULL << 8) &&
        PackedScaleProducerMask(sender, prefixes, 32, 0, 32, 1) == 1 &&
        PackedScaleProducerMask(sender, prefixes, 64, 0, 64, 63) == (UINT64_MAX >> 1);
}
static_assert(scale_helpers());

constexpr bool large_scales() {
    constexpr unsigned limit = (256U << 20) / 88U;
    DispatchTilingData t{};
    t.num_tokens = limit + 3; t.num_scales = 22; t.scale_element_bytes = 4;
    t.num_channels = 8; t.udma_workers_per_peer = 1; t.packed_scale_ready = 1ULL << 15;
    t.world_size = 512; t.udma_peers_per_worker = 32; t.block_dim = 32;
    int32_t ends[16]{};
    ends[7] = limit + 3; ends[15] = limit;
    DispatchPrefixCache prefixes{{nullptr}, {ends}, 8, true};
    Sender sender;
    DispatchPeerScales(sender, prefixes, t, 0, nullptr, nullptr, nullptr, ends, nullptr, 8);
    return sender.n == 3 && sender.writes[0].count == limit && sender.writes[1].source == limit &&
           sender.writes[1].dst == limit && sender.writes[1].count == 3 && sender.writes[2].count == limit;
}
static_assert(large_scales());
""",
        encoding="utf-8",
    )
    subprocess.run(
        [compiler, f"-DEP_NUM_TOPK_IDX_BITS={bits}", "-std=c++17", "-fsyntax-only", "-I", direct, program],
        check=True,
        timeout=60,
    )
