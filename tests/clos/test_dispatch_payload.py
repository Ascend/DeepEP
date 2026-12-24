"""Compile the peer payload loop with a checked DMA and WQE sink on the host."""

from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from tests.utils.cpp import cpp_functions


def test_bf16_payload_distinguishes_source_rows():
    torch = pytest.importorskip("torch")
    from tests.clos import common as golden

    args = SimpleNamespace(dtype="bf16", hidden=6144, num_tokens=514)
    tokens = torch.tensor([0, 1, 255, 256, 512, 513])
    expected = golden._make_x_rows(511, args, tokens, delta=1)
    actual = golden._make_x(511, args, delta=1)[tokens]
    golden._assert_equal("cached payload", actual, expected)
    assert actual[:, -7:].tolist() == [[t % 256, t // 256, 0, 0, 255, 1, 1] for t in tokens.tolist()]
    for wrong in (
        actual[[0, 1, 2, 4, 3, 5]],
        golden._make_x_rows(255, args, tokens, delta=1),
        golden._make_x_rows(511, args, tokens, delta=0),
    ):
        with pytest.raises(AssertionError, match="cached payload mismatch"):
            golden._assert_equal("cached payload", wrong, expected)


@pytest.mark.parametrize("int_scales", [False, True])
@pytest.mark.parametrize("delta", [0, 1, 64])
def test_fp8_payload_and_scale_rows(monkeypatch, int_scales, delta):
    torch = pytest.importorskip("torch")
    from tests.clos import common as golden

    args = SimpleNamespace(dtype="fp8", hidden=256, num_tokens=515)
    tokens = torch.tensor([0, 1, 127, 128, 255, 256, 257, 511, 512, 514])
    plan = dict(recv_src_idx=tokens, source_tokens=[torch.empty(0, dtype=torch.long), tokens])
    monkeypatch.setattr(golden, "_dispatch_reference_plan", lambda rank, args: plan)
    expected = golden._dispatch_reference(0, args, delta, use_int_scales=int_scales)["recv_x"]
    x, scales = golden._make_dispatch_x(1, args, delta, use_int_scales=int_scales)
    assert not scales.is_contiguous()
    raw = x.view(torch.uint8)[tokens]
    selected = raw.view(x.dtype), scales[tokens]
    golden._assert_equal("FP8", selected, expected)
    # Equal low token bits across two refills. Swapping only the payload or
    # only the scale must fail independently, including after cached replay.
    swapped = tokens.clone()
    swapped[5], swapped[8] = 512, 256
    with pytest.raises(AssertionError, match=r"FP8\.x mismatch"):
        golden._assert_equal("FP8", (x.view(torch.uint8)[swapped].view(x.dtype), selected[1]), expected)
    with pytest.raises(AssertionError, match=r"FP8\.x_scales mismatch"):
        golden._assert_equal("FP8", (selected[0], scales[swapped]), expected)
    if delta:
        fresh = golden._dispatch_reference(0, args, 0, use_int_scales=int_scales)["recv_x"]
        assert not torch.equal(fresh[0].view(torch.uint8), raw)
        assert not torch.equal(fresh[1], selected[1])


def test_dispatch_peer_payload(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("a C++17 compiler is required")
    direct = Path(__file__).resolve().parents[2] / "csrc/direct"
    source = (direct / "kernels/dispatch/udma_dispatch_schedule.h").read_text(encoding="utf-8")
    kernel = cpp_functions(source, "ReuseDispatchIndexWindow", "DispatchIndexLowerBound", "DispatchPeerPayload")
    program = tmp_path / "peer_payload.cpp"
    program.write_text(
        r"""
#include "common/types.h"
#include "common/udma_schedule.h"
#include "ops/dispatch_channel_metadata.h"
using namespace ascend_deepep;
using namespace ascend_deepep::udma;
#define __aicore__ constexpr
#define __ubuf__
#define EVENT_ID6 sender
namespace AscendC {
enum class HardEvent { S_MTE2, MTE2_S };
template<class T> struct LocalTensor {
    T* ptr;
    constexpr T* operator[](uint32_t i) const { return ptr + i; }
    constexpr T GetValue(uint32_t i) const { return ptr[i]; }
    constexpr T* GetPhyAddr() const { return ptr; }
};
template<class T> using GlobalTensor = LocalTensor<T>;
struct DataCopyExtParams { uint32_t blocks, bytes, a, b, c; };
template<class T> struct DataCopyPadExtParams { bool pad; int a,b,c; };
constexpr void DataCopyPad(int32_t* dst, const int32_t* src, DataCopyExtParams copy, DataCopyPadExtParams<int32_t>) {
    if (!copy.bytes || copy.bytes > kTileTokens * sizeof(int32_t)) throw "invalid UB refill";
    for (uint32_t i = 0; i < copy.bytes / sizeof(int32_t); ++i) dst[i] = src[i];
}
template<HardEvent E, class S> constexpr void SetFlag(S& sender) {
    if (E == HardEvent::S_MTE2 && sender.saves != sender.fences + 1) throw "unsaved index window";
}
template<HardEvent E, class S> constexpr void WaitFlag(S& sender) {
    if (E == HardEvent::MTE2_S) ++sender.fences;
}
}

struct DispatchDeviceTrace {
    enum Field { PayloadPeers, WholeChannel, ListWindows, ListCycles, PutRowsCalls };
    uint32_t windows = 0;
    constexpr void Set(Field, uint32_t) {}
    constexpr uint64_t Now() { return 0; }
    constexpr void Add(Field, uint64_t) {}
    constexpr void Count(Field f) { windows += f == ListWindows; }
};
constexpr uint32_t width = 521, stride = 528, channels = 3;
struct DispatchPrefixCache {
    uint32_t ends[kMaxRankPeers][channels]{};
    constexpr uint32_t First(uint32_t p, uint32_t ch) { return ch ? ends[p][ch-1] : 0; }
    constexpr uint32_t End(uint32_t p, uint32_t ch) { return ends[p][ch]; }
    constexpr uint32_t RankBase(uint32_t peer) { return 11 + peer; }
};
struct Sender {
    uint32_t peers, fields, visit;
    DispatchPrefixCache& prefixes;
    const int32_t* plan;
    uint32_t sent[kMaxRankPeers]{}, visits[kMaxRankPeers]{}, pending = 0, saves = 0, fences = 0;
    constexpr uint32_t Count() { return peers; }
    constexpr uint32_t Rank(uint32_t p) { return peers - p; }
    constexpr void BeginVisit(uint32_t p) { ++visits[p]; }
    constexpr void PreserveIndices() { ++saves; }
    constexpr uint32_t PutRowsUb(uint32_t p, const int32_t* src, uint32_t row, uint32_t field, uint32_t request) {
        if (saves != fences || !request || request > visit) throw "invalid batch";
        const auto n = request < kBatchWqes - pending ? request : kBatchWqes - pending;
        pending = (pending + n) % kBatchWqes;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t ordinal = sent[p] / fields;
            if (row + (field+i)/fields != prefixes.RankBase(Rank(p)) + ordinal ||
                (field+i)%fields != sent[p]%fields) throw "wrong destination";
            uint32_t ch = 0;
            while (ordinal >= prefixes.End(p, ch)) ++ch;
            const auto base = (Rank(p)*channels + ch)*stride;
            if (src[(field+i)/fields] != plan[base + ordinal - prefixes.First(p,ch)]) throw "wrong token";
            ++sent[p];
        }
        return n;
    }
};
"""
        # GetPhyAddr already has the correct pointer type on the host.
        + kernel.replace("reinterpret_cast<const __ubuf__ int32_t*>", "static_cast<const int32_t*>")
        + r"""
enum Payload { BF16, FP8Packed, FP8PerRow, FP16 };
using ascend_deepep::ops::UseWholeChannelDispatch;
static_assert(!UseWholeChannelDispatch(false, 1, false, false));
static_assert(!UseWholeChannelDispatch(false, 1, false, true));
static_assert(!UseWholeChannelDispatch(false, 2, true, true));
constexpr bool check(uint32_t world, uint32_t peers, uint32_t visit, bool cached, Payload format) {
    const bool fp8 = format == FP8Packed || format == FP8PerRow;
    const bool whole = format != FP16 || cached;
    DispatchTilingData td{};
    td.world_size = world;
    td.num_tokens = width*channels - 2;
    td.num_channels = channels;
    td.udma_workers_per_peer = 1;
    td.udma_wqes_per_visit = visit;
    td.cached_mode = cached;
    td.x_element_bytes = fp8 ? 1 : 2;
    td.whole_channel = UseWholeChannelDispatch(true, td.x_element_bytes, format == BF16, cached);
    if (td.whole_channel != whole) return false;
    td.has_x_scales = fp8;
    td.num_scales = fp8 ? 56 : 0;
    td.scale_element_bytes = fp8 ? 4 : 0;
    td.packed_peer_scales = format == FP8Packed;
    int32_t plan[(kMaxRankPeers+1)*channels*stride]{}, ub[kMaxRankPeers*kTileTokens]{};
    DispatchPrefixCache prefixes{};
    Sender sender{peers, format == FP8PerRow ? 2U : 1U, visit, prefixes, plan};
    // Sparse first channel with hits across all source tiles, empty middle,
    // then a partial last channel with multiple peers crossing UB boundaries.
    constexpr uint32_t dense[] = {0,1,255,256,257,512,513,519};
    for (uint32_t p = 0; p < peers; ++p) {
        const uint32_t sparse = p%3 == 0 ? 0 : 2;
        const uint32_t tail = p < 8 ? dense[p] : 1;
        const uint32_t base = sender.Rank(p)*channels*stride;
        prefixes.ends[p][0] = prefixes.ends[p][1] = sparse;
        prefixes.ends[p][2] = sparse + tail;
        plan[base] = p;
        plan[base + 1] = width - 1 - p;
        for (uint32_t i=0; i<tail; ++i) plan[base + 2*stride + i] = 2*width + i;
    }
    AscendC::LocalTensor<int32_t> lists{ub};
    AscendC::GlobalTensor<int32_t> gm{plan};
    DispatchDeviceTrace trace{};
    DispatchPeerPayload<kMaxRankPeers>(sender, prefixes, lists, gm, td, 0, width, stride, trace);
    if (sender.saves != sender.fences) return false;
    if (whole && (sender.fences != 4 || trace.windows != 4)) return false;
    if (!whole && trace.windows != (world == 512 ? 15 : 9)) return false;
    for (uint32_t p = 0; p < peers; ++p) {
        if (sender.sent[p] != sender.fields*prefixes.End(p,2)) return false;
        const uint32_t first = prefixes.End(p,0), last = prefixes.End(p,2)-first;
        const auto visits = (first*sender.fields + visit-1)/visit + (last*sender.fields + visit-1)/visit;
        if (whole && sender.visits[p] != visits) return false;
    }
    return true;
}
static_assert(check(128, 8, 4, false, BF16));
static_assert(check(256, 8, 8, true, BF16));
static_assert(check(256, 32, 16, false, BF16));
static_assert(check(512, 16, 32, true, BF16));
static_assert(check(512, 64, 64, false, BF16));
static_assert(check(512, 64, 128, true, BF16));
static_assert(check(512, 16, 8, false, FP16));
static_assert(check(256, 8, 16, true, FP16));
static_assert(check(128, 8, 4, false, FP8Packed));
static_assert(check(128, 8, 8, true, FP8PerRow));
static_assert(check(256, 8, 16, false, FP8PerRow));
static_assert(check(256, 32, 32, true, FP8Packed));
static_assert(check(512, 16, 64, false, FP8Packed));
static_assert(check(512, 16, 128, true, FP8Packed));
static_assert(check(512, 64, 32, false, FP8PerRow));
static_assert(check(512, 64, 64, true, FP8PerRow));
""",
        encoding="utf-8",
    )
    subprocess.run([compiler, "-std=c++17", "-fsyntax-only", "-I", direct, program], check=True, timeout=60)
