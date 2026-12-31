# Copyright (c) 2026, Lu Lu
# Modified by candy_cloud_fly 2026

"""CPU checks for LL Host contracts; these do not qualify device kernels."""

from types import SimpleNamespace
from contextlib import contextmanager
import sys
import threading

import pytest

from deep_ep.backends.mesh_clos import elastic
from deep_ep.utils import event as events


def test_handle_schema(monkeypatch):
    monkeypatch.setattr(elastic, "require_native", lambda _: None)
    args = [True, 32, 1, 64, 0, None, None, 0, None, None, None, None, None, None, None, None]
    ht, ll = elastic.EPHandle(*args), elastic.EPHandle(*args, is_low_latency=True)
    assert vars(ht).keys() == vars(ll).keys()
    assert not ht.is_low_latency and ll.is_low_latency
    assert ll.dst is None and ll.forward_list is None
    assert ht.source_weights is None and ht.send_counts is None


def make_buffer(group=None):
    buffer = elastic.ElasticBuffer.__new__(elastic.ElasticBuffer)
    buffer._runtime = SimpleNamespace(group=group, rank=0, world_size=2, closed=True)
    return buffer


def test_no_group_does_not_read_inputs():
    assert make_buffer()._notify_low_latency(object(), 32) is None


def _mock_ll_buffer(monkeypatch, capturing, world):
    from deep_ep.backends.ubx import elastic as ubx

    device = SimpleNamespace(type="npu", index=0)
    caller = SimpleNamespace(device=0, npu_stream=1)
    comm = SimpleNamespace(device=0, npu_stream=2)
    active, launches, initializations = [caller], [], []

    class Tensor:
        def __init__(self, shape, dtype="torch.bfloat16", device=device):
            self.shape, self.dtype, self.device = shape, dtype, device

        requires_grad = False

        def is_contiguous(self):
            return True

        def record_stream(self, stream):
            pass

        def clone(self):
            return Tensor(self.shape, self.dtype, self.device)

        def to(self, dtype):
            return Tensor(self.shape, dtype, self.device)

    class Event:
        def record(self, stream):
            pass

        def wait(self, stream):
            pass

    @contextmanager
    def stream(value):
        previous, active[0] = active[0], value
        try:
            yield
        finally:
            active[0] = previous

    npu = SimpleNamespace(
        stream=stream,
        current_device=lambda: 0,
        current_stream=lambda _: active[0],
        Event=Event,
        is_current_stream_capturing=lambda: capturing,
    )
    torch = SimpleNamespace(
        Tensor=Tensor,
        empty=Tensor,
        int8="torch.int8",
        int32="torch.int32",
        int64="torch.int64",
        float32="torch.float32",
    )
    torch.bfloat16, torch.float16 = "torch.bfloat16", "torch.float16"
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(ubx, "npu_api", lambda: npu)
    monkeypatch.setattr(ubx, "require_native", lambda _: native)
    monkeypatch.setattr(elastic, "npu_api", lambda: npu)
    monkeypatch.setattr(events, "npu_api", lambda: npu)

    def launch(session, tensors, *args):
        assert active[0] is comm and args[-1] == comm.npu_stream
        assert len(args) == 9
        launches.append(tensors)

    native = SimpleNamespace(
        dispatch_low_latency=launch,
        low_latency_put_route_tag=ubx._PUT_ROUTE_TAG,
        low_latency_core_config=lambda: {"active_aiv": 56},
    )
    monkeypatch.setattr(elastic, "require_native", lambda _: native)
    runtime = SimpleNamespace(
        rank=0,
        world_size=world,
        closed=True,
        ll_backend="rdma",
        native=object(),
        stream=comm,
        ensure_alive=lambda: None,
        device=0,
        notify_lock=threading.Lock(),
        notify_failed=False,
        notify_inflight=None,
        low_latency_comm_args=Tensor((1024,), "torch.uint8"),
        prepare_low_latency_dispatch=lambda *args: initializations.append(args),
    )
    buffer = elastic.ElasticBuffer.__new__(elastic.ElasticBuffer)
    buffer._runtime, buffer._handle_token = runtime, object()
    return buffer, runtime, native, Tensor, launches, initializations


@pytest.mark.parametrize("h,e,k", [(32, 16, 1), (3584, 384, 7), (3840, 384, 2), (4096, 640, 8), (8192, 1024, 8)])
@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize(
    "b,capacity", [(0, 16), (1, 16), (7, 16), (10, 16), (32, 32), (10, 80), (448, 512), (512, 512)]
)
def test_ep16_dispatch_for_every_shape(monkeypatch, h, e, k, smooth, capturing, b, capacity):
    buffer, runtime, _, Tensor, launches, initializations = _mock_ll_buffer(monkeypatch, capturing, 16)
    hidden = Tensor((b, h), "torch.bfloat16" if smooth else "torch.float8_e4m3fn")
    scales = None if smooth else Tensor((b, (h + 127) // 128), "torch.float32")
    table = Tensor((1, h), "torch.float32") if smooth else None
    output_rows = 16 * capacity * min(k, e // 16)
    # EP16 keeps row identities, rank lengths and separately produced source weights.
    weights = Tensor((b, k), "torch.float32")
    result = buffer._dispatch_low_latency(
        hidden if smooth else (hidden, scales),
        Tensor((b, k), "torch.int64"),
        weights,
        e,
        capacity,
        True,
        False,
        {"capacity_rows": output_rows},
        table,
    )
    handle, tensors = result[3], launches[0]
    assert "pair8_plan" not in tensors
    assert not hasattr(handle, "pair8_plan")
    assert not hasattr(handle, "_put_route_tag")

    assert handle.num_tokens_per_rank is tensors["num_tokens_per_rank"]
    assert handle.num_tokens_per_rank.shape == (16,)
    assert handle.num_tokens_per_rank.dtype == "torch.int32"
    assert handle.num_tokens == b
    assert handle.destination_index is tensors["destination_index"]
    assert handle.source_weights is tensors["source_weights"]
    assert handle.source_weights is not weights
    assert handle.source_weights.shape == (capacity, k)
    assert handle.source_weights.dtype == "torch.float32"
    assert tensors["weights"] is weights
    assert not {"token_type", "relay_read_index", "source_mask"}.intersection(tensors)
    assert all(getattr(handle, name) is None for name in ("token_type", "relay_read_index", "source_mask"))
    assert initializations and not runtime.notify_failed and runtime.notify_inflight is None


@pytest.mark.parametrize("b,h", [(1, 32), (32, 3840), (127, 4064), (511, 4096), (512, 8192)])
def test_ep32_smooth_dispatch_handle_drives_bf16_combine(monkeypatch, b, h):
    from deep_ep.backends.ubx import elastic as ubx

    buffer, runtime, native, Tensor, launches, _ = _mock_ll_buffer(monkeypatch, True, 32)
    capacity, experts, k = 512, 640, 8
    rows = 32 * capacity * k
    received, _, _, handle, _ = buffer._dispatch_low_latency(
        Tensor((b, h)),
        Tensor((b, k), "torch.int64"),
        Tensor((b, k), "torch.float32"),
        experts,
        capacity,
        True,
        False,
        {"capacity_rows": rows},
        Tensor((1, h), "torch.float32"),
    )
    assert received[0].dtype == "torch.int8" and received[1].shape == (rows, 1)

    def combine(session, tensors, *args):
        assert args == (b, h, k, experts, capacity, "bfloat16", runtime.stream.npu_stream)
        assert tensors["ep32_folds"] is launches[0]["relay_read_index"]
        for name in ("destination_index", "send_counts"):
            assert tensors[name] is launches[0][name]
        assert "source_weights" not in tensors and "tiling" not in tensors
        launches.append(tensors)

    native.combine_low_latency = combine
    for dtype in ("torch.int8", "torch.float16"):
        with pytest.raises(ValueError, match="contiguous BF16 expert output"):
            ubx.combine(buffer, Tensor((rows, h), dtype), handle, None, None, 0, 0, None, None, False, False)
        assert not runtime.notify_failed and runtime.notify_inflight is None and len(launches) == 1
    out, _, _ = ubx.combine(buffer, Tensor((rows, h)), handle, None, None, 0, 0, None, None, False, False)
    assert len(launches) == 2 and out.shape == (b, h)


@pytest.mark.parametrize("fp8", [False, True])
def test_ep32_without_smooth_keeps_original_combine(monkeypatch, fp8):
    from deep_ep.backends.ubx import elastic as ubx

    buffer, runtime, native, Tensor, launches, _ = _mock_ll_buffer(monkeypatch, True, 32)
    b, h, k, experts = 32, 4096, 8, 640
    rows = 32 * b * k
    x = Tensor((b, h))
    if fp8:
        x = (Tensor((b, h), "torch.float8_e4m3fn"), Tensor((b, h // 128), "torch.float32"))
    _, _, _, handle, _ = buffer._dispatch_low_latency(
        x,
        Tensor((b, k), "torch.int64"),
        Tensor((b, k), "torch.float32"),
        experts,
        b,
        True,
        False,
        {"capacity_rows": rows},
    )
    tiling = Tensor((16,), "torch.uint8")
    native.low_latency_combine_tiling = lambda *args, **kwargs: tiling
    buffer._upload_low_latency = lambda data, device: data
    native.combine_low_latency = lambda session, tensors, *args: launches.append(tensors)
    ubx.combine(buffer, Tensor((rows, h)), handle, None, None, 0, 0, None, None, False, False)
    assert launches[1]["tiling"] is tiling
    assert "ep32_folds" not in launches[1]
    for name in ("token_type", "relay_read_index", "source_mask", "source_weights"):
        assert launches[1][name] is launches[0][name]


def test_ep16_source_weights_live_prefix_and_bits(tmp_path):
    """Exercise the actual fused copy with DMA stubs, including partial lines."""
    from pathlib import Path
    import shutil
    import subprocess

    from tests.utils.cpp import cpp_functions

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    root = Path(__file__).resolve().parents[2]
    header = (root / "deep_ep/include/deep_ep/impls/ep/dispatch_ep16.hpp").read_text()
    code = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
#define __aicore__
#define __gm__
#define __ubuf__
enum Pipe { PIPE_S, PIPE_MTE2, PIPE_MTE3 };
namespace math { template<class T> T min(T a, T b) { return std::min(a,b); } }
static uint32_t stage, live, capacity, loaded, stores;
static uint8_t* input;
static uint8_t* output;
static std::vector<uint32_t> writes;
template<Pipe From, Pipe To> void ep16_sync() {
    if constexpr (From == PIPE_S && To == PIPE_MTE2) { assert(stage == 0); stage = 1; }
    if constexpr (From == PIPE_MTE2 && To == PIPE_MTE3) { assert(stage == 1); stage = 2; }
    if constexpr (From == PIPE_MTE3 && To == PIPE_S) { assert(stage == 2); stage = 0; }
}
static void ep16_load(uint8_t* dst, uint8_t* src, uint32_t rows, uint32_t bytes) {
    assert(stage == 1 && rows == 1 && bytes > 0 && bytes <= 1024);
    assert(src >= input && src + bytes <= input + live * 4);
    loaded = uint32_t(src - input);
    assert(loaded % 32 == 0);
    std::memcpy(dst, src, bytes);
}
static void ep16_store(uint8_t* dst, uint8_t* src, uint32_t rows, uint32_t bytes) {
    assert(stage == 2 && rows == 1 && dst == output + loaded);
    assert(dst + bytes <= output + live * 4 && live <= capacity);
    for (uint32_t i = loaded / 4; i < (loaded + bytes) / 4; ++i) assert(++writes[i] == 1);
    std::memcpy(dst, src, bytes);
    ++stores;
}
"""
    code += cpp_functions(header, "ep16_export_source_weights")
    code += r"""
template<unsigned K> struct Layout { static constexpr uint32_t kTopK = K; };
template<unsigned K> void Check() {
    for (uint32_t bs = 0; bs <= 512; ++bs) {
        live = bs * K; capacity = 512 * K; stage = stores = 0;
        std::vector<uint32_t> x(live), y(capacity + 8, 0xa5a5a5a5U);
        // Include signed zero, subnormal, infinity/NaN and ordinary FP32 bits.
        const uint32_t bits[] = {0U, 0x80000000U, 1U, 0x7f800000U, 0x7fc01234U, 0x3e800000U, 0x3f000000U};
        for (uint32_t i = 0; i < live; ++i) x[i] = bits[i % 7];
        input = reinterpret_cast<uint8_t*>(x.data());
        output = reinterpret_cast<uint8_t*>(y.data());
        writes.assign(capacity, 0);
        for (uint32_t shard = 0; shard < 16; ++shard) {
            std::vector<uint32_t> scratch(((512 * K + 127) / 128) * 8);
            ep16_export_source_weights<Layout<K>>(input, output, scratch.data(), shard, bs);
        }
        assert(stage == 0 && stores <= 16 && (stores == 0) == (bs == 0));
        assert(std::equal(x.begin(), x.end(), y.begin()));
        for (uint32_t i = live; i < y.size(); ++i) assert(y[i] == 0xa5a5a5a5U);
        for (uint32_t i = 0; i < live; ++i) assert(writes[i] == 1);
        std::fill(x.begin(), x.end(), 0U);
        for (uint32_t i = 0; i < live; ++i) assert(y[i] == bits[i % 7]);
    }
}
int main() { Check<1>(); Check<2>(); Check<3>(); Check<4>(); Check<5>(); Check<6>(); Check<7>(); Check<8>(); }
"""
    source, binary = tmp_path / "source_weights.cpp", tmp_path / "source_weights"
    source.write_text(code)
    built = subprocess.run(
        [compiler, "-std=c++17", "-O2", "-fsanitize=address,undefined", str(source), "-o", str(binary)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    checked = subprocess.run([str(binary)], capture_output=True, text=True)
    assert checked.returncode == 0, checked.stdout + checked.stderr
