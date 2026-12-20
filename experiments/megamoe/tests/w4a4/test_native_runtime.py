"""CPU verification of packed FP4 bytes, device view lifetime and launch selection."""

import contextlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deep_ep_experimental.megamoe import api, benchmark, native_a4
from deep_ep_experimental.megamoe.performance import summarize_rounds


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("gate_up", [False, True])
def test_native_projection_bytes(shared, gate_up):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("requires E8M0 storage")
    rng = torch.Generator().manual_seed(207)
    width = 256 if shared else 128
    raw = torch.randint(256, (2, 512, width), dtype=torch.uint8, generator=rng)
    exps = torch.randint(256, (2, 512, 4, 2), dtype=torch.uint8, generator=rng)
    data = raw.view(torch.float8_e4m3fn) if shared else raw
    w, sf = native_a4._pack(data, exps.view(torch.float8_e8m0fnu), gate_up)
    order = torch.arange(512)
    if gate_up:
        order = torch.cat((order[:128], order[256:384], order[128:256], order[384:]))
    assert w.is_contiguous() and sf.is_contiguous() and sf.dtype == torch.int16
    assert torch.equal(w.transpose(2, 3), raw.index_select(1, order).reshape(2, 2, 256, width // 32, 32))
    assert torch.equal(
        sf.view(torch.uint8).reshape(2, 2, 4, 256, 2).transpose(2, 3),
        exps.index_select(1, order).reshape(2, 2, 256, 4, 2),
    )


@pytest.mark.parametrize("experts", [384, 448])
@pytest.mark.parametrize("borrow_stream", [False, True])
def test_registered_window_and_native_binding(monkeypatch, experts, borrow_stream):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("requires E8M0 storage")
    # Check real offsets and shape for a full window on the meta device.
    dist = torch.distributed
    layout = native_a4.LL_LAYOUTS[experts]
    storage = torch.empty(layout["capacity"], dtype=torch.uint8, device="meta")
    group = Mock()
    owner = SimpleNamespace(group=group, _device=storage.device, num_experts=experts, num_max_tokens_per_rank=1024)
    ext = Mock()
    ext.LlTransport.return_value.buffer = storage
    npu = Mock()
    npu.current_device.return_value = 0
    npu.stream.return_value = contextlib.nullcontext()
    monkeypatch.setattr(native_a4, "npu_api", lambda: npu)
    monkeypatch.setattr(native_a4, "_group_and_hosts", lambda _: (group, [n // 8 for n in range(64)]))
    monkeypatch.setattr(
        native_a4, "collective_check", lambda group, stage, error: pytest.fail(error) if error else None
    )
    monkeypatch.setattr(dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(dist, "get_rank", lambda _: 3)
    shared_stream = Mock() if borrow_stream else None
    runtime = native_a4.NativeA4Runtime(owner, ext, stream=shared_stream)
    if borrow_stream:
        assert runtime.stream is shared_stream
        npu.Stream.assert_not_called()
    else:
        npu.Stream.assert_called_once_with(device=0)
    assert runtime.capacity == (456 if experts == 384 else 460) << 20
    for name, width in (
        ("x", 5120),
        ("x_sf", 160),
        ("x_fp4", 2560),
        ("x_fp4_sf", 160),
        ("topk_idx", 6),
        ("topk_weights", 6),
    ):
        tensor = getattr(owner, name)
        assert tensor.shape == (1024, width)
        assert tensor.storage_offset() * tensor.element_size() == layout[name]
    assert runtime.last_launched_backend == ""
    runtime.validate_views(owner)
    owner.x_fp4 = owner.x_fp4.clone()
    with pytest.raises(ValueError, match="x_fp4"):
        runtime.validate_views(owner)
    runtime.close()
    runtime.close()
    with pytest.raises(RuntimeError, match="destroyed"):
        runtime.ensure_alive()


@pytest.mark.parametrize("experts", [384, 448])
def test_native_forward_calls_only_a4_and_accumulates_counts(monkeypatch, experts):
    torch = pytest.importorskip("torch")
    import threading

    stream = Mock()
    npu = SimpleNamespace(
        current_device=lambda: 0, current_stream=lambda _: stream, stream=lambda _: contextlib.nullcontext()
    )
    monkeypatch.setattr(native_a4, "npu_api", lambda: npu)
    monkeypatch.setattr(api, "npu_api", lambda: npu)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    local = experts // 64

    class Extension:
        calls = 0

        def ll_a4_forward(self, transport, bs, weights, out, counts, timer, clamp):
            assert bs == 32 and timer is None and clamp == 10.0
            assert len(weights) == 8 and weights[0].dtype == torch.uint8 and weights[7].dtype == torch.int16
            self.calls += 1
            counts.fill_(2)
            out.fill_(3)

    b = api.SymmBuffer.__new__(api.SymmBuffer)
    b._device, b._lock, b.mma_type = torch.device("cpu"), threading.Lock(), "fp4xfp4"
    b.num_max_tokens_per_rank, b.num_experts = 1024, experts
    r = b._runtime = native_a4.NativeA4Runtime.__new__(native_a4.NativeA4Runtime)
    r.device, r.closed, r.counts = 0, False, torch.empty(local, dtype=torch.int32)
    r.stream, r.transport, r.ext, r.views = stream, SimpleNamespace(buffer=torch.empty(8)), Extension(), {}
    y = torch.empty((32, 5120), dtype=torch.bfloat16)
    stats = torch.full((local,), 7, dtype=torch.int32)
    pair = native_a4.NativeProjection((torch.empty(8, dtype=torch.uint8), torch.empty(8, dtype=torch.int16)))
    try:
        for _ in range(2):
            api.fp4_fp4_mega_moe(y, pair, pair, b, pair, pair, stats)
        assert torch.all(y == 3) and torch.all(stats == 11) and r.ext.calls == 2
        assert b.last_launched_backend == "ll_a4w4"
        with pytest.raises(ValueError, match="capacity"):
            api.fp4_fp4_mega_moe(y[:0], pair, pair, b, pair, pair)
        with pytest.raises(ValueError, match="a4w4_nd"):
            api.fp4_fp4_mega_moe(y, tuple(pair), pair, b, pair, pair)
        with pytest.raises(ValueError, match="clamp"):
            api.fp4_fp4_mega_moe(y, pair, pair, b, pair, pair, activation_clamp=float("nan"))
        assert r.ext.calls == 2
    finally:
        r.closed = True


@pytest.mark.parametrize(
    "mode,backend,enabled,kernel",
    [
        ("a8w4", "mte_legacy", True, "mega_moe_optimized_kernel"),
        ("a8w4", "mte_optimized", False, "mega_moe_optimized_kernel"),
        ("a8w4", "mte_optimized", True, "mega_moe_ll_a4_kernel"),
        ("a4w4", "ll_a4w4", True, "mega_moe_optimized_kernel"),
        ("a4w4", "mte_optimized", True, "mega_moe_ll_a4_kernel"),
    ],
)
def test_wrong_kernel_rejected(mode, backend, enabled, kernel):
    buf = SimpleNamespace(last_launched_backend=backend, _plan=SimpleNamespace(flash_ep64=enabled), num_experts=384)
    with pytest.raises(RuntimeError):
        benchmark.check_execution(buf, mode, True, [{"name": kernel}], bs=32)


def test_maxima_across_ranks_include_all_rounds():
    report = summarize_rounds([[900, 1, 3, 4], [2, 400, 6, 8]])
    assert report["rank_max_all_rounds_us"] == [900, 400, 6, 8]
    assert report["rank_max_p50_us"] == 204
    assert report["rank_max_p95_us"] == pytest.approx(825)
    assert report["rank_max_p99_us"] == pytest.approx(885)
    assert report["rank_max_rounds_us"] == [6, 8]
    assert report["rank_max_mean_us"] == 7


@pytest.mark.parametrize("bad", [None, "rank", "size", "backend", "host"])
def test_store_and_hccl_mapping_checked_together(monkeypatch, bad):
    torch = pytest.importorskip("torch")
    from deep_ep import _runtime

    dist = torch.distributed
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda _: 3)
    monkeypatch.setattr(dist, "get_backend", lambda _: "hccl")
    monkeypatch.setattr(dist, "get_world_size", lambda _: 64)
    monkeypatch.setattr(_runtime, "_host_boot_id", lambda: "host0")

    def gather(value, stage):
        assert value == (3, "host0", "hccl", 64)
        peers = [(i, f"host{i // 8}", "hccl", 64) for i in range(64)]
        if bad:
            peers[-1] = (
                0 if bad == "rank" else 63,
                "" if bad == "host" else "host7",
                "gloo" if bad == "backend" else "hccl",
                32 if bad == "size" else 64,
            )
        return peers

    store = api.StoreGroup.__new__(api.StoreGroup)
    store.all_gather = gather
    owner = SimpleNamespace(group=store)
    if bad:
        with pytest.raises(ValueError, match="matching EP64 HCCL"):
            native_a4._group_and_hosts(owner)
    else:
        assert native_a4._group_and_hosts(owner)[1] == [n // 8 for n in range(64)]


@pytest.mark.parametrize(
    "change",
    [
        dict(num_experts=512),
        dict(num_max_tokens_per_rank=1025),
        dict(num_shared_experts=0),
        dict(num_topk=8),
        dict(variable_token_counts=True),
        dict(route_weight_before_quant=False),
        dict(ranks_per_node=4),
        dict(hidden=7168),
    ],
)
def test_a4_unsupported_shapes_never_reach_registration(change, monkeypatch):
    torch = pytest.importorskip("torch")
    dist = torch.distributed
    monkeypatch.setattr(dist, "get_world_size", lambda _: 64)
    group = api.StoreGroup.__new__(api.StoreGroup)
    group._size = 64
    group.all_gather = lambda v, stage: [v] * 64
    monkeypatch.setattr(api, "_extension", lambda: pytest.fail("compiled extension touched before validation"))
    args = dict(
        num_experts=384,
        num_max_tokens_per_rank=1024,
        num_topk=6,
        hidden=5120,
        intermediate_hidden=2304,
        num_shared_experts=1,
        mma_type="fp4xfp4",
        ranks_per_node=8,
        route_weight_before_quant=True,
    )
    args.update(change)
    with pytest.raises(ValueError, match="fixed EP64 Flash"):
        api.SymmBuffer(group, **args)
