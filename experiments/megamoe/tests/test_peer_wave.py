"""Public LL contracts that can be checked without starting a device runtime."""

import sys
from types import SimpleNamespace

import pytest

from api_test_support import quantized_backend as quantized_backend
from deep_ep_experimental.megamoe import api, backend, ll_weights


@pytest.fixture
def peer(monkeypatch):
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: True)
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "auto")
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    return dict(
        world=64,
        ranks_per_node=8,
        experts=384,
        shared=1,
        hidden=5120,
        intermediate=2304,
        topk=6,
        capacity=1024,
        mma_type="fp8xfp4",
        preweighted=True,
        variable=False,
        need_grad=False,
    )


@pytest.mark.parametrize("experts", [384, 448])
@pytest.mark.parametrize("mma", ["fp8xfp4", "fp4xfp4"])
def test_peer_wave(peer, experts, mma):
    peer.update(experts=experts, mma_type=mma)
    backend.validate_peer_wave(**peer)
    assert backend.mte_config_supported(64, experts, 1024, 6, 5120, 2304, mma, 1)


@pytest.mark.parametrize(
    "override",
    [
        {"world": 1},
        {"world": 12},
        {"world": 128},
        {"world": 4, "ranks_per_node": 4, "experts": 516},
        {"ranks_per_node": 4},
        {"capacity": 1025},
        {"capacity": 0},
        {"experts": 0},
        {"experts": 383},
        {"experts": 1088},
        {"shared": 2},
        {"hidden": 512},
        {"hidden": 1280},
        {"hidden": 8704},
        {"intermediate": 0},
        {"intermediate": 384},
        {"intermediate": 4352},
        {"topk": 0},
        {"topk": 17},
        {"hidden": 8192, "topk": 13, "shared": 1},
        {"mma_type": "fp8xfp8"},
        {"preweighted": False},
        {"variable": True},
        {"need_grad": True},
    ],
)
def test_non_peer_layouts_do_not_reserve_queues(peer, override):
    with pytest.raises(ValueError, match="LL requires"):
        backend.validate_peer_wave(**{**peer, **override})


def test_dedicated_queue_required(peer, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "elastic")
    with pytest.raises(ValueError, match="dedicated"):
        backend.validate_peer_wave(**peer)
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: False)
    with pytest.raises(ValueError, match="dedicated"):
        backend.validate_peer_wave(**peer)


@pytest.mark.parametrize("mma", ["fp8xfp4", "fp4xfp4"])
@pytest.mark.parametrize(
    "h,inner,k,experts,shared",
    [
        (3072, 1536, 8, 256, 0),
        (4096, 1536, 8, 128, 0),
        (6144, 2048, 8, 256, 1),
        (3584, 3072, 16, 896, 0),
        (1024, 256, 1, 64, 0),
        (8192, 4096, 12, 1024, 1),  # 208 KiB, including the shared row
        (8192, 4096, 13, 1024, 0),
    ],
)
def test_extended_shapes_support_registered_ll_not_legacy_peer_wave(peer, mma, h, inner, k, experts, shared):
    def check(transport, ll):
        return backend.check_wave_options(
            64, 8, experts, shared, h, inner, k, 1, mma, True, False, False,
            transport, ll, None, "swiglu", (0, 0, 0, 0),
        )

    assert check("hybrid", True)
    assert not check("auto", False)
    with pytest.raises(ValueError, match="No dedicated"):
        check("hybrid", False)


@pytest.mark.parametrize("mma", ["fp8xfp4", "fp4xfp4"])
@pytest.mark.parametrize("world,experts", [(4, 448), (8, 384), (16, 384), (24, 384), (32, 896), (64, 896)])
@pytest.mark.parametrize("auto", [True, False])
def test_ll_window_geometry(peer, backend, monkeypatch, mma, world, experts, auto):
    # Exercise the public constructor, including the native registration ABI.
    dist, ext = backend.dist, backend.ext
    ext.ll_device_supported = lambda: True
    pg = dist.ProcessGroup()
    pg.size, pg.rank = lambda: world, lambda: 0
    pg._get_backend = lambda device: SimpleNamespace(get_hccl_comm_name=lambda rank: "ep64")
    dist.get_world_size = lambda group: group.size()
    dist.is_initialized = lambda: world > 8
    dist.get_backend = lambda group: "hccl"
    dist.all_gather_object = lambda rows, value, **kw: rows.__setitem__(slice(None), [value] * len(rows))
    backend.buffer._runtime.stream.synchronize = lambda: None
    ext.buffer_size = lambda *args, **kwargs: 2 << 20
    packed = mma == "fp4xfp4"
    calls = []

    def window(*args):
        calls.append(args)
        return SimpleNamespace(
            channels=42 if world > 8 else 1, target=lambda: b"1" if world > 8 else b"", post=lambda *args: None, finish=lambda: None,
            input=lambda data, scale: data, close=lambda: None,
        )

    ext._WaveWindow = window
    monkeypatch.setattr(type(backend.buffer.x), "data_ptr", lambda t: t.data.ctypes.data, raising=False)
    buf = api.SymmBuffer(
        pg, experts, 32, 16, 3584, 3072, 0, mma, ranks_per_node=min(8, world), route_weight_before_quant=True,
        **({} if auto else {"hybrid_ll": True, "combine_transport": "hybrid"}),
    )
    try:
        assert calls == [(4096, 2 << 20, packed, "ep64" if world > 8 else "", 3584, 16)]
        assert buf.hybrid_ll and buf._wave_options["ll_channels"] == (42 if world > 8 else 1)
        assert buf.topk_idx.shape == (32, 16)
        assert (buf.x_fp4_sf if packed else buf.x_sf).shape == (32, 112)
    finally:
        buf.destroy()


@pytest.mark.parametrize("other_rank", [True, False])
def test_ll_forward_agreement_is_collective_and_cached(backend, other_rank, monkeypatch):
    buf = backend.buffer
    buf._fallback_bytes = 2 << 20
    probes = []
    panels = object()
    monkeypatch.setattr(ll_weights, "streams", lambda *args: panels)

    def gather(rows, value, **kwargs):
        probes.append(value)
        rows[:] = [value, (other_rank, None)]

    backend.dist.all_gather_object = gather
    expected = panels if other_rank else None
    assert buf._ll_streams(True, (), (), False, False) is expected
    assert buf._ll_streams(True, (), (), False, True) is expected
    if other_rank:
        with pytest.raises(ValueError, match="prepare collectively"):
            buf._ll_streams(False, (), (), False, False)
    else:
        assert buf._ll_streams(False, (), (), False, False) is None
    assert probes == [(True, None)]


@pytest.mark.parametrize("automatic", [True, False])
def test_ll_conversion_failure_precedes_collective_selection(backend, automatic, monkeypatch):
    buf = backend.buffer
    buf._fallback_bytes = (2 << 20) if automatic else 0

    def unavailable(*args):
        raise ValueError("unrepresentable exponent")

    monkeypatch.setattr(ll_weights, "streams", unavailable)
    backend.dist.all_gather_object = lambda rows, value, **kw: rows.__setitem__(slice(None), [value, (True, None)])
    if automatic:
        assert buf._ll_streams(True, (), (), False, False) is None
        assert buf._agreed_ll is False
    else:
        with pytest.raises(ValueError, match="rank=0: .*unrepresentable exponent"):
            buf._ll_streams(True, (), (), False, False)
        assert buf._agreed_ll is None


def test_ll_and_wave_use_independent_protocol_state(backend):
    buf = backend.buffer
    buf._fallback_bytes = 3 << 20
    buf._wave_options = {"ll_channels": 1}
    buf.peer_queues_reserved = buf.early_reduce = buf.hybrid_ll = True
    plans = []
    native_plan = backend.ext.Plan

    def plan(example, *args, **kwargs):
        plans.append((args[9], args[10], kwargs))
        return native_plan(example, *args)

    backend.ext.Plan = plan
    buf._prepare(2, capturing=False, call_backend="mte")
    ll_plan = buf._plan
    buf._prepare(2, capturing=False, call_backend="wave")
    assert buf._plan is not ll_plan
    buf._prepare(2, capturing=False, call_backend="mte")
    assert buf._plan is ll_plan
    assert len(plans) == 2
    assert plans[0][:2] == (4096, 2 << 20)
    assert plans[0][2]["options"] == {"ll_channels": 1}
    assert plans[1] == (4096 + (2 << 20), 3 << 20, {})


def test_ll_registration_failure_falls_back_before_post(backend):
    buf = backend.buffer
    buf.hybrid_ll = buf.peer_queues_reserved = buf.early_reduce = True
    buf._fallback_bytes = 3 << 20
    calls = []

    def unavailable(*args):
        calls.append(args[:2])
        raise RuntimeError("device registration unavailable")

    backend.ext._WaveWindow = unavailable
    with pytest.warns(RuntimeWarning, match="registration unavailable"):
        buf._bind_window()
    assert calls == [(4096, 2 << 20)]
    assert not buf.hybrid_ll and not buf.peer_queues_reserved and not buf.early_reduce
    assert buf._registered is None and buf._fallback_bytes == 0
    assert (buf._ll_heap_offset, buf._mte_symm_bytes) == (2 << 20, 3 << 20)


def test_auto_selection_preserves_urma_crossover(peer, monkeypatch):
    ext = SimpleNamespace(ll_device_supported=lambda: True, urma_shape_supported=lambda *args: True)
    monkeypatch.setattr(api, "_extension", lambda: ext)

    def automatic(capacity):
        return backend.ll_eligible(4, 4, 16, 0, 1024, 256, 4, capacity, "fp8xfp4", True, automatic=True)

    assert automatic(255)
    assert not automatic(256)
    assert not automatic(512)
    ext.ll_device_supported = lambda: False
    assert not automatic(32)


def test_ll_resources_follow_topology(peer, monkeypatch):
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: False)
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "elastic")
    for ep in (2, 4, 8):
        assert backend.ll_eligible(ep, ep, 128, 1, 6144, 3072, 4, 1024, "fp8xfp4", True)
    assert not backend.ll_eligible(16, 8, 128, 1, 6144, 3072, 4, 1024, "fp8xfp4", True)


def test_fp4_vector_pairing_preserves_every_code():
    torch = pytest.importorskip("torch")
    # Exhaust every pair of compressed bytes across the two 128-byte halves.
    pairs = torch.arange(65536, dtype=torch.int32).view(-1, 128)
    packets = torch.cat((pairs % 256, pairs // 256), dim=1).to(torch.uint8)
    original = torch.stack((packets & 15, packets >> 4), dim=-1).flatten(1)
    ll_weights._pair_fp4_vectors_(packets)
    # Device order is one full vector of low nibbles, then a vector of high nibbles.
    assert torch.equal(torch.cat((packets & 15, packets >> 4), dim=1), original)


@pytest.mark.parametrize("packed", [False, True])
def test_s0_ll_streams_and_cache(monkeypatch, packed):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("CPU torch lacks E8M0")
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=lambda x, fmt: x))
    owner = SimpleNamespace(num_shared_experts=0)
    # I=256 exercises an incomplete K512 tile in the down projection.
    def projection(n, k):
        w = torch.arange(n * k // 2, dtype=torch.uint8).reshape(1, n, k // 2)
        sf = torch.full((1, n, k // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        return (w if packed else api._tilepack_fp4_for_nz_cast(w)), sf

    u, su = projection(512, 1024)
    v, sv = projection(1024, 256)
    routed, empty = (u, v, su, sv), (None,) * 4
    result = ll_weights.streams(owner, routed, empty, packed, False)
    assert result[1] == empty
    assert [t.shape for t in result[0]] == [t.shape for t in routed]
    assert result[0][3].view(torch.uint8).flatten()[0].item() == (127 if packed else 133)
    assert ll_weights.streams(owner, routed, empty, packed, True) is result
    v.add_(1)
    with pytest.raises(RuntimeError, match="Warm up"):
        ll_weights.streams(owner, routed, empty, packed, True)
