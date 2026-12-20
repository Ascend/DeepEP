"""Public EP64 contracts that can be checked without starting a device runtime."""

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
        {"world": 8},
        {"world": 16},
        {"world": 32},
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
    with pytest.raises(ValueError, match="fixed EP64"):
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
def test_extended_shapes_require_explicit_ll(peer, mma, h, inner, k, experts, shared):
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
def test_ll_window_geometry(peer, backend, monkeypatch, mma):
    # Exercise the public constructor, including the native registration ABI.
    dist, ext = backend.dist, backend.ext
    pg = dist.ProcessGroup()
    pg.size, pg.rank = lambda: 64, lambda: 0
    pg._get_backend = lambda device: SimpleNamespace(get_hccl_comm_name=lambda rank: "ep64")
    dist.get_world_size = lambda group: group.size()
    dist.is_initialized = lambda: True
    dist.get_backend = lambda group: "hccl"
    dist.all_gather_object = lambda rows, value, **kw: rows.__setitem__(slice(None), [value] * len(rows))
    backend.buffer._runtime.stream.synchronize = lambda: None
    ext.buffer_size = lambda *args, **kwargs: 2 << 20
    packed = mma == "fp4xfp4"
    calls = []

    def window(*args):
        calls.append(args)
        return SimpleNamespace(
            channels=42, target=lambda: b"1", post=lambda *args: None, finish=lambda: None,
            input=lambda data, scale: data, close=lambda: None,
        )

    ext._WaveWindow = window
    monkeypatch.setattr(type(backend.buffer.x), "data_ptr", lambda t: t.data.ctypes.data, raising=False)
    buf = api.SymmBuffer(
        pg, 896, 32, 16, 3584, 3072, 0, mma, ranks_per_node=8, route_weight_before_quant=True,
        hybrid_ll=True, combine_transport="hybrid",
    )
    try:
        assert calls == [(4096, 2 << 20, packed, "ep64", 3584, 16)]
        assert buf.peer_queues_reserved and buf._wave_options["ll_channels"] == 42
        assert buf.topk_idx.shape == (32, 16)
        assert (buf.x_fp4_sf if packed else buf.x_sf).shape == (32, 112)
    finally:
        buf.destroy()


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
