"""Public LL contracts that can be checked without starting a device runtime."""

from contextlib import contextmanager
import sys
from types import SimpleNamespace

import pytest

from api_test_support import quantized_backend as quantized_backend
from deep_ep_experimental.megamoe import api, backend, ll_weights


@pytest.mark.parametrize("protocol", [15, 16, 17, 18, 19, 20, 21])
def test_reject_incompatible_w4_native_protocol(monkeypatch, protocol):
    monkeypatch.setattr(api, "require_native", lambda _: SimpleNamespace(create_megamoe_runtime=True))
    monkeypatch.setitem(sys.modules, api.__package__ + "._C", SimpleNamespace(api_protocol=protocol))
    with pytest.raises(RuntimeError, match="versions differ"):
        api._extension.__wrapped__()


@pytest.fixture
def peer(monkeypatch):
    monkeypatch.setattr(api, "_extension", lambda: SimpleNamespace(ll_device_supported=lambda: True))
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
@pytest.mark.parametrize("pre", [False, True])
@pytest.mark.parametrize("variable", [False, True])
def test_peer_wave(peer, experts, mma, pre, variable):
    peer.update(experts=experts, mma_type=mma, preweighted=pre, variable=variable)
    assert backend.ll_eligible(**peer)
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
        {"intermediate": 320},
        {"intermediate": 4352},
        {"topk": 0},
        {"topk": 17},
        {"hidden": 8192, "topk": 13, "shared": 1},
        {"mma_type": "fp8xfp8"},
        {"need_grad": True},
    ],
)
def test_non_peer_layouts_do_not_reserve_queues(peer, override):
    assert not backend.ll_eligible(**{**peer, **override})


@pytest.mark.parametrize(
    "ep,experts,h,inner,k,shared",
    [
        (4, 8, 1024, 256, 2, 0),
        (8, 128, 6144, 3072, 4, 1),
        (16, 512, 2560, 640, 10, 0),
        (32, 288, 4096, 2048, 8, 1),
        (64, 256, 6144, 2048, 8, 1),
        (64, 896, 3584, 3072, 16, 0),
        (64, 512, 1536, 1536, 16, 1),
        (128, 384, 7168, 3072, 6, 0),
    ],
)
def test_a4_mte_layout_is_independent_of_ll(ep, experts, h, inner, k, shared):
    assert backend.mte_config_supported(ep, experts, 1024, k, h, inner, "fp4xfp4", shared)
    assert not backend.mte_config_supported(ep, experts, 1024, 33, h, inner, "fp4xfp4", shared)
    assert not backend.mte_config_supported(ep, experts, 1024, k, h + 64, inner, "fp4xfp4", shared)


@pytest.mark.parametrize("capacity", [1025, 4096, 65536])
def test_large_a4_capacity_is_mte_only(peer, capacity):
    # Admission checks geometry. The native window query checks the byte limit separately.
    peer.update(mma_type="fp4xfp4", capacity=capacity)
    assert not backend.ll_eligible(**peer)
    assert backend.mte_config_supported(2, 16, capacity, 2, 1024, 256, "fp4xfp4", 1)
    for invalid in (0, 65537):
        assert not backend.mte_config_supported(2, 16, invalid, 2, 1024, 256, "fp4xfp4", 1)


@pytest.mark.parametrize("pre", [None, False, True])
@pytest.mark.parametrize("variable", [None, False, True])
def test_large_a4_prepares_mte_with_requested_protocol(backend, pre, variable):
    backend.ext.ll_device_supported = lambda: True
    sizes = []

    def size(*args, **kwargs):
        sizes.append((args[2], kwargs))
        return 2 << 20

    backend.ext.buffer_size = size
    buf = api.SymmBuffer(
        backend.buffer.group,
        16,
        2048,
        6,
        1024,
        256,
        1,
        "fp4xfp4",
        ranks_per_node=2,
        route_weight_before_quant=pre,
        variable_token_counts=variable,
    )
    try:
        assert buf._session_backend == "mte" and not buf.uses_ll
        assert buf.route_weight_before_quant is bool(pre)
        assert buf.variable_token_counts is (variable is not False)
        assert sizes == [(2048, dict(is_a4w4=True, route_weight_before_quant=bool(pre)))]
        buf.prepare(1025)
        assert buf._plan.bs == 1025 and buf._plan.plan_kwargs["is_a4w4"]
        assert "ll_channels" not in buf._plan.plan_kwargs
    finally:
        buf.destroy()


def test_dedicated_queue_required(peer, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "elastic")
    assert not backend.ll_eligible(**peer)
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: False)
    assert not backend.ll_eligible(**peer)


@pytest.mark.parametrize("mma", ["fp8xfp4", "fp4xfp4"])
@pytest.mark.parametrize(
    "h,inner,k,experts,shared",
    [
        (2560, 640, 10, 512, 1),
        (1536, 1536, 16, 512, 1),
        (3072, 1536, 8, 256, 0),
        (4096, 1536, 8, 128, 0),
        (6144, 2048, 8, 256, 1),
        (3584, 3072, 16, 896, 0),
        (1024, 256, 1, 64, 0),
        (8192, 4096, 12, 1024, 1),  # 208 KiB, including the shared row
        (8192, 4096, 13, 1024, 0),
    ],
)
def test_extended_shapes_support_registered_ll(peer, mma, h, inner, k, experts, shared):
    assert backend.ll_eligible(64, 8, experts, shared, h, inner, k, 1, mma, True)


@pytest.mark.parametrize("mma", ["fp8xfp4", "fp4xfp4"])
@pytest.mark.parametrize(
    "world,experts,h,inner,k,shared",
    [
        (4, 448, 5120, 2304, 6, 1),
        (8, 8, 1024, 256, 2, 0),
        (16, 512, 2560, 640, 10, 1),
        (24, 384, 5120, 2304, 6, 1),
        (32, 288, 4096, 2048, 8, 1),
        (32, 352, 4096, 1536, 8, 1),
        (64, 384, 5120, 2304, 6, 1),
        (64, 448, 5120, 2304, 6, 1),
        (64, 256, 6144, 2048, 8, 1),
        (64, 512, 8192, 2048, 10, 1),
        (64, 256, 2048, 512, 8, 1),
        (64, 128, 6144, 3072, 4, 1),
        (64, 896, 3584, 3072, 16, 0),  # routed projection only
        (64, 512, 1536, 1536, 16, 1),
        (64, 384, 7168, 3072, 6, 0),
        (64, 384, 7168, 3072, 6, 1),
    ],
)
@pytest.mark.parametrize("variable", [False, True])
@pytest.mark.parametrize("pre", [False, True])
def test_ll_window_geometry(peer, backend, monkeypatch, mma, world, experts, h, inner, k, shared, variable, pre):
    check_window(backend, monkeypatch, mma, world, experts, h, inner, k, shared, variable, pre)


@pytest.mark.parametrize("peer_layers,direct", [([1, 2], True), ([3], False), ([], False), (None, False)])
def test_ll_direct_requires_common_layer(backend, monkeypatch, peer_layers, direct):
    def layers(name, rank, size):
        assert (name, rank, size) == ("ep64", 0, 16)
        if peer_layers is None:
            raise RuntimeError("topology unavailable")
        return [1]

    backend.ext._is_28_core = lambda: True
    backend.ext._ll_direct_layers = layers
    check_window(backend, monkeypatch, "fp4xfp4", 16, 384, 5120, 2304, 6, 1, False, False, peer_layers, direct)


def test_ll_original_profile_skips_mesh_probe(backend, monkeypatch):
    backend.ext._ll_direct_layers = lambda *args: pytest.fail("Unexpected topology probe")
    check_window(backend, monkeypatch, "fp8xfp4", 16, 384, 5120, 2304, 6, 1, False, False)


def check_window(
    backend, monkeypatch, mma, world, experts, h, inner, k, shared, variable, pre, peer_layers=None, direct=False
):
    # Exercise the public constructor, including the native registration ABI.
    dist, ext = backend.dist, backend.ext
    ext.ll_device_supported = lambda: True
    pg = dist.ProcessGroup()
    pg.size, pg.rank = lambda: world, lambda: 0
    pg._get_backend = lambda device: SimpleNamespace(get_hccl_comm_name=lambda rank: "ep64")
    dist.get_world_size = lambda group: group.size()
    dist.is_initialized = lambda: world > 8
    dist.get_backend = lambda group: "hccl"

    def all_gather(rows, value, **kw):
        rows[:] = [value] * len(rows)
        if value == [1] and peer_layers is not None:
            rows[-1] = peer_layers

    dist.all_gather_object = all_gather
    clos = world > 8 and not direct
    backend.buffer._runtime.stream.synchronize = lambda: None
    ext.buffer_size = lambda *args, **kwargs: 2 << 20
    packed = mma == "fp4xfp4"
    calls = []

    def window(*args):
        calls.append(args)
        return SimpleNamespace(
            channels=42 if clos else 1,
            target=lambda: b"1" if clos else b"",
            post=lambda *args: None,
            finish=lambda: None,
            input=lambda data, scale: data,
            close=lambda: None,
        )

    ext._WaveWindow = window
    monkeypatch.setattr(type(backend.buffer.x), "data_ptr", lambda t: t.data.ctypes.data, raising=False)
    buf = api.SymmBuffer(
        pg,
        experts,
        32,
        k,
        h,
        inner,
        shared,
        mma,
        ranks_per_node=min(8, world),
        route_weight_before_quant=pre,
        variable_token_counts=variable,
    )
    try:
        assert calls == [(4096, 2 << 20, packed, "ep64" if clos else "", h, k, False)]
        assert buf._session_backend == "mte" and buf.uses_ll and buf._ll_channels == (42 if clos else 1)
        assert buf.topk_idx.shape == (32, k)
        assert (buf.x_fp4_sf if packed else buf.x_sf).shape == (32, h // 32)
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
        rows[:] = [value, (other_rank, None, False)]

    backend.dist.all_gather_object = gather
    expected = panels if other_rank else None
    assert buf._ll_streams(True, (), (), False, False) is expected
    assert buf._ll_streams(True, (), (), False, True) is expected
    if other_rank:
        with pytest.raises(ValueError, match="prepare collectively"):
            buf._ll_streams(False, (), (), False, False)
    else:
        assert buf._ll_streams(False, (), (), False, False) is None
    assert probes == [(True, None, False)]


def test_ll_rejects_inconsistent_legacy_fallback(backend):
    buf = backend.buffer
    buf._fallback_bytes = 2 << 20
    backend.dist.all_gather_object = lambda rows, value, **kw: rows.__setitem__(
        slice(None), [value, (False, None, True)]
    )
    with pytest.raises(ValueError, match="legacy layout"):
        buf._ll_streams(False, (), (), False, False)
    assert buf._agreed_ll is None


@pytest.mark.parametrize("automatic", [True, False])
def test_ll_conversion_failure_precedes_collective_selection(backend, automatic, monkeypatch):
    buf = backend.buffer
    buf._fallback_bytes = (2 << 20) if automatic else 0

    def unavailable(*args):
        raise ValueError("unrepresentable exponent")

    monkeypatch.setattr(ll_weights, "streams", unavailable)
    backend.dist.all_gather_object = lambda rows, value, **kw: rows.__setitem__(
        slice(None), [value, (True, None, False)]
    )
    if automatic:
        assert buf._ll_streams(True, (), (), False, False) is None
        assert buf._agreed_ll is False
    else:
        with pytest.raises(ValueError, match="rank=0: .*unrepresentable exponent"):
            buf._ll_streams(True, (), (), False, False)
        assert buf._agreed_ll is None


@pytest.mark.parametrize("mma,shared", [("fp8xfp4", 2), ("fp4xfp4", 1)])
@pytest.mark.parametrize("pre", [False, True])
def test_w4_mte_weight_placement_without_registered_window(backend, mma, shared, pre):
    backend.ext.ll_device_supported = lambda: False
    calls = []

    def size(*args, **kwargs):
        calls.append((args[5], kwargs))
        return 2 << 20

    backend.ext.buffer_size = size
    backend.ext.Plan = lambda *args, **kwargs: SimpleNamespace(pre=args[13], **kwargs)
    buf = api.SymmBuffer(
        backend.buffer.group,
        128,
        32,
        16,
        3584,
        3072,
        shared,
        mma,
        ranks_per_node=2,
        route_weight_before_quant=pre,
    )
    try:
        buf.prepare(32)
        assert not buf.uses_ll and buf._session_backend == "mte"
        assert buf.route_weight_before_quant is buf._plan.pre is pre
        assert buf.topk_weights.shape == (32, 16)
        if mma == "fp4xfp4":
            assert calls == [(True, dict(is_a4w4=True, route_weight_before_quant=pre))]
            assert buf.routed_mode == "a4w4" and buf.x_fp4.shape == (32, 1792)
        else:
            assert calls == [(True, {})]
    finally:
        buf.destroy()


@pytest.mark.parametrize("mma,shared", [("fp8xfp4", 0), ("fp4xfp4", 1)])
def test_variable_token_counts_accepts_w4_wave(backend, mma, shared):
    """Ragged ranks use the direct-count Wave protocol without padding rows."""
    backend.ext.ll_device_supported = lambda: False
    backend.ext.buffer_size = lambda *args, **kwargs: 2 << 20
    backend.ext.Plan = lambda example, *args, **kwargs: SimpleNamespace(bs=example.shape[0], **kwargs)
    buf = api.SymmBuffer(
        backend.buffer.group,
        128,
        32,
        16,
        3584,
        3072,
        shared,
        mma,
        ranks_per_node=2,
        variable_token_counts=True,
    )
    try:
        assert buf.variable_token_counts
        assert buf._session_backend == "mte"
        buf.prepare(7)
        assert buf._plan_bs == buf._plan.bs == 7
        assert not buf.uses_ll and getattr(buf._plan, "is_a4w4", False) == (mma == "fp4xfp4")
    finally:
        buf.destroy()


@pytest.mark.parametrize("explicit,expected", [(None, True), (False, False), (True, True)])
def test_variable_token_counts_w4_default_at_1024(backend, explicit, expected):
    """W4 optimized plans default to ragged protocol through capacity 1024."""
    backend.ext.ll_device_supported = lambda: False
    backend.ext.buffer_size = lambda *args, **kwargs: 2 << 20
    backend.ext.Plan = lambda example, *args, **kwargs: SimpleNamespace(bs=example.shape[0], **kwargs)
    kwargs = {} if explicit is None else {"variable_token_counts": explicit}
    buf = api.SymmBuffer(
        backend.buffer.group,
        128,
        1024,
        16,
        3584,
        3072,
        0,
        "fp8xfp4",
        ranks_per_node=2,
        **kwargs,
    )
    try:
        assert buf.variable_token_counts is expected
        assert buf._session_backend == "mte"
    finally:
        buf.destroy()


def test_variable_token_counts_default_stays_off_for_w8(backend):
    backend.ext.ll_device_supported = lambda: False
    backend.ext.buffer_size = lambda *args, **kwargs: 2 << 20
    buf = api.SymmBuffer(
        backend.buffer.group,
        128,
        1024,
        16,
        3584,
        3072,
        0,
        "fp8xfp8",
        ranks_per_node=2,
        route_weight_before_quant=False,
    )
    try:
        assert buf.variable_token_counts is False
    finally:
        buf.destroy()


def test_mte_keeps_legacy_hidden_alignment_for_post_weighting(backend):
    group = backend.buffer.group
    # The automatic variable default must fall back instead of breaking this
    # legacy post-weighted shape, whose H is 64-aligned but not 256-aligned.
    buf = api.SymmBuffer(group, 128, 32, 16, 1152, 3072)
    try:
        assert not buf.route_weight_before_quant and not buf.variable_token_counts
    finally:
        buf.destroy()
    buf = api.SymmBuffer(group, 128, 32, 16, 1152, 3072, route_weight_before_quant=False)
    try:
        assert buf.variable_token_counts is False
    finally:
        buf.destroy()
    with pytest.raises(ValueError, match="H aligned to 256"):
        api.SymmBuffer(group, 128, 32, 16, 1152, 3072, route_weight_before_quant=True)
    with pytest.raises(ValueError, match="H aligned to 256"):
        api.SymmBuffer(group, 128, 32, 16, 1152, 3072, route_weight_before_quant=False, variable_token_counts=True)


def test_mixed_views_share_main_mte_runtime_without_ll(backend):
    backend.ext.ll_device_supported = lambda: False
    backend.ext.buffer_size = lambda *args, **kwargs: 2 << 20
    owner = api.SymmBuffer.mixed_model(backend.buffer.group, 4, 32, 2, 1024, 384)
    try:
        assert owner.draft is None
        for i, view in enumerate((owner.a8w4, owner.a4w4, owner.a8w8)):
            assert view._runtime is owner._runtime and view._session_backend == "mte"
            assert not view.uses_ll and view._ll_heap_offset == i * (2 << 20)
        assert owner.symmetric_buffer_bytes == 6 << 20
    finally:
        owner.destroy()


@pytest.fixture
def mixed(backend):
    backend.ext.ll_device_supported = lambda: False
    backend.ext.buffer_size = lambda *args, **kwargs: 2 << 20

    def create(capacity=1024, **kwargs):
        return api.SymmBuffer.mixed_model(backend.buffer.group, 4, capacity, 2, 1024, 384, **kwargs)

    return create


@pytest.mark.parametrize("capacity,remote,bound", [(1024, 64, 64), (1024, 65, 128), (2249, 2049, 2249)])
@pytest.mark.parametrize("pre", [True, False])
def test_mixed_w4_prepare_once(backend, mixed, capacity, remote, bound, pre):
    owner = mixed(capacity, modes=("a4w4", "a8w4"), variable_token_counts=True, route_weight_before_quant=pre)
    calls = []
    native = backend.ext.Plan

    def plan(*args, **kwargs):
        assert args[13:15] == (pre, True)
        return native(*args, **kwargs)

    def gather(out, value, **kwargs):
        calls.append(value)
        out[:] = [value, (None, remote, value[2]) if len(value) == 3 else value]

    backend.ext.Plan = plan
    backend.dist.all_gather_object = gather
    try:
        assert owner.a8w8 is None and owner.symmetric_buffer_bytes == 4 << 20
        assert owner.prepare(63) is owner
        assert len(calls) == 2
        for view in (owner.a4w4, owner.a8w4):
            assert view._plan.bs == 63 and view._plan.plan_kwargs["protocol_bs"] == bound
            assert view._plan.plan_kwargs["all_equal"] is False
            assert view._prepared_protocol.max_bs == remote
            with pytest.raises(ValueError, match="Local BS changed"):
                view._prepare(64)
            with pytest.raises(ValueError, match="owner.prepare"):
                view.prepare(64)
        old = [v._plan for v in owner._layers]
        owner.prepare(63)
        assert [v._plan for v in owner._layers] == old
        assert old[0].workspace_tensor is not old[1].workspace_tensor
    finally:
        owner.destroy()


def test_mixed_equal_ragged_equal_and_failed_prepare(backend, mixed):
    owner = mixed()
    peer = 32
    failure = None

    def gather(out, value, **kwargs):
        out[:] = [value, (None, peer, False) if len(value) == 3 else (failure, None)]

    backend.dist.all_gather_object = gather
    try:
        owner.prepare(32)
        original = [v._plan for v in owner._layers]
        peer = 65
        failure = "plan creation failed"
        with pytest.raises(ValueError, match="rank=1: plan creation failed"):
            owner.prepare(32)
        assert [v._plan for v in owner._layers] == original
        assert owner.a8w4._prepared_protocol.all_equal and owner.a4w4._prepared_protocol.all_equal
        failure = None
        owner.prepare(32)
        for v in (owner.a8w4, owner.a4w4):
            assert v._plan.plan_kwargs["protocol_bs"] == 128
        assert owner.a8w8._plan is original[2]
        with pytest.raises(ValueError, match="requires equal BS"):
            owner.a8w8._prepare(32)
        with pytest.raises(ValueError, match="rank=0"):
            owner.prepare(0)
        peer = 32
        owner.prepare(32)
        assert [v._plan for v in owner._layers] == original
        peer = 64
        owner.prepare(64)
        for v, plan in zip(owner._layers, original):
            v._prepare(32)
            assert v._plan is plan
    finally:
        owner.destroy()


@pytest.mark.parametrize("modes", [(), "a8w4", ("a8w4", "a8w4"), ("unknown",)])
def test_mixed_invalid_modes(mixed, modes):
    with pytest.raises(ValueError, match="modes"):
        mixed(modes=modes)


def test_mixed_reuse_requires_every_ll_view_and_rank(backend, mixed):
    owner = mixed(modes=("a8w4", "a4w4"))
    remote_ready = True

    def gather(out, value, **kwargs):
        out[:] = [value, (None, 33, remote_ready) if len(value) == 3 else value]

    backend.dist.all_gather_object = gather
    try:
        for view in owner._layers:
            view._use_ll, view._ll_channels = True, 1
        for local, remote_ready in ((True, True), (False, True), (True, False)):
            owner.a8w4._agreed_ll = True
            owner.a4w4._agreed_ll = local
            owner.prepare(32, reuse_ll=True)
            expected = True if local and remote_ready else None
            assert all(v._agreed_ll is expected for v in owner._layers)
    finally:
        owner.destroy()


def test_mixed_legacy_only_after_equal_prepare(backend, mixed):
    owner = mixed(route_weight_before_quant=False, modes=("a8w4", "a4w4"))
    view = owner.a8w4
    peer = 32

    def gather(out, value, **kwargs):
        out[:] = [value, (None, peer, False) if len(value) == 3 else value]

    backend.dist.all_gather_object = gather
    try:
        with pytest.raises(ValueError, match="equal BS"):
            view._prepare(32, legacy=True)
        owner.prepare(32)
        view._prepare(32, legacy=True)
        legacy = view._plan
        peer = 65
        owner.prepare(32)
        with pytest.raises(ValueError, match="equal BS"):
            view._prepare(32, legacy=True)
        peer = 32
        owner.prepare(32)
        view._prepare(32, legacy=True)
        assert view._plan is legacy
    finally:
        owner.destroy()


@pytest.mark.parametrize("mma", ["fp8xfp4", "fp4xfp4"])
def test_large_dynamic_plans_are_bounded(backend, mma):
    backend.ext.buffer_size = lambda *args, **kwargs: 2 << 20
    b = api.SymmBuffer(backend.buffer.group, 4, 4097, 2, 1024, 256, mma_type=mma)

    def gather(out, value, **kwargs):
        out[:] = [value, (None, peer, False) if len(value) == 3 else value]

    backend.dist.all_gather_object = gather
    try:
        assert b.variable_token_counts and not b.route_weight_before_quant
        for peer in range(33, 513):
            b.prepare(32)
            assert peer <= b._prepared_protocol.bound <= 512
        assert len(b._plans_by_key) == 4
        peer = 4097
        b.prepare(32)
        pinned = b._plan
        b.retain_prepared_plan()
        b.prepare(33)
        b._prepare(33, capturing=True)
        captured = b._plan
        for bs in range(34, 400):
            b.prepare(bs)
        assert len(b._plans_by_key) <= api._PLAN_CACHE_LIMIT + 2
        b.prepare(32)
        assert b._plan is pinned
        b.prepare(33)
        assert b._plan is captured
    finally:
        b.destroy()


def test_mixed_fixed_rejects_different_counts(backend, mixed):
    owner = mixed(variable_token_counts=False)
    try:
        owner.prepare(32)

        def disagree(out, value, **kwargs):
            out[:] = [value, (None, 33)]

        backend.dist.all_gather_object = disagree
        with pytest.raises(ValueError, match="ranks disagree"):
            owner.prepare(32)
        assert all(v._plan.bs == 32 and not v.variable_token_counts for v in owner._layers)
    finally:
        owner.destroy()


def test_mixed_modes_must_agree_before_partition(backend, mixed):
    def disagree(out, value, **kwargs):
        out[:] = [value, (None, ("a4w4",))]

    backend.dist.all_gather_object = disagree
    with pytest.raises(ValueError, match="mixed modes: ranks disagree"):
        mixed(modes=("a8w4",))


@pytest.mark.parametrize("key,value", [("hidden", 1536), ("num_experts", 8), ("num_topk", 3)])
def test_mixed_draft_inherits_other_dimensions(mixed, key, value):
    owner = mixed(33, modes=("a4w4",), draft={key: value})
    try:
        main, draft = owner.main.a4w4, owner.draft.a4w4
        assert main is owner.a4w4 and draft is not main
        assert owner.draft.a8w4 is owner.draft.a8w8 is None
        for name in ("hidden", "num_experts", "num_topk", "intermediate_hidden", "num_shared_experts"):
            assert getattr(draft, name) == (value if key == name else getattr(main, name))
        assert draft.x_fp4.shape == (33, draft.hidden // 2)
        assert draft.x_fp4_sf.shape == (33, draft.hidden // 32)
        assert draft.topk_idx.shape == draft.topk_weights.shape == (33, draft.num_topk)
        assert draft.route_weight_before_quant and draft.variable_token_counts
    finally:
        owner.destroy()


@pytest.mark.parametrize(
    "draft",
    [
        {"num_experts": 5},
        {"num_topk": 5},
        {"hidden": 1025},
        {"modes": ("a4w4", "a4w4")},
        {"hidden_size": 1536},
    ],
)
def test_mixed_invalid_draft_rejected_before_runtime(mixed, monkeypatch, draft):
    monkeypatch.setattr(api, "_MegaRuntime", lambda *a, **k: pytest.fail("invalid draft reached the runtime"))
    with pytest.raises(ValueError, match="rank=0"):
        mixed(33, draft=draft)


def test_mixed_draft_combined_window_limit(backend, mixed):
    def size(world, experts, rows, k, h, *args, **kw):
        if kw.get("double_combine"):
            return (rows * 32) << 20
        return 514 << 20

    backend.ext.buffer_size = size
    backend.ext.max_workspace_bytes = lambda *a, **kw: a[5] * (2 if kw.get("banked") else 1)
    owner = mixed(33, modes=("a8w4",), draft={"num_topk": 3})
    try:
        assert owner.symmetric_buffer_bytes == 576 << 20
        assert owner.main.a8w4._ll_heap_offset == 0
        assert owner.draft.a8w4._ll_heap_offset == 288 << 20
        for view in owner._layers:
            assert view._wave_rows == 9 and view.num_max_tokens_per_rank == 33
            assert view._workspace_size == 18 and not view._prefix_capable
        owner.prepare(33)
        assert all(v._plan.plan_kwargs["wave_rows"] == 9 for v in owner._layers)
    finally:
        owner.destroy()
    backend.ext.buffer_size = lambda *a, **kw: 1026 << 20
    with pytest.raises(ValueError, match="1 GiB"):
        mixed(33, modes=("a8w4",), draft={"num_topk": 3})


def test_mixed_draft_routing_validation_uses_its_own_shape(mixed):
    owner = mixed(17, modes=("a8w4",), draft={"hidden": 1536, "num_experts": 8, "num_topk": 3})
    try:
        main, draft = owner.a8w4, owner.draft.a8w4
        main.topk_idx.data[0] = [0, 3]
        main.topk_weights.data[0] = [0.5, 0.5]
        draft.topk_idx.data[0] = [2, 4, 7]
        draft.topk_weights.data[0] = [0.5, 0.3, 0.2]
        draft.validate_inputs(1)
        draft.topk_idx.data[0, 2] = 8
        with pytest.raises(ValueError, match="expert IDs"):
            draft.validate_inputs(1)
        draft.topk_idx = main.topk_idx
        with pytest.raises(ValueError, match="topk_idx"):
            draft.validate_inputs(1)
        main.validate_inputs(1)
    finally:
        owner.destroy()


def test_mixed_draft_independent_prepare_and_atomic_owner_prepare(mixed, monkeypatch):
    owner = mixed(257, modes=("a8w4", "a4w4"), draft={"hidden": 1536, "modes": ("a8w4",)})
    try:
        assert owner.draft.a4w4 is None
        owner.prepare(16)
        main, draft = owner.a8w4, owner.draft.a8w4
        main._agreed_ll = True
        owner.draft.prepare(7)
        assert main._agreed_ll is True and main._plan.bs == owner.a4w4._plan.bs == 16
        owner.main.prepare(32)
        assert draft._plan.bs == 7 and main._plan.bs == owner.a4w4._plan.bs == 32
        previous = [(v._plan, v._prepared_protocol) for v in owner._layers]

        def fail(*args, **kwargs):
            raise RuntimeError("draft plan failed")

        monkeypatch.setattr(draft, "_prepare", fail)
        with pytest.raises(ValueError, match="draft plan failed"):
            owner.prepare(9)
        assert previous == [(v._plan, v._prepared_protocol) for v in owner._layers]
    finally:
        owner.destroy()


@contextmanager
def _replay_peer(backend, operation):
    # Capture the exact control messages of one rank, then replay them as its peer.
    peer = []

    def record(out, value, **kwargs):
        peer.append(value)
        out[:] = [value, value]

    def replay(out, value, **kwargs):
        out[:] = [value, peer.pop(0)]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(backend.dist, "all_gather_object", record)
        operation()
        patch.setattr(backend.dist, "all_gather_object", replay)
        yield


@pytest.mark.parametrize("draft", [None, {"hidden": 2048}, {"hidden": 1536, "modes": ("a8w4",)}])
def test_mixed_draft_configuration_must_agree(backend, mixed, draft):
    with _replay_peer(backend, lambda: mixed(33, draft={"hidden": 1536}).destroy()):
        with pytest.raises(ValueError, match="ranks disagree"):
            mixed(33, draft=draft)


@pytest.mark.parametrize("view_only", [True, False])
def test_mixed_draft_rejects_cross_rank_prepare_order(backend, mixed, view_only):
    owner = mixed(33, modes=("a8w4",), draft={"num_experts": 8})
    try:
        main, draft = owner.main, owner.draft
        if view_only:
            main, draft = main.a8w4, draft.a8w4
        with _replay_peer(backend, lambda: main.prepare(7)):
            with pytest.raises(ValueError, match="disagree|mismatch"):
                draft.prepare(7)
        assert owner.draft.a8w4._plan is None
    finally:
        owner.destroy()


@pytest.mark.parametrize("prepacked", [False, True])
def test_mixed_model_warmup_distinguishes_weight_layout_from_view(backend, mixed, monkeypatch, prepacked):
    owner = mixed(33, modes=("a8w4",), draft={})
    monkeypatch.setattr(ll_weights, "streams", lambda *args: object())
    try:
        view = owner.draft.a8w4

        def select(converted):
            return view._ll_streams(
                True, (), (), False, False, prepared_panels=object() if converted else None, prepacked=converted
            )

        with _replay_peer(backend, lambda: select(not prepacked)):
            with pytest.raises(ValueError, match="pre-converted weight layout"):
                select(prepacked)
        assert view._agreed_ll is None
    finally:
        owner.destroy()


def test_mixed_draft_warmup_checks_model_even_for_same_shape(backend, mixed, monkeypatch):
    owner = mixed(33, modes=("a8w4",), draft={})
    monkeypatch.setattr(ll_weights, "streams", lambda *args: object())
    try:
        main, draft = owner.a8w4, owner.draft.a8w4
        with _replay_peer(backend, lambda: main._ll_streams(True, (), (), False, False)):
            with pytest.raises(ValueError, match="ranks disagree"):
                draft._ll_streams(True, (), (), False, False)
        assert draft._agreed_ll is None
    finally:
        owner.destroy()


@pytest.mark.parametrize("both", [False, True])
def test_mixed_draft_ragged_prepare_blocks_a8w8_in_prepared_scope(backend, mixed, both):
    # The first variable view can belong to the draft model.
    owner = mixed(65, modes=("a8w8",), draft={"num_experts": 8, "modes": ("a8w4", "a8w8")})
    try:
        owner.prepare(7)
        main_plan = owner.a8w8._plan
        target = owner if both else owner.draft
        with _replay_peer(backend, lambda: target.prepare(65)):
            target.prepare(7)
        assert not owner.draft.a8w4._prepared_protocol.all_equal
        with pytest.raises(ValueError, match="equal BS"):
            owner.draft.a8w8._prepare(7)
        if both:
            with pytest.raises(ValueError, match="equal BS"):
                owner.a8w8._prepare(7)
        else:
            owner.a8w8._prepare(7)
            assert owner.a8w8._plan is main_plan
        target.prepare(7)
        owner.draft.a8w8._prepare(7)
        assert owner.draft.a8w8._plan.bs == owner.a8w8._plan.bs == 7
    finally:
        owner.destroy()


def test_mixed_draft_reuse_with_wave_only_main(backend, mixed):
    owner = mixed(65, modes=("a8w4",), draft={"hidden": 2048})
    try:
        main, draft = owner.a8w4, owner.draft.a8w4
        assert not main.uses_ll and main._agreed_ll is None
        draft._use_ll, draft._ll_channels, draft._agreed_ll = True, 1, True
        owner.prepare(7, reuse_ll=True)
        assert draft._agreed_ll is True
    finally:
        owner.destroy()


def test_mixed_draft_fixed_legacy_width_requires_equal_prepare(backend, mixed):
    owner = mixed(65, modes=("a8w4",), route_weight_before_quant=False, draft={"hidden": 1152})
    try:
        main, draft = owner.a8w4, owner.draft.a8w4
        assert main.variable_token_counts and not draft.variable_token_counts
        owner.prepare(7)
        with _replay_peer(backend, lambda: owner.prepare(65)):
            owner.prepare(7)
        assert not main._prepared_protocol.all_equal
        with pytest.raises(ValueError, match="equal BS"):
            draft._prepare(7)
        owner.draft.prepare(7)
        draft._prepare(7)
        assert not main._prepared_protocol.all_equal
    finally:
        owner.destroy()


@pytest.mark.parametrize(
    "bank_mib,ordinary,expected",
    [
        ((60, 60, 30, 30), 0, 272),
        ((30, 60), 0, 196),
        ((192, 192, 192, 192), 0, 536),  # Four private pairs would exceed the heap.
        ((60, 30), 40, 236),
        ((60,), 40, 198),
    ],
)
def test_shared_ll_heap_geometry(monkeypatch, bank_mib, ordinary, expected):
    from deep_ep_experimental.megamoe.mixed_model import _layout_views

    monkeypatch.setattr(api, "_extension", lambda: SimpleNamespace(_ll_control_bytes=38 << 20))
    views = [SimpleNamespace(uses_ll=True, _mte_symm_bytes=(38 + 2 * size) << 20, _wave_rows=0) for size in bank_mib]
    other = SimpleNamespace(uses_ll=False, _mte_symm_bytes=ordinary << 20, _wave_rows=0)
    layers = [views[0], other, *views[1:]] if ordinary else views
    total, _ = _layout_views(layers, 1 << 30)
    assert total == expected << 20
    if ordinary:
        assert other._ll_heap_offset + other._mte_symm_bytes == total
    if len(views) == 1:
        assert not hasattr(views[0], "_ll_results_offset")
        return
    for index, view in enumerate(views):
        assert view._ll_heap_offset == (38 * index) << 20
        assert view._ll_bank_stride == max(bank_mib) << 20
        start = view._ll_heap_offset + view._ll_results_offset
        assert start == (38 * len(views)) << 20
        assert start + 2 * view._ll_bank_stride == total - other._mte_symm_bytes


def test_mixed_draft_windows_and_lifetime(backend, mixed, monkeypatch):
    windows, previous, closed = [], [], []

    def window(address, size, packed, comm, hidden, topk, draft, offset, stride, initialize):
        index = len(windows)
        assert address - 4096 + offset == 152 << 20
        assert address - 4096 + size == 170 << 20
        assert stride == 9 << 20 and initialize == (index == 0)
        windows.append(((address - 4096) >> 20, packed, hidden, topk, draft))
        return SimpleNamespace(
            target=lambda: b"",
            post=lambda records, bound: previous.append([w.channels for w in bound]),
            finish=lambda: None,
            input=lambda tensor, scale: tensor,
            channels=index + 1,
            close=lambda: closed.append(index),
        )

    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "auto")
    monkeypatch.setattr(type(backend.buffer.x), "data_ptr", lambda t: t.data.ctypes.data, raising=False)
    backend.buffer._runtime.stream.synchronize = lambda: None
    backend.ext.ll_device_supported = lambda: True
    backend.ext._ll_control_bytes = 38 << 20
    backend.ext.buffer_size = lambda world, local, cap, k, h, *a, **kw: (38 << 20) + 4096 * h * k
    backend.ext._WaveWindow = window
    backend.ext.max_workspace_bytes = lambda *args, **kwargs: 4096
    model = dict(hidden=1536, intermediate_hidden=512, num_experts=8, num_topk=3, num_shared_experts=0)
    owner = mixed(65, modes=("a4w4", "a8w4"), draft=model)
    try:
        layers = (owner.a8w4, owner.a4w4, owner.draft.a8w4, owner.draft.a4w4)
        assert owner._layers == layers
        assert windows == [
            (0, False, 1024, 2, False),
            (38, True, 1024, 2, False),
            (76, False, 1536, 3, True),
            (114, True, 1536, 3, True),
        ]
        assert previous == [[], [1], [1, 2], [1, 2, 3]]
        assert owner.symmetric_buffer_bytes == 170 << 20
        owner.prepare(7)
        for view in layers:
            assert view.symmetric_buffer_bytes == 38 << 20
            assert view._plan.plan_kwargs["ll_bank_stride"] == 9 << 20
            assert view._plan.plan_kwargs["ll_results_offset"] + view._ll_heap_offset == 152 << 20
        assert all(v._runtime is owner._runtime and v._lock is owner._lock for v in layers)
        assert all(v._plan.workspace_tensor is owner.a8w4._shared_workspace for v in layers)
        for view in layers[2:]:
            assert view.intermediate_hidden == 512 and view.num_shared_experts == 0
            with pytest.raises(RuntimeError, match="owner"):
                view.destroy()
    finally:
        owner.destroy()
    owner.destroy()
    assert closed == [3, 2, 1, 0] and backend.events.count("close") == 1
    assert all(v.x is None and v._plan is None for v in layers)


def test_ll_and_wave_use_independent_protocol_state(backend):
    buf = backend.buffer
    buf._fallback_bytes = 3 << 20
    buf._ll_channels = 1
    buf._use_ll = True
    plans = []
    native_plan = backend.ext.Plan

    def plan(example, *args, **kwargs):
        plans.append((args[9], args[10], kwargs))
        result = native_plan(example, *args)
        result.context_tensor = object()
        return result

    backend.ext.Plan = plan
    buf._prepare(2, capturing=False, call_backend="mte")
    ll_plan = buf._plan
    buf._prepare(2, capturing=False, call_backend="mte", fallback=True)
    assert buf._plan is not ll_plan
    buf._prepare(2, capturing=False, call_backend="mte")
    assert buf._plan is ll_plan
    assert buf._mte_context is ll_plan.context_tensor
    assert len(plans) == 2
    assert plans[0][:2] == (4096, 2 << 20)
    assert plans[0][2] == {"ll_channels": 1}
    assert plans[1] == (4096 + (2 << 20), 3 << 20, {})
    buf.retain_prepared_plan()
    assert ll_plan in buf._graph_plans.values()
    with pytest.raises(RuntimeError, match="live dispatch"):
        buf.enable_compute_replay()


@pytest.mark.parametrize("packed", [False, True])
def test_ll_fallback_sizes_wave_once_and_isolates_retained_workspace(backend, monkeypatch, packed):
    b = backend.buffer
    b._use_ll, b._ll_channels, b._fallback_bytes = True, 1, 2 << 20
    b.mma_type = "fp4xfp4" if packed else "fp8xfp4"
    monkeypatch.setattr(type(b.x), "numel", lambda t: t.data.size, raising=False)
    b._shared_workspace = b.x[:1]
    calls = []

    def size(*args, **kwargs):
        calls.append((args[5], args[11], kwargs.get("is_a4w4", False), kwargs.get("native_ll", False)))
        return 4096

    backend.ext.max_workspace_bytes = size
    b.prepare(2)
    assert not calls
    for bs in (2, 3, 4, 2):
        b.prepare(bs)
        b._prepare(bs, call_backend="mte", fallback=True)
        assert b._plan.workspace_tensor.numel() == 4096
    assert calls == [(17, False, packed, False)]
    wave = b._plan.workspace_tensor
    assert all(p.workspace_tensor is wave for k, p in b._plans_by_key.items() if k[3])
    b.retain_prepared_plan()
    b._prepare(3, call_backend="mte", fallback=True)
    assert b._plan.workspace_tensor is not wave
    b._prepare(2, call_backend="mte", fallback=True)
    assert b._plan.workspace_tensor is wave


@pytest.mark.parametrize("backend_name,force_s0", [("urma", False), ("mte", True)])
def test_retained_special_plan_does_not_override_ordinary_wave(backend, backend_name, force_s0):
    b = backend.buffer
    b._prepare(2, call_backend=backend_name, force_s0_mte=force_s0)
    special = b._plan
    b.retain_prepared_plan()
    b._prepare(2, call_backend="mte")
    assert b._plan is not special
    assert b._plan.plan_kwargs.get("backend", "mte") == "mte"
    b._prepare(2, call_backend=backend_name, force_s0_mte=force_s0)
    assert b._plan is special


def test_recapture_keeps_evicted_graph_alive_without_reusing_pinned_workspace(backend):
    b = backend.buffer
    b._prepare(2, call_backend="mte", capturing=True)
    original = b._plan
    b._prepare(3, call_backend="mte", capturing=False)
    assert b._plan.workspace_tensor is original.workspace_tensor
    b.retain_prepared_plan()

    # A new graph for BS 2 needs its own scratch. The first graph still
    # references the old plan's device resources until buffer destruction.
    b._prepare(2, call_backend="mte", capturing=True)
    assert b._plan.workspace_tensor is not original.workspace_tensor
    assert original in b._graph_plans.values()
    assert b._plan in b._graph_plans.values()


def test_ll_registration_failure_aborts_before_post(backend):
    buf = backend.buffer
    buf._use_ll = True
    buf._fallback_bytes = 3 << 20
    calls = []

    def unavailable(*args):
        calls.append(args[:2])
        raise RuntimeError("device registration unavailable")

    backend.ext._WaveWindow = unavailable
    with pytest.raises(RuntimeError, match="failed collectively.*recreate"):
        buf._bind_window()
    assert calls == [(4096, 2 << 20)]
    assert buf.uses_ll
    assert buf._registered is None and buf._fallback_bytes == 3 << 20
    assert (buf._ll_heap_offset, buf._mte_symm_bytes) == (0, 2 << 20)


@pytest.mark.parametrize("ep", [4, 8])
def test_auto_selection_keeps_ll_capacity_range(peer, monkeypatch, ep):
    ext = SimpleNamespace(ll_device_supported=lambda: True, urma_shape_supported=lambda *args: True)
    monkeypatch.setattr(api, "_extension", lambda: ext)

    def automatic(capacity):
        return backend.ll_eligible(ep, ep, 16, 0, 1024, 256, 4, capacity, "fp8xfp4", True)

    assert automatic(255)
    assert automatic(256)
    assert automatic(512)
    assert automatic(1024)
    assert not automatic(1025)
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


@pytest.mark.parametrize("packed", [False, True])
def test_ll_pads_gate_up_and_down_as_one_layer(monkeypatch, packed):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("CPU torch lacks E8M0")
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=lambda x, fmt: x))
    inner, hidden = 640, 1024

    def projection(up, dense, padded):
        n, k = (inner * 2, hidden) if up else (hidden, inner)
        packing = 1 if dense else 2
        data = torch.arange(n * k // packing, dtype=torch.uint8).view(1, n, -1)
        scale = (torch.arange(n * k // 32, dtype=torch.uint8) % 57 + 80).view(1, n, -1, 2)
        if padded:
            # Independent reference: pad planar gate and up *before* interleaving.
            def extend(x, fill):
                if up:
                    halves = x.reshape(2, inner, -1)
                    return torch.nn.functional.pad(halves, (0, 0, 0, 128), value=fill).reshape(1, -1, *x.shape[2:])
                return torch.nn.functional.pad(
                    x.flatten(2), (0, 128 * x.flatten(2).size(2) // inner), value=fill
                ).reshape(1, n, -1, *x.shape[3:])

            data = extend(data, 0)
            scale = extend(scale, 127 if dense or packed else 121)
        if not dense and up:
            data = api._interleave_gate_up_128(data)
            scale = api._interleave_gate_up_128(scale)
        scale = scale.view(torch.float8_e8m0fnu)
        if dense:
            data = data.view(torch.float8_e4m3fn)
        elif not packed:
            data = api._tilepack_fp4_for_nz_cast(data)
            scale = api._pack_weight_scale_blocks(scale)
        return data, scale

    def layer(dense, padded):
        u, su = projection(True, dense, padded)
        v, sv = projection(False, dense, padded)
        return u, v, su, sv

    def convert(padded):
        owner = SimpleNamespace(num_shared_experts=1)
        routed, shared = layer(False, padded), layer(True, padded)
        panels = ll_weights.streams(owner, routed, shared, packed, False)
        assert ll_weights.streams(owner, routed, shared, packed, True) is panels
        return panels[0] + panels[1]

    for actual, expected in zip(convert(False), convert(True)):
        assert actual.dtype == expected.dtype
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("with_shared", [False, True])
def test_ll_multilayer_capture_and_release(monkeypatch, packed, with_shared):
    import gc
    import weakref

    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("CPU torch lacks E8M0")
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_format_cast=lambda x, fmt: x))
    owner = SimpleNamespace(num_shared_experts=int(with_shared))

    def layer(seed, dense=False):
        def projection(n, k):
            w = torch.full((1, n, k if dense else k // 2), seed, dtype=torch.uint8)
            sf = torch.full((1, n, k // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
            if dense:
                w = w.view(torch.float8_e4m3fn)
            elif not packed:
                w = api._tilepack_fp4_for_nz_cast(w)
                sf = api._pack_weight_scale_blocks(sf)
            return w, sf

        u, su = projection(512, 1024)
        v, sv = projection(1024, 256)
        return u, v, su, sv

    shared = layer(3, True) if with_shared else (None,) * 4
    a, b = layer(1), layer(2)
    first = ll_weights.streams(owner, a, shared, packed, False)
    second = ll_weights.streams(owner, b, shared, packed, False)
    assert ll_weights.streams(owner, a, shared, packed, True) is first
    assert ll_weights.streams(owner, b, shared, packed, False) is second
    assert not torch.equal(first[0][0], second[0][0])
    if with_shared:
        other = layer(4, True)
        with pytest.raises(RuntimeError, match="Warm up"):
            ll_weights.streams(owner, a, other, packed, True)
        ll_weights.streams(owner, a, other, packed, False)
        assert ll_weights.streams(owner, a, shared, packed, True) is first
        del other

    # Only B has changed. Its old version must not remain in the cache.
    stale = weakref.ref(second[0][0])
    del second
    b[2].view(torch.uint8).add_(1)
    with pytest.raises(RuntimeError, match="Warm up"):
        ll_weights.streams(owner, b, shared, packed, True)
    ll_weights.streams(owner, b, shared, packed, False)
    gc.collect()
    assert stale() is None
    assert ll_weights.streams(owner, a, shared, packed, True) is first
    source, panel = weakref.ref(a[0]), weakref.ref(first[0][0])
    del a, first
    gc.collect()
    assert source() is None and panel() is None
    ll_weights.streams(owner, b, shared, packed, True)


@pytest.mark.parametrize("ep", [8, 16])
@pytest.mark.parametrize(
    "cores,capacity,override,pre,ep8,ep16",
    [
        (28, 2304, "auto", False, "urma", "mte"),
        (28, 2816, "auto", False, "urma", "mte"),
        (28, 3071, "auto", False, "urma", "mte"),
        (28, 3072, "auto", False, "mte", "mte"),
        (28, 3072, "urma", False, "urma", "urma"),
        (28, 3584, "auto", False, "mte", "mte"),
        (28, 4096, "auto", False, "mte", "mte"),
        (28, 8192, "auto", False, "mte", "mte"),
        (28, 16384, "auto", False, "mte", "mte"),
        (28, 16384, "urma", False, "urma", "urma"),
        (28, 16384, "auto", True, "urma", "urma"),
        (32, 3072, "auto", False, "urma", "mte"),
        (32, 4096, "auto", False, "urma", "mte"),
        (32, 8192, "auto", False, "urma", "mte"),
        (32, 16384, "auto", False, "urma", "urma"),
    ],
)
def test_flash_prefill_backend(backend, monkeypatch, ep, cores, capacity, override, pre, ep8, ep16):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", override)
    monkeypatch.setattr("deep_ep_experimental.megamoe.backend._board_supports_udma", lambda: True)
    backend.ext._is_28_core = lambda: cores == 28
    backend.ext.urma_shape_supported = lambda *args: True
    group = api.StoreGroup(None, 0, ep, prefix="flash-prefill")
    group.all_gather = lambda value, label: [value] * ep

    def size(*args, **kwargs):
        if args[6:7] == ("urma",):
            return 8 << 20
        if args[2] > 15900:
            raise RuntimeError("Wave window exceeds symmetric heap capacity")
        return 2 << 20

    backend.ext.buffer_size = size
    backend.ext._prefix_capacity = lambda *args: (1 << 30, 4096)
    expected = ep8 if ep == 8 else ep16
    buf = api.SymmBuffer(group, 384, capacity, 6, 5120, 2304, 1, route_weight_before_quant=pre)
    try:
        assert buf._session_backend == expected
        assert bool(buf._urma_symm_bytes) == (expected == "urma")
        buf.prepare(capacity)
        assert buf._plan_key[1] == expected
        if capacity == 16384 and expected == "mte":
            assert buf._plan.plan_kwargs["wave_rows"] == 8192
            assert buf._plan.plan_kwargs["prefix_capable"]
            assert buf.symmetric_buffer_bytes == 1 << 30
        buf.prepare(2048)
        assert buf._plan_key[1] == ("urma" if override == "urma" else "mte")
    finally:
        buf.destroy()


@pytest.mark.parametrize("cores", [28, 32])
@pytest.mark.parametrize("mma", ["fp4xfp4", "fp8xfp4"])
@pytest.mark.parametrize(
    "capacity,a8_rows,a4_rows",
    [
        (1024, 0, 0),
        (2048, 0, 0),
        (4095, 0, 0),
        (4096, 2048, 2048),
        (4097, 2049, 2048),
        (8192, 4096, 2048),
        (16384, 4096, 2048),
    ],
)
def test_single_model_prefill_layout(backend, monkeypatch, cores, mma, capacity, a8_rows, a4_rows):
    physical = a4_rows if mma == "fp4xfp4" else a8_rows
    if cores == 28:
        physical = 8192 if capacity == 16384 else 0
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    backend.ext._is_28_core = lambda: cores == 28
    sizes = []
    workspaces = []

    def size(world, experts, rows, *args, **kw):
        sizes.append((rows, kw.get("double_combine", False)))
        if rows > 12000:
            raise RuntimeError("Wave window exceeds symmetric heap capacity")
        return 100 << 20

    def workspace(*args, **kwargs):
        workspaces.append((args[5], kwargs.get("banked", False)))
        return 2048

    backend.ext.buffer_size = size
    backend.ext.max_workspace_bytes = workspace
    backend.ext._prefix_capacity = lambda *args: (1 << 30, 4096)
    buf = api.SymmBuffer(backend.buffer.group, 16, capacity, 6, 5120, 2304, 1, mma, route_weight_before_quant=True)
    try:
        expected = (physical or capacity, bool(physical))
        assert sizes[-1] == expected and workspaces[-1] == expected
        if cores == 28:
            assert sizes[0] == (capacity, False)
        assert buf.x.shape[0] == capacity and buf._wave_rows == physical
        buf.prepare(capacity)
        assert buf._plan.bs == capacity and buf._plan.plan_kwargs.get("wave_rows", 0) == physical
        prefix = cores == 28 and capacity == 16384
        assert buf._prefix_capable == prefix
        assert buf._plan.plan_kwargs.get("prefix_capable", False) == prefix
    finally:
        buf.destroy()


@pytest.mark.parametrize("mma", ["fp4xfp4", "fp8xfp4"])
@pytest.mark.parametrize("capacity, expected", [(1025, [1025]), (2051, [2051, 1026]), (4097, [4097, 2049, 1025])])
def test_wave_reuses_physical_window(backend, monkeypatch, mma, capacity, expected):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    backend.ext._is_28_core = lambda: True
    sizes = []

    def size(*args, **kwargs):
        sizes.append(args[2])
        if args[2] > 2048:
            if mma == "fp4xfp4":
                raise RuntimeError("Wave window exceeds symmetric heap capacity")
            raise RuntimeError("MegaMoE legacy SHMEM needs 2097153 bytes, limit is 2097152")
        return 2 << 20

    backend.ext.buffer_size = size
    buf = api.SymmBuffer(
        backend.buffer.group,
        16,
        capacity,
        6,
        1024,
        256,
        1,
        mma,
        ranks_per_node=2,
        route_weight_before_quant=False,
    )
    try:
        assert sizes == expected
        assert buf.num_max_tokens_per_rank == capacity
        assert buf.x.shape[0] == capacity
        buf.prepare(capacity)
        assert buf._plan.bs == capacity
        assert buf._plan.plan_kwargs.get("wave_rows", capacity) == expected[-1]
        if len(sizes) > 1:
            with pytest.raises(RuntimeError, match="retaining all dispatched"):
                buf.enable_compute_replay()
    finally:
        buf.destroy()


@pytest.mark.parametrize("cores", [28, 32])
def test_single_prefill_caps_return_banks_and_retries_only_capacity(backend, monkeypatch, cores):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    backend.ext._is_28_core = lambda: cores == 28
    seen = []

    def size(world, experts, rows, topk, hidden, *args, **kwargs):
        seen.append(rows)
        if not kwargs.get("double_combine"):
            assert cores == 28 and rows == 4097
            raise RuntimeError("Wave window exceeds symmetric heap capacity")
        assert rows * hidden * topk * 4 <= 1 << 30
        if cores == 32 and rows == 1024:
            raise RuntimeError("Wave window exceeds symmetric heap capacity")
        return 100 << 20

    backend.ext.buffer_size = size
    b = api.SymmBuffer(backend.buffer.group, 64, 4097, 32, 8192, 512, 1, "fp4xfp4")
    try:
        expected = [4097, 820] if cores == 28 else [1024, 512]
        assert seen == expected and b._wave_rows == expected[-1]
        b.prepare(4097)
        assert b._plan.plan_kwargs["wave_rows"] == expected[-1]
    finally:
        b.destroy()


@pytest.mark.parametrize("cores", [28, 32])
def test_single_prefill_respects_backend(backend, monkeypatch, cores):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "auto")
    monkeypatch.setattr("deep_ep_experimental.megamoe.backend._board_supports_udma", lambda: True)
    backend.ext._is_28_core = lambda: cores == 28
    backend.ext.urma_shape_supported = lambda *a: True
    backend.ext.buffer_size = lambda *a, **kw: 20 << 20
    group = api.StoreGroup(None, 0, 8, prefix="compact-prefill")
    group.all_gather = lambda value, label: [value] * 8
    for override, path, rows in (("auto", "urma", 0), ("urma", "urma", 0), ("mte", "mte", 0 if cores == 28 else 4096)):
        monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", override)
        b = api.SymmBuffer(group, 384, 8192, 6, 5120, 2304, 1, route_weight_before_quant=True)
        try:
            assert b._session_backend == path and b._wave_rows == rows
            b.prepare(8192)
            assert b._plan_key[1] == path
        finally:
            b.destroy()


@pytest.mark.parametrize("cores", [28, 32])
def test_single_prefill_preserves_legacy_and_replay(backend, monkeypatch, cores):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    backend.ext._is_28_core = lambda: cores == 28
    backend.ext.buffer_size = lambda *a, **kw: 60 << 20
    for shared, pre in [(0, True), (1, False)]:
        b = api.SymmBuffer(
            backend.buffer.group,
            16,
            8192,
            6,
            1024,
            512,
            shared,
            variable_token_counts=False,
            route_weight_before_quant=pre,
        )
        try:
            assert not b._wave_rows
            b.prepare(8192)
            assert "wave_rows" not in b._plan.plan_kwargs
        finally:
            b.destroy()


def test_wave_does_not_retry_invalid_configuration(backend, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    backend.ext._is_28_core = lambda: True
    calls = []

    def size(*args, **kwargs):
        calls.append(args[2])
        raise RuntimeError("invalid geometry")

    backend.ext.buffer_size = size
    with pytest.raises(RuntimeError, match="invalid geometry"):
        api.SymmBuffer(
            backend.buffer.group,
            16,
            4097,
            6,
            1024,
            256,
            1,
            "fp4xfp4",
            ranks_per_node=2,
            route_weight_before_quant=False,
        )
    assert calls == [4097]


@pytest.mark.parametrize(
    "window,maximum,expected",
    [
        (0, 8193, 16384),
        (8193, 8192, 8192),
        (8193, 8193, 8193),
        (8193, 8194, 16384),
        (8193, 16385, 16386),
        (8193, 16387, 24579),
    ],
)
def test_ragged_protocol_rounding_respects_window_passes(window, maximum, expected):
    view = SimpleNamespace(
        num_max_tokens_per_rank=32769,
        _wave_rows=window,
        _prepare_gather=lambda *args: (maximum, False, (maximum + 3) // 2, False),
    )
    protocol, keep = api.SymmBuffer._negotiate_protocol(view, None, 3)
    assert not keep and protocol.bound == expected
    assert protocol.local_bs == 3 and protocol.max_bs == maximum
    assert protocol.mean_bs == (maximum + 3) // 2


@pytest.mark.parametrize(
    "capacity,rows",
    [(4096, 4096), (4369, 4369), (4370, 4370), (8738, 8738), (8739, 8739), (9000, 9000), (16384, 8192), (16385, 8193)],
)
@pytest.mark.parametrize("mma", ["fp4xfp4", "fp8xfp4"])
def test_wave_combine_budget(backend, monkeypatch, capacity, rows, mma):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    backend.ext._is_28_core = lambda: True
    requests = []

    def size(world, experts, n, k, h, *args, **kwargs):
        banks = 2 if kwargs.get("double_combine") else 1
        requests.append((n, banks))
        if n > 15900:
            raise RuntimeError("Wave window exceeds symmetric heap capacity")
        assert n * h * k * 2 * banks <= 1 << 30
        return 2 << 20

    backend.ext.buffer_size = size
    b = api.SymmBuffer(
        backend.buffer.group,
        16,
        capacity,
        6,
        5120,
        2304,
        1,
        mma,
        ranks_per_node=2,
        route_weight_before_quant=False,
    )
    try:
        assert requests == ([(capacity, 1), (rows, 2)] if rows < capacity else [(capacity, 1)])
        assert b.num_max_tokens_per_rank == capacity
        assert b._wave_rows == (rows if rows < capacity else 0)
    finally:
        b.destroy()


def test_dual_model_allocates_max_once_and_isolates_pinned_plans(backend, mixed, monkeypatch):
    torch = sys.modules["torch"]
    allocated = []
    empty = torch.empty

    def track(shape, *, dtype, device):
        if dtype == torch.uint8 and len(shape) == 1:
            allocated.append(shape[0])
        return empty(shape, dtype=dtype, device=device)

    monkeypatch.setattr(torch, "empty", track)
    backend.ext.max_workspace_bytes = lambda h, *a, **kw: h * (2 if kw.get("is_a4w4") else 1)
    backend.ext.buffer_size = lambda world, experts, capacity, topk, h, *a, **kw: (h // 512) * (2 << 20)
    owner = mixed(33, modes=("a8w4", "a4w4"), draft={"hidden": 2048})
    try:
        assert allocated == [4096]
        assert owner.symmetric_buffer_bytes == 24 << 20
        assert [v._ll_heap_offset >> 20 for v in owner._layers] == [0, 4, 8, 16]
        owner.prepare(1)
        owner.prepare(8)
        pinned = owner.main.a8w4._plan
        old = pinned.workspace_tensor
        assert all(v._plan.workspace_tensor is old for v in owner._layers)
        owner.a8w4.retain_prepared_plan()
        assert owner.draft.a4w4._plan is None
        owner.prepare(1)
        assert allocated == [4096, 4096]
        assert all(v._plan.workspace_tensor is not old for v in owner._layers)
        owner.prepare(8)
        assert owner.a8w4._plan is pinned
        assert owner.draft.a8w4._plan.workspace_tensor is not old
        assert allocated == [4096, 4096]
    finally:
        owner.destroy()


def test_dual_model_workspace_allocation_failure_is_collective(backend, mixed, monkeypatch):
    torch = sys.modules["torch"]
    empty = torch.empty

    def fail_workspace(shape, *, dtype, device):
        if len(shape) == 1 and dtype == torch.uint8:
            raise RuntimeError("workspace OOM")
        return empty(shape, dtype=dtype, device=device)

    backend.ext.max_workspace_bytes = lambda *args, **kw: 4096
    monkeypatch.setattr(torch, "empty", fail_workspace)
    monkeypatch.setattr(api, "_MegaRuntime", lambda *a, **k: pytest.fail("opened a partial runtime"))
    with pytest.raises(ValueError, match="mixed workspace.*workspace OOM"):
        mixed(33, modes=("a4w4",), draft={})


def test_mixed_draft_growth_rebinds_main_only_after_success(backend, mixed, monkeypatch):
    size = 1024
    backend.ext.max_workspace_bytes = lambda h, *args, **kwargs: size if h == 2048 else 1024
    owner = mixed(64, modes=("a8w4",), draft={"hidden": 2048})
    try:
        main, draft = owner.main.a8w4, owner.draft.a8w4
        monkeypatch.setattr(type(main.x), "numel", lambda tensor: tensor.data.size, raising=False)
        owner.prepare(8)
        old = main._shared_workspace
        previous = [(v._plan, v._prepared_protocol, dict(v._plans_by_key)) for v in owner._layers]
        size = 4096

        def reject(rows, value, **kwargs):
            rows[:] = [value, value]
            if len(value) == 2:
                assert main._shared_workspace is draft._shared_workspace is old
                rows[1] = ("peer rejected larger workspace", None)

        with monkeypatch.context() as mp:
            mp.setattr(backend.dist, "all_gather_object", reject)
            with pytest.raises(ValueError, match="peer rejected larger workspace"):
                owner.prepare(12)
        assert main._shared_workspace is draft._shared_workspace is old
        assert previous == [(v._plan, v._prepared_protocol, dict(v._plans_by_key)) for v in owner._layers]
        owner.prepare(12)
        assert main._shared_workspace is draft._shared_workspace
        assert main._shared_workspace.numel() == size
        assert all(v._plan.workspace_tensor is main._shared_workspace for v in owner._layers)
    finally:
        owner.destroy()


def test_workspace_growth_drops_unpinned_old_plans(backend, monkeypatch):
    b = backend.buffer
    monkeypatch.setattr(type(b.x), "numel", lambda t: t.data.size, raising=False)
    old_workspace = b.x[:4]
    b._shared_workspace = old_workspace
    b._urma_capable = True
    backend.ext.max_workspace_bytes = lambda *args, **kwargs: 4096
    b._prepare(2, call_backend="mte")
    old_plan = b._plan
    assert old_plan.workspace_tensor is old_workspace

    backend.ext.max_workspace_bytes = lambda *args, **kwargs: 8192
    b._prepare(3, call_backend="mte")
    assert b._shared_workspace.data.size == 8192
    assert b._plan.workspace_tensor is b._shared_workspace
    assert old_plan not in b._plans_by_key.values()
    assert all(plan.workspace_tensor is not old_workspace for plan in b._plans_by_key.values())


@pytest.mark.parametrize(
    "cores,full_mib,expected_rows",
    [(28, 500, (0, 0)), (28, 600, (0, 2048)), (28, 800, (2048, 2048)), (32, 600, (2048, 2048))],
)
def test_dual_prefill_keeps_28_core_main_when_draft_alone_can_fit(backend, mixed, cores, full_mib, expected_rows):
    backend.ext._is_28_core = lambda: cores == 28

    def size(world, experts, rows, *args, **kwargs):
        if not kwargs.get("double_combine"):
            return full_mib << 20
        return (2 + rows // 8) << 20

    backend.ext.buffer_size = size
    backend.ext.max_workspace_bytes = lambda *args, **kw: args[5]
    owner = mixed(8192, modes=("a8w4",), draft={"num_topk": 3})
    try:
        main, draft = owner.main.a8w4, owner.draft.a8w4
        assert (main._wave_rows, draft._wave_rows) == expected_rows
        assert draft._ll_heap_offset == main._mte_symm_bytes
        assert owner.symmetric_buffer_bytes == main._mte_symm_bytes + draft._mte_symm_bytes <= 1 << 30
        assert main._shared_workspace is draft._shared_workspace
        owner.prepare(8192)
        assert tuple(v._plan.plan_kwargs.get("wave_rows", 0) for v in (main, draft)) == expected_rows
    finally:
        owner.destroy()


def test_draft_respects_per_view_wave_bounds(backend, mixed):
    def size(world, experts, rows, k, h, *args, **kwargs):
        if k == 2:
            return (100 if kwargs.get("double_combine") else 64) << 20
        return (rows * 32 if kwargs.get("double_combine") else 1024) << 20

    backend.ext.buffer_size = size
    backend.ext.max_workspace_bytes = lambda *args, **kw: 4096
    owner = mixed(65, modes=("a8w4",), draft={"num_topk": 3})
    try:
        assert owner.main.a8w4._wave_rows == 0
        assert owner.draft.a8w4._wave_rows == 17

        def gather(out, value, **kwargs):
            out[:] = [value, (None, 33, False, "both") if len(value) == 4 else value]

        backend.dist.all_gather_object = gather
        owner.prepare(3)
        assert owner.main.a8w4._prepared_protocol.bound == 64
        assert owner.draft.a8w4._prepared_protocol.bound == 34
        assert owner.draft.a8w4._plan.plan_kwargs["protocol_bs"] == 34
    finally:
        owner.destroy()


@pytest.mark.parametrize("cores", [28, 32])
def test_dual_can_segment_an_oversized_view(backend, mixed, cores):
    backend.ext._is_28_core = lambda: cores == 28

    def window(world, experts, rows, *args, **kwargs):
        if not kwargs.get("double_combine"):
            raise RuntimeError("Wave window exceeds symmetric heap capacity")
        return rows << 20

    backend.ext.buffer_size = window
    backend.ext.max_workspace_bytes = lambda *args, **kw: 4096
    owner = mixed(2048, modes=("a8w4", "a4w4"), draft={})
    try:
        views = owner._layers
        workspace = views[0]._shared_workspace
        assert [v._ll_heap_offset for v in views] == [i << 28 for i in range(4)]
        for bs in (32, 2048):
            owner.prepare(bs)
            for view in views:
                assert view._plan.plan_kwargs["wave_rows"] == 256
                assert view._plan.workspace_tensor is workspace
    finally:
        owner.destroy()


def test_mixed_different_capacity_protocol_bound(backend, mixed):
    owner = mixed(1024, modes=("a8w4",), draft={"num_max_tokens_per_rank": 80})
    try:

        def gather(out, value, **kwargs):
            out[:] = [value, (None, 65, False, "both") if len(value) == 4 else value]

        backend.dist.all_gather_object = gather
        owner.prepare(40)
        assert owner.main.a8w4._prepared_protocol.bound == 128
        assert owner.draft.a8w4._prepared_protocol.bound == 80
    finally:
        owner.destroy()


@pytest.mark.parametrize("cores", [28, 32])
@pytest.mark.parametrize("full", [500, 600])
def test_multi_precision_main_partitions_only_when_needed(backend, mixed, cores, full):
    backend.ext._is_28_core = lambda: cores == 28
    backend.ext.max_workspace_bytes = lambda *a, **kw: a[5] * 2
    backend.ext.buffer_size = lambda *a, **kw: (300 if kw.get("double_combine") else full) << 20
    owner = mixed(4096, modes=("a8w4", "a4w4"))
    try:
        owner.prepare(4096)
        assert owner.symmetric_buffer_bytes == (1000 if full == 500 else 600) << 20
        for view in owner._layers:
            assert view._wave_rows == (0 if full == 500 else 2048)
            assert view._plan.bs == 4096
    finally:
        owner.destroy()
