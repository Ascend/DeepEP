"""Host tests for shared model resources and pre-converted LL weight layouts."""

import contextlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api, backend, ll_weights


class _Device(str):
    @property
    def type(self):
        return self.split(":")[0]


_DTYPES = dict(
    uint8=np.uint8,
    int8=np.int8,
    int16=np.int16,
    int32=np.int32,
    int64=np.int64,
    float16=np.float16,
    float32=np.float32,
    bfloat16=np.float32,
    float8_e4m3fn=np.uint8,
    float8_e8m0fnu=np.uint8,
)


class _Tensor:
    def __init__(self, data, dtype, device="npu:0"):
        self.data = np.asarray(data, dtype=_DTYPES[dtype])
        self.dtype = dtype
        self.device = _Device(device)
        self.requires_grad = False
        self.npu_format = 2
        self._version = 0
        self.streams = []

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    def numel(self):
        return self.data.size

    def is_inference(self):
        return False

    def __getitem__(self, index):
        return _Tensor(self.data[index], self.dtype, self.device)

    def view(self, *args):
        if len(args) == 1 and isinstance(args[0], str):
            return _Tensor(self.data.view(_DTYPES[args[0]]), args[0], self.device)
        return _Tensor(self.data.reshape(*args), self.dtype, self.device)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        return _Tensor(self.data.reshape(shape), self.dtype, self.device)

    def transpose(self, first, second):
        return _Tensor(self.data.swapaxes(first, second), self.dtype, self.device)

    def permute(self, *axes):
        return _Tensor(self.data.transpose(axes), self.dtype, self.device)

    def unsqueeze(self, dim):
        return _Tensor(np.expand_dims(self.data, axis=dim), self.dtype, self.device)

    def contiguous(self):
        return _Tensor(np.ascontiguousarray(self.data), self.dtype, self.device)

    def clone(self):
        return _Tensor(self.data.copy(), self.dtype, self.device)

    def to(self, dtype):
        return _Tensor(self.data.astype(_DTYPES[dtype]), dtype, self.device)

    def is_contiguous(self):
        return self.data.flags.c_contiguous

    def data_ptr(self):
        return self.data.ctypes.data

    def untyped_storage(self):
        base = self.data
        while isinstance(base.base, np.ndarray):
            base = base.base
        return SimpleNamespace(data_ptr=lambda: base.ctypes.data)

    def copy_(self, other):
        self.data[...] = other.data
        self._version += 1
        return self

    def split(self, chunk_size, dim=0):
        n = self.data.shape[dim]
        return [_Tensor(self.data[i : i + chunk_size], self.dtype, self.device) for i in range(0, n, chunk_size)]

    def floor_(self):
        np.floor(self.data, out=self.data)
        return self

    def __mul__(self, other):
        rhs = other.data if isinstance(other, _Tensor) else other
        return _Tensor(self.data * rhs, self.dtype, self.device)

    def __sub__(self, other):
        rhs = other.data if isinstance(other, _Tensor) else other
        return _Tensor(self.data - rhs, self.dtype, self.device)

    def __add__(self, other):
        rhs = other.data if isinstance(other, _Tensor) else other
        return _Tensor(self.data + rhs, self.dtype, self.device)

    def __eq__(self, other):
        rhs = other.data if isinstance(other, _Tensor) else other
        return _BoolTensor(self.data == rhs)

    def __le__(self, other):
        rhs = other.data if isinstance(other, _Tensor) else other
        return _BoolTensor(self.data <= rhs)

    def record_stream(self, stream):
        self.streams.append(stream)


class _BoolTensor:
    def __init__(self, mask):
        self.mask = np.asarray(mask, dtype=bool)

    def __or__(self, other):
        return _BoolTensor(self.mask | other.mask)

    def all(self):
        return SimpleNamespace(item=lambda: bool(self.mask.all()))


@pytest.fixture(params=[28, 32])
def env(monkeypatch, request):
    events = []
    windows = []
    capturing = {"value": False}

    class Group:
        def __init__(self, size=8, rank=0):
            self._size = size
            self._rank = rank

        def size(self):
            return self._size

        def rank(self):
            return self._rank

    def gather(output, value, group=None, **kwargs):
        n = group.size() if group is not None else len(output)
        output[:] = [value] * n

    dist = SimpleNamespace(
        ProcessGroup=Group,
        get_world_size=lambda g: g.size(),
        get_rank=lambda g: g.rank(),
        all_gather_object=gather,
        is_initialized=lambda: False,
    )

    def pad_fn(t, pad, value=0):
        pairs = [(0, 0)] * t.ndim
        for i in range(0, len(pad), 2):
            axis = t.ndim - 1 - (i // 2)
            pairs[axis] = (pad[i], pad[i + 1])
        return _Tensor(np.pad(t.data, pairs, constant_values=value), t.dtype, t.device)

    def where_fn(cond, a, b):
        return _Tensor(np.where(cond.mask, a.data, b.data), a.dtype, a.device)

    def stack_fn(tensors, dim=-1):
        return _Tensor(np.stack([t.data for t in tensors], axis=dim), tensors[0].dtype, tensors[0].device)

    torch = SimpleNamespace(
        **{name: name for name in _DTYPES},
        device=_Device,
        empty=lambda shape, dtype, device: _Tensor(np.zeros(shape, dtype=_DTYPES[dtype]), dtype, device),
        zeros=lambda shape, dtype, device: _Tensor(np.zeros(shape, dtype=_DTYPES[dtype]), dtype, device),
        empty_like=lambda t, dtype=None: _Tensor(
            np.zeros(t.shape, dtype=_DTYPES[dtype or t.dtype]), dtype or t.dtype, t.device
        ),
        cat=lambda tensors, dim: _Tensor(
            np.concatenate([t.data for t in tensors], axis=dim), tensors[0].dtype, tensors[0].device
        ),
        where=where_fn,
        stack=stack_fn,
        nn=SimpleNamespace(functional=SimpleNamespace(pad=pad_fn)),
        distributed=dist,
        inference_mode=lambda _: contextlib.nullcontext(),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)

    def format_cast(t, acl_format, *, customize_dtype=None, input_dtype=None):
        out = _Tensor(t.data.copy(), t.dtype, t.device)
        out.npu_format = 2 if acl_format == 2 else (50 if t.dtype == "uint8" else 51)
        return out

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            get_npu_format=lambda t: t.npu_format,
            npu_format_cast=format_cast,
            float4_e2m1fn_x2="float4_e2m1fn_x2",
        ),
    )

    stream = SimpleNamespace(wait_stream=lambda _: None, synchronize=lambda: None)
    npu = SimpleNamespace(
        current_device=lambda: 0,
        current_stream=lambda _: stream,
        stream=lambda _: contextlib.nullcontext(),
        is_current_stream_capturing=lambda: capturing["value"],
    )
    monkeypatch.setattr(api, "npu_api", lambda: npu)
    monkeypatch.setattr(api, "require_native", lambda _: SimpleNamespace(megamoe_workspace_address=lambda _: 1 << 24))
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: True)
    monkeypatch.delenv("DEEPEP_MEGAMOE_BACKEND", raising=False)

    class Runtime:
        def __init__(self, group, capacity, timeout, **options):
            self.device = 0
            self.stream = stream
            self.native = SimpleNamespace(capacity=capacity)
            self.options = options
            self.closed = False
            events.append(("runtime_init", capacity, options.get("backend", "mte")))

        def ensure_alive(self):
            if self.closed:
                raise RuntimeError("closed")

        def close(self):
            events.append(("runtime_close", self.native.capacity))
            self.closed = True

    monkeypatch.setattr(api, "_MegaRuntime", Runtime)

    class WaveWindow:
        def __init__(self, base, nbytes, packed, comm_name, hidden, topk, draft, *layout):
            self.base = base
            self.nbytes = nbytes
            self.packed = packed
            self.other = None
            self.channels = 1
            self.closed = False
            windows.append(self)

        def target(self):
            return b""

        def post(self, records, other):
            self.other = other

        def finish(self):
            pass

        def input(self, like, is_scale):
            return _Tensor(like.data.copy(), like.dtype, like.device)

        def close(self):
            self.closed = True

    class Plan:
        optimized_available = True
        is_a4w4 = True

        def __init__(self, example, *args, **kwargs):
            self.bs = example.shape[0]
            self.args = args
            self.kwargs = kwargs
            self.workspace_tensor = args[-1]
            self.is_a4w4 = bool(kwargs.get("is_a4w4", False))
            self.last_launched_backend = "mte_optimized"
            events.append(("plan", self.bs, args[9], args[10], kwargs))

        def disable_compute_replay(self):
            pass

        def forward(self, *args, **kwargs):
            events.append(("forward", args, kwargs))
            out = next(a for a in args if isinstance(a, _Tensor) and a.dtype == "bfloat16")
            return out, _Tensor([1], "int32")

    def buffer_size(world, local_e, max_t, topk, hidden, opt, *rest, **kwargs):
        if kwargs.get("native_ll"):
            return (38 + 2 * topk * 10) << 20
        if rest and rest[0] == "urma":
            return 200 << 20
        return max(4, (max_t * topk // 64)) << 20

    ext = SimpleNamespace(
        _is_28_core=lambda: request.param == 28,
        quantized_enabled=True,
        ll_device_supported=lambda: True,
        urma_shape_supported=lambda *a: True,
        buffer_size=buffer_size,
        max_workspace_bytes=lambda *a, **kw: a[5] * 1024,
        Plan=Plan,
        ffts_config=lambda: 0,
        small_batch_max_tokens=256,
        _ll_control_bytes=38 << 20,
        _WaveWindow=WaveWindow,
    )
    monkeypatch.setattr(api, "_extension", lambda: ext)
    return SimpleNamespace(Group=Group, events=events, windows=windows, capturing=capturing, ext=ext)


@pytest.mark.parametrize("mma_type,layout", [("fp4xfp4", "a4w4_ll"), ("fp8xfp4", "a8w4_ll")])
def test_preconverted_ll_weights_skip_cache_allow_capture_and_inplace_eplb(env, mma_type, layout):
    group = env.Group(size=8, rank=0)
    buf = api.SymmBuffer(
        group,
        16,
        64,
        2,
        1024,
        512,
        num_shared_experts=1,
        mma_type=mma_type,
        ranks_per_node=8,
        variable_token_counts=True,
    )
    assert buf.uses_ll
    rng = np.random.default_rng(42)
    raw_w1 = _Tensor(rng.integers(0, 256, size=(2, 1024, 512), dtype=np.uint8), "uint8")
    raw_s1 = _Tensor(rng.integers(100, 140, size=(2, 1024, 16, 2), dtype=np.uint8), "float8_e8m0fnu")
    raw_w2 = _Tensor(rng.integers(0, 256, size=(2, 1024, 256), dtype=np.uint8), "uint8")
    raw_s2 = _Tensor(rng.integers(100, 140, size=(2, 1024, 8, 2), dtype=np.uint8), "float8_e8m0fnu")

    raw_sw1 = _Tensor(rng.integers(0, 256, size=(1, 1024, 1024), dtype=np.uint8), "float8_e4m3fn")
    raw_ss1 = _Tensor(rng.integers(100, 140, size=(1, 1024, 16, 2), dtype=np.uint8), "float8_e8m0fnu")
    raw_sw2 = _Tensor(rng.integers(0, 256, size=(1, 1024, 512), dtype=np.uint8), "float8_e4m3fn")
    raw_ss2 = _Tensor(rng.integers(100, 140, size=(1, 1024, 8, 2), dtype=np.uint8), "float8_e8m0fnu")

    l1_ll, l2_ll = api.transform_weights_for_mega_moe((raw_w1, raw_s1), (raw_w2, raw_s2), layout=layout)
    sl1_ll, sl2_ll = api.transform_weights_for_mega_moe(
        (raw_sw1, raw_ss1), (raw_sw2, raw_ss2), shared=True, layout="ll"
    )
    assert isinstance(l1_ll, api._LLWeightPair) and isinstance(l2_ll, api._LLWeightPair)
    assert isinstance(sl1_ll, api._LLWeightPair) and isinstance(sl2_ll, api._LLWeightPair)

    old_layout = "a4w4_nd" if mma_type == "fp4xfp4" else "tiled"
    old_l1, old_l2 = api.transform_weights_for_mega_moe((raw_w1, raw_s1), (raw_w2, raw_s2), layout=old_layout)
    old_sl1, old_sl2 = api.transform_weights_for_mega_moe(
        (raw_sw1, raw_ss1), (raw_sw2, raw_ss2), shared=True, layout="a4w4_nd" if mma_type == "fp4xfp4" else "auto"
    )
    ref_owner = SimpleNamespace(num_shared_experts=1)
    (ru, rv, rsu, rsv), (rsu1, rsu2, rss1, rss2) = ll_weights.streams(
        ref_owner,
        (old_l1[0], old_l2[0], old_l1[1], old_l2[1]),
        (old_sl1[0], old_sl2[0], old_sl1[1], old_sl2[1]),
        mma_type == "fp4xfp4",
        False,
    )
    assert np.array_equal(l1_ll[0].data, ru.data)
    assert np.array_equal(l1_ll[1].data, rsu.data)
    assert np.array_equal(l2_ll[0].data, rv.data)
    assert np.array_equal(l2_ll[1].data, rsv.data)
    assert np.array_equal(sl1_ll[0].data, rsu1.data)
    assert np.array_equal(sl1_ll[1].data, rss1.data)
    assert np.array_equal(sl2_ll[0].data, rsu2.data)
    assert np.array_equal(sl2_ll[1].data, rss2.data)

    out = _Tensor(np.zeros((8, 1024), dtype=np.float32), "bfloat16")
    fn = api.fp4_fp4_mega_moe if mma_type == "fp4xfp4" else api.fp8_fp4_mega_moe
    fn(out, l1_ll, l2_ll, buf, shared_l1_weights=sl1_ll, shared_l2_weights=sl2_ll)
    env.capturing["value"] = True
    fn(out, l1_ll, l2_ll, buf, shared_l1_weights=sl1_ll, shared_l2_weights=sl2_ll)
    assert buf._ll_panels is None
    assert not buf._ll_graph_panels

    l1_ll[0]._version += 1
    env.capturing["value"] = False
    fn(out, l1_ll, l2_ll, buf, shared_l1_weights=sl1_ll, shared_l2_weights=sl2_ll)
    assert buf._ll_panels is None

    wrong_fn = api.fp8_fp4_mega_moe if mma_type == "fp4xfp4" else api.fp4_fp4_mega_moe
    with pytest.raises(ValueError):
        wrong_fn(out, l1_ll, l2_ll, buf, shared_l1_weights=sl1_ll, shared_l2_weights=sl2_ll)
    buf.destroy()


def _ll_pairs(inner=512, layout="a4w4_ll"):
    def tensor(shape, dtype):
        return _Tensor(np.full(shape, 120, dtype=np.uint8), dtype)

    return api.transform_weights_for_mega_moe(
        (tensor((2, 2 * inner, 512), "uint8"), tensor((2, 2 * inner, 16, 2), "float8_e8m0fnu")),
        (tensor((2, 1024, inner // 2), "uint8"), tensor((2, 1024, inner // 64, 2), "float8_e8m0fnu")),
        layout=layout,
    )


@pytest.mark.parametrize("fault", ["dimensions", "roles", "precision", "input"])
def test_ll_bad_rank_joins_warmup_and_can_retry(env, fault):
    from test_store import groups, together

    good = _ll_pairs()
    bad = {"dimensions": _ll_pairs(384), "roles": good[::-1], "precision": _ll_pairs(layout="a8w4_ll")}.get(fault, good)

    def run(group):
        b = api.SymmBuffer(group, 4, 64, 2, 1024, 512, mma_type="fp4xfp4", ranks_per_node=2)
        try:
            b.prepare(8)
            y = _Tensor(np.zeros((8, 1024)), "bfloat16")
            wire = b._wire_pair
            if group.rank() and fault == "input":
                b._wire_pair = None
            with pytest.raises(ValueError, match="rank=1") as error:
                api.fp4_fp4_mega_moe(y, *(bad if group.rank() else good), b)
            assert b._agreed_ll is None and b._ll_prepacked is None
            b._wire_pair = wire
            api.fp4_fp4_mega_moe(y, *good, b)
            assert b._agreed_ll and b._ll_prepacked
            return str(error.value)
        finally:
            b._unbind_window(unused=True)
            b.destroy()

    errors = together(groups(2), run)
    assert errors[0] == errors[1]
    assert len([e for e in env.events if e[0] == "forward"]) == 2


@pytest.mark.parametrize(
    "mma,layout", [("fp4xfp4", "a4w4_ll"), ("fp8xfp4", "a8w4_ll"), ("fp4xfp4", "a4w4_nd"), ("fp8xfp4", "tiled")]
)
def test_ll_entry_errors_use_one_warmup_and_retry(env, mma, layout):
    from test_store import groups, together

    weights = _ll_pairs(layout=layout)
    fn = api.fp4_fp4_mega_moe if mma == "fp4xfp4" else api.fp8_fp4_mega_moe

    def run(group):
        b = api.SymmBuffer(group, 4, 64, 2, 1024, 512, mma_type=mma, ranks_per_node=2)
        try:
            b.prepare(8)
            y = _Tensor(np.zeros((8, 1024)), "bfloat16")
            bad_calls = [
                (y, dict(activation_clamp=0.0)),
                (_Tensor(np.zeros((8, 1024)), "float32"), {}),
                (_Tensor(np.zeros((8, 512)), "bfloat16"), {}),
                (_Tensor(np.zeros((65, 1024)), "bfloat16"), {}),
                (y, dict(recipe=(1, 1, 16))),
                (y, dict(activation="invalid")),
                (y, dict(fast_math=False)),
                (y, dict(x=y[:4])),
            ]
            calls = []
            gather = group.all_gather

            def record(value, label):
                calls.append(label)
                return gather(value, label)

            group.all_gather = record
            errors = []
            for bad_y, opts in bad_calls:
                calls.clear()
                with pytest.raises(ValueError, match="rank=1") as error:
                    if group.rank() == 1:
                        fn(bad_y, *weights, b, **opts)
                    else:
                        fn(y, *weights, b)
                assert calls == ["LL forward capabilities"]
                assert b._agreed_ll is None and b._ll_prepacked is None
                errors.append(str(error.value))

            if mma == "fp8xfp4":
                calls.clear()
                with pytest.raises(ValueError, match="rank=1") as error:
                    api.mega_moe(
                        (b.x[:8], b.x_sf[:8]),
                        b.topk_idx[:8],
                        b.topk_weights[:8],
                        *weights,
                        b,
                        out=y,
                        activation="invalid" if group.rank() else "swiglu",
                    )
                assert calls == ["LL forward capabilities"]
                assert b._agreed_ll is None
                errors.append(str(error.value))

            calls.clear()
            fn(y, *weights, b)
            assert calls == ["LL forward capabilities"]
            calls.clear()
            fn(y, *weights, b)
            assert not calls
            return errors
        finally:
            b._unbind_window(unused=True)
            b.destroy()

    errors = together(groups(2), run)
    assert errors[0] == errors[1]
    assert len([e for e in env.events if e[0] == "forward"]) == 4


def test_ll_capture_requires_warmup_without_collective(env, monkeypatch):
    b = api.SymmBuffer(env.Group(size=2), 4, 64, 2, 1024, 512, mma_type="fp4xfp4", ranks_per_node=2)
    b.prepare(8)
    y = _Tensor(np.zeros((8, 1024)), "bfloat16")
    weights = _ll_pairs()
    calls = []

    def gather(rows, value, **kw):
        assert not env.capturing["value"]
        calls.append(value)
        rows[:] = [value, value]

    with monkeypatch.context() as mp:
        mp.setattr(sys.modules["torch.distributed"], "all_gather_object", gather)
        env.capturing["value"] = True
        with pytest.raises(RuntimeError, match="before graph capture"):
            b.prepare(8)
        with pytest.raises(ValueError, match="activation_clamp"):
            api.fp4_fp4_mega_moe(y, *weights, b, activation_clamp=0)
        with pytest.raises(RuntimeError, match="before graph capture"):
            api.fp4_fp4_mega_moe(y, *weights, b)
        assert b._agreed_ll is None
        env.capturing["value"] = False
        api.fp4_fp4_mega_moe(y, *weights, b)
        env.capturing["value"] = True
        api.fp4_fp4_mega_moe(y, *weights, b)
        with pytest.raises(RuntimeError, match="before graph capture"):
            b._ll_streams(True, (), (), True, True)
        assert b._agreed_ll and b._ll_prepacked
        env.capturing["value"] = False
        assert len(calls) == 1
    b.destroy()


@pytest.mark.parametrize("fail_local", [False, True])
def test_failed_collective_growth_preserves_draft_and_retry(env, monkeypatch, fail_local):
    monkeypatch.setattr(_Tensor, "__hash__", object.__hash__)
    group = env.Group()
    opts = dict(num_shared_experts=1, ranks_per_node=8, variable_token_counts=True, route_weight_before_quant=True)
    owner = api.SymmBuffer.mixed_model(
        group,
        384,
        8192,
        6,
        5120,
        2304,
        **opts,
        modes=("a8w4",),
        draft=dict(num_experts=128, num_topk=3, num_max_tokens_per_rank=2048),
    )
    main, draft = owner.main.a8w4, owner.draft.a8w4
    size = env.ext.max_workspace_bytes
    env.ext.max_workspace_bytes = lambda *a, **kw: size(*a, **kw) * 2
    try:
        draft.prepare(64)
        ws, plan, state = draft._shared_workspace, draft._plan, draft._prepared_protocol
        assert ws is main._shared_workspace and plan is not None
        cache = dict(draft._plans_by_key)

        def fail_peer(rows, value, **kw):
            rows[:] = [value] * group.size()
            if len(value) == 2:
                rows[1] = ("peer allocation failed", value[1])

        with monkeypatch.context() as mp:
            if fail_local:

                def fail_plan(*args, **kwargs):
                    raise RuntimeError("local allocation failed")

                mp.setattr(env.ext, "Plan", fail_plan)
            else:
                mp.setattr(sys.modules["torch.distributed"], "all_gather_object", fail_peer)
            with pytest.raises(ValueError, match="allocation failed"):
                main.prepare(64)
        assert draft._shared_workspace is main._shared_workspace is ws
        assert draft._plan is plan and draft._prepared_protocol is state
        assert draft._plans_by_key == cache and not main._plans_by_key
        main.prepare(64)
        assert draft._shared_workspace is main._shared_workspace is main._plan.workspace_tensor
        assert main._shared_workspace.numel() > ws.numel() and draft._plan is None
        draft.prepare(64)
        assert draft._plan.workspace_tensor is main._plan.workspace_tensor
    finally:
        owner.destroy()


def test_preconverted_ll_joins_first_collective_and_caches_agreement(env, monkeypatch):
    """Pre-converted panels must join the same one-time LL negotiation."""
    group = env.Group(size=2, rank=0)
    buf = api.SymmBuffer(
        group,
        16,
        64,
        2,
        1024,
        512,
        num_shared_experts=0,
        mma_type="fp4xfp4",
        ranks_per_node=2,
    )
    calls = []

    def gather(rows, value, **kwargs):
        calls.append(value)
        rows[:] = [value, value]

    monkeypatch.setattr(sys.modules["torch.distributed"], "all_gather_object", gather)
    panels = object()
    assert (
        buf._ll_streams(
            True,
            (),
            (),
            False,
            False,
            prepared_panels=panels,
            prepacked=True,
        )
        is panels
    )
    assert calls == [(True, None, False, True)]
    assert buf._agreed_ll is True
    assert (
        buf._ll_streams(
            True,
            (),
            (),
            False,
            False,
            prepared_panels=panels,
            prepacked=True,
        )
        is panels
    )
    assert calls == [(True, None, False, True)]
    buf.destroy()


def test_preconverted_ll_rejects_mixed_representation_after_collective(env, monkeypatch):
    group = env.Group(size=2, rank=0)
    buf = api.SymmBuffer(
        group,
        16,
        64,
        2,
        1024,
        512,
        num_shared_experts=0,
        mma_type="fp4xfp4",
        ranks_per_node=2,
    )

    def gather(rows, value, **kwargs):
        rows[:] = [value, (True, None, False, False)]

    monkeypatch.setattr(sys.modules["torch.distributed"], "all_gather_object", gather)
    with pytest.raises(ValueError, match="pre-converted weight layout"):
        buf._ll_streams(
            True,
            (),
            (),
            False,
            False,
            prepared_panels=object(),
            prepacked=True,
        )
    monkeypatch.setattr(
        sys.modules["torch.distributed"],
        "all_gather_object",
        lambda rows, value, **kwargs: rows.__setitem__(slice(None), [value, value]),
    )
    buf.destroy()


def test_preconverted_ll_rejects_non_ll_buffer(env):
    group = env.Group(size=8, rank=0)
    non_ll = api.SymmBuffer(
        group,
        16,
        2048,
        2,
        1024,
        512,
        num_shared_experts=0,
        mma_type="fp4xfp4",
        ranks_per_node=8,
        variable_token_counts=True,
    )
    assert not non_ll.uses_ll
    rng = np.random.default_rng(7)
    raw_w1 = _Tensor(rng.integers(0, 256, size=(2, 1024, 512), dtype=np.uint8), "uint8")
    raw_s1 = _Tensor(rng.integers(100, 140, size=(2, 1024, 16, 2), dtype=np.uint8), "float8_e8m0fnu")
    raw_w2 = _Tensor(rng.integers(0, 256, size=(2, 1024, 256), dtype=np.uint8), "uint8")
    raw_s2 = _Tensor(rng.integers(100, 140, size=(2, 1024, 8, 2), dtype=np.uint8), "float8_e8m0fnu")
    l1_ll, l2_ll = api.transform_weights_for_mega_moe((raw_w1, raw_s1), (raw_w2, raw_s2), layout="a4w4_ll")
    out = _Tensor(np.zeros((8, 1024), dtype=np.float32), "bfloat16")
    with pytest.raises(ValueError, match="LL-enabled"):
        api.fp4_fp4_mega_moe(out, l1_ll, l2_ll, non_ll)

    non_ll.destroy()


@pytest.mark.parametrize("ll", [True, False])
def test_dual_prepare_keeps_ll_or_banked_workspace(env, ll):
    env.ext.urma_shape_supported = lambda *args: False
    # The first plan must use the same sizing mode as the initial allocation.
    if not ll:
        # Make even a full main plus a split draft exceed 1 GiB so both must split.
        env.ext.buffer_size = lambda *args, **kw: (256 if kw.get("double_combine") else 770) << 20

    calls = []

    def size(*args, **kw):
        calls.append((kw.get("native_ll", False), kw.get("banked", False)))
        return 1024

    env.ext.max_workspace_bytes = size
    owner = api.SymmBuffer.mixed_model(
        env.Group(), 16, 64 if ll else 2048, 2, 1024, 512, 1, ranks_per_node=8, modes=("a8w4",), draft={}
    )
    try:
        workspace = owner.main.a8w4._shared_workspace
        assert calls[-1] == (ll, not ll)
        assert all(view.uses_ll == ll and bool(view._wave_rows) != ll for view in owner._layers)
        calls.clear()
        owner.prepare(32)
        assert all(flags == (ll, not ll) for flags in calls)
        assert all(view._plan.workspace_tensor is workspace for view in owner._layers)
    finally:
        owner.destroy()


@pytest.mark.parametrize("main_cap,draft_cap", [(8192, 2048), (512, 8192), (8192, 512), (1024, 256)])
def test_mixed_capacities_and_switch(env, main_cap, draft_cap):
    from deep_ep_experimental.megamoe.mixed_model import Mixed_model

    owner = api.SymmBuffer.mixed_model(
        env.Group(),
        16,
        main_cap,
        2,
        1024,
        512,
        modes=("a8w4", "a4w4"),
        draft=dict(num_max_tokens_per_rank=draft_cap, num_topk=1),
    )
    try:
        assert isinstance(owner, Mixed_model)
        main, draft = owner.main.a8w4, owner.draft.a8w4
        assert [v.x.shape[0] for v in owner._layers] == [main_cap, main_cap, draft_cap, draft_cap]
        assert all(v.uses_ll == (v.num_max_tokens_per_rank <= 1024) for v in owner._layers)
        assert main._urma_capable == (main_cap == 8192)
        assert not any(v._urma_capable for v in owner._layers[1:])
        assert len([e for e in env.events if e[0] == "runtime_init"]) == 1
        owner.main.prepare(main_cap)
        owner.draft.prepare(draft_cap)
        assert draft._plan_key[1] == "mte"
        assert (main._plan.bs, draft._plan.bs) == (main_cap, draft_cap)
        plans = [v._plan for v in owner._layers]
        with pytest.raises(ValueError, match="BS"):
            owner.prepare(min(main_cap, draft_cap) + 1)
        assert plans == [v._plan for v in owner._layers]
        owner.prepare(min(main_cap, draft_cap))
        assert all(v._plan.workspace_tensor is main._shared_workspace for v in owner._layers)
        if main._urma_capable:
            assert owner._runtime.options["backend"] == "urma"
            assert main._urma_heap_offset + main._urma_symm_bytes == owner.symmetric_buffer_bytes
            for v in owner._layers:
                assert v._ll_heap_offset + v._ll_span() <= main._urma_heap_offset
            for bs, path in ((64, "mte"), (4096, "urma"), (64, "mte")):
                owner.main.prepare(bs)
                assert main._plan_key[1] == path
                offset = main._urma_heap_offset if path == "urma" else main._ll_heap_offset
                assert main._plan.args[9] == (1 << 24) + offset
                assert main._plan.workspace_tensor is draft._plan.workspace_tensor
    finally:
        owner.destroy()


def test_segmented_mte_reserves_logical_urma_capacity_and_releases_once(env):
    calls = []

    def size(*args, **kwargs):
        calls.append((args[5], args[11], args[13], kwargs.get("banked", False)))
        return args[5] * (3 if args[11] else 1)

    def window(*args, **kwargs):
        if "urma" in args:
            return 200 << 20
        return (256 if kwargs.get("double_combine") else 800) << 20

    env.ext.max_workspace_bytes = size
    env.ext.buffer_size = window
    owner = api.SymmBuffer.mixed_model(
        env.Group(), 16, 8192, 2, 1024, 512, modes=("a8w4",), draft={"num_max_tokens_per_rank": 4096}
    )
    released = []
    try:
        main, draft = owner.main.a8w4, owner.draft.a8w4
        assert main._wave_rows == 4096 and draft._wave_rows == 2048
        assert (4096, False, True, True) in calls and (8192, True, False, False) in calls
        assert main._shared_workspace.numel() == 3 * 8192
        assert main._urma_heap_offset == 512 << 20
        assert owner.symmetric_buffer_bytes == 712 << 20
        owner.prepare(4096)
        assert main._plan_key[1] == "urma" and draft._plan_key[1] == "mte"
        assert "wave_rows" not in main._plan.kwargs and draft._plan.kwargs["wave_rows"] == 2048
        assert main._plan.args[4] == 8192
        main._plan.release_urma_channels = lambda: released.append(owner._runtime.closed)
        owner.main.prepare(32)
        assert main._plan.kwargs["wave_rows"] == 4096
    finally:
        owner.destroy()
    owner.destroy()
    assert released == [False]


def test_removed_base_and_no_unused_ll_reservation(env):
    g = env.Group()
    with pytest.raises(TypeError, match="base"):
        api.SymmBuffer(g, 16, 64, 2, 1024, 512, base=None)
    buf = api.SymmBuffer(g, 16, 64, 2, 1024, 512, ranks_per_node=8)
    try:
        assert buf.uses_ll and buf._fallback_bytes > 0
        assert buf.symmetric_buffer_bytes == buf._mte_symm_bytes + buf._fallback_bytes
    finally:
        buf.destroy()


@pytest.mark.parametrize(
    "override,udma,expected", [("auto", True, "urma"), ("mte", True, "mte"), ("auto", False, "mte")]
)
def test_single_main_respects_backend_policy_and_no_draft(env, monkeypatch, override, udma, expected):
    from deep_ep_experimental.megamoe import Mixed_model

    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", override)
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: udma)
    owner = Mixed_model(env.Group(), 16, 4096, 2, 1024, 512, modes=("a8w4",))
    try:
        assert owner.draft is None
        owner.prepare(4096)
        assert owner.a8w4._plan_key[1] == expected
        assert owner.a8w4.symmetric_buffer_bytes == owner.symmetric_buffer_bytes
    finally:
        owner.destroy()


def test_ragged_auto_uses_group_mean_and_forced_urma_never_selects_draft(env, monkeypatch):
    group = env.Group()
    owner = api.SymmBuffer.mixed_model(
        group,
        16,
        4096,
        2,
        1024,
        512,
        modes=("a8w4",),
        draft={"num_max_tokens_per_rank": 3072},
    )
    try:

        def gather(rows, value, **kw):
            rows[:] = [value] * group.size()
            if len(value) == 4:
                rows[1:] = [(None, 3072, False, value[3])] * (group.size() - 1)

        with monkeypatch.context() as patch:
            patch.setattr(sys.modules["torch.distributed"], "all_gather_object", gather)
            owner.prepare(512)
        assert owner.main.a8w4._plan_key[1] == "urma"
        assert owner.draft.a8w4._plan_key[1] == "mte"
        assert owner.draft.a8w4._prepared_protocol.bound == 3072
        monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "urma")
        owner.prepare(128)
        assert owner.main.a8w4._plan_key[1] == "urma"
        assert owner.draft.a8w4._plan_key[1] == "mte"
    finally:
        owner.destroy()
