"""Host tests for SymmBuffer(..., base=...) and pre-converted LL weight layouts."""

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


def test_base_ll_shares_runtime_workspace_and_disjoint_window(env):
    group = env.Group(size=8, rank=0)
    target = api.SymmBuffer(
        group,
        384,
        768,
        6,
        5120,
        2304,
        num_shared_experts=1,
        mma_type="fp4xfp4",
        ranks_per_node=8,
        variable_token_counts=True,
    )
    draft = api.SymmBuffer(
        group,
        128,
        768,
        3,
        5120,
        2304,
        num_shared_experts=1,
        mma_type="fp4xfp4",
        ranks_per_node=8,
        variable_token_counts=True,
        base=target,
    )
    assert target.uses_ll and draft.uses_ll
    assert draft._runtime is target._runtime
    assert draft._lock is target._lock
    assert draft._shared_workspace is target._shared_workspace
    assert not draft._ll_view
    assert draft._ll_heap_offset == target._mte_symm_bytes
    assert len([e for e in env.events if e[0] == "runtime_init"]) == 1
    assert env.windows[1].other == [env.windows[0]]
    assert env.windows[1].base == env.windows[0].base + target._mte_symm_bytes

    draft.destroy()
    assert not target._runtime.closed
    assert env.windows[1].closed and not env.windows[0].closed
    target.destroy()
    assert target._runtime.closed


@pytest.mark.parametrize(
    "preweighted,force_urma", [(False, False), (False, True), (True, False)], ids=["auto", "urma-target", "preweighted"]
)
def test_base_prefill_partitions_windows_with_mte_draft(env, monkeypatch, preweighted, force_urma):
    if force_urma:
        monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "urma")
    group = env.Group(size=8, rank=0)
    target = api.SymmBuffer(
        group,
        384,
        8192,
        6,
        5120,
        2304,
        num_shared_experts=1,
        mma_type="fp8xfp4",
        ranks_per_node=8,
        route_weight_before_quant=preweighted,
        variable_token_counts=True,
    )
    # Only the postweighted 28-core target defaults to MTE for this shape.
    expect_urma = force_urma or preweighted or not env.ext._is_28_core()
    assert target._session_backend == ("urma" if expect_urma else "mte")
    assert target._urma_capable == expect_urma
    if force_urma:
        monkeypatch.delenv("DEEPEP_MEGAMOE_BACKEND")

    draft = api.SymmBuffer(
        group,
        128,
        2048,
        3,
        5120,
        2304,
        num_shared_experts=1,
        mma_type="fp8xfp4",
        ranks_per_node=8,
        variable_token_counts=True,
        base=target,
    )
    assert not draft.uses_ll
    assert draft._session_backend == "mte"
    assert draft._runtime is target._runtime
    assert draft._ll_heap_offset == target._mte_symm_bytes
    assert draft._ll_heap_offset + draft._mte_symm_bytes <= target._urma_heap_offset
    assert not draft._ll_view
    assert draft._shared_workspace is not None
    # The two views share compute scratch but keep their communication windows disjoint.
    assert target._shared_workspace is draft._shared_workspace
    assert len([e for e in env.events if e[0] == "runtime_init"]) == 1
    draft.destroy()
    assert not target._runtime.closed
    assert target._shared_workspace is not None
    target.destroy()


def test_base_downgrades_dual_urma_child_to_mte_instead_of_colliding(env, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "urma")
    group = env.Group(size=8, rank=0)
    target = api.SymmBuffer(
        group,
        384,
        8192,
        6,
        5120,
        2304,
        num_shared_experts=1,
        mma_type="fp8xfp4",
        ranks_per_node=8,
        variable_token_counts=True,
    )
    assert target._session_backend == "urma"
    assert target._urma_capable

    draft = api.SymmBuffer(
        group,
        128,
        8192,
        3,
        5120,
        2304,
        num_shared_experts=1,
        mma_type="fp8xfp4",
        ranks_per_node=8,
        variable_token_counts=True,
        base=target,
    )
    assert draft._session_backend == "mte"
    assert not draft._urma_capable
    assert draft._shared_workspace is not None
    assert target._shared_workspace is draft._shared_workspace
    draft.destroy()
    target.destroy()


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
    main = api.SymmBuffer(group, 384, 8192, 6, 5120, 2304, **opts)
    draft = api.SymmBuffer(group, 128, 2048, 3, 5120, 2304, base=main, **opts)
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
        draft.destroy()
        main.destroy()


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


def test_preconverted_ll_rejects_non_ll_buffer_and_base_validates_mismatches(env):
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

    with pytest.raises(ValueError, match="LL enabled"):
        api.SymmBuffer(
            group, 16, 64, 2, 1024, 512, num_shared_experts=0, mma_type="fp4xfp4", ranks_per_node=8, base=non_ll
        )
    with pytest.raises(ValueError, match="MTE window"):
        api.SymmBuffer(
            group, 16, 4096, 2, 1024, 512, num_shared_experts=0, mma_type="fp4xfp4", ranks_per_node=8, base=non_ll
        )
    non_ll.destroy()


def test_base_detach_requires_fresh_dispatch_and_blocks_reuse_of_dead_child(env):
    group = env.Group()
    options = dict(num_shared_experts=0, route_weight_before_quant=True, ranks_per_node=8)
    main = api.SymmBuffer(group, 16, 2048, 2, 1024, 512, **options)
    draft = api.SymmBuffer(group, 16, 2048, 2, 1024, 512, base=main, **options)
    main.prepare(8)
    draft.prepare(8)
    assert draft._plan.workspace_tensor is main._plan.workspace_tensor
    with pytest.raises(RuntimeError, match="attached"):
        main.destroy()
    with pytest.raises(RuntimeError, match="shared model"):
        main.enable_compute_replay()
    with pytest.raises(ValueError, match="already has an attached"):
        api.SymmBuffer(group, 16, 2048, 2, 1024, 512, base=main, **options)
    cleared = []
    main._plan.disable_compute_replay = lambda: cleared.append(True)
    draft.destroy()
    draft.destroy()
    assert cleared == [True]
    with pytest.raises(RuntimeError, match="destroyed"):
        draft.allocate_inputs()
    with pytest.raises(ValueError, match="destroyed"):
        draft.prepare(1)
    main.destroy()


def test_ll_child_returns_space_to_base(env):
    group = env.Group()
    opts = dict(ranks_per_node=8, mma_type="fp4xfp4")
    main = api.SymmBuffer(group, 16, 64, 2, 1024, 512, **opts)
    original = main._fallback_bytes
    for _ in range(2):
        draft = api.SymmBuffer(group, 8, 64, 1, 1024, 512, base=main, **opts)
        assert draft._ll_heap_offset == main._mte_symm_bytes and not main._fallback_bytes
        draft.destroy()
        assert main._ll_heap_end == main._mte_symm_bytes and main._fallback_bytes == original
    main.destroy()


@pytest.mark.parametrize("ll", [True, False])
def test_dual_prepare_keeps_ll_or_banked_workspace(env, ll):
    # The first plan must use the same sizing mode as the initial allocation.
    if not ll:
        # Make even a full main plus a split draft exceed 1 GiB so both must split.
        env.ext.buffer_size = lambda *args, **kw: (256 if kw.get("double_combine") else 770) << 20

    calls = []

    def size(*args, **kw):
        calls.append((kw.get("native_ll", False), kw.get("banked", False)))
        return 1024

    env.ext.max_workspace_bytes = size
    owner = api.SymmBuffer.mixed_ll(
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


def test_failed_ll_child_registration_invalidates_overlapping_fallback(env, monkeypatch):
    import torch.distributed as dist

    group = env.Group()
    opts = dict(ranks_per_node=8, mma_type="fp4xfp4")
    main = api.SymmBuffer(group, 16, 64, 2, 1024, 512, **opts)
    try:
        main._prepare(8, call_backend="mte", fallback=True)
        fallback_start = main._plan.args[9]
        gather = dist.all_gather_object

        def fail_peer(output, value, **kwargs):
            gather(output, value, **kwargs)
            _, signature = value
            if isinstance(signature, tuple) and signature[0] == "register":
                # The local constructor already cleared the parent's fallback directory.
                assert env.windows[-1].base == fallback_start
                output[1] = ("peer registration failed", signature)

        with monkeypatch.context() as patch:
            patch.setattr(dist, "all_gather_object", fail_peer)
            with pytest.raises(RuntimeError, match="LL registration failed"):
                api.SymmBuffer(group, 8, 64, 1, 1024, 512, base=main, **opts)
        assert env.windows[-1].closed and not main._attached
        with pytest.raises(ValueError, match="recreate"):
            main.prepare(8)
        with pytest.raises(ValueError, match="recreate"):
            api.SymmBuffer(group, 8, 64, 1, 1024, 512, base=main, **opts)
    finally:
        main.destroy()
    assert main._runtime.closed


@pytest.mark.parametrize("capture", [False, True])
def test_ll_child_rejects_live_fallback_graph(env, capture):
    group = env.Group()
    opts = dict(ranks_per_node=8, mma_type="fp4xfp4")
    main = api.SymmBuffer(group, 16, 64, 2, 1024, 512, **opts)
    main._prepare(8, call_backend="mte", fallback=True, capturing=capture)
    if not capture:
        main.retain_prepared_plan()
    main.prepare(9)
    with pytest.raises(ValueError, match="fallback window"):
        api.SymmBuffer(group, 8, 64, 1, 1024, 512, base=main, **opts)
    assert not main._attached and len(env.windows) == 1
    main.destroy()


def test_mte_partition_keeps_live_addresses_and_rejects_layout_changes(env, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    group = env.Group()
    args = (group, 16, 2048, 2, 1024, 512)
    options = dict(ranks_per_node=8, route_weight_before_quant=True)
    main = api.SymmBuffer(*args, **options)
    capacity = main.symmetric_buffer_bytes
    draft = api.SymmBuffer(*args, base=main, **options)
    offset = draft._ll_heap_offset
    assert 0 < main._mte_symm_bytes <= offset
    assert draft._mte_symm_bytes + offset <= capacity
    main.prepare(2048)
    draft.prepare(2048)
    plan = main._plan
    draft.destroy()
    with pytest.raises(ValueError, match="different draft"):
        api.SymmBuffer(*args, base=main, mma_type="fp4xfp4", **options)
    assert not main._attached and main._plan is plan
    draft = api.SymmBuffer(*args, base=main, **options)
    assert draft._ll_heap_offset == offset and main._plan is plan
    draft.destroy()
    main.destroy()


def test_mte_attach_after_prepare_rejected_without_modifying_base(env, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    args = (env.Group(), 16, 2048, 2, 1024, 512)
    main = api.SymmBuffer(*args, ranks_per_node=8)
    main.prepare(8)
    plan = main._plan
    with pytest.raises(ValueError, match="before preparing"):
        api.SymmBuffer(*args, ranks_per_node=8, base=main)
    assert not main._attached and main._plan is plan and main._child_window is None
    assert not main._wave_rows and main._mte_symm_bytes == main.symmetric_buffer_bytes
    main.destroy()


def test_bf16_base_child_reports_runtime_capacity():
    runtime = SimpleNamespace(native=SimpleNamespace(capacity=64 << 20))
    child = SimpleNamespace(
        mma_type="bf16xbf16",
        _runtime=runtime,
        _ll_view=False,
        _owns_runtime=False,
        _mte_symm_bytes=0,
    )
    assert api.SymmBuffer.symmetric_buffer_bytes.__get__(child, api.SymmBuffer) == 64 << 20


def test_base_rejects_different_ep_group_members(env):
    group = env.Group(size=8, rank=0)
    other = env.Group(size=8, rank=0)
    main = api.SymmBuffer(
        group,
        16,
        64,
        2,
        1024,
        512,
        num_shared_experts=0,
        mma_type="fp4xfp4",
        ranks_per_node=8,
    )
    try:
        with pytest.raises(ValueError, match="same ordered EP group members"):
            api.SymmBuffer(
                other,
                8,
                64,
                1,
                1024,
                512,
                num_shared_experts=0,
                mma_type="fp4xfp4",
                ranks_per_node=8,
                base=main,
            )
        assert not main._attached
    finally:
        main.destroy()
