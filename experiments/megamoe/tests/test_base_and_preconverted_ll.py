"""Host tests for SymmBuffer(..., base=...) and pre-converted LL weight layouts."""

import contextlib
import sys
from pathlib import Path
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


@pytest.fixture
def env(monkeypatch):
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
        def __init__(self, base, nbytes, packed, comm_name, hidden, topk):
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
        quantized_enabled=True,
        ll_device_supported=lambda: True,
        urma_shape_supported=lambda *a: True,
        buffer_size=buffer_size,
        max_workspace_bytes=lambda *a, **kw: (a[5] * 1024),
        Plan=Plan,
        ffts_config=lambda: 0,
        small_batch_max_tokens=256,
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
    assert env.windows[1].other is env.windows[0]
    assert env.windows[1].base == env.windows[0].base + target._mte_symm_bytes

    draft.destroy()
    assert not target._runtime.closed
    assert env.windows[1].closed and not env.windows[0].closed
    target.destroy()
    assert target._runtime.closed


def test_base_prefill_reuses_offset_zero_and_supports_urma_target_with_mte_draft(env):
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
    assert draft._ll_heap_offset == 0
    assert not draft._ll_view
    assert draft._shared_workspace is not None
    # Child MTE workspace must be written back to URMA base so Target reuses it lazily.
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


def test_base_and_child_share_the_larger_workspace_before_prepare(env, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    # The fake extension makes the child require a larger temporary tensor than
    # its already-constructed base.  No forward has run when the child attaches.
    extension = api._extension()
    monkeypatch.setattr(
        api,
        "_extension",
        lambda: SimpleNamespace(
            **{
                **extension.__dict__,
                "max_workspace_bytes": lambda *args, **kwargs: int(args[5]) * 1024,
            }
        ),
    )
    group = env.Group(size=8, rank=0)
    options = dict(num_shared_experts=0, mma_type="fp4xfp4", ranks_per_node=8, route_weight_before_quant=True)
    main = api.SymmBuffer(group, 16, 64, 2, 1024, 512, **options)
    draft = api.SymmBuffer(group, 16, 128, 2, 1024, 512, base=main, **options)
    try:
        assert main._shared_workspace is draft._shared_workspace
        assert main._shared_workspace.numel() >= draft._workspace_size
        assert main._workspace_size == draft._workspace_size
        main.prepare(64)
        draft.prepare(128)
        assert main._plan.workspace_tensor is draft._plan.workspace_tensor
    finally:
        draft.destroy()
        main.destroy()


def test_workspace_reservation_uses_optimized_contract_for_preweighted_w4():
    source = Path(__file__).resolve().parents[1] / "csrc" / "plan_quantized.cpp"
    text = source.read_text(encoding="utf8")
    assert "RequiresOptimizedMte" in text
    assert "route_weight_before_quant, variable_token_counts" in text
    assert "optimized_only ? optimized.workspace_bytes" in text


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

    env.capturing["value"] = True
    out = _Tensor(np.zeros((8, 1024), dtype=np.float32), "bfloat16")
    fn = api.fp4_fp4_mega_moe if mma_type == "fp4xfp4" else api.fp8_fp4_mega_moe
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
