# Copyright (c) 2026, FlexBal contributors

"""Host unit tests (no NPU/torch install required) for FlexBal single-slot reuse & backward_weights_provider."""

from __future__ import annotations

import contextlib
import importlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api as primary_api
from deep_ep_experimental.megamoe import _w8a8_api as api
from experiments.megamoe.tests.api_test_support import DTYPES, Tensor, quantized_backend as quantized_backend


@pytest.fixture(autouse=True)
def isolate_fake_torch_imports():
    package_name = "deep_ep_experimental.megamoe"
    before = set(sys.modules)
    yield
    # Modules first imported under the fake Torch namespace must not survive
    # into the real CPU-autograd tests that run in the same pytest process.
    for name in tuple(set(sys.modules) - before):
        if name.startswith(package_name + "."):
            module = sys.modules.pop(name)
            parent_name, _, attribute = name.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is not None and getattr(parent, attribute, None) is module:
                delattr(parent, attribute)


def _fake_torch(backend_torch, monkeypatch):
    applied_ctxs = []

    class Function:
        @classmethod
        def apply(cls, *args):
            ctx = SimpleNamespace(
                saved_tensors=(),
                save_for_backward=lambda *tensors: setattr(ctx, "saved_tensors", tensors),
                mark_non_differentiable=lambda *args: None,
                set_materialize_grads=lambda *args: None,
                mark_dirty=lambda *args: None,
            )
            out = cls.forward(ctx, *args)
            applied_ctxs.append(ctx)
            return out

    class Parameter(Tensor):
        def __init__(self, t, requires_grad=False):
            super().__init__(t.data, t.dtype, t.device)
            self._backing = t
            self.requires_grad = requires_grad

        def data_ptr(self):
            return self._backing.data_ptr()

        @property
        def nbytes(self):
            return self._backing.nbytes

        @property
        def element_size(self):
            return self._backing.element_size

    def _tensor_data_ptr(self):
        return int(self.data.ctypes.data)

    def _tensor_element_size(self):
        return int(self.data.dtype.itemsize)

    def _tensor_nbytes(self):
        return int(self.data.nbytes)

    def _tensor_numel(self):
        return int(self.data.size)

    def _tensor_to(self, *args, **kwargs):
        return self

    def _tensor_copy_(self, other):
        np.copyto(self.data, other.data)
        self._version += 1
        return self

    def _tensor_is_inference(self):
        return False

    def _tensor_new_empty(self, shape, dtype=None):
        dt = dtype or self.dtype
        return Tensor(np.empty(shape, dtype=DTYPES[dt]), dt, self.device)

    def _tensor_view(self, *args):
        if len(args) == 1 and isinstance(args[0], str):
            return Tensor(self.data.view(DTYPES[args[0]]), args[0], self.device)
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
        return Tensor(self.data.reshape(shape), self.dtype, self.device)

    def _tensor_untyped_storage(self):
        base = self.data
        while isinstance(base.base, np.ndarray):
            base = base.base
        return SimpleNamespace(data_ptr=lambda b=base: int(b.ctypes.data), nbytes=lambda b=base: int(b.nbytes))

    def _tensor_reshape(self, *args):
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
        return Tensor(self.data.reshape(shape), self.dtype, self.device)

    monkeypatch.setattr(Tensor, "data_ptr", _tensor_data_ptr, raising=False)
    monkeypatch.setattr(Tensor, "element_size", _tensor_element_size, raising=False)
    monkeypatch.setattr(Tensor, "nbytes", property(_tensor_nbytes), raising=False)
    monkeypatch.setattr(Tensor, "numel", _tensor_numel, raising=False)
    monkeypatch.setattr(Tensor, "to", _tensor_to, raising=False)
    monkeypatch.setattr(Tensor, "copy_", _tensor_copy_, raising=False)
    monkeypatch.setattr(Tensor, "is_inference", _tensor_is_inference, raising=False)
    monkeypatch.setattr(Tensor, "new_empty", _tensor_new_empty, raising=False)
    monkeypatch.setattr(Tensor, "view", _tensor_view, raising=False)
    monkeypatch.setattr(Tensor, "reshape", _tensor_reshape, raising=False)
    monkeypatch.setattr(Tensor, "T", property(lambda self: Tensor(self.data.T, self.dtype, self.device)), raising=False)
    monkeypatch.setattr(Tensor, "untyped_storage", _tensor_untyped_storage, raising=False)
    backend_torch.Tensor = Tensor

    class _NoGrad(contextlib.ContextDecorator):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    backend_torch.autograd = SimpleNamespace(
        Function=Function,
        graph=SimpleNamespace(increment_version=lambda *args: None),
        function=SimpleNamespace(once_differentiable=lambda fn: fn),
    )
    backend_torch.no_grad = lambda: _NoGrad()
    backend_torch.is_grad_enabled = lambda: True
    backend_torch.nn = SimpleNamespace(Parameter=Parameter)
    backend_torch.finfo = lambda dtype: SimpleNamespace(max=3.4028234663852886e38)
    monkeypatch.setitem(sys.modules, "torch.autograd", backend_torch.autograd)
    monkeypatch.setitem(sys.modules, "torch.autograd.function", backend_torch.autograd.function)
    return applied_ctxs


def _setup_flexbal_buffer(backend, monkeypatch, *, h=1024, f=256, home=2, layers=1):
    monkeypatch.setattr(api, "require_native", primary_api.require_native)
    monkeypatch.setattr(api, "_extension", primary_api._extension)
    world = 2
    events = []
    backend.dist.get_world_size = lambda _: world
    backend.dist.all_gather_object = lambda out, val, **kw: out.__setitem__(slice(None), [val] * world)
    backend.ext.w8a8_training_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_backward_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_default_udma_stages = 31
    backend.ext.training_udma_qps = Mock(return_value=32)
    backend.ext.w8a8_balance_protocol = 5
    backend.ext.bf16_balance_buffer_size = Mock(return_value=2 << 20)
    backend.ext.rank_planner_window_size = Mock(return_value=8192)
    backend.ext._StreamAllocations = lambda: SimpleNamespace(remember=lambda tensors: None)

    slot_bytes = 6 * home * h * f * 33 // 32
    backing = np.zeros(layers * slot_bytes, dtype=np.uint8)
    base_ptr = int(backing.ctypes.data)
    sym_base = 0x400000

    arena = SimpleNamespace(
        size=layers * slot_bytes,
        local_address=lambda off, n: base_ptr + off,
        symmetric_address=lambda off, n: sym_base + off,
        keepalive=lambda: backing,
    )

    def make_view(like, addr, shape, dtype, keepalive):
        off = addr - base_ptr
        itemsize = np.dtype({"float8_e4m3fn": np.uint8, "float8_e8m0fnu": np.uint8}[dtype]).itemsize
        nbytes = int(np.prod(shape)) * itemsize
        view = backing[off : off + nbytes].reshape(shape)
        t = Tensor.__new__(Tensor)
        t.data = view
        t.dtype = dtype
        t.device = like.device
        t.requires_grad = False
        t.streams = []
        t.npu_format = 2
        t._version = 0
        return t

    backend.ext._symmetric_weight_view = make_view
    native = api.require_native("MegaMoE")
    native._SymmetricWeightArena = Mock(return_value=arena)
    monkeypatch.setattr(api, "require_native", lambda _: native)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)

    balance_plan = SimpleNamespace(
        aic_workers=2,
        enable_rank_planner=Mock(),
        rank_outputs=lambda ids, cap=False: (
            Tensor(np.zeros(ids.shape, np.int32), "int32"),
            Tensor(np.zeros((world, 2 * home), np.int32), "int32"),
            Tensor(np.zeros(64, np.int32), "int32"),
        ),
        rank_plan=Mock(),
        make_forward_descriptor=lambda *a, **kw: object(),
        close=Mock(),
    )
    backend.ext.BalancePlan = Mock(return_value=balance_plan)

    bwd_plan = SimpleNamespace(
        backward=Mock(
            side_effect=lambda dy, p, *a, weight_grad_out=(), **kw: (
                Tensor(np.ones(dy.shape, np.float32), "bfloat16"),
                Tensor(np.ones(p.shape, np.float32), "float32"),
                weight_grad_out[0] if weight_grad_out else Tensor(np.ones((home, 2 * f, h), np.float32), "float32"),
                weight_grad_out[1] if weight_grad_out else Tensor(np.ones((home, h, f), np.float32), "float32"),
                None,
            )
        )
    )
    backend.ext.W8A8BackwardPlan = Mock(return_value=bwd_plan)

    fwd_plan = SimpleNamespace(
        workspace_bytes=4096,
        training_forward=lambda x, ids, p, *a, **kw: SimpleNamespace(
            counts=Tensor(np.array([len(x.data)] * (2 * home), np.int32), "int32"),
            routes=Tensor(np.zeros((4, 8), np.int32), "int32"),
            offsets=Tensor(np.zeros(2 * home + 1, np.int32), "int32"),
            gate_up=Tensor(np.zeros((2, 4, f), np.float32), "bfloat16"),
        ),
    )
    backend.ext.Plan = Mock(return_value=fwd_plan)

    class Stream:
        def __init__(self, device=None, name="default"):
            self.device = device
            self.name = name
            self.waits = []
            self.wait_streams = []
            self.events = 0

        def wait_stream(self, other):
            self.wait_streams.append(other)

        def wait_event(self, evt):
            self.waits.append(evt)
            events.append(("wait_event", self.name, evt))

        def record_event(self):
            self.events += 1
            return (self.name, self.events)

    caller_stream = Stream(name="caller")
    streams = {"caller": caller_stream, "current": caller_stream, "weight": Stream(name="weight")}

    @contextlib.contextmanager
    def _stream_ctx(target):
        prev = streams["current"]
        streams["current"] = target
        try:
            yield
        finally:
            streams["current"] = prev

    torch = sys.modules["torch"]
    applied_ctxs = _fake_torch(torch, monkeypatch)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            current_device=lambda: 0,
            current_stream=lambda dev=None: streams["current"],
            stream=_stream_ctx,
            Stream=lambda device=None: streams["weight"],
        ),
        raising=False,
    )
    npu_proxy = SimpleNamespace(
        current_device=lambda: 0,
        current_stream=lambda dev=None: streams["current"],
        stream=_stream_ctx,
        Stream=lambda device=None: streams["weight"],
    )
    monkeypatch.setattr(api, "npu_api", lambda: npu_proxy)

    runtime_cls = primary_api._MegaRuntime

    class Runtime(runtime_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rank = 0
            self.world_size = world

        def use_caller_stream(self):
            caller = streams["current"]
            if caller != self.stream:
                caller.wait_stream(self.stream)
                self.stream = caller
            return caller

    monkeypatch.setattr(primary_api, "_MegaRuntime", Runtime)

    quant_calls = []

    def quant_weight(weight):
        quant_calls.append(tuple(weight.shape))
        rows, cols = weight.shape
        return (
            Tensor(np.zeros((rows, cols), np.uint8), "float8_e4m3fn"),
            Tensor(np.zeros((rows, cols // 64, 2), np.uint8), "float8_e8m0fnu"),
            Tensor(np.zeros((rows // 64, cols, 2), np.uint8), "float8_e8m0fnu"),
        )

    w8a8 = importlib.import_module("deep_ep_experimental.megamoe._w8a8")
    flex = importlib.import_module("deep_ep_experimental.megamoe._w8a8_flexbal")
    # CPU autograd tests may have imported these names before the fake backend was installed.
    for module in (w8a8, flex):
        monkeypatch.setattr(module, "torch", torch)
        monkeypatch.setattr(module, "_extension", api._extension)
    monkeypatch.setattr(
        flex.W8A8Function, "apply", torch.autograd.Function.apply.__func__.__get__(flex.W8A8Function, type)
    )
    monkeypatch.setattr(w8a8, "_block_quant", quant_weight)
    monkeypatch.setattr(flex, "_block_quant", quant_weight)
    monkeypatch.setattr(flex, "validate_inputs", lambda buf, bs, x, ids, p: lambda *a, **kw: None)

    buf = api.SymmBuffer(
        backend.buffer.group,
        world * home,
        16,
        1,
        h,
        f,
        mma_type="fp8xfp8",
        need_grad=True,
        flexbal=True,
        max_recv_tokens=16,
        symmetric_weight_layers=layers,
        gmm1_save_type="bf16",
        save_dispatched_x=False,
    )
    return buf, bwd_plan, streams, events, flex, backing, applied_ctxs, quant_calls, fwd_plan


def test_flexbal_prepare_w8a8_weights_phases_and_slot_reuse_sync(backend, monkeypatch):
    buf, _, streams, events, _, _, _, _, _ = _setup_flexbal_buffer(backend, monkeypatch, layers=1)
    try:
        w1 = Tensor(np.zeros((2, 512, 1024), np.float32), "bfloat16")
        w2 = Tensor(np.zeros((2, 1024, 256), np.float32), "bfloat16")

        fwd_only = api.prepare_w8a8_weights(w1, w2, sym_buffer=buf, symmetric_layer=0, phase="forward")
        assert all(w.forward_pair is not None and w.dgrad_pair is None for w in fwd_only)
        assert fwd_only[0]._sym_slot == 0 and fwd_only[0]._sym_epoch == 1
        assert fwd_only[0]._replace(dgrad_pair=None)._sym_epoch == 1

        # Simulate consumer stream marking slot 0 as in-use.
        buf._mark_symmetric_slot_used(0, streams["current"])
        streams["current"] = streams["weight"]
        bwd_only = api.prepare_w8a8_weights(w1, w2, sym_buffer=buf, symmetric_layer=0, phase="backward")
        assert all(w.forward_pair is None and w.dgrad_pair is not None for w in bwd_only)
        assert bwd_only[0]._sym_epoch == 2
        assert any(e[0] == "wait_event" and e[1] == "weight" and e[2][0] == "caller" for e in events)

        recompute_bwd = api.prepare_w8a8_weights(w1, w2, sym_buffer=buf, symmetric_layer=0, phase="backward_recompute")
        assert recompute_bwd[0].forward_pair is not None and recompute_bwd[1].forward_pair is None
        assert all(w.dgrad_pair is not None for w in recompute_bwd)
        assert recompute_bwd[0]._sym_epoch == 3
    finally:
        buf.destroy()


def test_flexbal_single_slot_provider_runs_outside_lock_and_saves_no_weights(backend, monkeypatch):
    buf, bwd_plan, streams, _, flex, _, applied_ctxs, _, _ = _setup_flexbal_buffer(backend, monkeypatch, layers=1)
    try:
        h, f, home = 1024, 256, 2
        x = Tensor(np.ones((4, h), np.float32), "bfloat16")
        x.requires_grad = True
        ids = Tensor(np.zeros((4, 1), np.int32), "int32")
        p = Tensor(np.ones((4, 1), np.float32), "float32")
        w1 = Tensor(np.zeros((home, 2 * f, h), np.float32), "bfloat16")
        w2 = Tensor(np.zeros((home, h, f), np.float32), "bfloat16")

        # Forward-only without provider must be rejected when grad is enabled.
        fwd_only = api.prepare_w8a8_weights(w1, w2, sym_buffer=buf, symmetric_layer=0, phase="forward")
        with pytest.raises(ValueError, match="backward_weights_provider"):
            api.fp8_fp4_mega_moe(
                Tensor(np.empty((4, h), np.float32), "bfloat16"),
                w1,
                w2,
                buf,
                x=x,
                prepared_weights=fwd_only,
            )

        ctxs = []
        provider_calls = []
        for layer_idx in (0, 1):
            streams["current"] = streams["weight"]
            prepared = api.prepare_w8a8_weights(w1, w2, sym_buffer=buf, symmetric_layer=0, phase="forward")
            streams["current"] = streams["caller"]
            y = Tensor(np.empty((4, h), np.float32), "bfloat16")
            dw1 = Tensor(np.empty(w1.shape, np.float32), "float32")
            dw2 = Tensor(np.empty(w2.shape, np.float32), "float32")

            def make_provider(idx):
                def provide():
                    # Critical: provider runs BEFORE owner._lock is acquired in backward,
                    # so re-entering prepare_w8a8_weights on slot 0 cannot deadlock.
                    assert not buf._lock.locked()
                    provider_calls.append(idx)
                    return api.prepare_w8a8_weights(w1, w2, sym_buffer=buf, symmetric_layer=0, phase="backward"), None

                return provide

            flex.run(
                y,
                x,
                ids,
                p,
                w1,
                w2,
                buf,
                None,
                0,
                prepared=prepared,
                weight_grad_dtype=sys.modules["torch"].float32,
                weight_grad_out=(dw1, dw2),
                return_counts=False,
                backward_weights_provider=make_provider(layer_idx),
            )
            ctx = applied_ctxs[-1]
            saved_ptrs = {t.data_ptr() for t in ctx.saved_tensors if t is not None}
            for w in prepared:
                for t in w.forward_pair:
                    assert t.data_ptr() not in saved_ptrs
            ctxs.append(ctx)

        for ctx in reversed(ctxs):
            flex.W8A8Function.backward(ctx, Tensor(np.ones((4, h), np.float32), "bfloat16"))

        assert provider_calls == [1, 0]
        assert bwd_plan.backward.call_count == 2
    finally:
        buf.destroy()


def test_flexbal_slot_overwrite_without_provider_raises_epoch_error(backend, monkeypatch):
    buf, _, _, _, flex, _, applied_ctxs, _, _ = _setup_flexbal_buffer(backend, monkeypatch, layers=1)
    try:
        h, f, home = 1024, 256, 2
        x = Tensor(np.ones((4, h), np.float32), "bfloat16")
        x.requires_grad = True
        ids = Tensor(np.zeros((4, 1), np.int32), "int32")
        p = Tensor(np.ones((4, 1), np.float32), "float32")
        w1 = Tensor(np.zeros((home, 2 * f, h), np.float32), "bfloat16")
        w2 = Tensor(np.zeros((home, h, f), np.float32), "bfloat16")

        layer0 = api.prepare_w8a8_weights(w1, w2, sym_buffer=buf, symmetric_layer=0, phase="both")
        y = Tensor(np.empty((4, h), np.float32), "bfloat16")
        flex.run(y, x, ids, p, w1, w2, buf, None, 0, prepared=layer0, return_counts=False)
        ctx = applied_ctxs[-1]

        # Overwrite slot 0 with another layer's weights before layer0 backward runs.
        api.prepare_w8a8_weights(w1, w2, sym_buffer=buf, symmetric_layer=0, phase="both")
        with pytest.raises(ValueError, match="overwritten before backward"):
            flex.W8A8Function.backward(ctx, Tensor(np.ones((4, h), np.float32), "bfloat16"))
    finally:
        buf.destroy()


def test_flexbal_recompute_w1_does_not_pin_w2_replica_arena(backend, monkeypatch):
    buf, _, _, _, flex, _, _, _, _ = _setup_flexbal_buffer(backend, monkeypatch, layers=1)
    try:
        buf.gmm1_save_type = "none"
        h, f, home = 1024, 256, 2
        mapping = Tensor(np.array([[0, 1, -1, -1], [2, 3, -1, -1]], np.int32), "int32")
        q1 = (
            Tensor(np.zeros((home, 2 * f, h), np.uint8), "float8_e4m3fn"),
            Tensor(np.zeros((home, 2 * f, h // 64, 2), np.uint8), "float8_e8m0fnu"),
        )
        q2 = (
            Tensor(np.zeros((home, h, f), np.uint8), "float8_e4m3fn"),
            Tensor(np.zeros((home, h, f // 64, 2), np.uint8), "float8_e8m0fnu"),
        )
        p1, p2, _ = flex._physical_weight_planes(buf, mapping, q1, q2, backward=False, direct_home=False)
        arena, views = buf._replica_execution_arena
        assert arena is not None
        assert p1[0].untyped_storage().data_ptr() != arena.untyped_storage().data_ptr()
        assert p2[0].untyped_storage().data_ptr() == arena.untyped_storage().data_ptr()
        assert len(views) == 1
    finally:
        buf.destroy()


def _make_ordinary_prepared(stream, home, f, h, tag):
    w8a8 = importlib.import_module("deep_ep_experimental.megamoe._w8a8")

    def pair(n, k, fill):
        return (
            Tensor(np.full((home, n, k), fill, np.uint8), "float8_e4m3fn"),
            Tensor(np.full((home, n, k // 64, 2), fill + 1, np.uint8), "float8_e8m0fnu"),
        )

    return (
        w8a8.PreparedW8A8Weight(pair(2 * f, h, tag), pair(h, 2 * f, tag + 10), stream, ("ord", tag)),
        w8a8.PreparedW8A8Weight(pair(h, f, tag + 20), pair(f, h, tag + 30), stream, ("ord", tag + 1)),
    )


def test_raw_training_snapshot_stage_once(backend, monkeypatch):
    # Import the layout helper under the fake backend, with no torch_npu dependency.
    from pathlib import Path

    h, f, home = 1024, 512, 2
    buf, _, streams, _, flex, _, _, quant_calls, _ = _setup_flexbal_buffer(backend, monkeypatch, h=h, f=f)
    try:
        spec = importlib.util.spec_from_file_location("block_weights", Path(__file__).parent / "block_weights.py")
        helpers = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helpers)
        monkeypatch.setattr(Tensor, "stride", lambda t: t.data.strides, raising=False)
        source = _make_ordinary_prepared(streams["caller"], home, f, h, 1)
        rng = np.random.default_rng(37)
        for weight in source:
            values, scale = weight.forward_pair
            values.data[:] = rng.integers(256, size=values.shape, dtype=np.uint8)
            scale.data[:] = rng.integers(256, size=scale.shape, dtype=np.uint8)
            weight.dgrad_pair[0].data[:] = values.data.swapaxes(1, 2)
        local = helpers.row_major_operands(source)
        info = helpers.routed_layout_info("row-major", "bf16", local, source)
        assert all(w["reuses_fp8_storage"] for w in info["weights"])
        callback = helpers.row_major_operands(source, backward=True, recompute=True)
        assert callback[0].forward_row_major and callback[1].forward_pair is None
        assert all(w.dgrad_pair is ref.dgrad_pair for w, ref in zip(callback, source))
        bundled = flex._PreparedWeightsWithShared(source, object())
        staged = helpers.raw_training_snapshot(bundled, sym_buffer=buf)
        info = helpers.routed_layout_info("row-major", "bf16", staged, staged)
        assert staged.shared is bundled.shared
        assert all(w["forward_row_major"] and not w["reuses_fp8_storage"] for w in info["weights"])
        for weight, original in zip(staged, source, strict=True):
            for actual, expected in zip(weight.forward_pair, original.forward_pair, strict=True):
                np.testing.assert_array_equal(actual.data, expected.data.swapaxes(1, 2))
            for actual, expected in zip(weight.dgrad_pair, original.dgrad_pair, strict=True):
                np.testing.assert_array_equal(actual.data, expected.data)
        assert quant_calls == []
    finally:
        buf.destroy()


def _as_raw(weight):
    values = tuple(t.transpose(1, 2).contiguous() for t in weight.forward_pair)
    return weight._replace(forward_pair=values, forward_row_major=True)


@pytest.mark.parametrize("f", [256, 512])
def test_flexbal_raw_registration_and_recompute_bytes(backend, monkeypatch, f):
    home, h = 2, 1024
    buf, _, streams, _, flex, _, _, quant_calls, _ = _setup_flexbal_buffer(backend, monkeypatch, h=h, f=f)
    try:
        canonical = _make_ordinary_prepared(streams["caller"], home, f, h, 1)
        for t in canonical[0].forward_pair:
            t.data[:] = np.random.default_rng(91).integers(256, size=t.shape, dtype=np.uint8)
        raw = tuple(map(_as_raw, canonical))
        launches = []

        def stage(sources, destinations):
            launches.append(len(sources))
            for source, dest in zip(sources, destinations, strict=True):
                np.copyto(dest.data, source.data)

        monkeypatch.setattr(backend.ext, "_stage_mx_replica", stage, raising=False)
        staged = api.register_w8a8_weights(raw, sym_buffer=buf)
        assert launches == [8]
        assert all(w.forward_row_major for w in staged)
        for actual, expected in zip(staged, raw):
            for a, e in zip((*actual.forward_pair, *actual.dgrad_pair), (*expected.forward_pair, *expected.dgrad_pair)):
                np.testing.assert_array_equal(a.data, e.data)
        buf.gmm1_save_type = "none"
        mapping = Tensor(np.array([[0, 1, -1, -1], [2, 3, -1, -1]], np.int32), "int32")
        assert api._flexbal_direct_home(buf)
        physical, _, _ = flex._physical_weight_planes(buf, mapping, staged[0].forward_pair, staged[1].forward_pair)
        # Emulate a guest pull into the retained physical W1. Reusing the
        # symmetric slot for dgrad must leave both halves of this snapshot intact.
        for plane in physical:
            plane.data[home:] = plane.data[:home][::-1]
        assert quant_calls == []
        # P2 Small has a square W1. The scale, not the data shape, distinguishes layouts.
        with pytest.raises(ValueError, match="row-major"):
            flex._check_routed_forward_pair(canonical[0]._replace(forward_row_major=True), home, 2 * f, h, "W1")
        with pytest.raises(ValueError, match="same layout"):
            api.register_w8a8_weights((raw[0], canonical[1]), sym_buffer=buf)
        bwd = buf._stage_symmetric_weights(raw, slot=0, need_forward=False, need_dgrad=True)
        assert launches == [8, 4]
        assert all(w.forward_pair is None and not w.forward_row_major for w in bwd)
        for plane, expected in zip(physical, canonical[0].forward_pair, strict=True):
            compact = np.concatenate([expected.data, expected.data[::-1]])
            row_major = compact.swapaxes(1, 2)
            np.testing.assert_array_equal(plane.data, row_major)
            # Check each projection using the parent 2F row pitch, including
            # the two-byte scale pairs. Slicing at a compact F pitch is wrong.
            width = 2 if plane.data.ndim == 4 else 1
            for e in range(2 * home):
                for side in (0, 1):
                    first = e * plane.data[0].size + side * f * width
                    strides = np.arange(plane.shape[1])[:, None] * (2 * f * width)
                    offsets = first + strides + np.arange(f * width)[None, :]
                    actual = plane.data.ravel()[offsets]
                    np.testing.assert_array_equal(
                        actual, row_major[e, :, side * f : (side + 1) * f].reshape(actual.shape)
                    )
    finally:
        buf.destroy()


@pytest.mark.parametrize(
    "phase,forward_count,dgrad_count",
    [
        ("both", 4, 4),
        ("forward", 4, 0),
        ("backward", 0, 4),
        ("backward_recompute", 2, 4),
    ],
)
def test_megatron_shared_snapshot(backend, monkeypatch, phase, forward_count, dgrad_count):
    h, f = 1024, 512
    buf, _, _, _, flex, _, _, _, _ = _setup_flexbal_buffer(backend, monkeypatch, h=h, f=f)
    monkeypatch.setattr(Tensor, "flatten", lambda t, dim: t.reshape(*t.shape[:dim], -1), raising=False)
    try:
        masters = tuple(
            Tensor(np.arange(n * k, dtype=np.float32).reshape(1, n, k), "bfloat16") for n, k in ((h, 2 * f), (f, h))
        )
        calls = []
        quant = flex._block_quant

        def observe(weight):
            calls.append(weight.data)
            return quant(weight)

        monkeypatch.setattr(flex, "_block_quant", observe)
        prepared = flex.prepare_shared_weights((), masters, masters[0].device, phase=phase)
        for actual, source in zip(calls, masters, strict=True):
            np.testing.assert_array_equal(actual, source.data[0])
            assert np.shares_memory(actual, source.data)
        assert len(prepared.shared.forward) == forward_count
        assert len(prepared.shared.dgrad) == dgrad_count
        prepared.shared.validate(*masters)
        masters[0]._version += 1
        with pytest.raises(ValueError, match="changed"):
            prepared.shared.validate(*masters)
    finally:
        buf.destroy()


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("recompute", [False, True])
def test_flexbal_route_b_ordinary_weights_auto_staged_to_single_slot(backend, monkeypatch, raw, recompute):
    buf, bwd_plan, streams, _, flex, backing, applied_ctxs, quant_calls, fwd_plan = _setup_flexbal_buffer(
        backend, monkeypatch, layers=1
    )
    try:
        h, f, home = 1024, 256, 2
        x = Tensor(np.ones((4, h), np.float32), "bfloat16")
        x.requires_grad = True
        ids = Tensor(np.zeros((4, 1), np.int32), "int32")
        p = Tensor(np.ones((4, 1), np.float32), "float32")
        w1 = Tensor(np.zeros((home, 2 * f, h), np.float32), "bfloat16")
        w2 = Tensor(np.zeros((home, h, f), np.float32), "bfloat16")

        if recompute:
            buf.gmm1_save_type = "none"
        ordinary_l1 = _make_ordinary_prepared(streams["caller"], home, f, h, 1)
        # Training with ordinary NPU weights WITHOUT backward_weights_provider must fail.
        with pytest.raises(ValueError, match="registered"):
            flex.run(
                Tensor(np.empty((4, h), np.float32), "bfloat16"),
                x,
                ids,
                p,
                w1,
                w2,
                buf,
                None,
                0,
                prepared=ordinary_l1,
                return_counts=False,
            )

        observed_fwd_descriptors = []
        orig_desc = buf._balance.make_forward_descriptor
        buf._balance.make_forward_descriptor = lambda m, r, push, staged, sym: (
            observed_fwd_descriptors.append(sym),
            orig_desc(m, r, push, staged, sym),
        )[-1]

        ctxs = []
        layers_ord = [
            _make_ordinary_prepared(streams["caller"], home, f, h, 11),
            _make_ordinary_prepared(streams["caller"], home, f, h, 51),
        ]
        if raw:
            layers_ord = [tuple(map(_as_raw, layer)) for layer in layers_ord]
        for layer_idx, ord_prepared in enumerate(layers_ord):
            y = Tensor(np.empty((4, h), np.float32), "bfloat16")
            dw1 = Tensor(np.empty(w1.shape, np.float32), "float32")
            dw2 = Tensor(np.empty(w2.shape, np.float32), "float32")
            flex.run(
                y,
                x,
                ids,
                p,
                w1,
                w2,
                buf,
                None,
                0,
                prepared=ord_prepared,
                weight_grad_dtype=sys.modules["torch"].float32,
                weight_grad_out=(dw1, dw2),
                return_counts=False,
                backward_weights_provider=(lambda op=ord_prepared: (op, None)),
            )
            ctx = applied_ctxs[-1]
            ctxs.append((layer_idx, ctx, ord_prepared))
            # Forward staged ONLY forward_pair bytes sequentially at slot 0 offset 0, with zero quantization.
            fwd_bytes = ord_prepared[0].forward_pair[0].nbytes + ord_prepared[0].forward_pair[1].nbytes
            assert np.all(backing[: ord_prepared[0].forward_pair[0].nbytes] == (11 if layer_idx == 0 else 51))
            assert np.all(backing[ord_prepared[0].forward_pair[0].nbytes : fwd_bytes] == (12 if layer_idx == 0 else 52))
            saved_ptrs = {t.data_ptr() for t in ctx.saved_tensors if t is not None}
            for w in ord_prepared:
                for t in (*w.forward_pair, *w.dgrad_pair):
                    assert t.data_ptr() not in saved_ptrs

        for layer_idx, ctx, ord_prepared in reversed(ctxs):
            flex.W8A8Function.backward(ctx, Tensor(np.ones((4, h), np.float32), "bfloat16"))
            w1_dgrad_bytes = ord_prepared[0].dgrad_pair[0].nbytes
            if recompute:
                received = bwd_plan.backward.call_args.args[7]
                assert len(received) == 6
                home_weights = bwd_plan.backward.call_args.kwargs["home_weights"]
                assert len(home_weights) == 6
                for value, ref in zip(home_weights[4:], ord_prepared[0].forward_pair, strict=True):
                    np.testing.assert_array_equal(value.data, ref.data)
            expected_fill = 61 if layer_idx == 1 else 21
            assert np.all(backing[:w1_dgrad_bytes] == expected_fill)

        assert quant_calls == []
        assert bwd_plan.backward.call_count == 2
        assert len(observed_fwd_descriptors) == 4
    finally:
        buf.destroy()


def test_flexbal_async_prefetch_no_global_stream_serialization(backend, monkeypatch):
    buf, _, streams, events, _, _, _, quant_calls, _ = _setup_flexbal_buffer(backend, monkeypatch, layers=2)
    try:
        h, f, home = 1024, 256, 2
        ordinary = _make_ordinary_prepared(streams["caller"], home, f, h, 7)
        buf._symmetric_weight_slot_ready[0] = (streams["caller"], ("slot0_consumer", 99))

        # Staging into slot 1 on weight stream waits on ordinary's producer events,
        # NOT on caller stream (no use_caller_stream) and NOT on slot 0's consumer event.
        streams["current"] = streams["weight"]
        events.clear()
        streams["weight"].wait_streams.clear()
        staged_slot1 = api.register_w8a8_weights(ordinary, sym_buffer=buf, symmetric_layer=1)
        assert quant_calls == []
        assert streams["weight"].wait_streams == []
        assert ("wait_event", "weight", ("ord", 7)) in events
        assert ("wait_event", "weight", ("slot0_consumer", 99)) not in events
        assert staged_slot1[0]._sym_slot == 1 and staged_slot1[0]._sym_epoch == 1
        assert buf._symmetric_weight_addresses((*staged_slot1[0].forward_pair, *staged_slot1[0].dgrad_pair))

        # Staging into slot 0 on weight stream MUST wait on slot 0's consumer event, still without wait_stream.
        events.clear()
        staged_slot0 = api.register_w8a8_weights(ordinary, sym_buffer=buf, symmetric_layer=0)
        assert streams["weight"].wait_streams == []
        assert ("wait_event", "weight", ("slot0_consumer", 99)) in events
        assert staged_slot0[0]._sym_slot == 0 and staged_slot0[0]._sym_epoch == 1
    finally:
        buf.destroy()


def test_flexbal_auto_max_recv_tokens_default(backend, monkeypatch):
    assert primary_api._default_flexbal_max_recv_tokens(4096, 8, 32, 8) == 37888
    assert primary_api._default_flexbal_max_recv_tokens(16, 1, 2, 2) == 32

    buf, _, _, _, _, _, _, _, _ = _setup_flexbal_buffer(backend, monkeypatch, layers=1)
    buf.destroy()

    auto_buf = api.SymmBuffer(
        backend.buffer.group,
        4,
        16,
        1,
        1024,
        256,
        mma_type="fp8xfp8",
        need_grad=True,
        flexbal=True,
    )
    try:
        assert auto_buf.max_recv_tokens == 32
    finally:
        auto_buf.destroy()

    explicit_buf = api.SymmBuffer(
        backend.buffer.group,
        4,
        16,
        1,
        1024,
        256,
        mma_type="fp8xfp8",
        need_grad=True,
        flexbal=True,
        max_recv_tokens=24,
    )
    try:
        assert explicit_buf.max_recv_tokens == 24
    finally:
        explicit_buf.destroy()

    with pytest.raises(ValueError, match="flexbal_fixed_owner"):
        api.SymmBuffer(
            backend.buffer.group,
            4,
            16,
            1,
            1024,
            256,
            mma_type="fp8xfp8",
            need_grad=True,
            flexbal=True,
            flexbal_fixed_owner=True,
        )


@pytest.mark.parametrize("use_fused_stage", [True, False])
def test_flexbal_stage_symmetric_weights_runs_on_caller_stream(backend, monkeypatch, use_fused_stage):
    buf, _, streams, _, _, _, _, _, _ = _setup_flexbal_buffer(backend, monkeypatch, layers=2)
    try:
        h, f, home = 1024, 256, 2
        ordinary = _make_ordinary_prepared(streams["caller"], home, f, h, 11)
        # Keep the active current stream distinct from the explicit caller_stream.
        streams["current"] = streams["caller"]
        target_stream = streams["weight"]
        observed_streams = []

        if use_fused_stage:

            def fake_stage(sources, destinations):
                observed_streams.append(streams["current"])
                for src, dst in zip(sources, destinations):
                    dst.view("uint8").copy_(src.view("uint8"))

            monkeypatch.setattr(backend.ext, "_stage_mx_replica", fake_stage, raising=False)
        else:
            monkeypatch.delattr(backend.ext, "_stage_mx_replica", raising=False)
            orig_copy = Tensor.copy_

            def tracked_copy(self, other):
                observed_streams.append(streams["current"])
                return orig_copy(self, other)

            monkeypatch.setattr(Tensor, "copy_", tracked_copy, raising=False)

        staged = buf._stage_symmetric_weights(
            ordinary, slot=0, need_forward=True, need_dgrad=False, caller_stream=target_stream
        )
        assert staged[0].stream is target_stream
        assert observed_streams and all(s is target_stream for s in observed_streams)
        assert streams["current"] is streams["caller"]
    finally:
        buf.destroy()
