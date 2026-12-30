"""Exercise per-call W8A8 weight lifetimes with real CPU autograd and a stand-in native plan."""

import gc
import importlib
import numpy as np
import threading
import weakref
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
api = importlib.import_module("deep_ep_experimental.megamoe._w8a8_api")
op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")

H, F = 192, 64


def _gate_up(rows, width, save_mode):
    if save_mode == "bf16":
        return torch.zeros(2, rows, width, dtype=torch.bfloat16)
    return torch.zeros(rows, 2 * width + width // 16, dtype=torch.uint8)


@pytest.mark.parametrize("flexbal", [False, True])
@pytest.mark.parametrize("bs,override", [(8, False), (5, False), (5, True)])
def test_buffered_x_gradient(monkeypatch, flexbal, bs, override):
    w8_api = importlib.import_module("deep_ep_experimental.megamoe._w8a8_api")
    module = importlib.import_module(
        "deep_ep_experimental.megamoe._w8a8_flexbal" if flexbal else "deep_ep_experimental.megamoe._w8a8"
    )
    received = []

    def capture(y, x, *args, **kwargs):
        received.append(x)

    monkeypatch.setattr(w8_api, "SymmBuffer", SimpleNamespace)
    monkeypatch.setattr(module, "run", capture)
    x = torch.ones(8, H, dtype=torch.bfloat16, requires_grad=True)
    buf = SimpleNamespace(
        _runtime=SimpleNamespace(ensure_alive=lambda: None),
        _w8a8_training=True,
        flexbal=flexbal,
        hidden=H,
        x=x,
        topk_idx=torch.zeros(8, 1, dtype=torch.int32),
        topk_weights=torch.ones(8, 1),
    )
    supplied = torch.zeros(bs, H, dtype=x.dtype, requires_grad=True) if override else None
    w8_api.fp8_fp4_mega_moe(torch.empty(bs, H, dtype=x.dtype), None, None, buf, x=supplied)
    source = supplied if override else x
    (value,) = received
    assert value.data_ptr() == source.data_ptr()
    if bs == len(source):
        assert value is source
    assert value.shape == (bs, H)
    (grad,) = torch.autograd.grad(value, source, torch.ones_like(value))
    assert torch.equal(grad[:bs], torch.ones_like(value))
    assert not grad[bs:].count_nonzero()


def _prepared(stream, shared):
    def pair(n, k):
        return (
            torch.empty((1, n, k), dtype=torch.float8_e4m3fn),
            torch.empty((1, n, k // 64, 2), dtype=torch.float8_e8m0fnu),
        )

    def weight(n, k):
        return op.PreparedW8A8Weight(pair(n, k), pair(k, n), stream, object())

    routed = (weight(2 * F, H), weight(H, F))
    if not shared:
        return routed, None

    def native(n, k):
        q, scale = pair(n, k)
        return q[0], scale.view(torch.uint8).reshape(n, k // 32)

    return routed, op.PreparedSharedW8A8Weights(
        (*native(2 * F, H), *native(H, F)), (*native(2 * H, F), *native(F, H)), stream, object()
    )


@pytest.mark.parametrize("save_mode", ["bf16", "mxfp8", "none"])
@pytest.mark.parametrize("with_shared,shared_recompute", [(False, False), (True, False), (True, True)])
def test_deferred_prepared_weights(monkeypatch, save_mode, with_shared, shared_recompute):
    api = importlib.import_module("deep_ep_experimental.megamoe._w8a8_api")
    op = importlib.import_module("deep_ep_experimental.megamoe._w8a8")
    recompute = save_mode == "none"
    waits, calls = [], []
    stream = SimpleNamespace(wait_event=waits.append, record_event=lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device=None: stream), raising=False)
    monkeypatch.setattr(api, "SymmBuffer", SimpleNamespace)
    monkeypatch.setattr(api, "W8A8Buffer", SimpleNamespace)
    extension = SimpleNamespace(_StreamAllocations=lambda: SimpleNamespace(remember=lambda tensors: None))
    monkeypatch.setattr(op, "_extension", lambda: extension)
    monkeypatch.setattr(op, "_shared_operand", lambda x: (x, x))
    monkeypatch.setattr(op, "_token_operand", lambda x: (x, x))

    def forward(x, ids, p, q1, q2, s1, s2, out, *args):
        out.copy_(x)
        return SimpleNamespace(
            counts=torch.tensor([len(x)], dtype=torch.int32),
            routes=torch.zeros(len(x), 8, dtype=torch.int32),
            gate_up=_gate_up(len(x), F, save_mode),
        )

    def backward(
        dy, p, x, scales, maps, offsets, z, weights, limit, capture, inputs, shared, *args, weight_grad_out, **kw
    ):
        # Only the current microbatch's backward operands may reach this launch.
        routed, local = current
        assert {w.ready for w in routed}.issubset(waits)
        expected = (*routed[0].dgrad_pair, *routed[1].dgrad_pair)
        if recompute:
            expected += routed[0].forward_pair
        assert [v.data_ptr() for v in weights] == [v.data_ptr() for v in expected]
        assert bool(z) != recompute
        if with_shared:
            assert local.ready in waits
            assert len(shared) == (12 if shared_recompute else 10)
            if shared_recompute:
                assert [v.data_ptr() for v in shared[6:8]] == [v.data_ptr() for v in local.forward[:2]]
            assert [v.data_ptr() for v in shared[-4:]] == [v.data_ptr() for v in local.dgrad]
        for grad in (*weight_grad_out, *shared[4:6]):
            grad.fill_(calls[-1])
        return dy, torch.ones_like(p), *weight_grad_out, None

    buf = SimpleNamespace(
        _runtime=SimpleNamespace(world_size=1, ensure_alive=lambda: None, use_caller_stream=lambda: stream),
        _plan=SimpleNamespace(training_forward=forward),
        _prepare=lambda bs: None,
        _device=torch.device("cpu"),
        _prepare_w8a8_backward=lambda dy: SimpleNamespace(backward=backward),
        _lock=threading.Lock(),
        _w8a8_training=True,
        flexbal=False,
        _udma_stages=31,
        save_dispatched_x=False,
        dispatch_rebuilder=None,
        dispatch_bf16=False,
        hidden=H,
        intermediate_hidden=F,
        num_experts=1,
        num_topk=1,
        num_max_tokens_per_rank=2,
        topk_idx=torch.zeros(2, 1, dtype=torch.int32),
        topk_weights=torch.ones(2, 1, dtype=torch.bfloat16),
        shared_precision="mxfp8",
        num_shared_experts=int(with_shared),
        shared_forward=None,
        shared_backward=None,
        shared_gmm1_save_type="none" if shared_recompute else "bf16",
        save_shared_gate_up=not shared_recompute,
        gmm1_save_type=save_mode,
    )
    x = torch.ones(2, H, dtype=torch.bfloat16, requires_grad=True)
    params = [torch.empty(1, n, k) for n, k in [(2 * F, H), (H, F)] * (1 + int(with_shared))]
    current = None

    def launch(index, override=None):
        def provider():
            nonlocal current
            calls.append(index)
            new_routed, new_shared = _prepared(object(), with_shared)
            if not recompute:
                new_routed = tuple(w._replace(forward_pair=None) for w in new_routed)
            if new_shared and not shared_recompute:
                new_shared = new_shared._replace(forward=())
            current = new_routed, new_shared
            return current

        routed, local = _prepared(stream, with_shared)
        if index == 1:
            routed = tuple(w._replace(dgrad_pair=None) for w in routed)
            if with_shared:
                # The shared expert has the same dimensions and uses its own forward-only pack.
                shared_pair, _ = _prepared(stream, False)
                local = api.prepare_shared_w8a8_weights(*(w._replace(dgrad_pair=None) for w in shared_pair))
                assert not local.dgrad
        tensors = [v for w in routed for v in w.forward_pair + (w.dgrad_pair or ())]
        if local:
            tensors += [*local.forward, *local.dgrad]
        destinations = tuple(torch.empty_like(w) for w in params)
        y = torch.empty_like(x)
        api.fp8_fp4_mega_moe(
            y,
            *params[:2],
            buf,
            *params[2:],
            x=x,
            prepared_weights=routed,
            prepared_shared_weights=local,
            backward_weights_provider=override or provider,
            weight_grad_out=destinations,
        )
        saved = {t.data_ptr() for t in y.grad_fn.saved_tensors if t is not None}
        assert all(t.data_ptr() not in saved for t in tensors)
        return index, y, destinations, [weakref.ref(t) for t in tensors]

    batches = [launch(1), launch(2)]
    gc.collect()
    assert not calls
    assert all(ref() is None for *_, refs in batches for ref in refs)
    for index, y, destinations, _ in reversed(batches):
        waits.clear()
        (dx,) = torch.autograd.grad(y, x, torch.ones_like(y))
        assert torch.equal(dx, torch.ones_like(x))
        assert all(torch.all(dw == index) for dw in destinations)
    assert calls == [2, 1]

    _, y, _, _ = launch(3, override=lambda: (None, None))
    with pytest.raises(ValueError, match="backward_weights_provider"):
        torch.autograd.grad(y, x, torch.ones_like(y))


@pytest.mark.parametrize("recompute", [False, True])
def test_shared_backward_pack_needs_only_consumed_directions(monkeypatch, recompute):
    stream = SimpleNamespace(record_event=object)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    (w1, w2), _ = _prepared(stream, False)
    complete = api.prepare_shared_w8a8_weights(w1, w2)
    packed = api.prepare_shared_w8a8_weights(
        w1 if recompute else w1._replace(forward_pair=None),
        w2._replace(forward_pair=None),
    )
    assert len(packed.forward) == (2 if recompute else 0)
    if recompute:
        assert [t.data_ptr() for t in packed.forward] == [t.data_ptr() for t in complete.forward[:2]]
    for actual, expected in zip(packed.dgrad, complete.dgrad, strict=True):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("h,f", [(192, 64), (128, 64), (128, 128)])
@pytest.mark.parametrize("phase", ["both", "forward", "backward", "backward_recompute"])
def test_framework_pair_order(monkeypatch, h, f, phase):
    stream = SimpleNamespace(record_event=object)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)

    def pair(n, k):
        q = torch.arange(n * k, dtype=torch.uint8).view(1, n, k).view(torch.float8_e4m3fn)
        sf = torch.arange(n * k // 32, dtype=torch.uint8).view(1, n, k // 64, 2).view(torch.float8_e8m0fnu)
        return q, sf

    ordered = tuple(
        op.PreparedW8A8Weight(
            pair(n, k) if phase in ("both", "forward") or (phase == "backward_recompute" and i == 0) else None,
            pair(k, n) if phase != "forward" else None,
            stream,
            object(),
        )
        for i, (n, k) in enumerate(((2 * f, h), (h, f)))
    )
    source_order = tuple(op.PreparedW8A8Weight(w.dgrad_pair, w.forward_pair, w.stream, w.ready) for w in ordered)
    for actual, expected in zip(op._ordered_pairs(source_order), ordered, strict=True):
        assert actual.forward_pair is expected.forward_pair and actual.dgrad_pair is expected.dgrad_pair
        assert actual.stream is stream and actual.ready is expected.ready
    a = api.prepare_shared_w8a8_weights(*ordered)
    b = api.prepare_shared_w8a8_weights(*source_order)
    for actual, expected in zip(b.forward + b.dgrad, a.forward + a.dgrad, strict=True):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_single_block_mx_direction(monkeypatch):
    stream = SimpleNamespace(record_event=object)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    data = torch.randint(0, 256, (2, 192, 128), dtype=torch.uint8).view(torch.float8_e4m3fn)
    grid = torch.arange(2 * 6 * 4, dtype=torch.uint8).view(2, 6, 4)
    scale = grid.repeat_interleave(32, dim=1).reshape(2, 192, 2, 2).view(torch.float8_e8m0fnu)
    result = op.PreparedW8A8Weight.from_block_mx(data, scale)
    assert result.forward_pair[0] is data and result.forward_pair[1] is scale
    q, sf = result.dgrad_pair
    assert q.is_contiguous() and sf.is_contiguous()
    assert torch.equal(q.view(torch.uint8), data.view(torch.uint8).transpose(1, 2))
    expected = grid.transpose(1, 2).repeat_interleave(32, dim=1).reshape(2, 128, 3, 2)
    assert torch.equal(sf.view(torch.uint8), expected)
    with pytest.raises(ValueError, match="32x32"):
        op.PreparedW8A8Weight.from_block_mx(data, sf)


@pytest.mark.parametrize("with_shared,shared_recompute", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("save_mode", ["bf16", "mxfp8"])
def test_flexbal_single_slot_reuse_with_provider(monkeypatch, with_shared, shared_recompute, save_mode):
    symm_buffer_type = api.W8A8Buffer
    flex = importlib.import_module("deep_ep_experimental.megamoe._w8a8_flexbal")
    h, f, e = 256, 256, 2
    slot_bytes = 6 * e * h * f * 33 // 32
    arena_slab = torch.empty(slot_bytes, dtype=torch.uint8)
    sym_base = 0x400000

    class _Stream:
        def __init__(self, name):
            self.name = name
            self.waits = []
            self.events = 0

        def wait_event(self, event):
            self.waits.append(event)

        def record_event(self):
            self.events += 1
            return (self.name, self.events)

    caller = _Stream("caller")
    weight_stream = _Stream("weight")
    current = caller
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device=None: current), raising=False)
    monkeypatch.setattr(api, "npu_api", lambda: torch.npu)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    monkeypatch.setattr(api, "SymmBuffer", SimpleNamespace)
    monkeypatch.setattr(api, "W8A8Buffer", SimpleNamespace)

    def fake_block_quant(weight):
        m, k = weight.shape[-2:]
        q = torch.zeros_like(weight, dtype=torch.float8_e4m3fn)
        if weight.shape == (2 * f, h):
            s_pair = torch.zeros((m, k // 64, 2), dtype=torch.uint8).view(torch.float8_e8m0fnu)
            st_pair = torch.zeros((m // 64, k, 2), dtype=torch.uint8).view(torch.float8_e8m0fnu)
            return q, s_pair, st_pair
        return (
            q,
            torch.zeros((*weight.shape[:-2], m, k // 64, 2), dtype=torch.uint8).view(torch.float8_e8m0fnu),
            torch.zeros((*weight.shape[:-2], m // 64, k, 2), dtype=torch.uint8).view(torch.float8_e8m0fnu),
        )

    monkeypatch.setattr(op, "_block_quant", fake_block_quant)
    monkeypatch.setattr(flex, "_block_quant", fake_block_quant)
    monkeypatch.setattr(
        flex,
        "_shared_block_operand",
        lambda v: (
            torch.zeros((v.shape[0], v.shape[1]), dtype=torch.float8_e4m3fn),
            torch.zeros((v.shape[0], v.shape[1] // 32), dtype=torch.uint8),
        ),
    )
    monkeypatch.setattr(flex, "_shared_operand", lambda v: (v, v))
    monkeypatch.setattr(
        flex, "_shared_dgrad_from_blocks", lambda *_: tuple(torch.zeros(4, dtype=torch.uint8) for _ in range(4))
    )
    monkeypatch.setattr(
        flex,
        "_prepare_shared_planes",
        lambda sw1, sw2: (
            (
                torch.zeros((2 * f, h), dtype=torch.float8_e4m3fn),
                torch.zeros((2 * f, h // 32), dtype=torch.uint8),
                torch.zeros((h, f), dtype=torch.float8_e4m3fn),
                torch.zeros((h, f // 32), dtype=torch.uint8),
            ),
            (
                (
                    torch.zeros((2 * f, h), dtype=torch.float8_e4m3fn),
                    None,
                    torch.zeros((2 * f // 32, h, 2), dtype=torch.uint8),
                ),
                (torch.zeros((h, f), dtype=torch.float8_e4m3fn), None, torch.zeros((h // 32, f, 2), dtype=torch.uint8)),
            ),
        ),
    )

    def make_view(like, addr, shape, dtype, keepalive):
        off = addr - arena_slab.data_ptr()
        nbytes = int(torch.empty((), dtype=dtype).element_size())
        for dim in shape:
            nbytes *= dim
        return arena_slab[off : off + nbytes].view(dtype).view(shape)

    ext = SimpleNamespace(
        _StreamAllocations=lambda: SimpleNamespace(remember=lambda tensors: None),
        _symmetric_weight_view=make_view,
    )
    monkeypatch.setattr(api, "_extension", lambda: ext)
    monkeypatch.setattr(flex, "_extension", lambda: ext)

    from types import MethodType

    class _Buf:
        pass

    buf = _Buf()
    buf._device = torch.device("cpu")
    buf._lock = threading.Lock()
    buf._w8a8_training = True
    buf.flexbal = True
    buf._p1_udma_replica_pipeline = True
    buf._udma_stages = 31
    buf.fuse_shared_and_redispatch = True
    buf.shared_precision = "mxfp8"
    buf._shared_weight_quant = "2d"
    buf.save_shared_gate_up = not shared_recompute
    buf.shared_gmm1_save_type = "none" if shared_recompute else "bf16"
    buf.gmm1_save_type = save_mode
    buf.save_dispatched_x = False
    buf.dispatch_bf16 = False
    buf.flexbal_owner_push = False
    buf.flexbal_planner = "greedy"
    buf.group = SimpleNamespace(size=lambda: 1)
    buf.flexbal_proportional = False
    buf.flexbal_fixed_owner = False
    buf.flexbal_locality_quota = False
    buf.shared_forward = None
    buf.shared_backward = None
    buf.dispatch_rebuilder = None
    buf.dispatch_rebuilder_factory = None
    buf._host_plan_cache = {}
    buf._weight_stream = weight_stream
    buf._sequence = 0
    buf._gradient_epoch = 0
    buf._balance_offset = 0
    buf._symmetric_weight_layers = 1
    buf._symmetric_weight_layer_bytes = slot_bytes
    buf._symmetric_weight_range = (arena_slab.data_ptr(), sym_base, slot_bytes)
    buf._symmetric_weight_arena = SimpleNamespace(
        local_address=lambda off, n: arena_slab.data_ptr() + off,
        keepalive=lambda: arena_slab,
    )
    buf._symmetric_weight_slot_epochs = [0]
    buf._symmetric_weight_slot_ready = [None]
    for method_name in (
        "_symmetric_weight_addresses",
        "_wait_symmetric_slot_free",
        "_record_symmetric_slot_ready",
        "_mark_symmetric_slot_used",
        "_bump_symmetric_slot_epoch",
        "_check_symmetric_slot_epoch",
        "_slot_allocator",
        "_stage_symmetric_weights",
    ):
        setattr(buf, method_name, MethodType(getattr(symm_buffer_type, method_name), buf))
    buf.hidden, buf.intermediate_hidden, buf.num_experts, buf.num_topk = h, f, e, 1
    buf.num_max_tokens_per_rank, buf.max_recv_tokens = 2, 4
    buf.num_shared_experts = int(with_shared)
    buf.x = torch.ones((2, h), dtype=torch.bfloat16)
    buf.topk_idx = torch.zeros((2, 1), dtype=torch.int32)
    buf.topk_weights = torch.ones((2, 1), dtype=torch.float32)
    buf._prepare = lambda *a, **kw: None

    layer_tag = []

    def forward(x, ids, p, q1, q2, s1, s2, out, *args):
        out.copy_(x)
        return SimpleNamespace(
            counts=torch.tensor([len(x)], dtype=torch.int32),
            routes=torch.zeros((len(x), 8), dtype=torch.int32),
            offsets=torch.zeros(2 * e + 1, dtype=torch.int32),
            gate_up=_gate_up(len(x), f, save_mode),
        )

    def backward(
        dy, p, x, scales, maps, offsets, z, weights, limit, capture, inputs, shared, *args, weight_grad_out, **kw
    ):
        assert buf._lock.locked() is True
        idx = layer_tag[-1]
        if with_shared:
            assert len(shared) == (12 if shared_recompute else 10)
        for grad in (*weight_grad_out, *(shared[4:6] if with_shared else ())):
            grad.fill_(idx)
        return dy, torch.ones_like(p), *weight_grad_out, None

    buf._runtime = SimpleNamespace(
        rank=0,
        world_size=1,
        ensure_alive=lambda: None,
        use_caller_stream=lambda: current,
    )
    buf._balance = SimpleNamespace(
        aic_workers=2,
        make_forward_descriptor=lambda *a, **kw: object(),
    )
    buf._plan = SimpleNamespace(training_forward=forward)
    buf._prepare_w8a8_backward = lambda dy: SimpleNamespace(backward=backward)

    from deep_ep_experimental.megamoe import balancing_plan

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", lambda dst, src, group=None: dst.copy_(src[None]))
    monkeypatch.setattr(
        balancing_plan,
        "plan_expert_balance",
        lambda *a, **kw: SimpleNamespace(
            physical_to_logical=np.array([[0, 1, -1, -1]], dtype=np.int32),
            source_counts=np.array([[2, 0]], dtype=np.int32),
            is_identity=True,
        ),
    )
    monkeypatch.setattr(balancing_plan, "remap_physical_ids_fast", lambda plan, rank, ids_np: ids_np)
    monkeypatch.setattr(api, "SymmBuffer", _Buf)
    monkeypatch.setattr(api, "W8A8Buffer", _Buf)

    x = torch.ones((2, h), dtype=torch.bfloat16, requires_grad=True)
    x_input = x
    layer_records = []
    for layer_id in (1, 2):
        w1 = torch.empty((e, 2 * f, h), dtype=torch.bfloat16)
        w2 = torch.empty((e, h, f), dtype=torch.bfloat16)
        sw = (
            (torch.empty((1, 2 * f, h), dtype=torch.bfloat16), torch.empty((1, h, f), dtype=torch.bfloat16))
            if with_shared
            else None
        )
        # Prepare forward-only on weight_stream into single slot 0
        current = weight_stream
        prepared = api.prepare_w8a8_weights(
            w1, w2, sym_buffer=buf, symmetric_layer=0, phase="forward", shared_weights=sw
        )
        assert prepared[0].dgrad_pair is None and prepared[1].dgrad_pair is None
        fwd_refs = [weakref.ref(t) for w in prepared for t in w.forward_pair]
        if with_shared:
            assert prepared.shared.dgrad == ()
            fwd_refs.extend(weakref.ref(t) for t in prepared.shared.forward)

        current = caller
        destinations = tuple(torch.empty(w.shape) for w in (w1, w2, *(sw or ())))
        y = torch.empty_like(x_input)

        def make_provider(lid, lw1, lw2, lsw):
            def provide():
                # Must run outside buf._lock so prepare_w8a8_weights can acquire buf._lock cleanly.
                assert not buf._lock.locked()
                layer_tag.append(lid)
                nonlocal current
                prev_stream = current
                current = weight_stream
                try:
                    routed_bwd = api.prepare_w8a8_weights(
                        lw1,
                        lw2,
                        sym_buffer=buf,
                        symmetric_layer=0,
                        phase="backward_recompute" if shared_recompute else "backward",
                        shared_weights=lsw,
                    )
                finally:
                    current = prev_stream
                return routed_bwd, None

            return provide

        buf.x, buf.topk_idx, buf.topk_weights = (
            x_input,
            torch.zeros((2, 1), dtype=torch.int32),
            torch.ones((2, 1), dtype=torch.float32),
        )
        y_out, _ = flex.run(
            y,
            x_input,
            buf.topk_idx,
            buf.topk_weights,
            w1,
            w2,
            buf,
            None,
            0,
            *(sw or (None, None)),
            prepared=prepared,
            weight_grad_dtype=torch.float32,
            weight_grad_out=destinations,
            return_counts=False,
            backward_weights_provider=make_provider(layer_id, w1, w2, sw),
        )
        saved_ptrs = {t.data_ptr() for t in y_out.grad_fn.saved_tensors if t is not None}
        assert all(t.data_ptr() not in saved_ptrs for w in prepared for t in w.forward_pair)
        layer_records.append((layer_id, y_out, destinations, fwd_refs))
        x_input = y_out

    # Wait on consumer event when overwriting slot 0 on a different stream happened across layers.
    assert weight_stream.waits
    del prepared
    gc.collect()
    assert all(r() is None for *_, refs in layer_records for r in refs)

    (dx,) = torch.autograd.grad(layer_records[-1][1], x, torch.ones_like(layer_records[-1][1]))
    assert torch.equal(dx, torch.ones_like(x))
    for layer_id, _, destinations, _ in layer_records:
        assert all(torch.all(dw == layer_id) for dw in destinations)


@pytest.mark.parametrize("save_mode", ["bf16", "mxfp8"])
def test_flexbal_route_b_single_slot_auto_staging_no_requant(monkeypatch, save_mode):
    symm_buffer_type = api.W8A8Buffer
    flex = importlib.import_module("deep_ep_experimental.megamoe._w8a8_flexbal")
    h, f, e = 256, 256, 2
    slot_bytes = 6 * e * h * f * 33 // 32
    arena_slab = torch.empty(slot_bytes, dtype=torch.uint8)
    sym_base = 0x400000

    class _Stream:
        def __init__(self, name):
            self.name = name
            self.events = 0

        def wait_event(self, event):
            pass

        def record_event(self):
            self.events += 1
            return (self.name, self.events)

    from contextlib import nullcontext

    caller = _Stream("caller")
    fake_npu = SimpleNamespace(current_stream=lambda device=None: caller, stream=lambda s: nullcontext())
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(api, "npu_api", lambda: fake_npu)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    monkeypatch.setattr(api, "SymmBuffer", SimpleNamespace)
    monkeypatch.setattr(api, "W8A8Buffer", SimpleNamespace)
    monkeypatch.setattr(
        flex, "_block_quant", lambda *_: (_ for _ in ()).throw(AssertionError("unexpected re-quantization"))
    )

    def make_view(like, addr, shape, dtype, keepalive):
        off = addr - arena_slab.data_ptr()
        nbytes = int(torch.empty((), dtype=dtype).element_size())
        for dim in shape:
            nbytes *= dim
        return arena_slab[off : off + nbytes].view(dtype).view(shape)

    ext = SimpleNamespace(
        _StreamAllocations=lambda: SimpleNamespace(remember=lambda tensors: None),
        _symmetric_weight_view=make_view,
    )
    monkeypatch.setattr(api, "_extension", lambda: ext)
    monkeypatch.setattr(flex, "_extension", lambda: ext)

    from types import MethodType

    class _Buf:
        pass

    buf = _Buf()
    buf._device = torch.device("cpu")
    buf._lock = threading.Lock()
    buf._w8a8_training = True
    buf.flexbal = True
    buf._p1_udma_replica_pipeline = True
    buf._udma_stages = 31
    buf.fuse_shared_and_redispatch = False
    buf.shared_precision = "mxfp8"
    buf._shared_weight_quant = "2d"
    buf.save_shared_gate_up = True
    buf.gmm1_save_type = save_mode
    buf.save_dispatched_x = False
    buf.dispatch_bf16 = False
    buf.flexbal_owner_push = False
    buf.flexbal_planner = "greedy"
    buf.group = SimpleNamespace(size=lambda: 1)
    buf.flexbal_proportional = False
    buf.flexbal_fixed_owner = False
    buf.flexbal_locality_quota = False
    buf.shared_forward = None
    buf.shared_backward = None
    buf.dispatch_rebuilder = None
    buf.dispatch_rebuilder_factory = None
    buf._host_plan_cache = {}
    buf._weight_stream = caller
    buf._sequence = 0
    buf._gradient_epoch = 0
    buf._balance_offset = 0
    buf._symmetric_weight_layers = 1
    buf._symmetric_weight_layer_bytes = slot_bytes
    buf._symmetric_weight_range = (arena_slab.data_ptr(), sym_base, slot_bytes)
    buf._symmetric_weight_arena = SimpleNamespace(
        local_address=lambda off, n: arena_slab.data_ptr() + off,
        keepalive=lambda: arena_slab,
    )
    buf._symmetric_weight_slot_epochs = [0]
    buf._symmetric_weight_slot_ready = [None]
    for method_name in (
        "_symmetric_weight_addresses",
        "_wait_symmetric_slot_free",
        "_record_symmetric_slot_ready",
        "_mark_symmetric_slot_used",
        "_bump_symmetric_slot_epoch",
        "_check_symmetric_slot_epoch",
        "_slot_allocator",
        "_stage_symmetric_weights",
    ):
        setattr(buf, method_name, MethodType(getattr(symm_buffer_type, method_name), buf))
    buf.hidden, buf.intermediate_hidden, buf.num_experts, buf.num_topk = h, f, e, 1
    buf.num_max_tokens_per_rank, buf.max_recv_tokens = 2, 4
    buf.num_shared_experts = 0
    buf.x = torch.ones((2, h), dtype=torch.bfloat16)
    buf.topk_idx = torch.zeros((2, 1), dtype=torch.int32)
    buf.topk_weights = torch.ones((2, 1), dtype=torch.float32)
    buf._prepare = lambda *a, **kw: None
    buf._runtime = SimpleNamespace(rank=0, world_size=1, ensure_alive=lambda: None, use_caller_stream=lambda: caller)
    buf._balance = SimpleNamespace(aic_workers=2, make_forward_descriptor=lambda *a, **kw: object())
    buf._plan = SimpleNamespace(
        training_forward=lambda x, ids, p, q1, q2, s1, s2, out, *args: (
            out.copy_(x),
            SimpleNamespace(
                counts=torch.tensor([len(x)], dtype=torch.int32),
                routes=torch.zeros((len(x), 8), dtype=torch.int32),
                offsets=torch.zeros(2 * e + 1, dtype=torch.int32),
                gate_up=_gate_up(len(x), f, save_mode),
            ),
        )[1]
    )
    layer_tag = []
    buf._prepare_w8a8_backward = lambda dy: SimpleNamespace(
        backward=lambda dy, p, *a, weight_grad_out=(), **kw: (
            [grad.fill_(layer_tag[-1]) for grad in weight_grad_out],
            (dy, torch.ones_like(p), *weight_grad_out, None),
        )[1]
    )

    from deep_ep_experimental.megamoe import balancing_plan

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", lambda dst, src, group=None: dst.copy_(src[None]))
    monkeypatch.setattr(
        balancing_plan,
        "plan_expert_balance",
        lambda *a, **kw: SimpleNamespace(
            physical_to_logical=np.array([[0, 1, -1, -1]], dtype=np.int32),
            source_counts=np.array([[2, 0]], dtype=np.int32),
            is_identity=True,
        ),
    )
    monkeypatch.setattr(balancing_plan, "remap_physical_ids_fast", lambda plan, rank, ids_np: ids_np)

    def make_ord_pair(fill):
        def pair(n, k, val):
            return (
                torch.full((e, n, k), val, dtype=torch.uint8).view(torch.float8_e4m3fn),
                torch.full((e, n, k // 64, 2), val + 1, dtype=torch.uint8).view(torch.float8_e8m0fnu),
            )

        return (
            op.PreparedW8A8Weight(pair(2 * f, h, fill), pair(h, 2 * f, fill + 10), caller, None),
            op.PreparedW8A8Weight(pair(h, f, fill + 20), pair(f, h, fill + 30), caller, None),
        )

    x = torch.ones((2, h), dtype=torch.bfloat16, requires_grad=True)
    x_input = x
    records = []
    for layer_id in (1, 2):
        w1 = torch.empty((e, 2 * f, h), dtype=torch.bfloat16)
        w2 = torch.empty((e, h, f), dtype=torch.bfloat16)
        prepared_ord = make_ord_pair(layer_id * 10)
        refs = [weakref.ref(t) for w in prepared_ord for t in (*w.forward_pair, *w.dgrad_pair)]
        destinations = (torch.empty(w1.shape), torch.empty(w2.shape))
        y = torch.empty_like(x_input)

        def make_provider(lid):
            def provide():
                layer_tag.append(lid)
                return make_ord_pair(lid * 10), None

            return provide

        buf.x = x_input
        y_out, _ = flex.run(
            y,
            x_input,
            buf.topk_idx,
            buf.topk_weights,
            w1,
            w2,
            buf,
            None,
            0,
            prepared=prepared_ord,
            weight_grad_dtype=torch.float32,
            weight_grad_out=destinations,
            return_counts=False,
            backward_weights_provider=make_provider(layer_id),
        )
        assert torch.all(arena_slab[: e * 2 * f * h] == layer_id * 10)
        records.append((layer_id, y_out, destinations, refs))
        del prepared_ord
        x_input = y_out

    gc.collect()
    assert all(r() is None for *_, refs in records for r in refs)
    (dx,) = torch.autograd.grad(records[-1][1], x, torch.ones_like(records[-1][1]))
    assert torch.equal(dx, torch.ones_like(x))
    for layer_id, _, destinations, _ in records:
        assert all(torch.all(dw == layer_id) for dw in destinations)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("forward,dgrad", [(True, False), (False, True), (True, True)])
def test_registered_block_batches_preserve_expert_and_scale_axes(monkeypatch, legacy, forward, dgrad):
    calls = []

    def quantize(w):
        rows, cols = w.shape
        calls.append(rows)
        # Distinct bytes for both matrix axes, both scale lanes and every expert.
        q = w.to(torch.uint8)
        return (
            q,
            q[:, ::32].contiguous().view(rows, cols // 64, 2),
            q[::32].reshape(rows // 64, 2, cols).transpose(1, 2).contiguous(),
        )

    monkeypatch.setattr(op, "_block_quant", quantize)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    stream = SimpleNamespace(record_event=lambda: None)
    weight = torch.randint(0, 250, (7, 128, 192), generator=torch.Generator().manual_seed(14)).bfloat16()

    def prepare(w, allocate):
        return op._prepare_local_weight(
            w,
            stream,
            "2d",
            legacy,
            allocate=allocate,
            need_forward=forward,
            need_dgrad=dgrad,
        )

    def register(w, shape, dtype):
        return w.new_empty(shape, dtype=dtype)

    expected = prepare(weight, None)
    assert calls == [128] * 7
    calls.clear()
    actual = prepare(weight, register)
    assert calls == [4 * 128, 3 * 128]
    for attr in ("forward_pair", "dgrad_pair"):
        left, right = getattr(expected, attr), getattr(actual, attr)
        if left is None:
            assert right is None
        else:
            for a, b in zip(left, right):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    for w in (weight.float(), weight.transpose(1, 2)):
        calls.clear()
        prepare(w, register)
        assert calls == [w.shape[1]] * len(w)
