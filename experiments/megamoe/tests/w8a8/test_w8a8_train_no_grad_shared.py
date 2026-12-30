"""Run both full-wheel W8A8 training forwards without autograd or an NPU."""

from importlib import import_module
from threading import Lock
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from deep_ep_experimental import megamoe  # noqa: E402
from deep_ep_experimental.megamoe._prepared_w8a8 import PreparedSharedW8A8Weights, PreparedW8A8Weight  # noqa: E402


@pytest.mark.parametrize("flex", [False, True], ids=["native", "flexbal"])
@pytest.mark.parametrize(
    "count,width,legacy,separate,mx",
    [
        (1, 64, False, "none", False),
        (2, 96, False, "none", False),
        (2, 96, True, "output", False),
        (2, 64, False, "input", True),
        (2, 64, True, "both", True),
    ],
)
def test_no_grad_training_shared(monkeypatch, flex, count, width, legacy, separate, mx):
    """Keep planning, layout conversion, output selection and the actual training_forward ABI."""
    api = import_module("deep_ep_experimental.megamoe.api")
    op = import_module("deep_ep_experimental.megamoe._w8a8_flexbal" if flex else "deep_ep_experimental.megamoe._w8a8")
    waits, launches = [], []
    stream = SimpleNamespace(wait_event=waits.append)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device=None: stream), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    monkeypatch.setattr(api, "SymmBuffer", SimpleNamespace)
    extension = SimpleNamespace(_StreamAllocations=lambda: SimpleNamespace(remember=lambda values: None))
    monkeypatch.setattr(op, "_extension", lambda: extension)
    m, h, f = 3, 128, 64
    hs = 192 if separate in ("input", "both") else h
    total = count * width
    x = torch.ones(m, h, dtype=torch.bfloat16, requires_grad=True)
    y = torch.empty_like(x)
    sx = torch.full((m, hs), 2, dtype=x.dtype, requires_grad=True) if hs != h else None
    sy = torch.empty(m, hs, dtype=x.dtype) if separate in ("output", "both") else None
    shared_input = x if sx is None else sx

    def weight(rows, cols):
        # The stand-in plan only inspects addresses and shapes of the quantized operands.
        pair = (torch.empty(1, rows, cols, dtype=torch.uint8), torch.empty(1, rows, cols // 64, 2, dtype=torch.uint8))
        return PreparedW8A8Weight(pair, None, stream, None)

    routed = (weight(2 * f, h), weight(h, f))
    w1, w2 = (torch.empty_like(w.forward_pair[0], dtype=x.dtype) for w in routed)
    a = torch.arange(2 * count, dtype=x.dtype).reshape(count, 2, 1, 1).expand(-1, -1, width, hs)
    b = torch.arange(count, dtype=x.dtype).reshape(count, 1, 1).expand(-1, hs, width)
    sw = tuple((w.mT if legacy else w).contiguous() for w in (a.flatten(1, 2), b))
    prepared = None
    if mx:
        planes = tuple(
            torch.empty(rows, cols, dtype=torch.uint8)
            for rows, cols in ((2 * total, hs), (2 * total, hs // 32), (hs, total), (hs, total // 32))
        )
        prepared = PreparedSharedW8A8Weights(planes, (), object(), object())

        def quantize(value):
            assert value is sx
            return value.to(torch.uint8), value.new_empty((m, hs // 32), dtype=torch.uint8)

        monkeypatch.setattr(op, "_shared_operand", quantize)

    def forward(value, ids, p, q1, q2, s1, s2, out, limit, save, dispatch, capture, fp32, inputs, shared, *rest):
        assert not torch.is_grad_enabled() and save == "none" and not dispatch
        assert value is x and out is y
        source, up, down, tmp = shared[:4]
        assert source is shared_input and tmp.shape == (2, m, total)
        if mx:
            assert prepared.ready in waits and len(shared) == 11
            assert torch.equal(shared[4], sx.to(torch.uint8))
            assert all(t is expected for t, expected in zip(shared[6:10], planes))
            assert (up.data_ptr(), down.data_ptr()) == tuple(t.data_ptr() for t in sw)
        else:
            assert len(shared) == 4 + int(separate != "none")
            assert torch.equal(up[0], torch.cat([a[i, part] for part in (0, 1) for i in range(count)]))
            assert torch.equal(down[0], torch.cat(list(b), dim=1))
            if count == 1:
                assert up is sw[0] and down is sw[1]
        if separate != "none":
            shared[-1].copy_(source)
        out.copy_(value)
        launches.append(shared)
        return SimpleNamespace(counts=torch.tensor([m], dtype=torch.int32))

    w8a8_api = import_module("deep_ep_experimental.megamoe._w8a8_api")
    monkeypatch.setattr(w8a8_api, "SymmBuffer", SimpleNamespace)
    buf = SimpleNamespace(
        _training_api=w8a8_api._calls,
        _w8a8_training=True,
        _device=x.device,
        _lock=Lock(),
        _runtime=SimpleNamespace(world_size=2, rank=0, ensure_alive=lambda: None, use_caller_stream=lambda: stream),
        _prepare=lambda bs, **kwargs: None,
        _plan=SimpleNamespace(training_forward=forward),
        hidden=h,
        intermediate_hidden=f,
        num_experts=2,
        num_shared_experts=count,
        num_topk=1,
        num_max_tokens_per_rank=m,
        max_recv_tokens=2 * m,
        _udma_stages=31,
        topk_idx=torch.zeros(m, 1, dtype=torch.int32),
        topk_weights=torch.ones(m, 1, dtype=x.dtype),
        flexbal=flex,
        _sequence=0,
        flexbal_owner_push=False,
        flexbal_fixed_owner=False,
        flexbal_proportional=True,
        fuse_shared_and_redispatch=flex,
        dispatch_bf16=False,
        dispatch_rebuilder=None,
        dispatch_rebuilder_factory=None,
        save_dispatched_x=False,
        shared_precision="mxfp8" if mx else "bf16",
        gmm1_save_type="bf16",
        shared_forward=None,
        shared_backward=None,
    )
    if flex:
        buf._balance = SimpleNamespace(
            rank_outputs=lambda ids, timer: (ids, ids.new_empty((2, 2)), ids.new_empty(16)),
            make_forward_descriptor=lambda *args: object(),
            aic_workers=1,
        )
        buf._symmetric_weight_addresses = lambda values: tuple(t.data_ptr() for t in values)
        buf._symmetric_weight_range = (0, 0, 1 << 63)
        buf._symmetric_weight_layer_bytes = 1 << 63

    with torch.no_grad():
        result = megamoe.fp8_fp8_mega_moe(
            y,
            w1,
            w2,
            buf,
            *sw,
            x=x,
            shared_x=sx,
            shared_out=sy,
            prepared_weights=routed,
            prepared_shared_weights=prepared,
        )
    assert len(launches) == 1 and y.grad_fn is None and torch.equal(y, x)
    if separate == "none":
        assert result is None
    else:
        assert result[0] is y and result[1] is launches[0][-1] and torch.equal(result[1], shared_input)
        assert sy is None or result[1] is sy
