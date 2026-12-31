# Copyright (c) 2026, Lu Lu

"""CPU checks for differences between the two unbalanced W8A8 training ABIs."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from deep_ep_experimental.megamoe import _gate_up, _w8a8 as op  # noqa: E402


def test_quantizer_hooks_remain_local_to_each_extension(monkeypatch):
    def tagged(tag):
        def quantize(value):
            return torch.full_like(value, tag, dtype=torch.uint8), torch.full((2, 2), tag, dtype=torch.uint8)

        return quantize

    raw = torch.zeros(2, 1, 64, dtype=torch.bfloat16)
    monkeypatch.setattr(op, "_quantize", tagged(11))
    assert torch.all(_gate_up.pack_external(raw, 0) == 11)
    assert all(torch.all(plane == 11) for plane in op._shared_operand(raw))


def test_saved_planes_use_the_selected_extensions_dtype(monkeypatch):
    # A framework can install an alternate backend after the module was imported.
    raw = torch.arange(2 * 4 * 64, dtype=torch.float32).view(2, 4, 64)
    monkeypatch.setattr(op, "torch", SimpleNamespace(bfloat16=raw.dtype))
    gate, up = op._saved_gate_up_planes(raw, 3, 64, 0)
    assert torch.equal(gate, raw[0, :3]) and torch.equal(up, raw[1, :3])


def test_forward_order_and_saved_tensor_slots(monkeypatch):
    events, saved = [], []
    stream = SimpleNamespace(record_event=lambda: events.append("event"))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: stream), raising=False)
    counts = SimpleNamespace(
        to=lambda device, non_blocking: events.append((device, non_blocking)),
        new_zeros=lambda n: torch.zeros(n, dtype=torch.int32),
        cumsum=lambda dim, dtype: events.append("offsets") or torch.ones(1, dtype=dtype),
    )
    state = SimpleNamespace(counts=counts, routes=object(), dispatch=object(), scales=object(), gate_up=object())

    def launch(*args):
        assert len(args) == 14
        return state, (), SimpleNamespace(remember=lambda buffers: None)

    monkeypatch.setattr(op, "_launch_forward", launch)
    ctx = SimpleNamespace(
        save_for_backward=lambda *tensors: saved.extend(tensors),
        mark_non_differentiable=lambda counts: None,
        mark_dirty=lambda out: None,
    )
    owner = SimpleNamespace(save_dispatched_x=True, dispatch_bf16=False, gmm1_save_type="bf16")
    x = torch.empty(1, 128, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    result = op.W8A8Function.forward(
        ctx,
        owner,
        0.0,
        x,
        None,
        torch.ones(1, 1),
        torch.empty(1, 128, 128),
        torch.empty(1, 128, 64),
        out,
        None,
        None,
        None,
        torch.bfloat16,
        (),
        None,
    )
    assert result[0] is out and result[1] is counts
    assert saved[2:4] == [state.dispatch, state.scales] and saved[-1] is state.gate_up
    assert events == [("cpu", True), "event", "offsets"]
    assert saved[4] is state.routes


def test_first_backward_plan_preserves_copy_order_and_failure_rendezvous(monkeypatch):
    events = []
    contiguous = object()
    dy = SimpleNamespace(
        contiguous=lambda: events.append("copy") or contiguous, record_stream=lambda stream: events.append("record")
    )
    owner = SimpleNamespace(
        group=object(), _w8a8_backward_plan=None, _prepare_w8a8_backward=lambda value: events.append("plan") or value
    )
    ctx = SimpleNamespace(owner=owner, allocations=SimpleNamespace(remember=events.append))
    plan, payload = op._prepare_backward(ctx, dy, object())
    assert payload is contiguous
    assert events == ["plan", "copy", "record", (contiguous,)]
    assert plan is dy

    def fail():
        raise RuntimeError("copy failed")

    events.clear()
    dy.contiguous = fail
    with pytest.raises(RuntimeError, match="copy failed"):
        op._prepare_backward(ctx, dy, object())
    assert events == ["plan"]
