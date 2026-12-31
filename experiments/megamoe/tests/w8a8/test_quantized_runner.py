# Copyright (c) 2026, Lu Lu

"""Host checks for route selection and fault detection in the two-layer EP runner."""

from contextlib import contextmanager
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location("quantized_runner", Path(__file__).with_name("run_quantized_weights.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.mark.parametrize("ep", [8, 16, 32])
@pytest.mark.parametrize("tokens,capacity", [(4096, 78080), (8192, 156160)])
def test_route_contract(ep, tokens, capacity):
    ids = np.tile(np.arange(256, dtype=np.int32), ep * tokens * 8 // 256).reshape(ep, tokens, 8)
    assert runner.validate_routes(ids, ep) == capacity
    with pytest.raises(ValueError, match="routes"):
        runner.validate_routes(ids, ep // 2)
    ids[0, 0, 0] = 1
    with pytest.raises(ValueError, match="distinct"):
        runner.validate_routes(ids, ep)
    ids[:] = np.arange(8)
    with pytest.raises(ValueError, match="capacity"):
        runner.validate_routes(ids, ep)


@pytest.mark.parametrize("case", runner.CASES)
@pytest.mark.parametrize("stale", [False, True])
def test_reverse_order_detects_stale_weight(monkeypatch, case, stale):
    """Model a provider that incorrectly reads the last layer's weight at B1."""
    caller, producer = object(), SimpleNamespace(wait_stream=lambda _: None)
    streams = []

    @contextmanager
    def stream(value):
        streams.append(value)
        try:
            yield
        finally:
            streams.pop()

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_stream=lambda: caller, Stream=lambda: producer, stream=stream),
        raising=False,
    )
    monkeypatch.setattr(runner.dist, "get_world_size", lambda: 32)
    monkeypatch.setattr(runner, "H", 16)
    monkeypatch.setattr(runner, "F", 8)
    monkeypatch.setattr(runner, "gap", lambda: None)
    monkeypatch.setattr(runner, "quantize", lambda w: ((w.detach(), torch.ones(2)),) * 2)
    ids = torch.arange(32, dtype=torch.int32).view(4, 8)
    layers = tuple(runner.make_layer(ids, 32) for _ in range(2))
    for a, b in zip(layers[0].weights, layers[1].weights):
        assert not torch.equal(a, b)
    for name in ("x", "p", "dy"):
        assert not torch.equal(getattr(layers[0], name), getattr(layers[1], name))

    def buffer(*args, **kwargs):
        assert kwargs["symmetric_weight_layers"] == int(case.startswith("flexbal"))
        return SimpleNamespace(
            _udma_stages=31, prepare=lambda m: None, destroy=lambda: None, last_plan=SimpleNamespace(uses_physical=True)
        )

    events = []

    def snapshot(raw, phase, old):
        events.append((phase, old, streams[-1] is producer))
        return raw[0][0][0], None

    def launch(y, w1, w2, op, sw1, sw2, **kw):
        assert torch.equal(kw["prepared_weights"], w1)
        y.copy_(op.x + op.topk_weights.sum(-1, keepdim=True))
        kw["cumulative_local_expert_recv_stats"].fill_(4)

        def on_backward(dy):
            supplied, _ = kw["backward_weights_provider"]()
            if stale and len(events) == 8:
                supplied = layers[1].weights[0]
            for destination in kw["weight_grad_out"]:
                destination.fill_(1.0)
                if stale and len(events) == 8:
                    supplied = supplied.to(dtype=kw["weight_grad_out"][0].dtype)
                kw["weight_grad_out"][0].copy_(supplied)

        y.register_hook(on_backward)

    monkeypatch.setattr(runner, "SymmBuffer", buffer)
    monkeypatch.setattr(runner, "snapshot", snapshot)
    monkeypatch.setattr(runner, "fp8_fp4_mega_moe", launch)
    report = runner.run_case(case, layers, 78080, loops=0)
    phase = "backward_recompute" if case.endswith("_recompute") else "backward"
    assert events[4:] == [
        ("forward", False, False),
        ("forward", False, True),
        (phase, False, True),
        (phase, False, False),
    ]
    assert all(report["matches"]["cross"].values())
    failed = {key for key, ok in report["matches"]["same"].items() if not ok}
    assert failed == ({"dw1"} if stale else set())
