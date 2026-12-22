"""Exercise the EP64 owner through public APIs with CPU tensor and transport doubles."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from api_test_support import Tensor, quantized_backend as quantized_backend
from deep_ep_experimental.megamoe import api, backend as policy, mixed_ll


@pytest.fixture
def environment(backend, monkeypatch):
    group = api.StoreGroup(None, 0, 64, prefix="mixed")
    group.all_gather = Mock(side_effect=lambda value, label: [value] * 64)
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "auto")
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    monkeypatch.setattr(policy, "_board_supports_udma", lambda: True)
    monkeypatch.setattr(backend.dist, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(backend.ext, "ll_a4_forward", Mock(), raising=False)
    monkeypatch.setattr(api, "_MegaRuntime", Mock(wraps=api._MegaRuntime))
    calls = []
    plans = []

    class Plan(backend.ext.Plan):
        optimized_available = True

        def __init__(self, *args, **kwargs):
            super().__init__(*args)
            self.mode = "a8w4" if args[6] else "a8w8"
            self.local = args[3]
            plans.append((self.mode, self.bs, args[10], args[11]))

        def forward(self, *args):
            calls.append(self.mode)
            out = args[13]
            out.data.fill(4 if self.mode == "a8w4" else 8)
            return out, Tensor([1] * self.local, "int32")

    monkeypatch.setattr(backend.ext, "Plan", Plan)

    class Window:
        closed = False
        capacity = 456 << 20

        def __init__(self, layer, ext, *, stream):
            self.stream = stream
            rows = layer.num_max_tokens_per_rank
            layer.x = Tensor(np.zeros((rows, 5120)), "float8_e4m3fn")
            layer.x_sf = Tensor(np.zeros((rows, 160)), "float8_e8m0fnu")
            layer.topk_idx = Tensor(np.zeros((rows, 6)), "int32")
            layer.topk_weights = Tensor(np.zeros((rows, 6)), "float32")
            layer.x_fp4 = Tensor(np.zeros((rows, 2560)), "uint8")
            layer.x_fp4_sf = Tensor(np.zeros((rows, 160)), "float8_e8m0fnu")

        def validate_views(self, layer):
            assert not self.closed

        def launch(self, layer, projections, out, stats, clamp):
            assert self.stream is layer._runtime.stream
            calls.append("a4w4")
            stats.data += 1
            out.data.fill(44)
            self.last_launched_backend = "ll_a4w4"

        def close(self):
            assert not self.closed
            self.closed = True
            backend.events.append("window close")

    monkeypatch.setattr(mixed_ll, "NativeA4Runtime", Mock(side_effect=Window))
    return SimpleNamespace(group=group, ext=backend.ext, calls=calls, plans=plans, events=backend.events)


def make_owner(env, experts=384, **opts):
    return api.SymmBuffer.mixed_ll(env.group, experts, 1024, 6, 5120, 2304, **opts)


@pytest.mark.parametrize("experts", [384, 448])
@pytest.mark.parametrize("pre", [False, True])
def test_shared_lifetime_and_plan_reuse(environment, experts, pre):
    env = environment
    owner = make_owner(env, experts, a8w4_route_weight_before_quant=pre)
    layers = (owner.a8w4, owner.a4w4, owner.a8w8)
    assert [b.routed_mode for b in layers] == ["a8w4", "a4w4", "a8w8"]
    assert [b.num_shared_experts for b in layers] == [1, 1, 0]
    assert [b.route_weight_before_quant for b in layers] == [pre, True, False]
    assert all(b._runtime is owner._runtime and b._lock is owner._lock for b in layers)
    assert owner.a4w4._a4_runtime.stream is owner._runtime.stream
    assert owner.symmetric_buffer_bytes == (456 + 4) << 20
    assert owner.symmetric_buffer_bytes == sum(v.symmetric_buffer_bytes for v in layers)
    for key in ("x", "x_sf", "topk_idx", "topk_weights"):
        assert len({id(getattr(b, key)) for b in layers}) == 3
    owner.prepare(32).prepare(1024).prepare(32)
    assert env.plans == [
        (mode, bs, 4096 + i * (2 << 20), 2 << 20) for bs in (32, 1024) for i, mode in enumerate(("a8w4", "a8w8"))
    ]
    assert api._MegaRuntime.call_count == mixed_ll.NativeA4Runtime.call_count == 1
    assert api._MegaRuntime.call_args.kwargs["backend"] == "urma"
    for layer in layers:
        with pytest.raises(RuntimeError, match="owner"):
            layer.destroy()
    owner.destroy()
    owner.destroy()
    assert env.events[-2:] == ["window close", "close"]
    assert env.events.count("close") == 1
    assert all(v.x is None and not v._plans_by_key for v in layers)
    assert owner.a4w4.x_fp4 is None
    with pytest.raises(RuntimeError, match="destroyed"):
        owner.prepare(32)
    with pytest.raises(RuntimeError, match="destroyed"):
        api.fp4_fp4_mega_moe(None, None, None, owner.a4w4, None, None)


def test_switch_every_direction_with_no_reinitialization(environment):
    env = environment
    owner = make_owner(env)
    owner.prepare(32)
    owner.prepare(64)

    def pair(dtype, rows, n, fmt):
        w = Tensor(np.zeros((rows, n, 1)), dtype)
        w.npu_format = fmt
        return w, Tensor(np.ones((rows, n, 1)), "float8_e8m0fnu")

    w4 = api._RoutedWeightPair(pair("uint8", 6, 4608, 50), tiled=True)
    w8 = pair("float8_e4m3fn", 6, 4608, 2)
    shared = pair("float8_e4m3fn", 1, 4608, 29)
    modes = ["a8w4", "a4w4", "a8w8", "a4w4", "a8w4", "a8w8", "a8w4"]
    stats = {k: Tensor(np.zeros(6), "int32") for k in set(modes)}
    for step, mode in enumerate(modes):
        out = Tensor(np.zeros((32 if step % 2 else 64, 5120)), "bfloat16")
        if mode == "a4w4":
            api.fp4_fp4_mega_moe(out, w4, w4, owner.a4w4, shared, shared, stats[mode])
        elif mode == "a8w4":
            api.fp8_fp4_mega_moe(out, w4, w4, owner.a8w4, shared, shared, stats[mode])
        else:
            api.fp8_fp4_mega_moe(out, w8, w8, owner.a8w8, cumulative_local_expert_recv_stats=stats[mode])
        assert np.all(out.data == {"a8w4": 4, "a8w8": 8, "a4w4": 44}[mode])
    assert env.calls == modes
    assert all(np.all(v.data == modes.count(k)) for k, v in stats.items())
    assert len(env.plans) == 4 and api._MegaRuntime.call_count == mixed_ll.NativeA4Runtime.call_count == 1
    owner.destroy()


def test_registration_failure_closes_session(environment):
    mixed_ll.NativeA4Runtime.side_effect = RuntimeError("window failure")
    with pytest.raises(RuntimeError, match="window failure"):
        make_owner(environment)
    assert environment.events.count("close") == 1


@pytest.mark.parametrize("capacity", [0, 1, 600 << 20])
def test_invalid_heap_before_bootstrap(environment, capacity):
    environment.ext.buffer_size = lambda *args: capacity
    with pytest.raises(ValueError, match="partitions"):
        make_owner(environment)
    api._MegaRuntime.assert_not_called()


def test_inconsistent_mode_before_prepare(environment):
    owner = make_owner(environment)

    def exchange(value, stage):
        if stage == "check:prepare":
            return [value] * 63 + [(None, ("fp8xfp8", 32))]
        return [value] * 64

    environment.group.all_gather.side_effect = exchange
    with pytest.raises(ValueError, match="ranks disagree"):
        owner.a8w4.prepare(32)
    assert not environment.plans
    owner.destroy()


def test_verify_rejects_wrong_bits_and_counts():
    torch = pytest.importorskip("torch")
    from deep_ep_experimental.megamoe import mixed_check

    case = dict(bs=2, counts=np.array([3, 4]))
    y = torch.ones((2, 8), dtype=torch.bfloat16)
    counts = torch.tensor([10, 11], dtype=torch.int32)
    expected = mixed_check.verify((y, counts), case, "a4w4").copy()
    with pytest.raises(AssertionError):
        mixed_check.verify((y, counts + 1), case, "a4w4", expected)
    y.view(torch.int16)[1, 2] += 1
    with pytest.raises(AssertionError, match="mixed vs isolated"):
        mixed_check.verify((y, counts), case, "a4w4", expected)
    y[1, 2] = float("nan")
    with pytest.raises(AssertionError, match="nonfinite"):
        mixed_check.verify((y, counts), case, "a4w4")


def test_mixed_eight_bit_layers_use_mte_when_requested(environment, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    owner = make_owner(environment)
    assert api._MegaRuntime.call_args.kwargs["backend"] == "mte"
    assert owner.a8w8.symmetric_buffer_bytes == owner.a8w4.symmetric_buffer_bytes == 2 << 20
    owner.destroy()


@pytest.mark.parametrize("local", [6, 7])
def test_mixed_sequence_against_independent_calls(monkeypatch, local):
    """Exercise the actual runner and comparator with deterministic CPU stand-ins."""
    torch = pytest.importorskip("torch")
    from deep_ep_experimental.megamoe import mixed_check as check

    config = check.benchmark.load_config(f"deepseek_v4_1_flash_ep64_e{local}")
    group = SimpleNamespace(rank=lambda: 0, barrier=lambda stage: None, all_gather=lambda x, stage: [x] * 64)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    monkeypatch.setattr(
        check, "make_case", lambda config, group, bs, routing: dict(bs=bs, counts=np.arange(local) + bs)
    )
    monkeypatch.setattr(check, "make_weights", lambda config, rank, mode: mode)
    runtime = SimpleNamespace(closed=False, stream=object())

    class View:
        def __init__(self, **opts):
            self.mma_type = opts["mma_type"]
            self._runtime = runtime
            self._a4_runtime = SimpleNamespace(stream=runtime.stream, transport=object(), closed=False)
            self.x, self.topk_idx = object(), object()
            self._plans_by_key = {}

        def prepare(self, bs):
            self._plans_by_key.setdefault(bs, object())

        def validate_inputs(self, bs):
            assert bs == self.active_bs

        def destroy(self):
            self._plans_by_key.clear()
            self.x = None
            self._a4_runtime.closed = True

        @staticmethod
        def mixed_ll(**kwargs):
            wrapper = mixed_ll.MixedLL.__new__(mixed_ll.MixedLL)
            wrapper._runtime = runtime
            for mode, kind in check.MODES.items():
                setattr(wrapper, mode, View(mma_type=kind))
            wrapper._layers = (wrapper.a8w4, wrapper.a4w4, wrapper.a8w8)
            wrapper.prepare = lambda bs: [v.prepare(bs) for v in wrapper._layers]

            def destroy():
                for v in wrapper._layers:
                    v.destroy()
                runtime.closed = True

            wrapper.destroy = destroy
            return wrapper

    def stage(view, mode, case):
        assert view.mma_type == check.MODES[mode]
        view.active_bs = case["bs"]

    def submit(view, mode, case, weight):
        assert mode == weight and view.active_bs == case["bs"] and case["bs"] in view._plans_by_key
        value = 1 + list(check.MODES).index(mode)
        return torch.full((case["bs"], 3), value, dtype=torch.bfloat16), torch.tensor(7 + case["counts"])

    monkeypatch.setattr(api, "SymmBuffer", View)
    monkeypatch.setattr(check, "stage", stage)
    monkeypatch.setattr(check, "submit", submit)
    report = check.run(config, group, "balanced")
    assert report["isolated_cases"] == 18 and report["mixed_forwards"] == 252
    assert len(report["transitions"]) == 6 and set(report["transitions"].values()) == {36}
    assert report["passed"] and runtime.closed
