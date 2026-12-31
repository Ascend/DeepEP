# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

from contextlib import nullcontext
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api
from api_test_support import Tensor, quantized_backend as quantized_backend, weights
from deep_ep_experimental.megamoe.validation import collective_check


def test_output_and_stats_aliases_rejected_before_launch(backend):
    b = backend.buffer
    y = Tensor(np.zeros((17, 1024)), "bfloat16")
    with pytest.raises(ValueError, match="alias"):
        api.fp8_fp4_mega_moe(y, *weights(), b, cumulative_local_expert_recv_stats=b.topk_idx[0])
    with pytest.raises(ValueError, match="overlap"):
        api.fp8_fp4_mega_moe(y, *weights(), b, x=y)
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_cumulative_stats_cannot_modify_original_rms_weight(backend, dtype):
    b = backend.buffer
    gamma = Tensor(np.ones(b.hidden), dtype)
    stats = gamma.view("int32")[:2]
    y = Tensor(np.zeros((17, b.hidden)), "bfloat16")
    with pytest.raises(ValueError, match="alias RMS weight"):
        api.fp8_fp4_mega_moe(y, *weights(), b, rms_weight=gamma, cumulative_local_expert_recv_stats=stats)
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


@pytest.mark.parametrize("bad", [-1, 4, 0])
def test_collective_routing_preflight_rejects_bad_ids(backend, bad):
    backend.buffer.topk_idx.data[0, 1] = bad
    with pytest.raises(ValueError, match="rank=0.*token=0"):
        backend.buffer.validate_inputs(17)


def test_collective_remote_error_and_bs_mismatch(backend):
    def mismatched(output, value, **kwargs):
        output[:] = [value, (None, 96)]

    backend.dist.all_gather_object = mismatched
    with pytest.raises(ValueError, match="ranks disagree.*rank=1: 96"):
        collective_check(backend.buffer.group, "prepare", None, 17)

    def failed(output, value, **kwargs):
        output[:] = [value, ("out of memory", 17)]

    backend.dist.all_gather_object = failed
    with pytest.raises(ValueError, match="rank=1: out of memory"):
        collective_check(backend.buffer.group, "prepare", None, 17)


def test_timer_disabled_and_destroyed_buffer_fail_explicitly(backend):
    backend.ext.timer_enabled = False
    with pytest.raises(RuntimeError, match="DEEPEP_MEGAMOE_TIMER"):
        backend.buffer.allocate_timer()
    backend.buffer.destroy()
    with pytest.raises(RuntimeError, match="destroyed"):
        api.fp8_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), *weights(), backend.buffer)


def test_timer_follows_warmed_plan_for_same_batch(backend, monkeypatch):
    from deep_ep_experimental.megamoe import backend as policy

    b = backend.buffer
    monkeypatch.setattr(policy, "select_call_backend", lambda *a, **kw: "urma")
    backend.ext.allocate_timer = lambda x, backend: backend
    b._prepare(4, call_backend="mte")
    assert b.allocate_timer() == "mte"
    assert b.allocate_timer(bs=4) == "mte"
    assert b.allocate_timer(bs=5) == "urma"
    b._prepare(4, call_backend="urma")
    assert b.allocate_timer() == "urma"


def test_ll_weight_invalidation_drops_cached_panels(backend):
    b = backend.buffer
    b._ll_panels = ("sources", "versions", "panels")
    b._agreed_ll = True
    b._wire_pair = (1, 2)
    b.invalidate_ll_weights()
    assert b._ll_panels is None
    assert b._agreed_ll is None
    assert b._wire_pair == (1, 2)


def test_mega_moe_propagates_soft_clamp_from_buffer(backend, monkeypatch):
    captured = {}

    def fake_run(*args, **kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(api, "_run", fake_run)
    backend.buffer.activation = "swiglu_soft_clamp"
    b = backend.buffer
    api.mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), b.topk_idx, b.topk_weights, *weights(), b)
    assert captured["soft_clamp"] is True


def test_fp8_weights_remain_nd_without_fp4_format_cast(backend):
    pair = (Tensor(np.zeros((1, 128, 128)), "float8_e4m3fn"), Tensor(np.full((1, 128, 2, 2), 127), "float8_e8m0fnu"))
    for weight, scale in api.transform_weights_for_mega_moe(pair, pair):
        assert weight is pair[0]
        np.testing.assert_array_equal(scale.data, pair[1].data)
    assert not any(isinstance(event, tuple) and event[0] == "format_cast" for event in backend.events)


@pytest.mark.parametrize("table", [None, "routed", "shared"])
def test_ll_prepared_weight_layout(backend, monkeypatch, table):
    import torch
    from deep_ep_experimental.megamoe import ll_weights, prepare_weights_for_mega_moe

    monkeypatch.setattr(torch, "Tensor", Tensor, raising=False)
    monkeypatch.setattr(torch, "int16", "int16", raising=False)
    monkeypatch.setattr(Tensor, "data_ptr", lambda t: t.data.ctypes.data, raising=False)
    monkeypatch.setattr(api.npu_api(), "device", nullcontext, raising=False)
    b = backend.buffer
    b._use_ll, b._ll_channels, b.num_shared_experts, b._fallback_bytes = True, 1, 1, 4096
    b._wire_pair = (b.x.data_ptr(), b.x_sf.data_ptr())
    y = Tensor(np.zeros((17, 1024)), "bfloat16")
    forward = Mock(return_value=(y,))
    backend.ext.Plan.optimized_available = True
    backend.ext.Plan.forward = forward
    backend.ext.Plan.last_launched_backend = "mte_optimized"
    plan = backend.ext.Plan
    backend.ext.Plan = lambda example, *args, **kwargs: plan(example, *args)

    def raw(e, n, k, shared=False):
        w = Tensor(np.zeros((e, n, k if shared else k // 2)), "float8_e4m3fn" if shared else "uint8")
        return w, Tensor(np.full((e, n, k // 64, 2), 127), "float8_e8m0fnu")

    routed = prepare_weights_for_mega_moe(raw(2, 512, 1024), raw(2, 1024, 256))
    shared = prepare_weights_for_mega_moe(raw(1, 512, 1024, True), raw(1, 1024, 256, True), shared=True)
    args = (y, routed.l1, routed.l2, b, shared.l1, shared.l2)
    panels = tuple(object() for _ in range(4)), tuple(object() for _ in range(4))
    convert = Mock(return_value=panels)
    monkeypatch.setattr(ll_weights, "streams", convert)
    if table:
        # A TensorList provides only the first expert and a pointer table to all entries.
        owner = routed if table == "routed" else shared
        p1, p2, _ = owner.select_for_call("tiled")
        for w, s in (p1, p2):
            w.data, s.data = w.data[:1], s.data[:1]
        pointers = Tensor(np.zeros((4, owner.count)), "int64")
        owner.select_for_call = Mock(return_value=(p1, p2, pointers))
        api.fp8_fp4_mega_moe(*args, activation_clamp=10)
        convert.assert_not_called()
        assert b.last_launched_backend == "mte_optimized" and not b.last_launched_ll
        assert forward.call_args.args[-2 if table == "routed" else -1] is pointers
        return

    api.fp8_fp4_mega_moe(*args)
    assert b.last_launched_ll
    (w1, s1), (w2, s2), _ = routed.select_for_call("tiled")
    (u1, t1), (u2, t2), _ = shared.select_for_call("tiled")
    convert.assert_called_once_with(b, (w1, w2, s1, s2), (u1, u2, t1, t2), False, False)
    assert forward.call_args.args[4:8] == panels[0] and forward.call_args.args[9:13] == panels[1]
    with monkeypatch.context() as patch:
        patch.setattr(y, "untyped_storage", routed._continuous[0]._planar[0].untyped_storage)
        with pytest.raises(ValueError, match="overlap"):
            api.fp8_fp4_mega_moe(*args, activation_clamp=10)
    with monkeypatch.context() as patch:
        patch.setattr(b, "mma_type", "fp4xfp4")
        with pytest.raises(ValueError, match="a4w4_nd"):
            api.fp4_fp4_mega_moe(*args)
    s2.add_(s2)
    with pytest.raises(ValueError, match="modified in-place"):
        api.fp8_fp4_mega_moe(*args, activation_clamp=10)
    forward.assert_called_once()


@pytest.mark.parametrize("row_major", [False, True])
@pytest.mark.parametrize("shared_precision", [None, "bf16", "mxfp8"])
def test_full_w8_inference_uses_original_forward_abi(backend, monkeypatch, row_major, shared_precision):
    from deep_ep_experimental.megamoe import _w8a8 as w8a8_api

    monkeypatch.setattr(sys.modules["torch"], "Tensor", Tensor, raising=False)
    shared_mx = tuple(object() for _ in range(4))
    quantize = Mock(side_effect=[shared_mx[:2], shared_mx[2:]])
    monkeypatch.setitem(
        sys.modules, "deep_ep_experimental.megamoe._w8a8_autograd", SimpleNamespace(_shared_operand=quantize)
    )
    x = Tensor(np.zeros((17, 1024)), "bfloat16")
    y = Tensor(np.empty_like(x.data), x.dtype)
    counts = Tensor([12, 22], "int32")
    plan = Mock()
    plan.forward.return_value = (y, counts)
    ext = SimpleNamespace(
        build_mode="full",
        buffer_size=Mock(return_value=2 << 20),
        training_udma_qps=lambda: 32,
        ffts_config=lambda: 123,
        Plan=Mock(return_value=plan),
    )
    monkeypatch.setattr(api, "_extension", lambda: ext)
    monkeypatch.setattr(w8a8_api, "_extension", lambda: ext)
    monkeypatch.setattr(w8a8_api, "npu_api", api.npu_api)
    options = dict(num_shared_experts=1, shared_precision=shared_precision) if shared_precision else {}
    b = api.SymmBuffer(
        backend.buffer.group,
        4,
        17,
        2,
        1024,
        256,
        mma_type="fp8xfp8",
        forward_dispatch="udma",
        forward_combine="udma",
        **options,
    )
    try:
        assert type(b) is w8a8_api.W8A8Buffer and b._training_api is None
        ext.buffer_size.assert_called_once_with(2, 2, 17, 2, 1024, False)
        b.prepare(17)
        assert ext.Plan.call_args.args[1:8] == (256, 2, 2, 2, 17, False, int(bool(shared_precision)))

        def pair(n, k):
            w = Tensor(np.zeros((2, k, n) if row_major else (2, n, k)), "float8_e4m3fn")
            return w, Tensor(np.full((2, n, k // 64, 2), 127), "float8_e8m0fnu")

        a, d = pair(512, 1024), pair(1024, 256)
        l1, l2 = api.transform_weights_for_mega_moe(a, d, layout="legacy", keep_planar=False, legacy_batch_size=17)
        assert l1[0] is a[0] and l2[0] is d[0]
        assert l1[1].shape == (2, 512, 16, 2) and l2[1].shape == (2, 1024, 4, 2)
        sw1 = Tensor(np.zeros((1, 512, 1024)), "bfloat16") if shared_precision else None
        sw2 = Tensor(np.zeros((1, 1024, 256)), "bfloat16") if shared_precision else None
        result = api.mega_moe(
            x,
            b.topk_idx,
            b.topk_weights,
            l1,
            l2,
            b,
            out=y,
            shared_l1_weights=sw1,
            shared_l2_weights=sw2,
            activation_clamp=10,
        )
        assert result == (y, counts)
        expected_mx = shared_mx if shared_precision == "mxfp8" else ()
        plan.forward.assert_called_once_with(
            x,
            None,
            b.topk_idx,
            b.topk_weights,
            a[0],
            d[0],
            l1[1],
            l2[1],
            None,
            sw1,
            sw2,
            None,
            None,
            y,
            False,
            10.0,
            shared_mx=expected_mx,
            udma_stages=3,
        )
        with pytest.raises(ValueError, match="activation_clamp"):
            api.mega_moe(x, b.topk_idx, b.topk_weights, l1, l2, b, activation_clamp=float("nan"))
        if shared_precision:
            with pytest.raises(ValueError, match="original BF16"):
                api.fp8_fp4_mega_moe(y, l1, l2, b, sw1, sw2)
        else:
            stats = Tensor([0, 0], "int32")
            assert api.fp8_fp4_mega_moe(y, l1, l2, b, cumulative_local_expert_recv_stats=stats) is None
            assert plan.forward.call_args.args[14:] == (False, None)
            assert plan.forward.call_args.kwargs == {"shared_mx": (), "udma_stages": 3}
            assert stats.tolist() == [12, 22]
    finally:
        b.destroy()


def test_store_group_public_configuration_and_prepare_without_process_group(backend, monkeypatch):
    from ascend_deepep._store import StoreGroup

    stages = []
    group = StoreGroup(None, 0, 2, prefix="api-test")

    def gather(value, stage):
        stages.append(stage)
        return [value, value]

    group.all_gather = gather

    def forbidden(*args, **kwargs):
        pytest.fail("Store API accessed a ProcessGroup")

    monkeypatch.setattr(backend.dist, "get_world_size", forbidden)
    monkeypatch.setattr(backend.dist, "all_gather_object", forbidden)
    buffer = api.SymmBuffer(group, 4, 17, 2, 1024, 256, route_weight_before_quant=False, variable_token_counts=False)
    buffer.topk_idx.data[:] = [0, 1]
    buffer.topk_weights.data[:] = [0.4, 0.6]
    buffer.validate_inputs(17)
    buffer.prepare(17)
    buffer.destroy()
    assert stages == [
        "check:configuration",
        "check:input allocation",
        "check:input preflight",
        "check:prepare",
        "check:prepare BS=17",
    ]


def test_store_group_ep256_with_eight_bf16_experts_per_rank(backend, monkeypatch):
    group = api.StoreGroup(None, 255, 256, prefix="ep256", bf16=True)
    monkeypatch.setattr(group, "all_gather", lambda value, stage: [value] * group.size())
    backend.ext.bf16_enabled = True
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    options = dict(mma_type="bf16xbf16", need_grad=True, max_recv_tokens=128)
    with pytest.raises(ValueError, match="num_experts"):
        api.SymmBuffer(group, 256 * 9, 17, 2, 1024, 256, **options)
    for mma_type in ("fp8xfp4", "fp8xfp8"):
        with pytest.raises(ValueError, match="world_size"):
            api.SymmBuffer(group, 256 * 8, 17, 2, 1024, 256, mma_type=mma_type)
    buf = api.SymmBuffer(group, 256 * 8, 17, 2, 1024, 256, **options)
    try:
        backend.ext.bf16_buffer_size.assert_called_once_with(17, 1024, 256, 2, 256, 8, 128, True)
    finally:
        buf.destroy()


def test_non_finite_route_weights_and_bad_capacity_fail_before_launch(backend):
    backend.buffer.topk_weights.data[2, 0] = np.nan
    with pytest.raises(ValueError, match="token=2.*finite"):
        backend.buffer.validate_inputs(17)
    with pytest.raises(ValueError, match="prepare.*BS"):
        backend.buffer.prepare(18)
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


def test_plan_allocation_failure_is_collective_and_retryable(backend):
    plan_type = backend.ext.Plan

    def fail(*args):
        raise RuntimeError("workspace allocation failed")

    backend.ext.Plan = fail
    with pytest.raises(ValueError, match="rank=0: workspace allocation failed"):
        backend.buffer.prepare(17)
    assert backend.buffer._plan is None and backend.buffer._plan_bs is None
    backend.ext.Plan = plan_type
    backend.buffer.prepare(17)
    assert backend.buffer._plan_bs == 17


def _record_plan_kwargs(backend):
    recorded = {}
    original = backend.ext.Plan

    def plan(example, *args, **kwargs):
        recorded.clear()
        recorded.update(kwargs)
        return original(example, *args, **kwargs)

    backend.ext.Plan = plan
    return recorded


def test_prepare_negotiates_equal_protocol(backend):
    backend.buffer.variable_token_counts = True
    recorded = _record_plan_kwargs(backend)
    backend.buffer.prepare(17)
    assert recorded["protocol_bs"] == 17
    assert recorded["all_equal"] is True


def test_prepare_negotiates_ragged_protocol(backend, monkeypatch):
    backend.buffer.variable_token_counts = True
    recorded = _record_plan_kwargs(backend)
    gather = backend.dist.all_gather_object

    def ragged(output, value, **kwargs):
        if isinstance(value, tuple) and len(value) == 3 and isinstance(value[1], int):
            output[:] = [value, (None, 17, False)]
        else:
            gather(output, value, **kwargs)

    monkeypatch.setattr(backend.dist, "all_gather_object", ragged)
    backend.buffer.prepare(12)
    assert recorded["protocol_bs"] == 17
    assert recorded["all_equal"] is False


def test_urma_prepare_switches_on_peer_batch_changes(backend, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "auto")
    monkeypatch.setattr("deep_ep_experimental.megamoe.backend._board_supports_udma", lambda: True)
    backend.ext.urma_shape_supported = lambda *args: True
    group = api.StoreGroup(None, 0, 4, prefix="urma-prepare")
    peer_bs, fail = 1984, False

    def gather(value, stage):
        if stage == "check:prepare":
            return [value] + [(None, peer_bs, False)] * 3
        if fail and stage == "check:prepare complete":
            return [value, ("allocation failed", None), value, value]
        return [value] * 4

    group.all_gather = gather
    buf = api.SymmBuffer(group, 384, 4096, 6, 5120, 2304, num_shared_experts=1, variable_token_counts=True)
    try:
        # Rank 0 stays at the EP4 threshold while the other three ranks move across it.
        buf.prepare(2048)
        first = buf._plan
        assert buf._prepared_protocol.mean_bs == 2000
        assert buf._plan_key[1] == "mte" and first.plan_kwargs["protocol_bs"] == 2048

        peer_bs, fail = 2112, True
        with pytest.raises(ValueError, match="allocation failed"):
            buf.prepare(2048)
        assert buf._prepared_protocol.mean_bs == 2000 and buf._plan is first

        fail = False
        buf.prepare(2048)
        assert buf._prepared_protocol.mean_bs == 2096 and buf._prepared_protocol.bound == 4096
        assert buf._plan.plan_kwargs["backend"] == "urma"
        buf._prepare(2048)
        assert buf._plan_key[1] == "urma"

        peer_bs = 1984
        buf.prepare(2048)
        assert buf._prepared_protocol.mean_bs == 2000 and buf._plan is first
        buf._prepare(2048)
        assert buf._plan is first
    finally:
        buf.destroy()


def test_variable_protocol_is_bound_to_last_collective(backend, monkeypatch):
    b = api.SymmBuffer(backend.buffer.group, 4, 1024, 2, 1024, 256)
    peer_bs = 32
    peer_reuse = False
    gather = backend.dist.all_gather_object

    def peer(output, value, **kwargs):
        if isinstance(value, tuple) and len(value) == 3:
            output[:] = [value, (None, peer_bs, peer_reuse)]
        else:
            gather(output, value, **kwargs)

    monkeypatch.setattr(backend.dist, "all_gather_object", peer)
    try:
        # Direct calls before the first prepare always use capacity.
        for bs in (32, 65):
            b._prepare(bs)
            assert "protocol_bs" not in b._plan.plan_kwargs
        b.prepare(32)
        assert b._plan.plan_kwargs["all_equal"]
        with pytest.raises(ValueError, match="prepare on all ranks"):
            b._prepare(65)
        peer_bs = 64
        b.prepare(32)
        assert b._plan.plan_kwargs["protocol_bs"] == 64
        assert not b._plan.plan_kwargs["all_equal"]
        peer_bs = 65
        b.prepare(32)
        full = b._plan
        assert full.plan_kwargs["protocol_bs"] == 128
        full.flash_schedule = {"protocol_bs": 128}
        assert b.flash_schedule["max_bs"] == 65
        for peer_bs in (66, 67, 128):
            b.prepare(32)
            assert b._plan is full
            assert b.flash_schedule["max_bs"] == peer_bs
        peer_bs = 129
        b.prepare(32)
        assert b._plan is not full and b._plan.plan_kwargs["protocol_bs"] == 256
        peer_bs = 257
        b.prepare(32)
        assert b._plan.plan_kwargs["protocol_bs"] == 512
        for peer_bs, bound in ((1024, 1024), (32, 32), (64, 64), (922, 1024)):
            b.prepare(32)
            assert b._plan.plan_kwargs["protocol_bs"] == bound
        with pytest.raises(ValueError, match="equal BS"):
            b._prepare(32, legacy=True)
        b._agreed_ll = True
        b.prepare(32, reuse_ll=True)
        assert b._agreed_ll is None
        b._agreed_ll = peer_reuse = True
        b.prepare(32, reuse_ll=True)
        assert b._agreed_ll is True
        b.prepare(32)
        assert b._agreed_ll is None
    finally:
        b.destroy()


@pytest.mark.parametrize("options", [{}, {"route_weight_before_quant": False, "variable_token_counts": False}])
def test_legacy_fp4_shared_uses_fixed_post_plan(backend, monkeypatch, options):
    b = api.SymmBuffer(backend.buffer.group, 4, 17, 2, 1024, 256, 1, **options)
    original = backend.ext.Plan

    def plan(*args, **kwargs):
        result = original(*args, **kwargs)
        result.flags = args[13:15]
        result.optimized_available = True
        return result

    monkeypatch.setattr(backend.ext, "Plan", plan)
    try:
        b.prepare(17)
        first = b._plan
        shared = [(w[:1], s[:1]) for w, s in weights()]
        for w, _ in shared:
            w.npu_format = 50
        api.fp8_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), *weights(), b, *shared)
        assert b._plan.flags == (False, False)
        b.prepare(17)
        assert b._plan is first
    finally:
        b.destroy()


@pytest.mark.parametrize("options", [{"route_weight_before_quant": True}, {"variable_token_counts": True}])
def test_explicit_wave_features_never_silently_use_legacy(backend, options):
    b = api.SymmBuffer(backend.buffer.group, 4, 17, 2, 1024, 256, **options)
    try:
        b.prepare(17)
        with pytest.raises(ValueError, match="Legacy A8W4"):
            api.fp8_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), *weights(), b)
    finally:
        b.destroy()


def test_failed_collective_keeps_previous_protocol(backend, monkeypatch):
    b = backend.buffer
    b.variable_token_counts = True
    b.prepare(17)
    previous = b._plan
    gather = backend.dist.all_gather_object

    def fail_complete(output, value, **kwargs):
        if value == (None, None):
            output[:] = [value, ("allocation failed", None)]
        else:
            gather(output, value, **kwargs)

    monkeypatch.setattr(backend.dist, "all_gather_object", fail_complete)
    with pytest.raises(ValueError, match="allocation failed"):
        b.prepare(16)
    b._prepare(17)
    assert b._plan is previous
    with pytest.raises(ValueError, match="prepare on all ranks"):
        b._prepare(16)
    with pytest.raises(ValueError, match="prepare.*BS"):
        b.prepare(None)


def test_fixed_count_prepare_keeps_capacity_fallback(backend):
    recorded = _record_plan_kwargs(backend)
    backend.buffer.prepare(17)
    assert "protocol_bs" not in recorded and "all_equal" not in recorded


@pytest.mark.parametrize("need_grad,capacity", [(False, None), (False, 80), (True, 80), (True, None)])
def test_bf16_receive_capacity(backend, need_grad, capacity):
    args = (backend.buffer.group, 8, 17, 3, 1024, 256)
    backend.ext.bf16_enabled = True
    backend.ext._inference_max_recv_tokens = Mock(return_value=102)
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    options = {} if capacity is None else {"max_recv_tokens": capacity}
    if need_grad and capacity is None:
        with pytest.raises(ValueError, match="max_recv_tokens"):
            api.SymmBuffer(*args, mma_type="bf16xbf16", need_grad=True, **options)
        backend.ext._inference_max_recv_tokens.assert_not_called()
        backend.ext.bf16_buffer_size.assert_not_called()
        return

    buf = api.SymmBuffer(*args, mma_type="bf16xbf16", need_grad=need_grad, **options)
    try:
        if capacity is None:
            backend.ext._inference_max_recv_tokens.assert_called_once_with(17, 2, 3, 4)
            assert buf.max_recv_tokens == 102
        else:
            backend.ext._inference_max_recv_tokens.assert_not_called()
            assert buf.max_recv_tokens == capacity
        backend.ext.bf16_buffer_size.assert_called_once_with(17, 1024, 256, 3, 2, 4, buf.max_recv_tokens, need_grad)
    finally:
        buf.destroy()


def test_urma_clos_env_validation_and_consensus(backend, monkeypatch):
    class Group4(backend.dist.ProcessGroup):
        def size(self):
            return 4

    def gather4(out, val, **kwargs):
        out[:] = [val] * 4

    monkeypatch.setattr(backend.dist, "get_world_size", lambda _: 4)
    monkeypatch.setattr(backend.dist, "all_gather_object", gather4)
    monkeypatch.setattr("deep_ep_experimental.megamoe.backend._board_supports_udma", lambda: True)
    orig_plan = backend.ext.Plan
    backend.ext.Plan = lambda example, *args, **kwargs: orig_plan(example, *args)
    backend.ext.urma_shape_supported = lambda *args: True
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "urma")

    def make_urma_buf():
        buf = api.SymmBuffer(Group4(), 16, 128, 2, 1024, 256, route_weight_before_quant=False)
        buf.topk_idx.data[:] = [0, 1]
        buf.topk_weights.data[:] = [0.4, 0.6]
        return buf

    monkeypatch.delenv("DEEPEP_MEGAMOE_URMA_CLOS", raising=False)
    b0 = make_urma_buf()
    try:
        assert b0._urma_clos is False
        b0.prepare(16)
        monkeypatch.setenv("DEEPEP_MEGAMOE_URMA_CLOS", "1")
        with pytest.raises(ValueError, match="DEEPEP_MEGAMOE_URMA_CLOS changed"):
            b0.prepare(16)
        with pytest.raises(ValueError, match="DEEPEP_MEGAMOE_URMA_CLOS changed"):
            b0.prepare(32)
    finally:
        b0.destroy()

    monkeypatch.setenv("DEEPEP_MEGAMOE_URMA_CLOS", "0")
    b_zero = make_urma_buf()
    try:
        assert b_zero._urma_clos is False
    finally:
        b_zero.destroy()

    monkeypatch.setenv("DEEPEP_MEGAMOE_URMA_CLOS", " 1 ")
    b1 = make_urma_buf()
    try:
        assert b1._urma_clos is True
    finally:
        b1.destroy()

    monkeypatch.setenv("DEEPEP_MEGAMOE_URMA_CLOS", "invalid")
    with pytest.raises(ValueError, match="DEEPEP_MEGAMOE_URMA_CLOS must be 0 or 1"):
        make_urma_buf()

    monkeypatch.setenv("DEEPEP_MEGAMOE_URMA_CLOS", "1")
    orig_gather = backend.dist.all_gather_object

    def disagree(dest, value, **kwargs):
        other = (value[0], value[1][:-1] + (False,)) if isinstance(value[1], tuple) else value
        dest[:] = [value, other] + [value] * (len(dest) - 2)

    backend.dist.all_gather_object = disagree
    try:
        with pytest.raises(ValueError, match="ranks disagree"):
            make_urma_buf()
    finally:
        backend.dist.all_gather_object = orig_gather


@pytest.mark.parametrize("tokens", [16384, 16385, 49152, 65536])
def test_bf16_large_source_capacity_reaches_native(backend, tokens):
    backend.ext.bf16_enabled = True
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    buf = api.SymmBuffer(
        backend.buffer.group,
        4,
        tokens,
        2,
        1024,
        256,
        mma_type="bf16xbf16",
        need_grad=True,
        max_recv_tokens=4 * tokens,
    )
    try:
        assert buf.num_max_tokens_per_rank == tokens
        backend.ext.bf16_buffer_size.assert_called_once_with(tokens, 1024, 256, 2, 2, 2, 4 * tokens, True)
    finally:
        buf.destroy()


@pytest.mark.parametrize("tokens", [0, 65537])
def test_bf16_invalid_source_capacity_fails_before_native(backend, tokens):
    backend.ext.bf16_enabled = True
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    with pytest.raises(ValueError, match=r"num_max_tokens_per_rank.*\[1, 65536\]"):
        api.SymmBuffer(
            backend.buffer.group,
            4,
            tokens,
            2,
            1024,
            256,
            mma_type="bf16xbf16",
            need_grad=True,
            max_recv_tokens=128,
        )
    backend.ext.bf16_buffer_size.assert_not_called()
