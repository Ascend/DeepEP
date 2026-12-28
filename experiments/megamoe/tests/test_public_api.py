# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

from contextlib import nullcontext
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api, build_mode
from api_test_support import Tensor, quantized_backend as quantized_backend, weights
from deep_ep_experimental.megamoe.validation import collective_check


def test_legacy_extension_defaults_to_full(backend):
    assert not hasattr(backend.ext, "build_mode")
    assert build_mode() == "full"


@pytest.mark.parametrize("mode", ["full", "train", "w8a8_train", "bf16_train"])
@pytest.mark.parametrize(
    "mma_type,need_grad,supported",
    [
        ("fp8xfp4", False, {"full"}),
        ("fp8xfp8", False, {"full"}),
        ("bf16xbf16", False, {"full"}),
        ("fp8xfp8", True, {"full", "train", "w8a8_train"}),
        ("bf16xbf16", True, {"full", "train", "bf16_train"}),
    ],
)
def test_build_mode_buffer_contract(backend, monkeypatch, mode, mma_type, need_grad, supported):
    ext = backend.ext
    ext.build_mode = mode
    ext.bf16_enabled = mode != "w8a8_train"
    ext.quantized_enabled = mode == "full"
    if ext.quantized_enabled:
        ext._inference_max_recv_tokens = Mock(return_value=34)
    else:
        del ext.buffer_size
    if ext.bf16_enabled:
        ext.bf16_buffer_size = Mock(return_value=2 << 20)
    if mode != "bf16_train":
        ext.w8a8_training_buffer_size = Mock(return_value=2 << 20)
        ext.w8a8_backward_buffer_size = Mock(return_value=2 << 20)

    assert build_mode() == mode
    args = (backend.buffer.group, 4, 17, 2, 1024, 256)
    kwargs = dict(mma_type=mma_type, need_grad=need_grad, ranks_per_node=2)
    if mma_type == "bf16xbf16" and need_grad:
        kwargs["max_recv_tokens"] = 34
    if mode not in supported:
        runtime = Mock()
        monkeypatch.setattr(api, "_MegaRuntime", runtime)
        with pytest.raises(ValueError, match=f"DEEPEP_MEGAMOE_BUILD_MODE={mode} does not include"):
            api.SymmBuffer(*args, **kwargs)
        runtime.assert_not_called()
        return
    buf = api.SymmBuffer(*args, **kwargs)
    buf.destroy()


@pytest.mark.parametrize("mma_type", ["bf16xbf16", "fp8xfp8"])
def test_inference_combine_transport(backend, mma_type):
    backend.ext.bf16_enabled = True
    backend.ext.bf16_buffer_size = Mock(return_value=2 << 20)
    backend.ext.training_udma_qps = Mock(return_value=32)
    kwargs = {"mma_type": mma_type, "need_grad": False}
    if mma_type == "bf16xbf16":
        kwargs["max_recv_tokens"] = 34
    args = (backend.buffer.group, 4, 17, 2, 1024, 256)
    for engine, mask in ((None, 0), ("mte", 0), ("udma", 2)):
        buf = api.SymmBuffer(*args, forward_combine=engine, **kwargs)
        try:
            assert buf._udma_stages == mask
            assert buf.ranks_per_node == 0
        finally:
            buf.destroy()
    with pytest.raises(ValueError, match="backward stages require training"):
        api.SymmBuffer(*args, backward_combine="udma", **kwargs)


@pytest.mark.parametrize(
    "world,ranks_per_node,expected",
    [(2, 0, 0), (2, 1, 1), (2, 2, 2), (8, None, 8), (32, None, 8), (64, None, 8), (128, None, 8),
     (32, 0, 0), (32, 4, 4)],
)
def test_w8a8_backward_plan_receives_buffer_topology(backend, monkeypatch, world, ranks_per_node, expected):
    def gather(output, value, **kwargs):
        output[:] = [value] * world

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    backend.dist.get_world_size = lambda _: world
    backend.dist.all_gather_object = gather
    backend.ext.w8a8_training_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_backward_buffer_size = Mock(return_value=2 << 20)
    backend.ext.W8A8BackwardPlan = Mock()
    group = backend.buffer.group
    topology = {} if ranks_per_node is None else {"ranks_per_node": ranks_per_node}
    buffer = api.SymmBuffer(
        group, world * 2, 17, 2, 1024, 256, mma_type="fp8xfp8", need_grad=True, **topology
    )
    try:
        assert buffer.ranks_per_node == expected
        buffer._runtime.world_size = world
        buffer._prepare_w8a8_backward(buffer.x)
        assert backend.ext.W8A8BackwardPlan.call_args.args[-1] == expected
    finally:
        buffer.destroy()


@pytest.mark.parametrize(
    "world, udma, stage_override, expected_mask",
    [
        (32, True, None, 31),
        (64, True, None, 31),
        (64, False, None, 0),
        (64, True, "mte", 30),
    ],
)
def test_w8a8_training_transport_default(backend, world, udma, stage_override, expected_mask):
    def gather(output, value, **kwargs):
        output[:] = [value] * world

    backend.dist.get_world_size = lambda _: world
    backend.dist.all_gather_object = gather
    backend.ext.w8a8_training_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_backward_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_default_udma_stages = 31
    if udma:
        backend.ext.training_udma_qps = Mock(return_value=32)

    buffer = api.SymmBuffer(
        backend.buffer.group, world * 8, 17, 8, 7168, 2560, mma_type="fp8xfp8", need_grad=True,
        forward_dispatch=stage_override, save_dispatched_x=False,
    )
    try:
        assert buffer._udma_stages == expected_mask
    finally:
        buffer.destroy()


def test_w8a8_flexbal_reads_default_planner_from_environment(backend, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_FLEXBAL_PLANNER", "owner_cost")
    with pytest.raises(ValueError, match="owner_cost requires EP32"):
        api.SymmBuffer(
            backend.buffer.group, 4, 17, 2, 1024, 256,
            mma_type="fp8xfp8", need_grad=True, flexbal=True, flexbal_proportional=True,
        )


@pytest.mark.parametrize("flexbal", [False, True])
@pytest.mark.parametrize("buffered", [False, True])
def test_w8a8_entry_selects_flexbal_only_when_enabled(backend, monkeypatch, flexbal, buffered):
    run_upstream, run_flexbal = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "deep_ep_experimental.megamoe._w8a8", SimpleNamespace(run=run_upstream))
    monkeypatch.setitem(sys.modules, "deep_ep_experimental.megamoe._w8a8_flexbal", SimpleNamespace(run=run_flexbal))
    buffer = backend.buffer
    x = Tensor(np.zeros((2, buffer.hidden)), "bfloat16")
    y = Tensor(np.zeros_like(x.data), "bfloat16")
    ids = Tensor(np.zeros((2, buffer.num_topk)), "int32")
    probs = Tensor(np.ones_like(ids.data), "float32")
    with monkeypatch.context() as patch:
        patch.setattr(buffer, "_w8a8_training", True)
        patch.setattr(buffer, "flexbal", flexbal)
        if buffered:
            api.fp8_fp4_mega_moe(y, None, None, buffer, x=x)
        else:
            api.mega_moe(x, ids, probs, None, None, buffer, out=y)

    expected, other = (run_flexbal, run_upstream) if flexbal else (run_upstream, run_flexbal)
    expected.assert_called_once()
    assert expected.call_args.args[0] is y
    assert expected.call_args.args[1] is x
    other.assert_not_called()


def _mock_w8a8_flexbal(backend, monkeypatch, world):
    import torch

    def gather(output, value, **kwargs):
        output[:] = [value] * world

    backend.dist.get_world_size = lambda _: world
    backend.dist.all_gather_object = gather
    backend.ext.w8a8_training_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_backward_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_default_udma_stages = 31
    backend.ext.training_udma_qps = Mock(return_value=32)
    backend.ext.w8a8_balance_protocol = 5
    arena = Mock()
    arena.size = 6 * 3 * 1024 * 256 * 33 // 32
    arena.local_address.return_value = 0x100000
    arena.symmetric_address.return_value = 0x400000
    native = api.require_native("MegaMoE")
    native._SymmetricWeightArena = Mock(return_value=arena)
    monkeypatch.setattr(api, "require_native", lambda _: native)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    backend.ext.bf16_balance_buffer_size = Mock(return_value=2 << 20)
    backend.ext.rank_planner_window_size = Mock(return_value=8192)
    backend.ext.BalancePlan = Mock()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Stream=Mock()), raising=False)
    runtime = api._MegaRuntime

    class Runtime(runtime):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rank = world - 1
            self.world_size = world

    monkeypatch.setattr(api, "_MegaRuntime", Runtime)
    backend.ext.W8A8BackwardPlan = Mock()
    return native, arena


@pytest.mark.parametrize(
    "world,ranks_per_node,expected,costs",
    [(2, None, 2, None), (3, 1, 1, None), (4, None, 4, None), (8, 8, 8, None), (9, None, 0, None),
     (16, 8, 8, None), (32, 8, 8, None), (64, 8, 8, None), (128, 8, 8, None),
     (8, 8, 8, (533, 189180, 108134, 496463)), (8, 8, 8, [533, 189180, 108134, 496463, 136448])],
)
@pytest.mark.parametrize("fused", [False, True])
def test_w8a8_flexbal_uses_the_group_world_size(backend, monkeypatch, world, ranks_per_node, expected, costs, fused):
    native, arena = _mock_w8a8_flexbal(backend, monkeypatch, world)
    buffer = api.SymmBuffer(
        backend.buffer.group, world * 3, 17, 2, 1024, 256, mma_type="fp8xfp8", need_grad=True,
        ranks_per_node=ranks_per_node, flexbal=True, flexbal_proportional=True, max_recv_tokens=64,
        num_shared_experts=int(fused), fuse_shared_and_redispatch=fused, flexbal_cost_ns=costs,
    )
    try:
        assert buffer.ranks_per_node == expected
        native._SymmetricWeightArena.assert_called_once_with(arena.size, 0)
        assert buffer._symmetric_weight_range == (0x100000, 0x400000, arena.size)
        backend.ext.rank_planner_window_size.assert_called_once_with(world, 3)
        backend.ext.bf16_balance_buffer_size.assert_called_once_with(world, 1024, 256, 3, 3)
        backend.ext.w8a8_training_buffer_size.assert_called_once_with(world, 6, 17, 2, 1024, False)
        assert backend.ext.BalancePlan.call_args.args[3:5] == (world - 1, world)
        if costs is None:
            assert buffer.flexbal_cost_ns is None
            buffer._balance.enable_rank_planner.assert_called_once_with()
        else:
            normalized = tuple(costs) + ((0,) if len(costs) == 4 else ())
            assert buffer.flexbal_cost_ns == normalized
            buffer._balance.enable_rank_planner.assert_called_once_with(cost_ns=normalized)
        backend.ext.W8A8BackwardPlan.assert_called_once()
        assert buffer._prepare_w8a8_backward(buffer.x) is backend.ext.W8A8BackwardPlan.return_value
        assert buffer._udma_stages == 31 and buffer._w8a8_standalone
        assert buffer.gmm1_save_type == buffer.shared_gmm1_save_type == "bf16"
        assert api._flexbal_direct_home(buffer) is fused
        assert buffer._p1_udma_replica_pipeline is fused
    finally:
        buffer.destroy()


@pytest.mark.parametrize("mode", ["flexbal_dev", "flexbal_train"])
@pytest.mark.parametrize("save", [None, "mxfp8"])
@pytest.mark.parametrize("tokens", [4096, 8192])
def test_flexbal_train_registration_lifecycle(backend, monkeypatch, mode, save, tokens):
    from deep_ep_experimental.megamoe import FlexBalTrain, flexbal

    backend.ext.build_mode = mode
    group = backend.buffer.group
    group.size = lambda: 32
    buffer = Mock(hidden=3584, intermediate_hidden=1792)
    monkeypatch.setattr(flexbal, "SymmBuffer", Mock(return_value=buffer))
    prepare = Mock(return_value=object())
    monkeypatch.setattr(flexbal, "prepare_w8a8_weights", prepare)
    run = Mock(return_value=("result", None))
    monkeypatch.setitem(sys.modules, "deep_ep_experimental.megamoe._w8a8_flexbal", SimpleNamespace(run=run))

    def bf16(*shape):
        return SimpleNamespace(shape=shape, _version=0, device="npu:0", dtype="bfloat16",
                               is_contiguous=lambda: True, is_inference=lambda: False)

    weights = bf16(8, 3584, 3584), bf16(8, 3584, 1792), bf16(1, 3584, 3584), bf16(1, 3584, 1792)
    x = bf16(tokens, 3584)
    options = {} if save is None else {"gmm1_save_type": save}
    layer = FlexBalTrain(group, max_recv_tokens=78080, **options)
    with pytest.raises(RuntimeError, match="prepare"):
        layer(x, None, None)
    layer.prepare(x, *weights)
    from deep_ep_experimental.megamoe.validation import resolve_weight_grad_dtype
    import torch

    assert flexbal.SymmBuffer.call_args.kwargs["gmm1_save_type"] == (save or "bf16")
    assert flexbal.SymmBuffer.call_args.kwargs["shared_gmm1_save_type"] == "bf16"
    assert flexbal.SymmBuffer.call_args.args[2] == tokens
    probs = Tensor(np.ones((tokens, 8)), torch.float32)
    assert layer(x, "ids", probs, out="out", activation_clamp=10) == "result"
    assert run.call_args.args[3] is probs
    assert run.call_args.args[8] == 10
    assert resolve_weight_grad_dtype(run.call_args.kwargs["weight_grad_dtype"],
                                     run.call_args.kwargs["weight_grad_out"]) == torch.float32
    probs = Tensor(np.ones((tokens, 8)), torch.bfloat16)
    assert layer(x, "ids", probs, out="out", weight_grad_dtype=torch.bfloat16) == "result"
    assert run.call_args.args[3] is probs
    assert run.call_args.args[8] is None
    assert run.call_args.kwargs["weight_grad_dtype"] == torch.bfloat16
    assert run.call_args.args[-1] is prepare.return_value
    assert prepare.call_count == 1 and run.call_count == 2
    weights[0]._version += 1
    with pytest.raises(RuntimeError, match="changed"):
        layer(x, None, None)
    layer.prepare(x, *weights)
    assert prepare.call_count == 2
    prepare.side_effect = ValueError("weight failure")
    with pytest.raises(ValueError, match="weight failure"):
        layer.prepare(x, *weights)
    with pytest.raises(RuntimeError, match="prepare"):
        layer(x, None, None)
    layer.close()
    layer.close()
    buffer.destroy.assert_called_once()


def _product_buffer(backend, **updates):
    options = dict(num_experts=256, num_max_tokens_per_rank=4096, num_topk=8,
                   hidden=3584, intermediate_hidden=1792, mma_type="fp8xfp8", need_grad=True,
                   flexbal=True, flexbal_proportional=True, max_recv_tokens=78080, num_shared_experts=1,
                   fuse_shared_and_redispatch=True, shared_weight_quant="2d")
    return api.SymmBuffer(backend.buffer.group, **{**options, **updates})


@pytest.mark.parametrize("save", ["bf16", "mxfp8"])
@pytest.mark.parametrize("tokens,capacity", [(4096, 37888), (8192, 75520)])
def test_flexbal_train_ep32_provider_entry(backend, monkeypatch, save, tokens, capacity):
    """Exercise the framework API through its call to the FlexBal autograd adapter."""
    import torch

    _, arena = _mock_w8a8_flexbal(backend, monkeypatch, 32)
    backend.ext.build_mode = "flexbal_train"
    arena.size = 6 * 8 * 3584 * 1792 * 33 // 32
    run = Mock()
    monkeypatch.setitem(sys.modules, "deep_ep_experimental.megamoe._w8a8_flexbal", SimpleNamespace(run=run))
    buf = _product_buffer(backend, num_max_tokens_per_rank=tokens, max_recv_tokens=None, symmetric_weight_layers=1,
                          flexbal_planner="device", gmm1_save_type=save)
    try:
        assert build_mode() == "flexbal_train"
        assert buf.max_recv_tokens == capacity and buf.ranks_per_node == 8
        assert buf.gmm1_save_type == save and buf.shared_gmm1_save_type == "bf16"
        assert buf._p1_udma_replica_pipeline and buf._udma_stages == 31 and not buf.save_dispatched_x
        assert buf.topk_weights.dtype == "float32"
        provider, snapshot = Mock(), (object(), object())
        outputs = tuple(Mock(dtype=torch.float32) for _ in range(4))
        api.fp8_fp4_mega_moe(
            torch.empty_like(buf.x, dtype=torch.bfloat16), "w1", "w2", buf, "sw1", "sw2",
            activation_clamp=10.0, prepared_weights=snapshot,
            weight_grad_out=outputs, backward_weights_provider=provider,
        )
        provider.assert_not_called()
        args, kwargs = run.call_args
        assert args[3] is buf.topk_weights and args[8:12] == (10.0, "sw1", "sw2", snapshot)
        assert kwargs["backward_weights_provider"] is provider and kwargs["weight_grad_out"] is outputs
    finally:
        buf.destroy()


@pytest.mark.parametrize("world", [2, 4, 8, 16, 32, 64, 128])
@pytest.mark.parametrize("h,f", [(3584, 1792), (7168, 2560)])
@pytest.mark.parametrize("save", [None, "mxfp8"])
@pytest.mark.parametrize("tokens", [2048, 4096, 8192])
def test_flexbal_product_layout(backend, monkeypatch, world, h, f, save, tokens):
    _, arena = _mock_w8a8_flexbal(backend, monkeypatch, world)
    backend.ext.build_mode = "flexbal_dev"
    home = 256 // world
    arena.size = 6 * home * h * f * 33 // 32
    options = {} if save is None else {"gmm1_save_type": save}
    buf = _product_buffer(backend, hidden=h, intermediate_hidden=f, num_max_tokens_per_rank=tokens, **options)
    try:
        assert buf.gmm1_save_type == (save or "bf16")
        assert buf.shared_gmm1_save_type == "bf16"
        assert buf.topk_weights.dtype == "float32"
        assert buf._udma_stages == 31 and buf._p1_udma_replica_pipeline
        assert buf.max_recv_tokens == min(78080, tokens * world * min(8, 2 * home))
        backend.ext.bf16_balance_buffer_size.assert_called_once_with(world, h, f, home, home)
        backend.ext.w8a8_training_buffer_size.assert_called_once_with(world, 2 * home, tokens, 8, h, False)
        backend.ext.w8a8_backward_buffer_size.assert_called_once_with(world, 2 * home, tokens, 8, h, True)
        buf._runtime.use_caller_stream = Mock()
        with pytest.raises(ValueError, match="full configured batch"):
            buf.prepare(tokens - 256)
    finally:
        buf.destroy()


@pytest.mark.parametrize("world,e,m,k,h,f", [(64, 384, 6144, 6, 7168, 2304), (16, 48, 2048, 2, 1024, 256)])
def test_flexbal_aligned_training_shapes(backend, monkeypatch, world, e, m, k, h, f):
    _, arena = _mock_w8a8_flexbal(backend, monkeypatch, world)
    backend.ext.build_mode = "flexbal_dev"
    arena.size = 6 * (e // world) * h * f * 33 // 32
    buf = _product_buffer(backend, num_experts=e, num_topk=k, num_max_tokens_per_rank=m,
                          hidden=h, intermediate_hidden=f)
    try:
        assert buf.max_recv_tokens >= m * k
        assert buf._udma_stages == 31
    finally:
        buf.destroy()


@pytest.mark.parametrize("updates", [
    dict(num_max_tokens_per_rank=8191),
    dict(num_max_tokens_per_rank=8448), dict(num_max_tokens_per_rank=8192, max_recv_tokens=65535),
    dict(flexbal_proportional=False), dict(flexbal_planner="owner_cost"),
    dict(gmm1_save_type="none"), dict(shared_gmm1_save_type="mxfp8"),
    dict(dispatch_bf16=True), dict(backward_combine="mte"), dict(shared_weight_quant="1d"),
])
def test_flexbal_product_rejects_before_allocation(backend, monkeypatch, updates):
    _mock_w8a8_flexbal(backend, monkeypatch, 32)
    backend.ext.build_mode = "flexbal_dev"
    with pytest.raises(ValueError, match="flexbal_dev"):
        _product_buffer(backend, **updates)
    backend.ext.w8a8_training_buffer_size.assert_not_called()


@pytest.mark.parametrize("routed", ["none", "bf16", "mxfp8"])
@pytest.mark.parametrize("shared", ["none", "bf16", "mxfp8"])
def test_flexbal_replica_pipeline_save_modes(backend, monkeypatch, routed, shared):
    _mock_w8a8_flexbal(backend, monkeypatch, 16)
    buffer = api.SymmBuffer(
        backend.buffer.group, 48, 512, 2, 1024, 256, mma_type="fp8xfp8", need_grad=True,
        ranks_per_node=8, flexbal=True, max_recv_tokens=2048, num_shared_experts=1,
        fuse_shared_and_redispatch=True, gmm1_save_type=routed, shared_gmm1_save_type=shared,
    )
    try:
        assert api._flexbal_direct_home(buffer) is (routed != "none")
        assert buffer._p1_udma_replica_pipeline is (routed != "none" and shared != "none")
    finally:
        buffer.destroy()


@pytest.mark.parametrize("world,flexbal,fixed,costs", [
    (16, True, False, (1, 0, 0, 0)), (8, False, False, (1, 0, 0, 0)), (8, True, True, (1, 0, 0, 0)),
    (8, True, False, ()), (8, True, False, (1, 2, 3)), (8, True, False, (1, 2, 3, 4, 5, 6)),
    (8, True, False, (0, 1, 2, 3)), (8, True, False, (1, -1, 2, 3)), (8, True, False, (1, 2, 3, 4, -1)),
    (8, True, False, (True, 1, 1, 1)), (8, True, False, (1, 1, 1 << 31, 1)),
])
def test_cost_placement_rejected_before_allocating(backend, world, flexbal, fixed, costs):
    def gather(output, value, **kwargs):
        output[:] = [value] * world

    backend.dist.get_world_size = lambda _: world
    backend.dist.all_gather_object = gather
    with pytest.raises(ValueError, match="flexbal_cost_ns"):
        api.SymmBuffer(backend.buffer.group, world * 3, 17, 2, 1024, 256, mma_type="fp8xfp8",
                       need_grad=True, flexbal=flexbal, max_recv_tokens=64, flexbal_fixed_owner=fixed,
                       flexbal_cost_ns=costs)


def test_cost_placement_requires_identical_costs_on_all_ranks(backend):
    def disagree(output, value, **kwargs):
        error, signature = value
        assert error is None and signature[-1] == (1, 2, 3, 4, 0)
        output[:] = [value] * 8
        output[-1] = (None, signature[:-1] + (None,))

    backend.dist.get_world_size = lambda _: 8
    backend.dist.all_gather_object = disagree
    with pytest.raises(ValueError, match="ranks disagree"):
        api.SymmBuffer(backend.buffer.group, 24, 17, 2, 1024, 256, mma_type="fp8xfp8",
                       need_grad=True, flexbal=True, max_recv_tokens=64, flexbal_cost_ns=(1, 2, 3, 4))


@pytest.fixture
def w8a8_ep64(backend):
    def gather(output, value, **kwargs):
        output[:] = [value] * 64

    backend.dist.get_world_size = lambda _: 64
    backend.dist.all_gather_object = Mock(side_effect=gather)
    backend.ext.w8a8_training_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_backward_buffer_size = Mock(return_value=2 << 20)
    backend.ext.w8a8_default_udma_stages = 31
    backend.ext.training_udma_qps = Mock(return_value=32)
    backend.ext.W8A8BackwardPlan = Mock()

    def buffer(**overrides):
        options = dict(mma_type="fp8xfp8", need_grad=True, ranks_per_node=8, save_dispatched_x=False)
        options.update(overrides)
        return api.SymmBuffer(backend.buffer.group, 64 * 4, 17, 8, 7168, 2560, **options)

    return buffer


@pytest.mark.parametrize("routed", [None, "none", "bf16", "mxfp8"])
@pytest.mark.parametrize("shared", [None, "none", "bf16", "mxfp8"])
def test_w8a8_independent_gate_up_modes(w8a8_ep64, routed, shared):
    buffer = w8a8_ep64(num_shared_experts=1, gmm1_save_type=routed, shared_gmm1_save_type=shared)
    try:
        assert buffer.gmm1_save_type == (routed or "bf16")
        assert buffer.shared_gmm1_save_type == (shared or "bf16")
        assert buffer.save_shared_gate_up == (shared != "none")
    finally:
        buffer.destroy()


def test_w8a8_save_defaults_match_benchmark(w8a8_ep64, monkeypatch):
    from experiments.megamoe.tests.w8a8.run_training import arguments

    monkeypatch.setattr("sys.argv", ["run_training", "--shared-expert", "fused", "--output", "results"])
    args = arguments()
    buffer = w8a8_ep64(num_shared_experts=1)
    try:
        assert args.routing_mode == "balanced"
        assert args.save_gmm1_output == buffer.gmm1_save_type == "bf16"
        assert args.shared_gmm1_save_type == buffer.shared_gmm1_save_type == "bf16"
        assert args.shared_precision == buffer.shared_precision == "mxfp8"
    finally:
        buffer.destroy()


def test_w8a8_legacy_shared_flag_and_invalid_modes(w8a8_ep64):
    buffer = w8a8_ep64(num_shared_experts=1, save_shared_gate_up=False)
    try:
        assert buffer.shared_gmm1_save_type == "none"
    finally:
        buffer.destroy()
    with pytest.raises(ValueError, match="shared_gmm1_save_type"):
        w8a8_ep64(shared_gmm1_save_type="fp32")
    with pytest.raises(ValueError, match="conflicts"):
        w8a8_ep64(save_shared_gate_up=False, shared_gmm1_save_type="bf16")
    with pytest.raises(ValueError, match="UDMA dY"):
        w8a8_ep64(gmm1_save_type="none", backward_dispatch_qp_weights=(3, 1) * 16)


@pytest.mark.parametrize("save_type", ["mxfp8", "bf16"])
def test_w8a8_backward_dispatch_qp_weights_are_rank_local(backend, w8a8_ep64, save_type):
    signatures = []
    for qp_weights in (None, (3, 1) * 16, (1, 3) * 16):
        backend.dist.all_gather_object.reset_mock()
        options = {} if qp_weights is None else {"backward_dispatch_qp_weights": qp_weights}
        buffer = w8a8_ep64(gmm1_save_type=save_type, **options)
        try:
            configuration = backend.dist.all_gather_object.call_args_list[0].args[1]
            assert configuration[0] is None
            signatures.append(configuration[1])
            buffer._runtime.world_size = 64
            buffer._prepare_w8a8_backward(buffer.x)
            expected = {} if qp_weights is None else {"dispatch_qp_weights": qp_weights}
            assert backend.ext.W8A8BackwardPlan.call_args.kwargs == expected
        finally:
            buffer.destroy()
    assert signatures[0] == signatures[1] == signatures[2]


def _qp_route(peer, qp, plane, ports):
    return (
        f'UDMA route selected, myRank 0, targetRank {peer}, routeIdx {qp}, '
        f'netType 1, netLayer 1, netInstanceId "pod", planeId "{plane}", portCount {ports},\n'
    ).encode()


@pytest.mark.parametrize("capture, expected", [
    ("complete", (3, 1) * 16),
    ("uneven", (63,) * 8 + (11,) * 21 + (63,) * 3),
    ("conflict", ()),
    ("missing", ()),
    ("equal", ()),
    ("port-weighted", ()),
])
def test_auto_qp_weights_use_only_current_runtime_routes(backend, w8a8_ep64, monkeypatch, tmp_path, capture, expected):
    monkeypatch.setenv("SHMEM_LOG_PATH", str(tmp_path))
    monkeypatch.setenv("SHMEM_LOG_TO_STDOUT", "0")
    log = tmp_path / f"aclshmem_{os.getpid()}_20261206000000.log"
    log.write_bytes(_qp_route(8, 0, "old", 99))
    runtime = api._MegaRuntime

    class Runtime(runtime):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.rank, self.world_size = 0, 64
            with log.open("ab") as output:
                for peer in range(8, 64):
                    for qp in range(32):
                        if capture == "missing" and (peer, qp) == (63, 31):
                            continue
                        if capture == "port-weighted":
                            narrow = qp % 4 == 3
                        else:
                            narrow = (8 <= qp < 29) if capture == "uneven" else qp % 2
                        ports = 2 if narrow or capture == "equal" else 6
                        output.write(_qp_route(peer, qp, int(narrow), ports))
                if capture == "conflict":
                    output.write(_qp_route(8, 0, "conflict", 1))

    monkeypatch.setattr(api, "_MegaRuntime", Runtime)
    buffer = w8a8_ep64(backward_dispatch_qp_weights="auto")
    try:
        buffer._prepare_w8a8_backward(buffer.x)
        assert backend.ext.W8A8BackwardPlan.call_args.kwargs == (
            {"dispatch_qp_weights": expected} if expected else {}
        )
    finally:
        buffer.destroy()


@pytest.mark.parametrize(
    "qp_weights, overrides, message",
    [
        ((3, 1), {}, "one weight per local QP"),
        ((3, 1) * 16, {"backward_dispatch": "mte"}, "UDMA dY Dispatch"),
        ((3, 1) * 16, {"ranks_per_node": 0}, "multi-node EP group"),
        ((0,) * 32, {}, "backward_dispatch_qp_weights entry"),
        ((256,) * 32, {}, "backward_dispatch_qp_weights entry"),
        ((True,) * 32, {}, "backward_dispatch_qp_weights entry"),
    ],
)
def test_w8a8_backward_dispatch_qp_weights_validation(backend, w8a8_ep64, qp_weights, overrides, message):
    with pytest.raises(ValueError, match=message):
        w8a8_ep64(backward_dispatch_qp_weights=qp_weights, **overrides)
    backend.ext.W8A8BackwardPlan.assert_not_called()
    backend.ext.w8a8_training_buffer_size.assert_not_called()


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


@pytest.mark.parametrize("legacy", [False, True])
def test_fp8_inference_passes_both_weight_layouts_without_a_copy(backend, legacy):
    def pair(n, k):
        shape = (2, k, n) if legacy else (2, n, k)
        return (
            Tensor(np.zeros(shape), "float8_e4m3fn"),
            Tensor(np.full((2, n, k // 64, 2), 127), "float8_e8m0fnu"),
        )

    w1, w2 = pair(512, 1024), pair(1024, 256)
    p1, p2 = api.transform_weights_for_mega_moe(w1, w2)
    group = backend.buffer.group
    buf = api.SymmBuffer(group, 4, 17, 2, 1024, 256, mma_type="fp8xfp8")
    try:
        y = Tensor(np.zeros((17, 1024)), "bfloat16")
        buf._plan = None
        buf.prepare(17)
        native_forward = Mock(return_value=(y, Tensor([2, 3], "int32")))
        buf._plan.forward = native_forward
        api.fp8_fp4_mega_moe(y, p1, p2, buf)
        passed = native_forward.call_args.args
        assert passed[4] is w1[0] and passed[5] is w2[0]
        assert passed[6] is p1[1] and passed[7] is p2[1]
        mixed = Tensor(w2[0].data.swapaxes(-1, -2).copy(), "float8_e4m3fn")
        with pytest.raises(ValueError, match="Routed weights must use"):
            api.fp8_fp4_mega_moe(y, p1, (mixed, w2[1]), buf)
    finally:
        buf.destroy()


def test_store_group_public_configuration_and_prepare_without_process_group(backend, monkeypatch):
    from deep_ep._store import StoreGroup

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
    if need_grad:
        options["ranks_per_node"] = 2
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
