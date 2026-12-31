# Copyright (c) 2026, Lu Lu
"""CPU coverage for dense_x_relay selection, saved inputs and replica ownership."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from deep_ep_experimental.megamoe._balanced_autograd import BalancedBF16Function, prepare_execution  # noqa: E402
from deep_ep_experimental.megamoe.balancing import _BalancedCall, _dense_x_relay_enabled  # noqa: E402


def test_replay_is_limited_to_the_dense_x_relay_contract():
    buffer = SimpleNamespace(save_dispatched_x=True, _udma_stages=31, _replica_weight_udma=False, ranks_per_node=8)
    owner = SimpleNamespace(
        _buffer=buffer,
        _dense_x_relay=True,
        planner="moonep_rank_proportional",
        world_size=64,
        home_experts=8,
        replica_slots=8,
        hidden=1536,
        intermediate_hidden=1536,
        num_topk=16,
        gradient_return="tile",
        gmm1_save_type="none",
        fuse_shared_and_redispatch=False,
    )
    assert _dense_x_relay_enabled(owner, 8192, True, None)
    for size in (8, 16, 32, 128):
        assert not _dense_x_relay_enabled(SimpleNamespace(**{**vars(owner), "world_size": size}), 8192, True, None)
    assert not _dense_x_relay_enabled(SimpleNamespace(**{**vars(owner), "_k3_situ": True}), 8192, True, None)
    assert not _dense_x_relay_enabled(owner, 4096, True, None)
    assert not _dense_x_relay_enabled(owner, 8192, False, None)
    assert not _dense_x_relay_enabled(owner, 8192, True, object())
    for obj, changes in (
        (
            owner,
            dict(
                _dense_x_relay=False,
                planner="tile",
                world_size=8,
                home_experts=4,
                replica_slots=4,
                hidden=3584,
                intermediate_hidden=3072,
                num_topk=8,
                gmm1_save_type="bf16",
                gradient_return="staged",
                fuse_shared_and_redispatch=True,
            ),
        ),
        (buffer, dict(ranks_per_node=4, save_dispatched_x=False, _udma_stages=0, _replica_weight_udma=True)),
    ):
        for key, value in changes.items():
            original = getattr(obj, key)
            setattr(obj, key, value)
            assert not _dense_x_relay_enabled(owner, 8192, True, None), key
            setattr(obj, key, original)


def test_source_snapshot_and_replica_lifetime(monkeypatch):
    """Exercise actual autograd with a small CPU double for the device calls."""
    import threading

    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    runtime = SimpleNamespace(ensure_alive=lambda: None, use_bf16_caller_stream=lambda: None)
    buffer = SimpleNamespace(
        _runtime=runtime, _lock=threading.Lock(), _device=torch.device("cpu"), save_dispatched_x=True
    )
    x = torch.full((2, 4), 5, dtype=torch.bfloat16, requires_grad=True)
    p = torch.ones((2, 1), requires_grad=True)
    w1, w2 = (torch.full((1, 4, 4), val, dtype=x.dtype, requires_grad=True) for val in (2, 3))
    scratch = (torch.empty_like(w1), torch.empty_like(w2))
    restored = []

    def restore(a, b, mapping, u, v):
        restored.append(True)
        u.copy_(a)
        v.copy_(b)

    owner = SimpleNamespace(
        _buffer=buffer,
        _sequence=1,
        _get_shared_execution_weights=lambda a, b, compact: scratch,
        _balance=SimpleNamespace(
            base_offset=16, restore_replica_weights=restore, rank_control=lambda *args: torch.tensor(0)
        ),
        hidden=4,
        home_experts=1,
        replica_slots=1,
        physical_slots=2,
        planner="moonep_rank_proportional",
    )
    ids = torch.zeros((2, 1), dtype=torch.int32)
    mapping = torch.tensor([[0, 1]], dtype=torch.int32)

    def forward(out, src, ids, p, u, v, cap, limit, mode, timer, save_x, desc, shared, **kwargs):
        assert not save_x and desc is None and not shared and kwargs["compact_replica_weights"]
        assert torch.equal(u, w1) and torch.equal(v, w2)
        return SimpleNamespace(y=out.copy_(src), counts=ids, saved_state=torch.empty(0), dispatch_output=None)

    def backward(dy, p, u, v, counts, saved, dispatch, *args, **kwargs):
        assert kwargs["source_replay"] and not kwargs.get("restore_replicas_in_kernel")
        assert torch.all(dispatch == 5)
        assert torch.equal(u, w1) and torch.equal(v, w2)
        return SimpleNamespace(
            dx=dy.clone(), dtopk_weights=torch.ones_like(p), dw1=torch.ones_like(u), dw2=torch.ones_like(v)
        )

    def run():
        execution = prepare_execution(owner, True, mapping, w1, w2, direct_home=True, dense_x_relay=True)
        assert execution[0] is scratch[0] and execution[1] is scratch[1]
        call = _BalancedCall(8, 0.0, "none", True, execution, direct_home=True, dense_x_relay=True)
        native = SimpleNamespace(forward=forward, backward=backward)
        return BalancedBF16Function.apply(owner, native, call, ids, mapping, x, p, w1, w2, torch.empty_like(x))

    y = run()
    with torch.no_grad():
        x.zero_()
        for t in scratch:
            t.zero_()
    loss = y.float().sum()
    loss.backward(retain_graph=True)
    loss.backward()
    assert len(restored) == 3
    for tensor in (x, p, w1, w2):
        assert torch.all(tensor.grad == 2)
