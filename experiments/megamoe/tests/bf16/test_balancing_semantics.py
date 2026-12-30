# Copyright (c) 2026, Wanhao Zhang

"""Independent CPU semantics for route remapping and replica-gradient SUM.

These tests compare two mathematical MoE executions in float64. They exercise
the real Torch remapper and frozen placement contract, but do not qualify the
NPU kernel, BF16 rounding, SHMEM visibility, or device synchronization.
"""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from deep_ep_experimental.megamoe.balancing import remap_routes_device
from deep_ep_experimental.megamoe.balancing_plan import (
    identity_plan,
    plan_expert_balance,
    plan_from_quota,
    remap_physical_ids,
)


def _torch():
    return pytest.importorskip("torch")


def _counts(routes, experts):
    return np.stack([np.bincount(ids.ravel(), minlength=experts) for ids in routes])


@pytest.mark.parametrize("ep", [2, 4, 8, 16, 32])
def test_torch_remap_matches_independent_numpy_oracle(ep):
    torch = _torch()
    rng = np.random.default_rng(6017 + ep)
    for case in range(40):
        home = int(rng.choice([1, 3, 32]))
        slots = int(rng.choice([0, 1, 4, 32]))
        experts = ep * home
        topk = min(int(rng.integers(1, 5)), experts)
        routes = []
        for source in range(ep):
            tokens = int(rng.integers(0, 33))
            probability = rng.random(experts) ** 3
            probability /= probability.sum()
            ids = np.array(
                [rng.choice(experts, topk, replace=False, p=probability) for _ in range(tokens)], dtype=np.int32
            ).reshape(tokens, topk)
            routes.append(ids)
        source_counts = _counts(routes, experts)
        plan = plan_expert_balance(
            source_counts,
            home_experts=home,
            replica_slots=slots,
            max_recv_tokens=max(1, int(source_counts.sum())),
            tile_rows=int(rng.choice([1, 4, 16, 256])),
            min_transfer_rows=1,
        )
        histogram = np.zeros(ep * plan.physical_slots, dtype=np.int64)
        for source, ids in enumerate(routes):
            tensor = torch.from_numpy(ids.copy())
            original = tensor.clone()
            actual = remap_routes_device(tensor, plan, source)
            expected = remap_physical_ids(plan, source, ids)
            assert actual.dtype == torch.int32 and actual.shape == tensor.shape
            assert torch.equal(tensor, original), f"input mutated in case {case}"
            np.testing.assert_array_equal(actual.numpy(), expected)
            np.testing.assert_array_equal(plan.physical_to_logical.ravel()[actual.numpy()], ids)
            histogram += np.bincount(actual.numpy().ravel(), minlength=histogram.size)
        np.testing.assert_array_equal(histogram.reshape(plan.execution_counts.shape), plan.execution_counts)


def test_remap_exact_tail_boundaries_and_empty_owner():
    torch = _torch()
    source = np.array([[1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0], [7, 0, 0, 0]], dtype=np.int32)
    quota = np.zeros((4, 4, 4), dtype=np.int32)
    quota[:, 0, :] = [[0, 1, 0, 0], [0, 2, 0, 0], [0, 1, 2, 0], [0, 0, 1, 6]]
    plan = plan_from_quota(source, [[-1], [0], [0], [0]], quota, home_experts=1, max_recv_tokens=7)
    expected = ([3], [3, 3], [3, 5, 5], [5, 7, 7, 7, 7, 7, 7])
    assert plan.contributors[0] == ((1, 1), (2, 1), (3, 1))
    for rank, count in enumerate([1, 2, 3, 7]):
        ids = torch.zeros((count, 1), dtype=torch.int32)
        assert remap_routes_device(ids, plan, rank).flatten().tolist() == expected[rank]


def _logical_moe(torch, x, ids, probability, w1, w2):
    """Direct logical-expert evaluation, with no placement or dispatch tables."""
    expert_w1 = w1[ids]
    expert_w2 = w2[ids]
    gate_up = torch.einsum("bh,bkfh->bkf", x, expert_w1)
    gate, up = gate_up.chunk(2, dim=-1)
    activation = torch.nn.functional.silu(gate) * up
    per_route = torch.einsum("bkf,bkhf->bkh", activation, expert_w2)
    # The logical reference weights the final expert output. Exact arithmetic
    # permits moving this multiplication before W2, as the training kernel does.
    return (per_route * probability[..., None]).sum(dim=1)


def _physical_moe(torch, xs, probabilities, physical_ids, plan, execution_w1, execution_w2):
    """Independently pack canonical rows, execute copies, and scatter outputs."""
    ys = [torch.zeros_like(x) for x in xs]
    counts = np.zeros_like(plan.execution_counts)
    for rank in range(plan.world_size):
        for slot in range(plan.physical_slots):
            physical = rank * plan.physical_slots + slot
            selected = [(ids == physical).nonzero(as_tuple=False) for ids in physical_ids]
            counts[rank, slot] = sum(index.shape[0] for index in selected)
            if not counts[rank, slot]:
                continue
            packed_x = torch.cat([x[index[:, 0]] for x, index in zip(xs, selected)])
            packed_p = torch.cat([p[index[:, 0], index[:, 1]] for p, index in zip(probabilities, selected)])
            gate, up = torch.nn.functional.linear(packed_x, execution_w1[rank, slot]).chunk(2, dim=1)
            weighted = torch.nn.functional.silu(gate) * up * packed_p[:, None]
            output = torch.nn.functional.linear(weighted, execution_w2[rank, slot])
            offset = 0
            for source, index in enumerate(selected):
                rows = index.shape[0]
                ys[source] = ys[source].index_add(0, index[:, 0], output[offset : offset + rows])
                offset += rows
    np.testing.assert_array_equal(counts, plan.execution_counts)
    return ys


def _assert_moe_gradients_match(routes, plan, seed):
    torch = _torch()
    generator = torch.Generator().manual_seed(seed)
    hidden, ffn = 5, 3

    def values(shape):
        return torch.randn(shape, dtype=torch.float64, generator=generator) * 0.3

    x_values = [values((len(ids), hidden)) for ids in routes]
    p_values = [values(ids.shape) + 0.7 for ids in routes]
    w1_values = values((plan.num_experts, 2 * ffn, hidden))
    w2_values = values((plan.num_experts, hidden, ffn))
    upstream = [values(x.shape) for x in x_values]
    logical_ids = [torch.from_numpy(ids.astype(np.int64)) for ids in routes]
    xs = [value.clone().requires_grad_() for value in x_values]
    ps = [value.clone().requires_grad_() for value in p_values]
    w1 = w1_values.clone().requires_grad_()
    w2 = w2_values.clone().requires_grad_()
    expected = [_logical_moe(torch, x, ids, p, w1, w2) for x, ids, p in zip(xs, logical_ids, ps)]
    logical_loss = sum((y * dy).sum() for y, dy in zip(expected, upstream))
    logical_grad = torch.autograd.grad(logical_loss, [*xs, *ps, w1, w2])

    copied_xs = [value.clone().requires_grad_() for value in x_values]
    copied_ps = [value.clone().requires_grad_() for value in p_values]
    # Each copy has independent autograd storage, so equality requires an
    # explicit owner SUM; sharing the logical weight tensor would hide bugs.
    mapping = plan.physical_to_logical
    execution_w1 = torch.zeros((plan.world_size, plan.physical_slots, 2 * ffn, hidden), dtype=torch.float64)
    execution_w2 = torch.zeros((plan.world_size, plan.physical_slots, hidden, ffn), dtype=torch.float64)
    for rank in range(plan.world_size):
        for slot, expert in enumerate(mapping[rank]):
            if expert >= 0:
                execution_w1[rank, slot] = w1_values[int(expert)]
                execution_w2[rank, slot] = w2_values[int(expert)]
    execution_w1.requires_grad_()
    execution_w2.requires_grad_()
    physical_ids = [remap_routes_device(torch.from_numpy(ids), plan, rank) for rank, ids in enumerate(routes)]
    actual = _physical_moe(torch, copied_xs, copied_ps, physical_ids, plan, execution_w1, execution_w2)
    physical_loss = sum((y * dy).sum() for y, dy in zip(actual, upstream))
    physical_grad = torch.autograd.grad(physical_loss, [*copied_xs, *copied_ps, execution_w1, execution_w2])
    owner_dw1, owner_dw2 = torch.zeros_like(w1_values), torch.zeros_like(w2_values)
    for rank in range(plan.world_size):
        for slot, expert in enumerate(mapping[rank]):
            if expert >= 0 and plan.execution_counts[rank, slot] > 0:
                owner_dw1[int(expert)] += physical_grad[-2][rank, slot]
                owner_dw2[int(expert)] += physical_grad[-1][rank, slot]
            else:
                assert torch.count_nonzero(physical_grad[-2][rank, slot]) == 0
                assert torch.count_nonzero(physical_grad[-1][rank, slot]) == 0
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, rtol=1e-11, atol=1e-12)
    for result, reference in zip([*physical_grad[:-2], owner_dw1, owner_dw2], logical_grad):
        torch.testing.assert_close(result, reference, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("ep,home,slots", [(2, 2, 2), (4, 2, 2), (8, 2, 2), (8, 32, 32), (16, 4, 4), (32, 2, 2)])
def test_physical_replicas_match_logical_forward_backward(ep, home, slots):
    experts = ep * home
    routes = [
        np.array([[0, 1 + (token + rank) % (experts - 1)] for token in range(31 + rank % 3)], dtype=np.int32)
        for rank in range(ep)
    ]
    counts = _counts(routes, experts)
    plan = plan_expert_balance(
        counts,
        home_experts=home,
        replica_slots=slots,
        max_recv_tokens=int(counts.sum()),
        tile_rows=4,
        min_transfer_rows=1,
    )
    assert not plan.is_identity
    if home == 32:
        assert plan.physical_slots == 64
    _assert_moe_gradients_match(routes, plan, seed=1700 + ep + home)


def test_zero_owner_and_multiple_remote_contributions_match_logical_gradients():
    ep = 4
    routes = [np.zeros((tokens, 1), dtype=np.int32) for tokens in (1, 2, 3, 7)]
    source = _counts(routes, ep)
    quota = np.zeros((ep, ep, ep), dtype=np.int32)
    quota[:, 0, :] = [[0, 1, 0, 0], [0, 2, 0, 0], [0, 1, 2, 0], [0, 0, 1, 6]]
    plan = plan_from_quota(source, [[-1], [0], [0], [0]], quota, home_experts=1, max_recv_tokens=7)
    assert plan.execution_counts[0, 0] == 0
    assert len(plan.contributors[0]) == 3
    _assert_moe_gradients_match(routes, plan, seed=9311)


def test_identity_plan_matches_logical_forward_backward():
    routes = [np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32), np.array([[3, 0], [0, 2]], dtype=np.int32)]
    source = _counts(routes, 4)
    plan = identity_plan(source, home_experts=2, replica_slots=0, max_recv_tokens=int(source.sum()))
    _assert_moe_gradients_match(routes, plan, seed=2019)


def test_balanced_public_import_does_not_import_torch_or_native_extension():
    root = Path(__file__).resolve().parents[4]
    environment = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(root), str(root / "experiments/megamoe/python"))),
        PYTHONNOUSERSITE="1",
    )
    code = """
import sys
import deep_ep_experimental.megamoe.balancing
assert 'torch' not in sys.modules, 'balanced public import eagerly imported Torch'
assert 'torch_npu' not in sys.modules, 'balanced public import eagerly imported torch_npu'
assert 'ascend_deepep._C' not in sys.modules, 'balanced public import eagerly loaded the native extension'
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, env=environment, text=True, capture_output=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
