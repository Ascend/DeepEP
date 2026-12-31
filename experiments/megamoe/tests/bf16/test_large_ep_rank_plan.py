# Copyright (c) 2026, Lu Lu

"""CPU regressions for large-rank placement, status and per-source remapping."""

import numpy as np
import pytest
import torch

from deep_ep_experimental.megamoe._rank_plan import DeviceRankPlan
from deep_ep_experimental.megamoe.balancing_plan import proportional_rank_plan, remap_physical_ids


@pytest.mark.parametrize("world", [16, 32, 64, 128])
def test_bypass_and_capacity(world):
    target = 100
    source = np.eye(world, dtype=np.int32) * target
    source[0, 0] -= 15
    source[0, -1] += 15

    def plan(capacity):
        return proportional_rank_plan(source, home_experts=1, max_recv_tokens=capacity)

    assert plan(115).is_identity
    assert not plan(114).is_identity
    source[0, 0] -= 1
    source[0, -1] += 1
    got = plan(116)
    assert got.copies[0, 0] == world - 1
    np.testing.assert_array_equal(got.receive_counts, np.full(world, target))
    with pytest.raises(ValueError, match="capacity"):
        plan(99)


@pytest.mark.parametrize("world", [16, 32, 64, 128])
def test_rank_snapshot_and_source_order(world):
    # Source totals tie. Every expert except the last is initially empty.
    sources = np.zeros((world, world), dtype=np.int32)
    sources[:, -1] = world
    expected = proportional_rank_plan(sources, home_experts=1, max_recv_tokens=world)
    allocation = expected.source_quota.sum(0).T
    assert np.all(expected.source_quota[:, -1, :] == 1)
    mapping = torch.tensor(expected.physical_to_logical.copy(), dtype=torch.int32)
    # Prefix, balance, transfer and workspace padding must not leak into diagnostics.
    work = torch.full((5 * world * world + 2 * world + 56 * (world + 8) + world,), 123, dtype=torch.int32)
    work[: sources.size] = torch.from_numpy(sources.ravel())
    start = sources.size + world + world + world * world
    work[start : start + sources.size] = torch.from_numpy(allocation.ravel().copy())
    work[-world:] = 0
    work[-1] = 1
    logical = np.full((world, 1), world - 1, dtype=np.int32)
    ids = remap_physical_ids(expected, world - 1, logical)
    np.testing.assert_array_equal(ids.ravel(), [2 * r + int(r != world - 1) for r in range(world)])
    result = DeviceRankPlan(torch.from_numpy(ids), mapping, work, 1, world, proportional=True)
    assert not result.is_identity and result.snapshot.digest == expected.digest
    work[-1] = -(16 + (world - 1) * 16 + 2)
    with pytest.raises(ValueError, match=f"rank={world - 1}: duplicate"):
        result.check_status()


@pytest.mark.parametrize("world,home", [(16, 4), (32, 8), (64, 2)])
def test_generalized_home_row_budget(world, home):
    target = 16384
    capacity = target + 2048
    source = np.zeros((world, world * home), dtype=np.int32)
    for r in range(world):
        source[r, r * home : (r + 1) * home] = target // home
    # Rank 0 (node 0) has >15% surplus (3128 > 16384*0.15=2457.6), donating large
    # chunks to ranks 8 & 10 (node 1) plus a tiny 128-row cross-node slice to rank 9.
    source[8, 8 * home] -= 1500
    source[8, 0] += 1500
    source[10, 10 * home] -= 1500
    source[10, 0] += 1500
    source[9, 9 * home] -= 128
    source[9, 1] += 128
    plan = proportional_rank_plan(source, home_experts=home, max_recv_tokens=capacity)
    assert plan.receive_counts.max() <= capacity
    # Rank 9's tiny 128-row cross-node deficit is retained on owner 0 rather than spawning a replica.
    assert (plan.copies[9] < 0).all()
    assert plan.receive_counts[0] == target + 128
    # Ranks 8 and 10 still spawn replicas for their 1500-row chunks.
    assert (plan.copies[8] >= 0).any() and (plan.copies[10] >= 0).any()
