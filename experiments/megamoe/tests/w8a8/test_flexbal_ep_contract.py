"""Exercise the proportional routing oracle across the product EP range."""

import numpy as np
import pytest

from deep_ep_experimental.megamoe.balancing_plan import (
    _proportional_source_quota,
    plan_from_quota,
    remap_physical_ids,
)


@pytest.mark.parametrize("ep", (2, 4, 8, 16, 32, 64, 128))
def test_proportional_remap_conserves_tokens_with_hot_and_empty_experts(ep):
    experts, tokens, topk = 256, 4096, 8
    home = experts // ep
    # Use a scalar hotspot shared by every rank. Routes remain unique within
    # each token, and one logical expert has no routes anywhere.
    rows = np.arange(tokens * (topk - 1)).reshape(tokens, topk - 1)
    ids = np.empty((ep, tokens, topk), dtype=np.int32)
    ids[:, :, 0] = 0
    ids[:, :, 1:] = 1 + (rows + np.arange(ep)[:, None, None]) % (experts - 2)
    source = np.stack([np.bincount(routes.ravel(), minlength=experts) for routes in ids])
    destination = np.zeros((experts, ep), dtype=np.int64)
    totals = source.sum(axis=0)
    destination[np.arange(experts), np.arange(experts) // home] = totals
    destination[0, 0] //= 2
    destination[0, -1] = totals[0] - destination[0, 0]

    copies = np.full((ep, min(home, 32)), -1, dtype=np.int32)
    copies[-1, 0] = 0
    quota = _proportional_source_quota(source, destination)
    capacity = int(destination.sum(axis=0).max())
    plan = plan_from_quota(source, copies, quota, home_experts=home, max_recv_tokens=capacity)

    physical_to_logical = np.concatenate((np.arange(experts).reshape(ep, home), copies), axis=1).ravel()
    received = np.zeros(ep * plan.physical_slots, dtype=np.int64)
    for rank, routes in enumerate(ids):
        physical = remap_physical_ids(plan, rank, routes)
        np.testing.assert_array_equal(physical_to_logical[physical], routes)
        received += np.bincount(physical.ravel(), minlength=received.size)
    np.testing.assert_array_equal(received.reshape(ep, plan.physical_slots), plan.execution_counts)
    np.testing.assert_array_equal(received.reshape(ep, plan.physical_slots).sum(axis=1), destination.sum(axis=0))
    assert sum(received) == ep * tokens * topk
    assert plan.contributors[-1] == ()

    with pytest.raises(ValueError, match="capacity"):
        plan_from_quota(source, copies, quota, home_experts=home, max_recv_tokens=capacity - 1)
