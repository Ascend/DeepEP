"""CPU placement tests with synthetic, unique Top8 routes and exact row margins."""

import numpy as np
import pytest

from experiments.megamoe.scripts.p50.placement import expected_placement


def routes_with_moves(*moves):
    # Each expert occurs once per 32 tokens, 4096 times across all sources.
    routes = np.tile(np.arange(256, dtype=np.int32), (4096, 1))
    for old, new, rows in moves:
        assert old // 8 != new // 8 and np.all(routes[:rows, old] == old)
        routes[:rows, old] = new
    return routes.reshape(32, 4096, 8)


@pytest.mark.parametrize(
    "hidden,ffn,headroom,retained",
    [
        (7168, 2560, 45312, (9,)),
        (3584, 1792, 45312, (9,)),
        (3584, 1792, 159, (10,)),
        (3584, 1792, 0, ()),
    ],
)
def test_home_budget_is_per_owner_and_only_whole_cross_node_fragments(hidden, ffn, headroom, retained):
    # Owner zero has one large quota, two cross-node tails, and one
    # smaller same-node tail. 160 + 128 would exceed a 256-row budget.
    routes = routes_with_moves((8, 0, 3000), (9, 1, 3000), (72, 2, 160), (80, 3, 128), (16, 4, 64))
    plan = expected_placement(routes, hidden, ffn, 32768 + headroom)
    expected = np.full((32, 8), -1, dtype=np.int32)
    expected[1, 0] = 0
    expected[2, 0] = 1
    expected[9, 0] = -1 if 9 in retained else 1
    expected[10, 0] = -1 if 10 in retained else 1
    np.testing.assert_array_equal(plan.copies, expected)
    receives = np.full(32, 32768, dtype=np.int64)
    for rank in retained:
        rows = 160 if rank == 9 else 128
        receives[0] += rows
        receives[rank] -= rows
    np.testing.assert_array_equal(plan.receive_counts, receives)
    np.testing.assert_array_equal(plan.execution_counts.sum(1), receives)
    np.testing.assert_array_equal(plan.allocation.sum(1), np.bincount(routes.ravel(), minlength=256))


def test_equal_guest_rows_prefer_larger_expert_id_for_physical_slot():
    routes = routes_with_moves(*[(8 + i, i, 4096) for i in range(4)])
    plan = expected_placement(routes, 7168, 2560, 78080)
    np.testing.assert_array_equal(plan.copies[1], [1, 0, -1, -1, -1, -1, -1, -1])
    np.testing.assert_array_equal(plan.execution_counts[1, 8:], [8192, 8192, 0, 0, 0, 0, 0, 0])


def test_small_skew_bypasses_only_when_capacity_permits():
    routes = routes_with_moves((8, 0, 1))
    assert (expected_placement(routes, 7168, 2560, 32769).copies == -1).all()
    assert expected_placement(routes, 7168, 2560, 32768).copies[1, 0] == 0
    with pytest.raises(ValueError, match="capacity"):
        expected_placement(routes, 7168, 2560, 32767)
