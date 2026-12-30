"""Exercise both RankWorkspace adapters with the same CPU-only device layout."""

import runpy

import numpy as np
import pytest

from deep_ep_experimental.megamoe import _rank_plan as bf16, _rank_plan as w8, balancing_plan as planner


class _Array(np.ndarray):
    def cpu(self):
        return self

    def contiguous(self):
        return self

    def numpy(self):
        return np.asarray(self)


@pytest.fixture
def workspace():
    # EP3, three homes each. The 9 experts use a 16-word stride. RankWorkspace
    # pads transfers to word 72 and alloc to word 88. Poison all padding.
    work = np.full(88 + 3 * 3 * 16 + 56 * 24 + 3, -99, dtype=np.int32).view(_Array)
    for start, rows in ((0, [5, 3, 4]), (88, [2, 4, 6])):
        matrix = work[start : start + 48].reshape(3, 16)
        matrix[:, :9] = 0
        matrix[:, 3] = rows
    work[-3:] = [1, 0, 1]
    mapping = np.array([[0, 1, 2, 3], [3, 4, 5, -1], [6, 7, 8, 3]], dtype=np.int32).view(_Array)
    return (object(), mapping, work, 3, 6)


@pytest.mark.parametrize(
    "adapter,options,expected",
    [
        (bf16, {}, [[2, 3, 0], [0, 1, 2], [0, 0, 4]]),
        (w8, {}, [[2, 3, 0], [0, 1, 2], [0, 0, 4]]),
        (bf16, dict(proportional=True), [[1, 2, 2], [0, 1, 2], [1, 1, 2]]),
        (w8, dict(proportional=True), [[1, 2, 2], [0, 1, 2], [1, 1, 2]]),
        (w8, dict(proportional=True, locality=True), [[2, 1, 2], [0, 3, 0], [0, 0, 4]]),
    ],
)
def test_aligned_snapshot_quota_and_cache(adapter, options, expected, workspace, monkeypatch):
    builds = []

    def capture(*args, **kwargs):
        builds.append(planner.plan_from_quota(*args, **kwargs))
        return builds[-1]

    monkeypatch.setattr(adapter, "plan_from_quota", capture)
    cls = w8.W8A8DeviceRankPlan if adapter is w8 else adapter.DeviceRankPlan
    placement = cls(*workspace, **options)
    assert placement.physical_ids is workspace[0] and placement.mapping is workspace[1]
    assert not placement.is_identity and not builds
    snapshot = placement.snapshot
    assert type(snapshot) is planner.FixedOwnerPlan
    np.testing.assert_array_equal(snapshot.source_quota[:, 3, :], expected)
    np.testing.assert_array_equal(snapshot.physical_to_logical, workspace[1])
    snapshot.validate()
    workspace[2][:] = -99
    assert placement.snapshot is snapshot and builds == [snapshot]
    np.testing.assert_array_equal(snapshot.receive_counts, [2, 4, 6])


def test_deferred_bf16_admission_and_lazy_flexbal_status_are_distinct(workspace):
    work = workspace[2]
    work[-3:] = [-41, 0, 0]
    with pytest.raises(ValueError, match="rank=1: ranks disagree"):
        bf16.DeviceRankPlan(*workspace)
    deferred = bf16.DeviceRankPlan(*workspace, False, True)
    deferred.accept_status(0, False)
    assert deferred.is_identity and deferred.status_words.tolist() == [-41, 0, 0]
    work[-3:] = [0, -2, 0]
    fixed = w8.W8A8DeviceRankPlan(*workspace, False, True)
    assert not fixed.is_identity and fixed.uses_physical
    assert fixed.planner_status.tolist() == [0, -2, 0]
    with pytest.raises(ValueError, match="exceeds max_recv_tokens"):
        _ = fixed.snapshot


def test_public_planner_remains_standalone_for_route_scripts():
    standalone = runpy.run_path(planner.__file__)
    args = dict(home_experts=1, replica_slots=1, max_recv_tokens=4)
    counts = [[1, 2], [3, 0]]
    assert standalone["identity_plan"](counts, **args).digest == planner.identity_plan(counts, **args).digest
