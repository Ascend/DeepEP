"""Host-only tests for per-round clock release and explicit L2 flushing."""

import json
from types import SimpleNamespace

import pytest

from deep_ep._store import StoreGroup
from deep_ep_experimental.megamoe import api, clock
from deep_ep_experimental.megamoe.performance import enqueue_batch


class Marks:
    def cpu(self):
        return self

    def tolist(self):
        return self.values


class Pair(StoreGroup):
    """Rank one runs 400 ticks ahead of rank zero."""

    def __init__(self):
        self._rank, self._size = 0, 2
        self.peer_status = 0
        self.late = False

    def all_gather(self, value, stage):
        if stage.startswith("benchmark ready"):
            _, row = value
            return [value, (self.peer_status, [t + 400 for t in row] if row else None)]
        if stage.startswith("clock release"):
            start, end = value
            return [value, [(end if self.late else start) + 400, end + 400]]
        return [value, value]


@pytest.fixture
def hardware(monkeypatch):
    events = []

    def mark(out, deadline, rank, world):
        assert (rank, world) == (0, 2)
        events.append("gate" if deadline else "calibrate")
        out.values = [deadline - 1, deadline + 1] if deadline else list(range(10, 110, 10))

    def flush(reserved):
        assert reserved is None
        events.append("flush")
        return 0

    monkeypatch.setattr(clock, "load_flush", lambda: flush)
    monkeypatch.setattr(api, "_extension", lambda: SimpleNamespace(_clock_marks=mark))
    torch = SimpleNamespace(
        npu=SimpleNamespace(synchronize=lambda: events.append("sync")), empty=lambda *a, **kw: Marks(), int64=int
    )
    return Pair(), torch, events


@pytest.mark.parametrize("align,flush", [(True, True), (True, False), (False, True)])
def test_every_sample_and_separate_timer(hardware, tmp_path, align, flush):
    group, torch, events = hardware
    gate = clock.ClockGate(group, torch, tmp_path, 96, align=align, lead_us=200, flush_l2=flush)
    before = ["sync"] + ["calibrate"] * align + ["flush"] * flush + ["gate"] * align
    for name, timer in (("profile", None), ("timer", "on")):
        events.clear()
        enqueue_batch(events.append, torch, None, {}, 3, timer, gate=gate)
        assert events == (before + [None]) * 2 + before + [timer]
        assert gate.finish(name)["count"] == 3
        data = json.loads((tmp_path / f"clock_{name}.json").read_text())
        assert data["flush_l2"] == flush and data["device_clock"] == align
        assert [r["iteration"] for r in data["rounds"]] == [0, 1, 2]
        if align:
            row = data["rounds"][0]
            assert row["offset_ticks"] == [0, 400]
            assert row["rank_zero_target"] == 100 + 200 * clock.CYCLE_TO_US
            assert row["release_skew_bound_us"] == 20 / clock.CYCLE_TO_US


def test_flush_failure_rejected_before_launch(hardware, tmp_path):
    group, torch, events = hardware
    group.peer_status = 17
    gate = clock.ClockGate(group, torch, tmp_path, 96, align=True, lead_us=200, flush_l2=True)
    with pytest.raises(RuntimeError, match="aclrtDeviceL2CacheFlush.*1, 17"):
        gate.run(events.append, None)
    assert events == ["sync", "calibrate", "flush"]


def test_unavailable_flush_fails_at_setup(hardware, tmp_path, monkeypatch):
    group, torch, _ = hardware

    def unavailable():
        raise AttributeError("missing aclrtDeviceL2CacheFlush")

    monkeypatch.setattr(clock, "load_flush", unavailable)
    with pytest.raises(ValueError, match="missing aclrtDeviceL2CacheFlush"):
        clock.ClockGate(group, torch, tmp_path, 96, align=True, lead_us=200, flush_l2=True)


def test_late_rank_invalidates_sample_after_collective(hardware, tmp_path):
    group, torch, events = hardware
    group.late = True
    gate = clock.ClockGate(group, torch, tmp_path, 96, align=True, lead_us=200, flush_l2=True)
    with pytest.raises(RuntimeError, match=r"deadline.*ranks \[1\]"):
        gate.run(events.append, "launched")
    assert events[-1] == "launched"
    assert not gate.rounds


def test_bad_calibration_and_all_round_rank_max():
    with pytest.raises(ValueError, match="Non-monotonic"):
        clock.estimate_offsets([[1] * 10])
    with pytest.raises(RuntimeError, match="Inconsistent"):
        clock.estimate_offsets([list(range(1, 11)), list(range(10, 110, 10))])
    summary = clock.summarize_aligned([[8, 2, 6, 4], [1, 3, 2, 5]])
    assert summary["rank_max_rounds_us"] == [8, 3, 6, 5]
    assert summary["p50_us"] == 5.5
    assert summary["p95_us"] == pytest.approx(7.7)
