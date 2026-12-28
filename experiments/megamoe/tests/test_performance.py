# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

import os

import pytest

from deep_ep_experimental.megamoe.performance import summarize_rounds


def test_round_policy_node_scope_and_no_device_timestamp_subtraction():
    per_rank = [[1000, 900, 3, 9], [1100, 800, 8, 4], [1200, 700, 20, 2], [1300, 600, 12, 15]]
    report = summarize_rounds(per_rank, 2)
    assert report["mean_us"] == 2.5  # min per round, NOT min of rank means
    assert report["rank_max_mean_us"] == 17.5
    assert [node["mean_us"] for node in report["per_node"]] == [3.5, 7]
    assert report["metric"] == "megamoe_kernel_duration_us"
    assert report["per_rank_rounds_us"] == [[3, 9], [8, 4], [20, 2], [12, 15]]
    assert report["recorded_rounds"] == 4 and report["rounds"] == 2
    assert per_rank[0] == [1000, 900, 3, 9]  # Selection does not mutate the raw input.
    with pytest.raises(ValueError, match="divide"):
        summarize_rounds(per_rank, 3)


@pytest.mark.parametrize(
    "iterations,first,selected,mean",
    [
        (1, 0, 1, 1),
        (2, 1, 1, 2),
        (3, 1, 2, 2.5),
        (5, 2, 3, 4),
        (20, 10, 10, 15.5),
        (40, 20, 20, 30.5),
    ],
)
def test_tail_half_selection_even_odd_and_single_round(iterations, first, selected, mean):
    report = summarize_rounds([list(range(1, iterations + 1)), list(range(2, 2 * iterations + 1, 2))])
    assert report["iteration_selection"] == "tail_half_ceil"
    assert report["recorded_rounds"] == iterations
    assert report["first_selected_iteration"] == first
    assert report["rounds"] == selected
    assert report["mean_us"] == mean
    assert report["rank_max_mean_us"] == 2 * mean
    assert report["rank_min_rounds_us"][0] == first + 1
    assert report["rank_min_rounds_us"][-1] == iterations


@pytest.mark.parametrize("previous", [None, "0", "1", "ON"])
def test_launch_barrier_scope(monkeypatch, previous):
    from experiments.megamoe.tests.training_kernel_benchmark import device_entry

    key = "DEEPEP_MEGAMOE_LAUNCH_BARRIER"
    if previous is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, previous)
    with device_entry(None):
        assert os.environ.get(key) == previous
    with device_entry("host"):
        assert os.environ[key] == "0"
        with device_entry("device"):
            assert os.environ[key] == "1"
        assert os.environ[key] == "0"
    assert os.environ.get(key) == previous
    with pytest.raises(RuntimeError, match="profiler failed"):
        with device_entry("device"):
            assert os.environ[key] == "1"
            raise RuntimeError("profiler failed")
    assert os.environ.get(key) == previous


def test_training_rendezvous_order(monkeypatch):
    import sys
    from types import SimpleNamespace
    from experiments.megamoe.tests import training_kernel_benchmark as bench

    calls = []
    dist = SimpleNamespace(barrier=lambda group: calls.append(group))
    npu = SimpleNamespace(synchronize=lambda: calls.append("sync"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(distributed=dist, npu=npu))
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setattr(bench.time, "sleep", calls.append)
    bench.finish_previous("training-group")
    assert calls == ["sync", 0.002, "training-group"]


def test_training_entry_intervals_exclude_barriers_and_warmup():
    from experiments.megamoe.tests.training_kernel_benchmark import extract_intervals

    def task(name, start, duration):
        return {"ph": "X", "name": name, "ts": start, "dur": duration, "args": {"Task Type": "KERNEL_AICORE"}}

    events = []
    for start in (0, 100):
        events.extend([
            task("barrier_on_stream_kernel", start, 10),
            task("fw", start + 11, 5),
            task("barrier_on_stream_kernel", start + 20, 11),
            task("bw", start + 32, 9),
        ])
    names = {"forward": "fw", "backward": "bw"}
    samples = extract_intervals(events, names, 1, 1, "device")
    assert samples == {
        "forward": [[111, 5]], "backward": [[132, 9]],
        "forward_barrier_gap_us": [1], "backward_barrier_gap_us": [1],
    }
    with pytest.raises(ValueError, match="one device barrier per launch"):
        extract_intervals(events[1:], names, 1, 1, "device")
