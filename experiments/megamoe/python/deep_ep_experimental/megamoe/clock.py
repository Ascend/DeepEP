"""Optional device-clock alignment and all-round critical-rank statistics."""

import json
import math
from pathlib import Path

from .timer.w4a8.protocol import CYCLE_TO_US


def summarize_aligned(per_rank):
    """Reduce by rank first, then take linearly interpolated all-round percentiles."""
    if not per_rank or not per_rank[0] or any(len(row) != len(per_rank[0]) for row in per_rank):
        raise ValueError("Clock summary requires one complete row per rank")
    if any(not math.isfinite(t) or t <= 0 for row in per_rank for t in row):
        raise ValueError("Invalid rank duration")
    maximum = [max(values) for values in zip(*per_rank)]
    ordered = sorted(maximum)

    def percentile(q):
        pos = (len(ordered) - 1) * q
        lo, hi = math.floor(pos), math.ceil(pos)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)

    return dict(
        metric="megamoe_kernel_duration_us",
        aggregation="all_rounds_max_rank",
        percentile_method="linear",
        ranks=len(per_rank),
        recorded_rounds=len(maximum),
        acceptance_rounds=len(maximum) == 30,
        p50_us=percentile(0.50),
        p95_us=percentile(0.95),
        rank_max_rounds_us=maximum,
        timer_pass=False,
    )


def estimate_offsets(rows):
    """Bracket local minus rank-zero ticks at the common instant of each SHMEM barrier."""
    if not rows or any(len(row) != 10 or row[0] <= 0 for row in rows):
        raise ValueError("Expected ten consecutive device marks per rank")
    if any(a >= b for row in rows for a, b in zip(row, row[1:])):
        raise ValueError("Non-monotonic device clock during calibration")
    ref = rows[0]
    offsets, bounds = [0], [[0, 0]]
    for rank, local in enumerate(rows[1:], 1):
        # Each entry precedes every exit. Intersect the nine intervals to
        # suppress late starts and host enqueue jitter without assuming equal RTT.
        lower = max(a - b for a, b in zip(local, ref[1:]))
        upper = min(b - a for a, b in zip(ref, local[1:]))
        if lower > upper:
            raise RuntimeError(f"Inconsistent clock calibration for rank {rank}")
        offsets.append((lower + upper) // 2)
        bounds.append([lower, upper])
    return offsets, bounds


class ClockGate:
    """Calibrate once per batch and gate the first operator on the caller stream."""

    def __init__(self, group, torch, case, bs, lead_us=200000):
        from .api import _extension

        if type(lead_us) is not int or not 0 < lead_us <= 1_000_000:
            raise ValueError("clock lead must be an integer in [1, 1000000] us")
        self.group, self.case, self.bs = group, Path(case), bs
        self.rank, self.world = group.rank(), group.size()
        self.lead_us = lead_us
        self._marks = _extension()._clock_marks
        self.samples = torch.empty(10, dtype=torch.int64, device="npu")
        self.release = torch.empty(2, dtype=torch.int64, device="npu")
        self.pending = None
        self.passes = {}

    def arm(self, iterations, use_timer):
        if self.pending is not None:
            raise RuntimeError("Previous clock batch was not retired")
        self._marks(self.samples, 0, self.rank, self.world)
        local = self.samples.cpu().tolist()
        records = self.group.all_gather(
            [local, self.lead_us, iterations, use_timer], f"clock calibration BS={self.bs}"
        )
        if any((lead, count) != (self.lead_us, iterations) for _, lead, count, _ in records):
            raise ValueError("Clock lead and iteration count must match on all ranks")
        rows = [record[0] for record in records]
        offsets, bounds = estimate_offsets(rows)
        # Compute one future instant in rank-zero ticks. Queue all work behind
        # the gate before it expires, without a host barrier between rounds.
        latest = max(row[-1] - offset for row, offset in zip(rows, offsets))
        target = latest + round(self.lead_us * CYCLE_TO_US)
        self.pending = dict(
            bs=self.bs,
            rank=self.rank,
            iterations=iterations,
            timer_ranks=[rank for rank, row in enumerate(records) if row[3]],
            lead_us=self.lead_us,
            ticks_per_us=CYCLE_TO_US,
            method="shmem_stream_barrier_intersection",
            rank_zero_target=target,
            offset_ticks=offsets,
            offset_bounds_ticks=bounds,
            local_calibration_ticks=local,
        )
        self._marks(self.release, target + offsets[self.rank], self.rank, self.world)

    def finish(self, name):
        """Called after the batch drains, including ranks without a timer buffer."""
        report, self.pending = self.pending, None
        if report is None or name not in ("profile", "timer"):
            raise RuntimeError("Missing clock batch or unexpected pass")
        release = self.group.all_gather(self.release.cpu().tolist(), f"clock {name} BS={self.bs}")
        target = report["rank_zero_target"]
        actual = [end - offset for (_, end), offset in zip(release, report["offset_ticks"])]
        missed = [
            rank
            for rank, ((start, end), offset) in enumerate(zip(release, report["offset_ticks"]))
            if not 0 < start < target + offset <= end
        ]
        # Target-relative skew alone is overly optimistic. The conservative
        # upper bound retains the uncertainty of the barrier calibration.
        windows = [
            (end - high, end - low)
            for (_, end), (low, high) in zip(release, report["offset_bounds_ticks"])
        ]
        span = max(end for _, end in windows) - min(start for start, _ in windows)
        report.update(
            batch=name,
            release_skew_bound_us=span / CYCLE_TO_US,
            release_ticks=release,
            estimated_release_skew_us=(max(actual) - min(actual)) / CYCLE_TO_US,
            missed_ranks=missed,
        )
        (self.case / f"clock_{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if missed:
            raise RuntimeError(f"Missed {name} device deadline on ranks {missed}, increase --clock-align-lead-us")
        if (name == "timer") != bool(report["timer_ranks"]):
            raise RuntimeError("Timer ranks disagree with the clock batch label")
        self.passes[name] = report
        if name == "timer" and "profile" in self.passes:
            off = self.passes["profile"]
            if off["iterations"] != report["iterations"]:
                raise ValueError("Timer and profiler must use the same iteration count")
            pair = dict(
                bs=self.bs,
                iterations=report["iterations"],
                timer_iteration=report["iterations"] - 1,
                timer_ranks=report["timer_ranks"],
                timer_off="clock_profile.json",
                timer_on="clock_timer.json",
                kernel_samples="kernel_samples.json",
            )
            (self.case / "clock_pair.json").write_text(json.dumps(pair, indent=2), encoding="utf-8")
