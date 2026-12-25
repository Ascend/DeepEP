"""Optional device-clock alignment and all-round critical-rank statistics."""

import ctypes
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


def load_flush():
    # Resolve lazily so normal benchmarks can run on older runtimes.
    flush = ctypes.CDLL("libascendcl.so").aclrtDeviceL2CacheFlush
    flush.argtypes = [ctypes.c_void_p]
    flush.restype = ctypes.c_int
    return flush


class ClockGate:
    """Opt-in per-round controls for both the profiler and the separate timer pass."""

    def __init__(self, group, torch, case, bs, *, align, lead_us, flush_l2):
        from .validation import collective_check

        self.group, self.torch, self.case, self.bs = group, torch, Path(case), bs
        self.rank, self.world = group.rank(), group.size()
        self.align, self.lead_us = align, lead_us
        self.rounds = []
        error = None
        try:
            self.flush = load_flush() if flush_l2 else None
            if align:
                from .api import _extension

                self.marks = _extension()._clock_marks
                self.samples = torch.empty(10, dtype=torch.int64, device="npu")
                self.release = torch.empty(2, dtype=torch.int64, device="npu")
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        collective_check(group, "benchmark clock/L2 setup", error, (align, lead_us, flush_l2))

    def run(self, call, timer):
        iteration = len(self.rounds)
        label = f"BS={self.bs} round={iteration}"
        # Complete the previous call and all calibration traffic before flushing.
        self.torch.npu.synchronize()
        local = None
        if self.align:
            self.marks(self.samples, 0, self.rank, self.world)
            local = self.samples.cpu().tolist()
        status = 0
        if self.flush is not None:
            try:
                status = self.flush(None)
            except Exception as exc:
                status = str(exc) or type(exc).__name__
        # TCPStore only. All ranks must see a flush failure before anyone
        # enters the next device collective. No tensor traffic in this gap.
        records = self.group.all_gather((status, local), f"benchmark ready {label}")
        failures = [(rank, code) for rank, (code, _) in enumerate(records) if code != 0]
        if failures:
            raise RuntimeError(f"aclrtDeviceL2CacheFlush failed {label} (rank, status): {failures}")
        if not self.align:
            call(timer)
            self.rounds.append(dict(iteration=iteration))
            return

        rows = [row for _, row in records]
        offsets, bounds = estimate_offsets(rows)
        latest = max(row[-1] - offset for row, offset in zip(rows, offsets))
        target = latest + round(self.lead_us * CYCLE_TO_US)
        self.marks(self.release, target + offsets[self.rank], self.rank, self.world)
        call(timer)
        # Read the release stamps in stream order after every rank has issued its call.
        release = self.group.all_gather(self.release.cpu().tolist(), f"clock release {label}")
        missed = [
            rank
            for rank, ((start, end), offset) in enumerate(zip(release, offsets))
            if not 0 < start < target + offset <= end
        ]
        if missed:
            raise RuntimeError(f"Missed device deadline {label} on ranks {missed}, increase --clock-align-lead-us")
        windows = [(end - hi, end - lo) for (_, end), (lo, hi) in zip(release, bounds)]
        span = max(end for _, end in windows) - min(start for start, _ in windows)
        self.rounds.append(
            dict(
                iteration=iteration,
                rank_zero_target=target,
                offset_ticks=offsets,
                offset_bounds_ticks=bounds,
                release_ticks=release,
                release_skew_bound_us=span / CYCLE_TO_US,
            )
        )

    def finish(self, name):
        report = dict(
            device_clock=bool(self.align),
            flush_l2=self.flush is not None,
            per_round=True,
            count=len(self.rounds),
            lead_us=self.lead_us if self.align else None,
        )
        path = self.case / f"clock_{name}.json"
        path.write_text(json.dumps(dict(report, rounds=self.rounds), indent=2), encoding="utf-8")
        self.rounds.clear()
        return report
