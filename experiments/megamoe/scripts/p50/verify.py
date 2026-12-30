"""Independently replay the release's precision and timing acceptance on CPU."""

import csv
import math
import sys
from pathlib import Path

from protocol import (
    EP,
    KERNELS,
    workload,
    OUTPUTS,
    PEAK_TFLOPS,
    SCOPES,
    expected_masks,
    ideal_forward_ms,
    expected_forward_flags,
    expected_transport_flags,
    identity,
    json_bytes,
    phase_config,
    read_json,
    require,
    sha_id,
    validate_reference,
)
from quality import accuracy


PERFORMANCE_COLUMNS = (
    "scope",
    "phase",
    "p50_ms",
    "p95_ms",
    "mean_ms",
    "mfu_pct",
    "aggregate_mfu_pct",
    "slowest_rank",
    "slowest_wins",
    "budget_ms",
)


def validated_report(raw, lock, kind, phase=None):
    report = read_json(raw / "report.json")
    require(
        report["passed"] is True and report["ep"] == EP and report["source"] == identity(lock),
        "Result identity, precision or EP mismatch",
    )
    require(report["config"] == phase_config(lock, kind), "Unexpected workload or measurement configuration")
    require(
        sha_id(report["wheel_sha256"]) and (phase is None or phase["wheel_sha256"] == report["wheel_sha256"]),
        "Unexpected wheel provenance",
    )
    ranks = report["ranks"]
    route, meta, _ = workload(lock)
    routes = None
    if lock.get("model") == "1t":
        import numpy as np

        routes = np.load(Path("/runbench") / route, allow_pickle=False)
    gate = accuracy(ranks, Path("/runbench") / meta, lock["planner"], config=report["config"], routes=routes)
    require(
        gate == report["guard"] == read_json(raw / "accuracy_before_warmup.json"),
        "The full precision gate must pass before warmups",
    )
    expected = expected_transport_flags(lock)
    stages = {"kernel", "event" if kind == "perf" else "timer"}
    for rank in ranks:
        native = rank["native"]
        require(
            [native["forward_mask"], native["backward_mask"]] == expected_masks(lock["pipeline"])
            and native["abi"] == 5
            and rank["kernel_alignment"] == "device_barrier_before_native_launch",
            "Native launch alignment, pipeline, or ABI differs",
        )
        if "fwd_defer_quiet" in lock:
            forward = expected_forward_flags(lock)
            fs = rank.get("forward_samples", {})
            require(
                set(fs) == stages
                and all(type(v) is int and v == forward for v in (native.get("forward_transport_flags"), *fs.values())),
                f"Rank {rank['rank']} forward transport differs",
            )
        samples = rank.get("transport_samples", {})
        observed = (native.get("backward_transport_flags"), *samples.values())
        require(
            set(samples) == stages and all(type(value) is int and value == expected for value in observed),
            f"Rank {rank['rank']} backward transport differs in precision or {kind} sampling",
        )
    return report, gate


def kernel_trace(raw, rank, actual, warmup, loops):
    trace = read_json(raw / f"rank_{rank}_profiler.json")
    events = trace if isinstance(trace, list) else trace["traceEvents"]
    kernels = sorted(
        (
            event
            for event in events
            if event.get("ph") == "X" and event.get("args", {}).get("Task Type", "").startswith("KERNEL")
        ),
        key=lambda e: float(e["ts"]),
    )
    require(
        not any("mega_moe_balance" in event.get("name", "") for event in kernels),
        f"Rank {rank} included a standalone weight publisher",
    )
    barriers = [event for event in kernels if "barrier_on_stream_kernel" in event.get("name", "")]
    require(len(barriers) == 2 * (warmup + loops), f"Rank {rank} device barrier count differs")
    for index, (scope, kernel) in enumerate(KERNELS.items()):
        launches = [event for event in kernels if kernel in event.get("name", "")]
        require(len(launches) == warmup + loops, f"Rank {rank} unexpected {scope} kernel count")
        expected = [float(event["dur"]) / 1000 for event in launches[warmup:]]
        require(expected == actual[scope], f"Rank {rank} profiler and {scope} duration report differ")
        require(
            all(
                float(event["ts"]) - float(barrier["ts"]) - float(barrier["dur"]) >= -1
                for event, barrier in zip(launches, barriers[index::2], strict=True)
            ),
            f"Rank {rank} {scope} barrier ordering differs",
        )


def performance(ranks, out, config):
    import numpy as np

    forward_ms = ideal_forward_ms(config)
    metrics = {}
    with (out / "samples.csv").open("w", encoding="utf-8", newline="") as stream:
        samples = csv.writer(stream)
        samples.writerow(("scope", "phase", "sample", "max_ms", "slowest_rank"))
        for scope, key in (("event", "event_ms"), ("main_kernel", "kernel_ms")):
            arrays = {phase: np.array([row[key][phase] for row in ranks]) for phase in SCOPES}
            require(
                all(
                    array.shape == (EP, 30) and np.isfinite(array).all() and (array > 0).all()
                    for array in arrays.values()
                ),
                f"Incomplete or invalid {scope} measurements",
            )
            if key == "kernel_ms":
                np.testing.assert_allclose(
                    arrays["complete"], arrays["forward"] + arrays["backward"], rtol=1e-12, atol=1e-12
                )
            metrics[scope] = {}
            for index, phase in enumerate(SCOPES):
                durations = arrays[phase].max(0)
                slowest = arrays[phase].argmax(0)
                p50, p95 = map(float, np.percentile(durations, [50, 95]))
                mean = float(durations.mean())
                peak = forward_ms * (index + 1)
                wins = np.bincount(slowest, minlength=EP)
                metrics[scope][phase] = dict(
                    slowest_rank=int(wins.argmax()),
                    slowest_wins=int(wins.max()),
                    budget_ms=peak / 0.8,
                    p50_ms=p50,
                    p95_ms=p95,
                    mean_ms=mean,
                    mfu_pct=100 * peak / p50,
                    aggregate_mfu_pct=100 * peak / mean,
                )
                for step, (duration, rank) in enumerate(zip(durations, slowest, strict=True)):
                    samples.writerow((scope, phase, step, float(duration), int(rank)))
    return metrics


def same_hashes(reference, timer):
    require(len(reference) == len(timer) == EP, "Timer hash comparison requires all 32 ranks")
    for old, new in zip(reference, timer, strict=True):
        rank = new["rank"]
        require(
            rank == old["rank"] and new["entry_exact"] is True and new["timer_exact"] is True,
            f"Rank {rank} Timer or launch-entry outputs differ",
        )
        require(
            set(new["timer_output_sha256"]) == set(OUTPUTS)
            and old["output_sha256"] == new["output_sha256"] == new["timer_output_sha256"]
            and old["output_tensor_specs"] == new["output_tensor_specs"] == new["timer_output_tensor_specs"]
            and old["plan_digest"] == new["plan_digest"] == new["timer_plan_digest"]
            and old["native"] == new["native"],
            f"Rank {rank} differs from Timer OFF performance run",
        )


def verify(kind):
    root = Path("/results")
    reference = Path("/reference")
    lock = read_json("/runbench/source_lock.json")
    phase = root / kind
    raw = phase / "raw"
    report, gate = validated_report(raw, lock, kind, read_json("/runbench-job.json"))
    loops, warmup = report["config"]["loops"], report["config"]["warmup"]
    for rank in report["ranks"]:
        kernel_trace(raw, rank["rank"], rank["kernel_ms"], warmup, loops)
        if kind == "perf":
            require(
                rank["event_ms"] == read_json(raw / f"rank_{rank['rank']}_events.json"),
                "Raw Event samples differ from the assembled report",
            )
        else:
            for direction in KERNELS:
                capture = raw / "timer" / f"rank_{rank['rank']}_{direction}_time.bin"
                require(capture.stat().st_size > 0, f"Missing Timer data for rank {rank['rank']} {direction}")
                samples = rank["kernel_ms"][direction]
                require(
                    len(samples) == 1 and math.isfinite(samples[0]) and samples[0] > 0,
                    "Invalid Timer ON profiler sample",
                )
    result = dict(
        accuracy=gate,
        source=identity(lock),
        config=report["config"],
        wheel_sha256=report["wheel_sha256"],
        native=report["ranks"][0]["native"],
        passed=True,
        publisher_launches=0,
    )
    if kind == "perf":
        result.update(performance=performance(report["ranks"], phase, report["config"]), peak_tflops=PEAK_TFLOPS)
    else:
        previous = read_json(reference / "verified.json")
        require(previous["passed"] is True, "Reference performance run did not pass")
        validate_reference(lock, previous["source"])
        baseline, _ = validated_report(reference / "raw", lock, "perf")
        require(baseline["wheel_sha256"] == previous["wheel_sha256"], "Verified performance wheel differs")
        same_hashes(baseline["ranks"], report["ranks"])
        result["performance_hashes_compared"] = EP * len(OUTPUTS)
    (phase / "verified.json").write_bytes(json_bytes(result))


if __name__ == "__main__":
    verify(sys.argv[1])
