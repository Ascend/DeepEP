# Copyright (c) 2026, Lu Lu

"""Single-call training kernel profiles. A sample owns its forward state and matching backward."""

from contextlib import contextmanager
import json
import os
import time


@contextmanager
def device_entry(mode):
    """An explicit benchmark mode scopes alignment across the autograd workers."""
    if mode is None:
        yield
        return
    key = "DEEPEP_MEGAMOE_LAUNCH_BARRIER"
    previous = os.environ.get(key)
    os.environ[key] = "1" if mode == "device" else "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def finish_previous(group):
    import torch
    import torch.distributed as dist

    torch.npu.synchronize()
    # Match the training benchmark cadence for warmups, profiler and Timer.
    # The pause precedes the rendezvous and stays outside the kernel interval.
    time.sleep(0.002)
    dist.barrier(group=group)


def extract_intervals(trace, names, warmup, loops, mode):
    events = trace if isinstance(trace, list) else trace["traceEvents"]
    kernels = sorted(
        (e for e in events if e.get("ph") == "X" and e.get("args", {}).get("Task Type", "").startswith("KERNEL")),
        key=lambda e: float(e["ts"]),
    )
    measured = {}
    for scope, name in names.items():
        rows = [e for e in kernels if name in e.get("name", "")]
        if len(rows) != warmup + loops:
            raise ValueError(f"{scope}: expected {warmup + loops} kernels, found {len(rows)}")
        measured[scope] = [[float(e["ts"]), float(e["dur"])] for e in rows[warmup:]]
    if mode == "device":
        barriers = [e for e in kernels if "barrier_on_stream_kernel" in e.get("name", "")]
        if len(barriers) != 2 * (warmup + loops):
            raise ValueError(f"Expected one device barrier per launch, found {len(barriers)}")
        for index, scope in enumerate(("forward", "backward")):
            gates = barriers[2 * warmup + index :: 2]
            gaps = [
                start - (float(gate["ts"]) + float(gate["dur"]))
                for (start, _), gate in zip(measured[scope], gates, strict=True)
            ]
            if any(gap < -1 for gap in gaps):
                raise ValueError(f"{scope}: barrier and kernel intervals out of order")
            measured[scope + "_barrier_gap_us"] = gaps
    return measured


def profile_calls(forward, backward, names, args, path, group):
    import torch
    from torch_npu import profiler

    mode = args.kernel_benchmark
    activities = [profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU]
    with device_entry(mode), profiler.profile(activities=activities) as prof:
        for _ in range(args.warmup + args.loops):
            finish_previous(group)
            output = forward()
            finish_previous(group)
            backward(output)
            del output
        torch.npu.synchronize()
    prof.export_chrome_trace(str(path))
    intervals = extract_intervals(json.loads(path.read_bytes()), names, args.warmup, args.loops, mode)
    path.with_suffix(".intervals.json").write_text(json.dumps(intervals))
    return {scope: [duration / 1000 for _, duration in intervals[scope]] for scope in names}
