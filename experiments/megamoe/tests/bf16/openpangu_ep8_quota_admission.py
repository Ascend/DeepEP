"""Isolate planner admission on aligned EP8 calls, independently of profiler export."""

import argparse
import json
from pathlib import Path
import time

import torch

from openpangu_ep8 import measure_plan_frontend, run


def diagnose(args, rank, buf, on, step, leaves, report):
    arm = report["arm"]
    for _ in range(3):
        step(wall=True)
    samples = {}

    def timed(name, fn):
        def measure(*a, **kw):
            torch.npu.synchronize()
            start = time.perf_counter()
            value = fn(*a, **kw)
            torch.npu.synchronize()
            samples.setdefault(name, []).append((time.perf_counter() - start) * 1000)
            return value

        return measure

    with measure_plan_frontend(buf, arm, samples, timed):
        for _ in range(6):
            step(wall=True)
    report["isolated_ms"] = samples
    (args.out / f"{args.batch}-{arm}-{rank}.json").write_text(json.dumps(report))
    args.batch += 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--routes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(phase="admission", arms=["rank", "proportional", "proportional", "rank"], batch=0)
    run(p.parse_args(), diagnostic=diagnose)
