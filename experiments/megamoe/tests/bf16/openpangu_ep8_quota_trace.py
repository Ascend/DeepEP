"""Capture one linked planner and fused-kernel training step per online policy."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from openpangu_ep8 import run
from openpangu_ep8_diagnostics import timers


def capture(args, rank, buf, on, step, leaves, report):
    from deep_ep_experimental.megamoe.api import _extension

    out = args.out / report["arm"]
    out.mkdir(exist_ok=True)
    step(verify=True)
    for _ in range(2):
        step()
    if on:
        native = buf._balance

        class RecordingPlanner:
            def __getattr__(self, name):
                return getattr(native, name)

            def rank_outputs(self, ids):
                return native.rank_outputs(ids, True)

        with patch.object(buf, "_balance", RecordingPlanner()):
            timers(argparse.Namespace(out=out), rank, buf, True, step, report)
        ext = _extension()
        marks = list(ext.rank_timer_marks)
        lanes = ext.rank_timer_lanes
        cycles = buf.last_plan._work[-8 - 2 * lanes * len(marks) : -8].cpu().view(torch.int64).reshape(lanes, -1)
        if cycles.min() <= 0 or (cycles[:, 1:] < cycles[:, :-1]).any():
            raise ValueError("Invalid planner timer capture")
        report.update(marks=marks, linked_cycles=cycles.tolist())
    else:
        timers(argparse.Namespace(out=out), rank, buf, False, step, report)
    (out / f"rank{rank}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gradient-return", choices=("tile", "staged"), default="tile")
    parser.add_argument("--arms", nargs="+", default=["rank", "proportional"], choices=("off", "rank", "proportional"))
    parser.set_defaults(phase="trace")
    run(parser.parse_args(), diagnostic=capture)
