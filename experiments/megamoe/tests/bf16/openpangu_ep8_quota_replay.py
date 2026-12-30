"""Same logical expert/token and slot loads, change only expert 0 source quotas."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np


def make(routes):
    logical, old = routes["logical_ids"], routes["physical_ids"]
    mask = logical == 0
    assert np.all(mask.sum(axis=(1, 2)) == 4096)
    slots, totals = np.unique(old[mask], return_counts=True)
    quota = np.tile(totals // 8, (8, 1))
    cursor = 0
    for j, total in enumerate(totals):
        rem = total % 8
        quota[(cursor + np.arange(rem)) % 8, j] += 1
        cursor = (cursor + rem) % 8
    new = old.copy()
    for s in range(8):
        new[s][mask[s]] = np.repeat(slots, quota[s])
    assert np.array_equal(np.bincount(new.ravel()), np.bincount(old.ravel()))
    assert np.array_equal(new[~mask], old[~mask])
    return old, new


def measure(args, rank, buf, on, step, leaves, report):
    from openpangu_ep8 import error_metrics
    from openpangu_ep8_diagnostics import timers
    import torch
    import torch_npu.profiler as prof

    step(verify=True)
    ids = [torch.from_numpy(x[rank].copy()).npu() for x in make(np.load(args.routes))]
    native = buf._rank_plan
    arm = 0

    def replay(*a):
        plan = native(*a)
        plan.physical_ids = ids[arm]
        return plan

    with patch.object(buf, "_rank_plan", replay):
        expected = None
        for arm in (0, 1):
            y, _ = step()
            actual = [v.detach().cpu() for v in (y, *(x.grad for x in leaves))]
            if arm == 0:
                expected = actual
            else:
                report["accuracy"] = {
                    k: error_metrics(a, b) for k, a, b in zip(("y", "dx", "dp", "dw1", "dw2"), expected, actual)
                }
                assert all(v["passed"] for v in report["accuracy"].values())
            assert buf.last_counts.cpu().tolist() == report["execution_rows"]
        del actual, expected, y
        for arm in (0, 1, 1, 0):
            step()
        modes = []
        with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU]) as profile:
            for i in range(12):
                for arm in (0, 1) if i % 2 == 0 else (1, 0):
                    step(profile=True)
                    modes.append(arm)
        path = args.out / f"profiler-{rank}.json"
        profile.export_chrome_trace(str(path))
        data = json.loads(path.read_bytes())
        events = data if isinstance(data, list) else data["traceEvents"]
        for ph in ("forward", "backward"):
            es = sorted(
                (
                    e
                    for e in events
                    if e.get("ph") == "X"
                    and "mega_moe_bf16_" + ph in e.get("name", "")
                    and e.get("args", {}).get("Task Type", "").startswith("KERNEL")
                ),
                key=lambda e: float(e["ts"]),
            )
            assert len(es) == len(modes)
            report[ph] = [(m, float(e["dur"])) for m, e in zip(modes, es)]
        for arm in (0, 1):
            dest = args.out / f"arm{arm}"
            dest.mkdir(exist_ok=True)
            timers(SimpleNamespace(out=dest), rank, buf, True, step, report)
    (args.out / f"rank{rank}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    from openpangu_ep8 import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--routes", required=True, type=Path)
    args = parser.parse_args()
    args.phase, args.arm = "diagnostic", "rank"
    run(args, diagnostic=measure)
