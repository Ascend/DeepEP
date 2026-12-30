"""Verify complete paired P1 runs and summarize full-layer wall time across ranks."""

import argparse
import json
from pathlib import Path

import numpy as np


ARMS = ("fixed-fused", "tile-fused", "C-fused")


def summarize(root, world):
    def reports(batch, arm, phase):
        rows = []
        for rank in range(world):
            path = root / batch / arm / f"rank{rank}.json"
            data = json.loads(path.read_text())
            if (data["rank"], data["world"], data["arm"], data["phase"]) != (rank, world, arm, phase):
                raise ValueError(f"unexpected rank/configuration in {path}")
            order = {"gate": ("B", *ARMS), "first": ARMS, "reverse": tuple(reversed(ARMS))}[batch]
            if tuple(data["arm_order"]) != order:
                raise ValueError(f"unexpected arm order in {path}")
            rows.append(data)
        return rows

    reference = reports("gate", "B", "gate")
    for row in reference:
        checks = row["shared_reference"]
        if checks.keys() != {"y", "dx", "dw1", "dw2"} or not all(v["passed"] for v in checks.values()):
            raise ValueError(f"framework shared-expert reference failed on rank {row['rank']}")

    def check_inputs(rows):
        for ref, item in zip(reference, rows):
            if item["input_sha256"] != ref["input_sha256"]:
                raise ValueError(f"unpaired inputs on rank {item['rank']}")

    def percentiles(values):
        p50, p95 = np.percentile(values, (50, 95))
        return {"p50_ms": float(p50), "p95_ms": float(p95)}

    summary = {"ep": world, "arms": {}}
    home = 64 // world
    for arm in ARMS:
        gates = reports("gate", arm, "gate")
        check_inputs(gates)
        expected = {
            f"{mb}/{name}" for mb in range(3) for name in ("y", "dx", "dp", "dw1", "dw2", "shared_dw1", "shared_dw2")
        }
        expected.update(f"{mb}/{name}/{expert}" for mb in range(3) for name in ("dw1", "dw2") for expert in range(home))
        loads = []
        for rank, row in enumerate(gates):
            checks = row["checks"]
            if checks.keys() != expected or not all(c["passed"] for c in checks.values()):
                raise ValueError(f"{arm}, rank {rank}: missing or failed numerical checks")
            loads.append([sum(row["routes"][str(mb)]["received"]) for mb in range(3)])
        timing, peaks = [], []
        for batch in ("first", "reverse"):
            rows = reports(batch, arm, "performance")
            check_inputs(rows)
            timings = np.asarray(
                [[[x[phase]["wall"] for phase in ("fwd", "bwd")] for x in row["samples"]] for row in rows]
            )
            if timings.shape != (world, 6, 2) or not np.all(np.isfinite(timings) & (timings > 0)):
                raise ValueError(f"invalid timing samples in {batch}/{arm}")
            # Each phase starts at a group fence; the slowest rank can change between phases.
            timing.extend(timings.max(axis=0))
            peaks.extend(row["peak_bytes"]["allocated"] for row in rows)
        values = np.asarray(timing)
        summary["arms"][arm] = dict(
            samples=len(values),
            fwd=percentiles(values[:, 0]),
            bwd=percentiles(values[:, 1]),
            paired=percentiles(values.sum(axis=1)),
            peak_allocated_bytes=max(peaks),
            peak_received=max(map(max, loads)),
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep", type=int, choices=(32, 64), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.dumps(summarize(args.out, args.ep), indent=2)
    (args.out / "summary.json").write_text(result + "\n")
    print(result)
