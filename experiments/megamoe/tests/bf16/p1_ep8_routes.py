"""Freeze P1 router inputs and CPU placement expectations before using devices."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path
from random import Random

import numpy as np


def make_routes():
    order = list(range(32768))
    Random(20260825).shuffle(order)
    skew = np.empty((32768, 8), dtype=np.int32)
    even = np.empty_like(skew)
    cold = [8 * rank + local for local in range(8) for rank in range(1, 8)]
    hot_cursor = cold_cursor = 0
    for i, token in enumerate(order):
        extra = 1 + int(i < 5571)
        skew[token] = (
            [0]
            + [1 + (hot_cursor + j) % 7 for j in range(extra)]
            + [cold[(cold_cursor + j) % len(cold)] for j in range(7 - extra)]
        )
        even[token] = [8 * rank + (i + rank) % 8 for rank in range(8)]
        hot_cursor += extra
        cold_cursor += 7 - extra
    return even.reshape(8, 4096, 8), skew.reshape(8, 4096, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    historical = runpy.run_path(str(args.oracle))
    model = Path(__file__).resolve().parents[2] / "python/deep_ep_experimental/megamoe/balancing_plan.py"
    policy = runpy.run_path(str(model))
    even, skew = make_routes()
    assert all(np.all(np.diff(np.sort(a, axis=-1), axis=-1) > 0) for a in (even, skew))
    counts = np.stack([np.bincount(a.ravel(), minlength=64) for a in skew])
    owned = counts.sum(0).reshape(8, 8)
    assert owned.sum(1).tolist() == [71107] + [27291] * 7
    assert owned[0].tolist() == [32768] + [5477] * 7
    assert np.array_equal(np.bincount(even.ravel(), minlength=64), np.full(64, 4096))
    placement = historical["moonep"](counts, 8, 8)
    quota = policy["_proportional_source_quota"](counts, placement.quota.sum(0))
    logical = np.stack([np.roll(skew, offset, axis=1) for offset in (0, 71, 257)])
    physical = []
    for ids in logical:
        plan = historical["compile_plan"](
            ids, historical["PlannerProposal"](placement.copies, quota), historical["PlannerResources"](8, 8, 71168)
        )
        assert plan.execution_counts.sum(1).tolist() == [32768] * 8
        physical.append(plan.physical_ids)
    args.out.mkdir(parents=True, exist_ok=True)
    balanced = np.stack([np.roll(even, offset, axis=1) for offset in (0, 71, 257)])
    np.savez_compressed(
        args.out / "routes.npz",
        balanced=balanced,
        skew=logical,
        physical=physical,
        copies=placement.copies,
        quota=quota,
        execution=plan.execution_counts,
    )
    info = dict(
        seed=20260825,
        offsets=[0, 71, 257],
        home=owned.tolist(),
        max_mean=71107 / 32768,
        source_counts=counts.tolist(),
        execution=plan.execution_counts.tolist(),
        copies=placement.copies.tolist(),
        maxvio=7,
        logical_sha256=[hashlib.sha256(ids.tobytes()).hexdigest() for ids in logical],
    )
    (args.out / "route_manifest.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
