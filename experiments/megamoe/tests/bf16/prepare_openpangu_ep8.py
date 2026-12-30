"""Freeze the OpenPangu EP8 routes and compare against the historical MoonEP oracle."""

import hashlib
import json
import runpy
import argparse
from pathlib import Path
from random import Random

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oracle", required=True, type=Path, help="historical matched-chain-policy-v1/planner_contract.py"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    oracle = runpy.run_path(str(args.oracle))
    order = list(range(32768))
    Random(20260825).shuffle(order)
    cold = [rank * 6 + local for local in range(6) for rank in range(1, 8)]
    ids = np.empty((32768, 8), dtype=np.int32)
    a = b = 0
    for i, token in enumerate(order):
        extra = 1 + int(i < 5571)
        ids[token] = [0] + [1 + (a + j) % 5 for j in range(extra)] + [cold[(b + j) % 42] for j in range(7 - extra)]
        a += extra
        b += 7 - extra
    assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
    ids = ids.reshape(8, 4096, 8)
    source = np.stack([np.bincount(rank.ravel(), minlength=48) for rank in ids])
    plan = oracle["compile_plan"](ids, oracle["moonep"](source, 6, 6), oracle["PlannerResources"](6, 6, 71168))
    home = source.sum(axis=0).reshape(8, 6).sum(axis=1)
    assert home.tolist() == [71107] + [27291] * 7
    assert plan.execution_counts.sum(axis=1).tolist() == [32768] * 8
    np.savez(
        out / "routes.npz",
        logical_ids=ids,
        physical_ids=plan.physical_ids,
        copies=plan.copies,
        source_counts=source,
        quota=plan.quota,
        execution_counts=plan.execution_counts,
    )
    info = dict(
        logical_id_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
        expert_counts=source.sum(axis=0).tolist(),
        fixed_rows=home.tolist(),
        planned_rows=plan.execution_counts.sum(axis=1).tolist(),
        rank_imbalance=home.max() / home.mean(),
        maxvio=source.sum(axis=0).max() / source.sum(axis=0).mean() - 1,
    )
    (out / "route_manifest.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()
