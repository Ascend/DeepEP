"""Generate deterministic three-microbatch P1 gate inputs for EP32 and EP64."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from deep_ep_experimental.megamoe.balancing_plan import (
    plan_expert_balance,
    proportional_rank_plan,
    remap_physical_ids,
)


def generate(world, out):
    if world not in (32, 64):
        raise ValueError("expected EP32 or EP64")
    experts, seq, k, peak = 64, 4096, 8, 71107
    home = experts // world
    rng = np.random.default_rng(20261203)
    # Each eight-token block contains every logical expert exactly once.
    blocks = np.broadcast_to(np.arange(experts, dtype=np.int32), (world * seq // 8, experts))
    even = rng.permuted(blocks, axis=1).reshape(world, seq, k)
    skew = even.copy()
    rows = skew.reshape(-1, k)
    eligible = np.flatnonzero(np.all(rows >= home, axis=1))
    added = peak - seq * k
    chosen = rng.choice(eligible, size=added, replace=False)
    rows[chosen, rng.integers(k, size=added)] = np.arange(added) % home
    assert np.all(np.diff(np.sort(rows, axis=1), axis=1) > 0)
    sources = np.stack([np.bincount(ids.ravel(), minlength=experts) for ids in skew])
    owner_loads = sources.sum(0).reshape(world, home).sum(1)
    assert owner_loads.max() == peak and np.all(sources.sum(1) == seq * k)
    capacity = ((peak + 255) // 256) * 256
    offsets = (0, 71, 257)
    logical = np.stack([np.roll(skew, offset, axis=1) for offset in offsets])
    fixture = dict(
        world=world,
        capacity=capacity,
        skew=logical,
        balanced=np.stack([np.roll(even, offset, axis=1) for offset in offsets]),
    )
    info = dict(
        ep=world,
        home_experts=home,
        hidden=7168,
        ffn=2560,
        seq=seq,
        topk=k,
        seed=20261203,
        offsets=offsets,
        capacity=capacity,
        owner_loads=owner_loads.tolist(),
        max_mean=float(peak / owner_loads.mean()),
        logical_sha256=[hashlib.sha256(ids.tobytes()).hexdigest() for ids in logical],
    )
    for prefix, plan in [
        ("", proportional_rank_plan(sources, home_experts=home, max_recv_tokens=capacity)),
        ("tile_", plan_expert_balance(sources, home_experts=home, replica_slots=home, max_recv_tokens=capacity)),
    ]:
        physical = np.stack(
            [[remap_physical_ids(plan, rank, ids) for rank, ids in enumerate(batch)] for batch in logical]
        )
        for actual, expected in zip(physical, logical):
            np.testing.assert_array_equal(plan.physical_to_logical.ravel()[actual], expected)
            np.testing.assert_array_equal(
                np.bincount(actual.ravel(), minlength=world * plan.physical_slots), plan.execution_counts.ravel()
            )
        if not prefix:
            np.testing.assert_array_equal(plan.receive_counts, np.full(world, seq * k))
        for name, value in dict(
            copies=plan.copies, quota=plan.source_quota, execution=plan.execution_counts, physical=physical
        ).items():
            fixture[prefix + name] = value
        info[prefix + "receive_counts"] = plan.receive_counts.tolist()
        info[prefix + "plan_digest"] = plan.digest
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "routes.npz", **fixture)
    (out / "route_manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"EP{world}: {world * seq * k} routes per microbatch, owner peak {peak}, capacity {capacity}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep", type=int, choices=(32, 64), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.ep, args.out)
