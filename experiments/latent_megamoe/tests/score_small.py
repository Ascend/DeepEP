"""Strict, full-token three-way comparison using the installed DeepEP checker."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import latent_golden as lg
from deep_ep_experimental.latent_megamoe import golden, reference as mx


def fp32(x):
    assert x.dtype == np.uint16
    return (x.astype(np.uint32) << 16).view(np.float32)


def compare(key, *, candidate, fused_dir, golden_dir):
    name, bs, rank = key.split("_")
    rank = int(rank)
    meta = json.loads((candidate / (key + ".json")).read_text())
    full = json.loads((fused_dir / (key + ".json")).read_text())
    spec = meta["spec"]
    parser = argparse.ArgumentParser()
    lg.add_arguments(parser)
    cfg = parser.parse_args(
        [
            "--mode",
            name,
            "--batch",
            bs,
            "--kimi-widths",
            "--local-experts",
            "72",
            "--topk",
            "16",
            "--shared-experts",
            "2",
            "--shared-intermediate",
            "2048",
            "--shared-weight-bits",
            "8",
        ]
    )
    assert spec == lg.contract(cfg, 8, rank)
    assert spec == full["spec"] and spec["bs"] == int(bs) and spec["mode"] == name
    assert meta["rank"] == full["rank"] == rank and spec["check_tokens"] == 0
    assert full["fused"] and full["shared"]
    expected, counts, selected = golden.load(golden_dir, spec, rank)
    assert np.array_equal(meta["counts"], counts) and np.array_equal(full["counts"], counts)
    assert np.array_equal(full["cumulative"], 7 + 2 * counts)
    assert np.array_equal(selected, np.arange(int(bs)))
    fused = fp32(np.load(fused_dir / (key + ".npy"), allow_pickle=False))
    base = np.load(candidate / (key + ".npy"), allow_pickle=False)
    ref = fp32(base)
    rows = []

    def record(test, against, x, y):
        info = golden.compare(x, y)
        assert info["diff_thd"] == 0.01 and info["pct_thd"] == 0.05 and info["max_diff"] == 0.1
        assert x.shape == y.shape == (int(bs), 4352)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        error = mx.error_metrics(x, y)
        diff = np.abs(x - y)
        denom = np.maximum(np.maximum(np.abs(x), np.abs(y)), (1.0 / (1 << 14)) / 0.01) + 1e-9
        mixed = np.where(diff < 0.01, diff, diff / denom)
        i, j = np.unravel_index(mixed.argmax(), x.shape)
        assert float(mixed[i, j]) == info["max_mixed_error"]
        rows.append(
            dict(
                mode=name,
                batch=int(bs),
                rank=rank,
                test=test,
                against=against,
                counts_equal=True,
                different=int(np.count_nonzero(x.view(np.uint32) != y.view(np.uint32))),
                peak_tokens=int(np.any(mixed > 0.1, axis=1).sum()),
                token=int(i),
                channel=int(j),
                actual=float(x[i, j]),
                expected=float(y[i, j]),
                relative_rmse=error["relative_rmse"],
                **info,
            )
        )

    record("fused", "cpu", fused, expected)
    record("explicit", "cpu", ref, expected)
    record("explicit", "fused", ref, fused)
    with np.load(candidate / (key + ".npz"), allow_pickle=False) as delta:
        for variant in delta.files:
            x = fp32(base ^ delta[variant])
            record(variant, "cpu", x, expected)
            record(variant, "fused", x, fused)
            record(variant, "explicit", x, ref)
    return rows


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("fused_dir", type=Path)
    parser.add_argument("golden_dir", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--variant",
        default="native_refined",
        choices=[
            "native",
            "explicit",
            "native_ordered",
            "explicit_ordered",
            "native_refined",
            "explicit_refined",
        ],
    )
    parser.add_argument("--against", choices=["cpu", "fused", "both"], default="both")
    args = parser.parse_args()
    keys = [f"{m}_{b}_{r}" for b in (700, 8192) for m in ("w4a4", "w4a8") for r in range(8)]
    run = partial(compare, candidate=args.candidate, fused_dir=args.fused_dir, golden_dir=args.golden_dir)
    args.dest.mkdir(exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for key, result in zip(keys, pool.map(run, keys)):
            rows.extend(result)
            print(
                key,
                [(r["test"], r["passed"], r["bad_elements"]) for r in result if r["against"] == "fused"],
                flush=True,
            )
    write(args.dest / "ranks.csv", rows)
    summary = []
    fields = ("mode", "batch", "test", "against")
    for key in dict.fromkeys(tuple(r[k] for k in fields) for r in rows):
        group = [r for r in rows if tuple(r[k] for k in fields) == key]
        assert len(group) == 8
        summary.append(
            dict(
                zip(fields, key),
                passed=sum(r["passed"] for r in group),
                equal_ranks=sum(r["different"] == 0 for r in group),
                **{k: sum(r[k] for r in group) for k in ("bad_elements", "elements", "different", "peak_tokens")},
                **{k: max(r[k] for r in group) for k in ("max_mixed_error", "max_abs_error", "relative_rmse")},
            )
        )
    write(args.dest / "summary.csv", summary)
    against = ["cpu", "fused"] if args.against == "both" else [args.against]
    selected = [r for r in summary if r["test"] == args.variant and r["against"] in against]
    if len(selected) != 4 * len(against):
        raise ValueError(f"Missing EP8 results for {args.variant}")
    for r in selected:
        print(r["mode"], r["batch"], r["test"], "vs", r["against"], f"{r['passed']}/8")
    return int(any(r["passed"] != 8 for r in selected))


if __name__ == "__main__":
    raise SystemExit(main())
