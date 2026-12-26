"""Check EP8 outputs against NPU-quantized and original CPU references."""

import argparse
import json
from pathlib import Path

import numpy as np

from deep_ep_experimental.latent_megamoe import golden
from hybrid_golden import ep8_spec
from score_small import fp32, write


def compare(args, mode, batch, rank):
    spec = ep8_spec(mode, batch, rank)
    key = f"{mode}_{batch}_{rank}"
    hybrid, fused = [json.loads((base / (key + ".json")).read_text()) for base in (args.hybrid, args.fused)]
    cpu, counts, selected = golden.load(args.cpu, spec, rank)
    if not np.array_equal(selected, np.arange(batch)):
        raise ValueError(f"{key}: CPU reference is not full-token")
    for meta in (hybrid, fused):
        if meta["spec"] != spec or meta["rank"] != rank or not np.array_equal(meta["counts"], counts):
            raise ValueError(f"{key}: mismatched contract or route counts")
    if not (fused["fused"] and fused["shared"] and np.array_equal(fused["cumulative"], 7 + 2 * counts)):
        raise ValueError(f"{key}: invalid fusion or cumulative counts")
    values = dict(
        cpu=cpu,
        hybrid=np.load(args.hybrid / (key + ".npy"), allow_pickle=False),
        fused=fp32(np.load(args.fused / (key + ".npy"), allow_pickle=False)),
    )
    for name, x in values.items():
        if x.shape != (batch, 4352) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"{key}: invalid {name} data")
    info = dict(mode=mode, batch=batch, rank=rank)
    rows = []
    for test, against in (("fused", "hybrid"), ("fused", "cpu"), ("hybrid", "cpu")):
        a, b = values[test], values[against]
        score = golden.compare(a, b)
        diff = np.count_nonzero(a.view(np.uint32) != b.view(np.uint32))
        rows.append(dict(**info, test=test, against=against, different=int(diff), **score))
    audit = [dict(**info, stage=k, **v) for k, v in hybrid["quantization"].items()]
    return rows, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hybrid", "fused", "cpu", "dest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    rows, audit, summary = [], [], []
    for batch in (700, 8192):
        for mode in ("w4a4", "w4a8"):
            group = []
            for rank in range(8):
                scores, stages = compare(args, mode, batch, rank)
                group.extend(scores)
                audit.extend(stages)
            rows.extend(group)
            for test, against in dict.fromkeys((r["test"], r["against"]) for r in group):
                part = [r for r in group if (r["test"], r["against"]) == (test, against)]
                summary.append(
                    dict(
                        mode=mode,
                        batch=batch,
                        test=test,
                        against=against,
                        passed=sum(r["passed"] for r in part),
                        failed_ranks=" ".join(str(r["rank"]) for r in part if not r["passed"]),
                        **{k: sum(r[k] for r in part) for k in ("elements", "different", "bad_elements")},
                        **{k: max(r[k] for r in part) for k in ("max_abs_error", "max_mixed_error")},
                    )
                )
                print(summary[-1], flush=True)
    write(args.dest / "summary.csv", summary)
    write(args.dest / "ranks.csv", rows)
    write(args.dest / "quantization.csv", audit)
    # Failure is meaningful even when the two reference paths agree.
    return int(any(not r["passed"] for r in rows if r["against"] == "hybrid"))


if __name__ == "__main__":
    raise SystemExit(main())
