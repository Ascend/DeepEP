"""Score the CPU + NPU SwiGLU reference against frozen EP8 fused tensors."""

import argparse
import json
from pathlib import Path

import numpy as np

from deep_ep_experimental.latent_megamoe import golden
from score_small import write
from swiglu_golden import digest, ep8_spec, lg, unpack


def evaluate(root, fused, golden_dir, mode, batch, rank):
    spec = ep8_spec(mode, batch, rank)
    key = f"{mode}_{batch}_{rank}"
    case = root / key
    trace = json.loads((case / "result.json").read_text())
    meta = json.loads((fused / (key + ".json")).read_text())
    if any(m["spec"] != spec or m["rank"] != rank for m in (trace, meta)):
        raise ValueError(f"{key}: mismatched inputs")
    if trace["operator"] != "torch_npu.npu_swiglu" or not (meta["fused"] and meta["shared"]):
        raise ValueError(f"{key}: unexpected backend")
    if trace["ids"] != digest(lg.local_routes(spec, rank)[0]):
        raise ValueError(f"{key}: routing mismatch")
    for kind, width in (("routed", 16), ("shared", 2)):
        if trace["stats"][kind]["elements"] != width * batch * 2048:
            raise ValueError(f"{key}: incomplete {kind} activations")
    cpu, counts, selected = golden.load(golden_dir, spec, rank)
    if (
        not np.array_equal(selected, np.arange(batch))
        or not np.array_equal(meta["counts"], counts)
        or not np.array_equal(meta["cumulative"], 7 + 2 * counts)
    ):
        raise ValueError(f"{key}: token or count mismatch")
    actual = np.load(fused / (key + ".npy"), allow_pickle=False)
    if actual.dtype != np.uint16 or actual.shape != cpu.shape:
        raise ValueError(f"{key}: expected full BF16 output")
    x = unpack(actual)
    if not np.isfinite(x).all():
        raise ValueError(f"{key}: nonfinite fused data")
    rows = []
    info = dict(mode=mode, batch=batch, rank=rank)
    for variant in ("cpu", "route_only", "shared_only", "hybrid"):
        y = np.load(case / (variant + ".npy"), allow_pickle=False)
        if y.dtype != np.uint16 or y.shape != actual.shape or digest(y) != trace["outputs"][variant]:
            raise ValueError(f"{key}: corrupt {variant} output")
        expected = unpack(y)
        if not np.isfinite(expected).all():
            raise ValueError(f"{key}: nonfinite {variant} reference")
        if variant == "cpu" and not np.array_equal(expected.view(np.uint32), cpu.view(np.uint32)):
            raise ValueError(f"{key}: pure CPU control does not match original Golden")
        score = golden.compare(x, expected)
        rows.append(dict(**info, variant=variant, different=int(np.count_nonzero(y != actual)), **score))
    return rows, [dict(**info, branch=k, **v) for k, v in trace["stats"].items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "fused", "golden_dir", "dest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    rows, summary, activations = [], [], []
    for mode in ("w4a8", "w4a4"):
        for batch in (700, 8192):
            group = []
            for rank in range(8):
                scores, stats = evaluate(args.root, args.fused, args.golden_dir, mode, batch, rank)
                group.extend(scores)
                activations.extend(stats)
            rows.extend(group)
            for variant in dict.fromkeys(r["variant"] for r in group):
                part = [r for r in group if r["variant"] == variant]
                summary.append(
                    dict(
                        mode=mode,
                        batch=batch,
                        variant=variant,
                        passed=sum(int(r["passed"]) for r in part),
                        equal=sum(r["different"] == 0 for r in part),
                        failed_ranks=" ".join(str(r["rank"]) for r in part if not r["passed"]),
                        **{k: sum(r[k] for r in part) for k in ("elements", "different", "bad_elements")},
                        **{k: max(r[k] for r in part) for k in ("max_abs_error", "max_mixed_error")},
                    )
                )
                print(summary[-1], flush=True)
    write(args.dest / "ranks.csv", rows)
    write(args.dest / "summary.csv", summary)
    write(args.dest / "activations.csv", activations)
    return int(any(not r["passed"] for r in rows if r["variant"] == "hybrid"))


if __name__ == "__main__":
    raise SystemExit(main())
