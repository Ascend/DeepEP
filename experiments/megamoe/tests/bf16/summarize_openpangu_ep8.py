"""Aggregate validated EP8 samples. The input directory contains gate/, first/ and second/."""

import json
import statistics as st
import argparse
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2))


def describe(samples):
    return dict(rank_max_ms=samples, p50_ms=st.median(samples), min_ms=min(samples), max_ms=max(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--arms", nargs="+", choices=("off", "on", "typed", "rank", "proportional"), default=["off", "on"]
    )
    args = parser.parse_args()
    if "off" not in args.arms or len(args.arms) < 2 or len(set(args.arms)) != len(args.arms):
        parser.error("include off and at least one balanced arm; arm names must be unique")
    root = args.results
    results = {}
    for arm in args.arms:
        families = {
            name: [] for name in ("forward", "backward", "forward_wall", "backward_wall", "forward_backward_wall")
        }
        gate = [read(root / "gate" / f"{arm}-{r}.json") for r in range(8)]
        assert all(all(i["passed"] for i in g.get("metrics", {}).values()) for g in gate)
        assert all(g["forward_schedule"] == 0 for g in gate)
        if arm != "off":
            assert all(
                len(g["metrics"]) == 17 and g["input_sha256"] == read(root / "gate" / f"off-{r}.json")["input_sha256"]
                for r, g in enumerate(gate)
            )
        rows = [sum(g["execution_rows"]) for g in gate]
        assert sum(rows) == 262144
        rank_samples = {str(r): {"forward_ms": [], "backward_ms": [], "wall_ms": []} for r in range(8)}
        for batch in ("first", "second"):
            perrank = {key: [] for key in families}
            for rank in range(8):
                directory = root / batch / arm
                if not directory.is_dir():
                    directory = root / batch
                report = read(directory / f"{arm}-{rank}.json")
                assert (
                    report["input_sha256"]
                    == gate[rank]["input_sha256"]
                    == read(root / "gate" / f"off-{rank}.json")["input_sha256"]
                )
                assert report["execution_rows"] == gate[rank]["execution_rows"]
                trace = read(directory / f"rank{rank}-{arm}.json")
                events = trace if isinstance(trace, list) else trace["traceEvents"]
                rank_samples[str(rank)]["wall_ms"].extend(report["wall_ms"])
                if arm != "off":
                    opname = "mega_moe_moonep_rank" if arm in ("rank", "proportional") else "mega_moe_moonep_placement"
                    launches = sorted(
                        (
                            e
                            for e in events
                            if e.get("ph") == "X"
                            and opname in e.get("name", "")
                            and str(e.get("args", {}).get("Task Type", "")).startswith("KERNEL")
                        ),
                        key=lambda e: float(e["ts"]),
                    )
                    assert len(launches) == 6, (batch, rank, arm, opname, len(launches))
                    times = [float(e["dur"]) / 1000 for e in launches]
                    perrank.setdefault("planner_kernel", []).append(times)
                    rank_samples[str(rank)].setdefault("planner_kernel_ms", []).extend(times)
                for direction, col in (("forward", 0), ("backward", 1)):
                    kernels = sorted(
                        (
                            e
                            for e in events
                            if e.get("ph") == "X"
                            and "mega_moe_bf16_" + direction in e.get("name", "")
                            and str(e.get("args", {}).get("Task Type", "")).startswith("KERNEL")
                        ),
                        key=lambda e: float(e["ts"]),
                    )
                    assert len(kernels) == 6, (batch, rank, arm, direction, len(kernels))
                    times = [float(e["dur"]) / 1000 for e in kernels]
                    rank_samples[str(rank)][direction + "_ms"].extend(times)
                    perrank[direction].append(times)
                    wall = [t[col] for t in report["wall_ms"]]
                    assert len(wall) == 6
                    perrank[direction + "_wall"].append(wall)
                perrank["forward_backward_wall"].append([fwd + bwd for fwd, bwd in report["wall_ms"]])
                for key, values in report["isolated_ms"].items():
                    perrank.setdefault(key, []).append(values)
            for key, samples in perrank.items():
                assert len(samples) == 8
                families.setdefault(key, []).extend(max(t) for t in zip(*samples, strict=True))
        obj = {key: describe(vals) for key, vals in families.items()}
        for key, flops in (("forward", 1803886264320), ("backward", 3607772528640)):
            obj[key]["mfu_pct"] = 100 * flops / (432e9 * obj[key]["p50_ms"])
        obj["per_rank"] = rank_samples
        obj["recv_rows"] = rows
        obj["rank_imbalance"] = max(rows) / st.mean(rows)
        results[arm] = obj
    for arm in args.arms:
        if arm != "off":
            name = "speedup" if arm == "on" else f"{arm}_speedup_vs_off"
            results[name] = {
                key: results["off"][key]["p50_ms"] / results[arm][key]["p50_ms"]
                for key in ("forward", "backward", "forward_wall", "backward_wall", "forward_backward_wall")
            }
    write(root / "summary.json", results)


if __name__ == "__main__":
    main()
