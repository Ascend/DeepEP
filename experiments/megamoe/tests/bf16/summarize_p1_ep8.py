"""Validate the P1 experiment, pair reverse-order microbatches and aggregate rank maxima."""

import argparse
import json
from pathlib import Path
from statistics import median
from ep8_shape import P1


def read(path):
    return json.loads(path.read_bytes())


def events(path):
    data = read(path)
    return data if isinstance(data, list) else data["traceEvents"]


def kernels(data, name):
    return sorted(
        (
            e
            for e in data
            if e.get("ph") == "X"
            and name in e.get("name", "")
            and str(e.get("args", {}).get("Task Type", "")).startswith("KERNEL")
        ),
        key=lambda e: float(e["ts"]),
    )


def describe(rows, flops=None):
    assert len(rows) == 12
    p50 = median(rows)
    result = dict(rank_max_ms=rows, p50_ms=p50, min_ms=min(rows), max_ms=max(rows))
    if flops:
        result["mfu_pct"] = 100 * flops / (432e9 * p50)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--arms", choices=("A", "B", "C", "C-fused"), nargs="+", default=list("ABC"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.runs
    summary = {}
    unit = 6 * P1.seq * P1.hidden * P1.ffn
    flops = {"fwd_kernel": unit * 8, "bwd_kernel": unit * 16}
    for method in ("wall", "event"):
        for d, factor in (("fwd", 9), ("bwd", 18), ("total", 27)):
            flops[d + "_" + method] = unit * factor
    for arm in args.arms:
        arm_flops = dict(flops)
        if arm == "C-fused":
            arm_flops.update(fwd_kernel=unit * 9, bwd_kernel=unit * 18)
        arm_flops["total_kernel"] = arm_flops["fwd_kernel"] + arm_flops["bwd_kernel"]
        raw, matrices, received, error_max, peaks = {}, [], [], {}, []
        gathered = {}
        for batch in ("first", "second"):
            bucket = {}
            for rank in range(8):
                gate = read(root / "gate" / arm / f"rank{rank}.json")
                b = read(root / "gate/B" / f"rank{rank}.json")
                report = read(root / batch / arm / f"rank{rank}.json")
                assert gate["input_sha256"] == report["input_sha256"]
                for k, value in b["input_sha256"].items():
                    if arm != "A" or not k.startswith("ids"):
                        assert value == report["input_sha256"][k]
                assert len(gate["routes"]) == 3
                assert len(gate["checks"]) == (69 if arm.startswith("C") else 0)
                if arm == "B":
                    assert len(gate["shared_reference"]) == 4
                for k, v in {**gate["checks"], **gate.get("shared_reference", {})}.items():
                    assert v["passed"]
                    error_max[k] = max(error_max.get(k, 0), v["rrmse"])
                route = gate["routes"]["0"]
                for mb in ("1", "2"):
                    assert gate["routes"][mb] == route
                if batch == "first":
                    matrices.append(route["to_rank"])
                    received.append(route["received"])
                samples = report["samples"]
                assert len(samples) == 6
                row = {}
                for timing in ("wall", "event"):
                    for d in ("fwd", "bwd"):
                        row[d + "_" + timing] = [s[d][timing] for s in samples]
                    row["total_" + timing] = [s["fwd"][timing] + s["bwd"][timing] for s in samples]
                profile = events(root / batch / arm / f"prof-{rank}.json")
                targets = {"fwd_kernel": "mega_moe_bf16_forward", "bwd_kernel": "mega_moe_bf16_backward"}
                if arm.startswith("C"):
                    targets["planner_kernel"] = "mega_moe_moonep_rank"
                for k, target in targets.items():
                    durations = [float(e["dur"]) / 1000 for e in kernels(profile, target)]
                    assert len(durations) == 6, (batch, arm, rank, target, len(durations))
                    if k == "bwd_kernel":
                        durations = durations[:3][::-1] + durations[3:][::-1]
                    row[k] = durations
                row["total_kernel"] = [f + b for f, b in zip(row["fwd_kernel"], row["bwd_kernel"], strict=True)]
                peaks.append(report["peak_bytes"])
                for k, series in row.items():
                    bucket.setdefault(k, []).append(series)
                raw[f"{batch}-{rank}"] = row
            for k, series in bucket.items():
                assert len(series) == 8
                gathered.setdefault(k, []).extend(max(s) for s in zip(*series, strict=True))
        totals = list(map(sum, received))
        assert totals == ([71107] + [27291] * 7 if arm == "B" else [32768] * 8)
        assert all(sum(s) == 32768 for s in matrices) and list(map(sum, zip(*matrices))) == totals
        summary[arm] = dict(
            metrics={k: describe(v, arm_flops.get(k)) for k, v in gathered.items()},
            flops_per_rank=arm_flops,
            per_rank=raw,
            source_to_execution=matrices,
            received_slots=received,
            received_rows=totals,
            rank_max_mean=max(totals) / 32768,
            max_rrmse=error_max,
            peak_bytes={k: max(p[k] for p in peaks) for k in peaks[0]},
        )
    for before, after, label in (
        ("B", "C", "BC_speedup"),
        ("B", "C-fused", "total_speedup"),
        ("C", "C-fused", "fusion_speedup"),
    ):
        if before in summary and after in summary:
            summary[label] = {
                k: v["p50_ms"] / summary[after]["metrics"][k]["p50_ms"]
                for k, v in summary[before]["metrics"].items()
                if k in summary[after]["metrics"]
            }
    summary["config"] = dict(
        seq=P1.seq,
        hidden=P1.hidden,
        ffn=P1.ffn,
        ep=P1.ep,
        topk=P1.topk,
        experts=P1.ep * P1.home,
        shared_experts=P1.shared,
        max_recv_tokens=P1.capacity,
        peak_bf16_tflops=432,
        gmm1_save_type="bf16",
        clipping=10,
        save_dispatched_x=False,
        planner_arm_C="moonep_rank_proportional",
        shared_and_redispatch={arm: ("native" if arm == "C-fused" else "framework") for arm in args.arms},
    )
    summary["batch_environments"] = {}
    for batch in ("first", "second"):
        provenance = root / (batch + ".environment")
        if provenance.is_file():
            summary["batch_environments"][batch] = provenance.read_text().splitlines()
    args.out.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
