"""Plan or run the EP64 LL accuracy and performance cases."""

import argparse
import importlib.util
from itertools import product
import json
import math
import os
from pathlib import Path
import signal
import statistics
import sys
import uuid

# The controller can use isolated Python (-I) before any wheel is installed.
spec = importlib.util.spec_from_file_location("batch_launch", Path(__file__).with_name("batch_launch.py"))
batch_launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch_launch)

FLASH_ALIGNMENT = dict(rows=100000, cols=30000, repeats=20)
BATCHES = [32, 64, 128, 256, 512, 1024]
PRECISIONS = {"a8w4": "deepll-a8w4", "a4w4": "deepll-a4w4"}
EXPERTS = (6, 7)
BACKEND = "mte_optimized"
WORLD = 64
ROUNDS = 30
CLAMP = 10.0
CONFIGS = Path("experiments/megamoe/python/deep_ep_experimental/megamoe/configs")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", action="store_true", help="Print the 24-case matrix offline without launching or writing"
    )
    parser.add_argument("--mode", choices=("accuracy", "perf", "both"), default="both")
    parser.add_argument("--precision", choices=(*PRECISIONS, "both"), default="both")
    parser.add_argument("--hosts-file", type=Path, help="Host list for eight nodes, required unless using --plan")
    parser.add_argument("--shared-code", type=Path, default=Path(os.environ.get("SHARED_CODE", batch_launch.ROOT)))
    parser.add_argument("--master-ip")
    parser.add_argument("--master-port", type=int)
    parser.add_argument("--shmem-port", type=int)
    parser.add_argument("--timeout", type=int)
    build = parser.add_mutually_exclusive_group()
    build.add_argument("--wheel", type=Path)
    build.add_argument("--skip-build", action="store_true")
    args = parser.parse_args(argv)
    if not args.plan and not args.hosts_file:
        parser.error("--hosts-file is required to launch the suite")
    return args


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def flash_config(root, precision, local):
    experts = local * WORLD
    path = root / CONFIGS / f"ep64_ll_{precision}_e{experts}.json"
    config = read_json(path)
    expected = dict(hidden=5120, intermediate_hidden=2304, num_experts=experts, num_topk=6, num_shared_experts=1)
    if (
        config.get("model") != expected
        or config.get("bs_values") != BATCHES
        or config.get("numerics") != PRECISIONS[precision]
        or config.get("routed_mode", precision) != precision
        or config.get("activation", "swiglu") != "swiglu"
        or config.get("activation_clamp") != CLAMP
        or config.get("rms_eps") is not None
        or config.get("shared_weight_bits") != 8
        or config.get("route_weight_before_quant", True) is not True
        or config.get("warmup") != 10
        or config.get("iters") != ROUNDS
        or config.get("seed") != 1234
        or config.get("schema_version") != 1
    ):
        raise ValueError(f"Incomplete or unexpected EP64 LL configuration in {path}")
    return path, config


def launch(args, mode, path, wheel):
    # Override BS_VALUES explicitly so the suite always includes all six sizes.
    argv = [
        "--ep-size",
        str(WORLD),
        "--config",
        str(path),
        "--input",
        "fp8",
        "--routing",
        "balanced",
        "--no-timer",
        "--require-ll",
        "--mode",
        mode,
        "--bs-values",
        ",".join(map(str, BATCHES)),
    ]
    for key in ("hosts_file", "shared_code", "master_ip", "master_port", "shmem_port", "timeout"):
        value = getattr(args, key)
        if value is not None:
            argv.extend(["--" + key.replace("_", "-"), str(value)])
    if wheel is not None:
        argv.extend(["--wheel", str(wheel)])
    elif args.skip_build:
        argv.append("--skip-build")
    return Path(batch_launch.main(argv)).resolve(strict=True)


def verify_samples(run, case, report, maxima):
    """Check all rounds against the per-rank profiler exports, including the discarded first half."""
    bs = case["bs"]
    root = run / f"bs_{bs}"
    tail = report.get("per_rank_rounds_us")
    if not isinstance(tail, list) or len(tail) != WORLD:
        raise ValueError(f"Incomplete per-rank samples in {root}")
    observed = [0.0] * ROUNDS
    for rank in range(WORLD):
        path = root / f"rank_{rank}/bs_{bs}/kernel_samples.json"
        samples = read_json(path)
        if not isinstance(samples, list) or len(samples) != ROUNDS:
            raise ValueError(f"Incomplete kernel samples in {path}")
        durations = []
        names = set()
        for i, sample in enumerate(samples):
            name = sample.get("name") if isinstance(sample, dict) else None
            if not isinstance(name, str) or "megamoepanelkernel" not in name.replace("_", "").lower():
                raise ValueError(f"Unexpected LL kernel in {path} at round {i + 1}")
            names.add(name)
            value = sample.get("duration_us")
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid kernel duration in {path} at round {i + 1}")
            durations.append(value)
            observed[i] = max(observed[i], value)
        # profiling.json stores the local kernel names and the last half of every rank's samples.
        if rank == 0 and report.get("kernel_names") != sorted(names):
            raise ValueError(f"Kernel names disagree with {path}")
        if tail[rank] != durations[ROUNDS // 2 :]:
            raise ValueError(f"Per-rank samples disagree with {path}")
    if observed != maxima or report.get("rank_max_rounds_us") != observed[ROUNDS // 2 :]:
        raise ValueError(f"Rank maxima disagree with kernel samples in {root}")


def read_case(run, mode, case):
    bs = case["bs"]
    precision = case["precision"]
    filename = "accuracy.json" if mode == "accuracy" else "profiling.json"
    path = run / f"bs_{bs}/rank_0/bs_{bs}" / filename
    report = read_json(path)
    if mode == "accuracy":
        if not isinstance(report, list) or len(report) != WORLD or not all(isinstance(row, dict) for row in report):
            raise ValueError(f"Missing, duplicate, sampled or failed rank in {path}")
        rows = report
        if sorted(row.get("rank") for row in rows) != list(range(WORLD)) or any(
            row.get("passed") is not True
            or row.get("finite") is not True
            or row.get("counts_equal") is not True
            or row.get("cumulative_counts_equal") is not True
            or row.get("checked_token_count") != bs
            or row.get("total_tokens") != bs
            or row.get("backend") != case["backend"]
            or row.get("last_launched_ll") is not True
            or row.get("route_weight_before_quant") is not True
            or row.get("numerical_contract") != f"deepll_{precision}_pre_quant_v1"
            for row in rows
        ):
            raise ValueError(f"Missing, duplicate, sampled or failed rank in {path}")
        return dict(run_id=run.name, passed=True, checked_tokens=WORLD * bs)

    resources = read_json(path.with_name("resources.json"))
    schedule = report.get("schedule")
    if (
        not isinstance(schedule, dict)
        or schedule.get("uses_ll") != 1
        or schedule.get("routed_bits") != (4 if precision == "a4w4" else 8)
        # Variable LL receivers cover the full registration even if all
        # ranks happen to submit the same smaller BS on this iteration.
        or schedule.get("variable_token_counts") != 1
        or schedule.get("local_bs") != bs
        or schedule.get("protocol_bs") != resources.get("max_tokens")
        or resources.get("schedule") != schedule
        or resources.get("prepared_bs") != bs
        or resources.get("max_tokens") != max(BATCHES)
        or resources.get("numerical_contract") != f"deepll_{precision}_pre_quant_v1"
        or resources.get("require_ll") is not True
        or resources.get("uses_ll") is not True
        or resources.get("ll_ranks") != [True] * WORLD
        or report.get("alignment") != FLASH_ALIGNMENT
        or report.get("measurement") != "full_moe"
        or report.get("backend") != case["backend"]
        or report.get("last_launched_ll") is not True
        or report.get("route_weight_before_quant") is not True
    ):
        raise ValueError(f"Unexpected or unverified EP64 LL performance path in {path}")
    critical = report.get("rank_max_all_rounds")
    if not isinstance(critical, dict):
        raise ValueError(f"Incomplete rank-max samples in {path}")
    maxima = critical.get("rank_max_rounds_us", [])
    if (
        report.get("recorded_rounds") != ROUNDS
        or critical.get("recorded_rounds") != ROUNDS
        or critical.get("ranks") != WORLD
        or critical.get("acceptance_rounds") is not True
        or critical.get("metric") != "megamoe_kernel_duration_us"
        or critical.get("aggregation") != "all_rounds_max_rank"
        or not isinstance(maxima, list)
        or len(maxima) != ROUNDS
        or not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in maxima)
    ):
        raise ValueError(f"Incomplete rank-max samples in {path}")
    verify_samples(run, case, report, maxima)
    percentiles = statistics.quantiles(maxima, n=100, method="inclusive")
    if not math.isclose(critical.get("p50_us", 0), percentiles[49]) or not math.isclose(
        critical.get("p95_us", 0), percentiles[94]
    ):
        raise ValueError(f"Invalid rank-max percentile in {path}")
    return dict(
        run_id=run.name,
        alignment=report["alignment"],
        rank_max_p50_us=percentiles[49],
        rank_max_p95_us=percentiles[94],
        rank_max_p99_us=percentiles[98],
    )


def main(argv=None):
    args = parse_args(argv)
    root = args.shared_code.resolve(strict=True)
    modes = ["accuracy", "perf"] if args.mode == "both" else [args.mode]
    precisions = list(PRECISIONS) if args.precision == "both" else [args.precision]
    configs = {
        (precision, local): flash_config(root, precision, local) for precision in precisions for local in EXPERTS
    }
    cases = {
        (precision, local, bs): dict(
            precision=precision,
            numerics=PRECISIONS[precision],
            config=configs[precision, local][0].stem,
            num_experts=local * WORLD,
            experts_per_rank=local,
            bs=bs,
            backend=BACKEND,
        )
        for precision, local, bs in product(precisions, EXPERTS, BATCHES)
    }
    summary = dict(
        status="planned",
        ep_size=WORLD,
        nodes=8,
        routing="balanced",
        timer=False,
        shared_weight_bits=8,
        warmup=10,
        iters=ROUNDS,
        capacity=max(BATCHES),
        activation="swiglu",
        activation_clamp=CLAMP,
        route_weight_before_quant=True,
        modes=modes,
        case_count=len(cases),
        cases=list(cases.values()),
    )
    if "perf" in modes:
        for path, config in configs.values():
            if config.get("alignment", FLASH_ALIGNMENT) != FLASH_ALIGNMENT:
                raise ValueError(f"Unexpected or missing EP64 LL alignment in {path}")
        summary["alignment"] = FLASH_ALIGNMENT
    if args.plan:
        print(json.dumps(summary, indent=2))
        return

    runs = set()
    wheel = args.wheel.resolve(strict=True) if args.wheel else None
    for mode, precision, local in product(modes, precisions, EXPERTS):
        path, config = configs[precision, local]
        run = launch(args, mode, path, wheel)
        manifest = read_json(run / "launch.json")
        if (
            run in runs
            or manifest["run_id"] != run.name
            or manifest["mode"] != mode
            or manifest["config"] != config
            or manifest["capacity"] != max(BATCHES)
            or manifest["ep_size"] != WORLD
            or manifest["require_ll"] is not True
            or manifest["timer"]
            or manifest["routing"] != "balanced"
            or manifest["input"] != "fp8"
        ):
            raise ValueError(f"Duplicate or mismatched EP64 LL launch in {run}")
        artifacts = read_json(run / "artifacts.json")
        # --skip-build searches dist/ and may be ambiguous after repeated builds.
        # Pin the first resolved artifact for every subsequent deployment.
        selected = Path(artifacts["wheel"]).resolve(strict=True)
        if wheel is not None and selected != wheel:
            raise ValueError(f"EP64 LL suite changed wheel path in {run}")
        wheel = selected
        for key in ("commit", "wheel_sha256"):
            if summary.setdefault(key, artifacts[key]) != artifacts[key]:
                raise ValueError(f"EP64 LL suite changed {key} in {run}")
        runs.add(run)
        for bs in BATCHES:
            case = cases[precision, local, bs]
            case[mode] = read_case(run, mode, case)
    summary["status"] = "completed"
    output = root / "benchmark-runs" / f"flash_ep64_{uuid.uuid4().hex[:12]}.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"[FLASH EP64] {len(cases)} cases completed ({', '.join(modes)}) {output}")
    return output


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, batch_launch.interrupt)
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print(f"[ERROR] {type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
