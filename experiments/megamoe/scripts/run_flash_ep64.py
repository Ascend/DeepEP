"""Plan or run the DeepSeek V4.1 Flash EP64 accuracy and performance cases."""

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
PRECISIONS = {"a8w4": ("legacy", "mte_optimized"), "a4w4": ("deepgemm-a4w4", "ll_a4w4")}
CONFIGS = Path("experiments/megamoe/python/deep_ep_experimental/megamoe/configs")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", action="store_true", help="Print the case matrix offline without launching or writing"
    )
    parser.add_argument("--mode", choices=("accuracy", "perf", "mixed", "both"), default="both")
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
    if args.mode == "mixed" and args.precision != "both":
        parser.error("--mode mixed always exercises A8W4, A4W4 and A8W8")
    if not args.plan and not args.hosts_file:
        parser.error("--hosts-file is required to launch the suite")
    return args


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def flash_config(root, local):
    name = f"deepseek_v4_1_flash_ep64_e{local}.json"
    path = root / CONFIGS / name
    config = read_json(path)
    expected = dict(hidden=5120, intermediate_hidden=2304, num_experts=local * 64, num_topk=6, num_shared_experts=1)
    if (
        config.get("model") != expected
        or config.get("bs_values") != BATCHES
        or config.get("shared_weight_bits") != 8
        or config.get("warmup") != 10
        or config.get("iters") != 30
        or config.get("seed") != 1234
        or config.get("schema_version") != 1
    ):
        raise ValueError(f"Incomplete or unexpected Flash EP64 configuration in {path}")
    return path, config


def launch(args, mode, precision, path, reuse):
    # Override BS_VALUES explicitly so the suite always includes all six sizes.
    argv = [
        "--ep-size",
        "64",
        "--config",
        str(path),
        "--input",
        "fp8",
        "--routing",
        "balanced",
        "--no-timer",
        "--verify-flash",
        "--numerics",
        "legacy" if mode == "mixed" else PRECISIONS[precision][0],
        "--mode",
        mode,
        "--bs-values",
        ",".join(map(str, BATCHES)),
    ]
    for key in ("hosts_file", "shared_code", "master_ip", "master_port", "shmem_port", "timeout", "wheel"):
        value = getattr(args, key)
        if value is not None:
            argv.extend(["--" + key.replace("_", "-"), str(value)])
    if not args.wheel and (args.skip_build or reuse):
        argv.append("--skip-build")
    return Path(batch_launch.main(argv)).resolve(strict=True)


def read_case(run, mode, case):
    bs = case["bs"]
    filename = "accuracy.json" if mode == "accuracy" else "profiling.json"
    path = run / f"bs_{bs}/rank_0/bs_{bs}" / filename
    report = read_json(path)
    rows = report if mode == "accuracy" else [report]
    if any(
        row.get("flash_verified") is not True
        or row.get("backend") != case["backend"]
        or row.get("routed_mode") != case["precision"]
        or row.get("bs") != bs
        or row.get("num_experts") != case["num_experts"]
        for row in rows
    ):
        raise ValueError(f"Wrong Flash case or unverified execution path in {path}")
    # batch_launch checks the numerical policy and tail-half performance data.
    # The standard suite additionally requires full token coverage and all 30 rank maxima.
    if mode == "accuracy":
        if sorted(row["rank"] for row in rows) != list(range(64)) or any(
            row["checked_token_count"] != bs
            or row["total_tokens"] != bs
            or not all(row[key] is True for key in ("passed", "finite", "counts_equal", "cumulative_counts_equal"))
            for row in rows
        ):
            raise ValueError(f"Missing, duplicate, sampled or failed rank in {path}")
        return dict(run_id=run.name, passed=True, checked_tokens=64 * bs)

    if report.get("alignment") != FLASH_ALIGNMENT:
        raise ValueError(f"Unexpected or missing Flash alignment in {path}")
    maxima = report.get("rank_max_all_rounds_us", [])
    if (
        report.get("recorded_rounds") != 30
        or len(maxima) != 30
        or report.get("rank_max_rounds_us") != maxima[15:]
        or report.get("rank_max_percentile_selection") != "all_formal_rounds_linear"
        or not all(type(x) in (int, float) and 0 < x < math.inf for x in maxima)
    ):
        raise ValueError(f"Incomplete rank-max samples in {path}")
    percentiles = statistics.quantiles(maxima, n=100, method="inclusive")
    result = dict(run_id=run.name, alignment=report["alignment"])
    for p in (50, 95, 99):
        key = f"rank_max_p{p}_us"
        if not math.isclose(report.get(key, 0), percentiles[p - 1]):
            raise ValueError(f"Invalid {key} in {path}")
        result[key] = report[key]
    return result


def run_mixed(args, root, configs):
    summary = dict(
        status="planned",
        ep_size=64,
        mode="mixed",
        precisions=["a8w4", "a4w4", "a8w8"],
        bs=BATCHES,
        experts=[64 * n for n in configs],
        runs=[],
    )
    if args.plan:
        print(json.dumps(summary, indent=2))
        return
    for path, config in configs.values():
        run = launch(args, "mixed", None, path, bool(summary["runs"]))
        plan = read_json(run / "launch.json")
        if (
            plan["run_id"] != run.name
            or plan["mode"] != "mixed"
            or plan["routing"] != "balanced"
            or plan["config"] != dict(config, numerics="legacy", verify_flash=True)
        ):
            raise ValueError(f"Unexpected mixed launch in {run}")
        result = read_json(run / "mixed.json")
        batch_launch.validate_mixed(result, plan)
        artifacts = read_json(run / "artifacts.json")
        for key in ("commit", "wheel_sha256"):
            if summary.setdefault(key, artifacts[key]) != artifacts[key]:
                raise ValueError(f"Mixed EP64 changed {key} in {run}")
        summary["runs"].append(dict(run_id=run.name, **result))
    summary["status"] = "completed"
    output = root / "benchmark-runs" / f"flash_ep64_mixed_{uuid.uuid4().hex[:12]}.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"[FLASH EP64] mixed precision transitions passed: {output}")
    return output


def main(argv=None):
    args = parse_args(argv)
    root = args.shared_code.resolve(strict=True)
    configs = {n: flash_config(root, n) for n in (6, 7)}
    if args.mode == "mixed":
        return run_mixed(args, root, configs)
    modes = ["accuracy", "perf"] if args.mode == "both" else [args.mode]
    precisions = list(PRECISIONS) if args.precision == "both" else [args.precision]
    cases = {
        (precision, local, bs): dict(
            precision=precision,
            config=configs[local][0].stem,
            num_experts=local * 64,
            experts_per_rank=local,
            bs=bs,
            backend=PRECISIONS[precision][1],
        )
        for precision, local, bs in product(precisions, configs, BATCHES)
    }
    summary = dict(
        status="planned",
        ep_size=64,
        nodes=8,
        routing="balanced",
        timer=False,
        shared_weight_bits=8,
        warmup=10,
        iters=30,
        modes=modes,
        case_count=len(cases),
        cases=list(cases.values()),
    )
    if "perf" in modes:
        for path, config in configs.values():
            if config.get("alignment") != FLASH_ALIGNMENT:
                raise ValueError(f"Unexpected or missing Flash alignment in {path}")
        summary["alignment"] = FLASH_ALIGNMENT
    if args.plan:
        print(json.dumps(summary, indent=2))
        return

    runs = set()
    for mode, precision, local in product(modes, precisions, configs):
        path, config = configs[local]
        run = launch(args, mode, precision, path, bool(runs))
        manifest = read_json(run / "launch.json")
        expected = dict(config, numerics=PRECISIONS[precision][0], verify_flash=True)
        if (
            run in runs
            or manifest["run_id"] != run.name
            or manifest["mode"] != mode
            or manifest["config"] != expected
            or manifest["timer"]
            or manifest["routing"] != "balanced"
            or manifest["input"] != "fp8"
        ):
            raise ValueError(f"Duplicate or mismatched Flash launch in {run}")
        artifacts = read_json(run / "artifacts.json")
        for key in ("commit", "wheel_sha256"):
            if summary.setdefault(key, artifacts[key]) != artifacts[key]:
                raise ValueError(f"Flash suite changed {key} in {run}")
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
