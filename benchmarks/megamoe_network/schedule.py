"""Network schedule runner, idle control, torch_npu.profiler collection, and CSV parsing."""

import csv
from math import ceil, isfinite
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns, sleep


def at(value, i):
    return value[i % len(value)] if isinstance(value, list) else value


def wait_until(deadline_ns):
    remaining = deadline_ns - perf_counter_ns()
    if remaining > 600_000:
        sleep((remaining - 500_000) / 1e9)
    while perf_counter_ns() < deadline_ns:
        pass


def idle_wait(us):
    if us > 0:
        wait_until(perf_counter_ns() + int(round(us * 1000)))


def do_sync(ctx, mode, tag):
    if mode == "none":
        return
    if mode == "hccl_barrier":
        if ctx.hccl_group is not None:
            ctx.torch.distributed.barrier(group=ctx.hccl_group)
    elif mode == "store_barrier":
        ctx.group.barrier(tag)
    else:
        raise ValueError(f"Unknown sync mode: {mode!r}")


def gather(ctx, value, tag):
    return ctx.group.all_gather(value, tag)


def stats(values):
    data = sorted(values)
    n = len(data)
    return {
        "count": n,
        "min": data[0],
        "mean": fmean(data),
        "p50": data[ceil(0.50 * n) - 1],
        "p95": data[ceil(0.95 * n) - 1],
        "max": data[-1],
    }


def parse_kernel_details(directory):
    """Parse all kernel_details*.csv files exported by torch_npu.profiler."""
    rows = []
    paths = sorted(Path(directory).rglob("kernel_details*.csv"))
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for idx, raw in enumerate(reader):
                row = {k.strip(): v for k, v in raw.items() if k is not None}
                name = (row.get("Name") or row.get("Kernel Name") or row.get("Type") or "").strip()
                if not name:
                    continue
                try:
                    start = float(row["Start Time(us)"])
                    duration = float(row["Duration(us)"])
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Invalid profiler row {path}:{idx + 2}: {row}") from exc
                if not isfinite(start) or not isfinite(duration) or duration <= 0:
                    raise ValueError(f"Non-finite/non-positive kernel timing at {path}:{idx + 2}")
                rows.append(
                    (
                        start,
                        row.get("Device_id", ""),
                        row.get("Stream ID", ""),
                        name,
                        round(duration, 3),
                    )
                )
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    kernels = {}
    megamoe_durations = []
    megamoe_starts = []
    megamoe_names = set()
    for start, _dev, _stream, name, duration in rows:
        kernels.setdefault(name, []).append(duration)
        if "megamoe" in name.replace("_", "").lower():
            megamoe_durations.append(duration)
            megamoe_starts.append(round(start, 3))
            megamoe_names.add(name)
    return {
        "files": [str(p) for p in paths],
        "total_kernels": len(rows),
        "kernel_counts": {k: len(v) for k, v in kernels.items()},
        "kernel_stats": {k: stats(v) for k, v in kernels.items()},
        "megamoe_names": sorted(megamoe_names),
        "megamoe_durations": megamoe_durations,
        "megamoe_starts": megamoe_starts,
    }


def summarize_megamoe_rounds(per_rank_durations, rounds, megamoe_per_round):
    """Compute cross-rank MAX/MIN per invocation, per-round curve, and early-vs-late drift."""
    expected = rounds * megamoe_per_round
    if expected <= 0 or not per_rank_durations:
        return None
    if any(len(seq) != expected for seq in per_rank_durations):
        return {
            "expected_count": expected,
            "actual_counts": [len(seq) for seq in per_rank_durations],
            "note": "MegaMoE kernel count did not match rounds * megamoe_per_round",
        }
    max_inv = [max(vals) for vals in zip(*per_rank_durations)]
    min_inv = [min(vals) for vals in zip(*per_rank_durations)]
    by_round = []
    for r in range(rounds):
        lo = r * megamoe_per_round
        hi = lo + megamoe_per_round
        s_max = stats(max_inv[lo:hi])
        s_min = stats(min_inv[lo:hi])
        by_round.append(
            {
                "round": r,
                "max_rank_mean_us": round(s_max["mean"], 3),
                "max_rank_p50_us": round(s_max["p50"], 3),
                "max_rank_p95_us": round(s_max["p95"], 3),
                "max_rank_max_us": round(s_max["max"], 3),
                "min_rank_mean_us": round(s_min["mean"], 3),
            }
        )
    window = max(1, rounds // 5)
    early_vals = [v for r in range(window) for v in max_inv[r * megamoe_per_round : (r + 1) * megamoe_per_round]]
    late_vals = [
        v for r in range(rounds - window, rounds) for v in max_inv[r * megamoe_per_round : (r + 1) * megamoe_per_round]
    ]
    early_stats = stats(early_vals)
    late_stats = stats(late_vals)
    drift_mean_pct = (late_stats["mean"] - early_stats["mean"]) * 100.0 / early_stats["mean"]
    drift_p50_pct = (late_stats["p50"] - early_stats["p50"]) * 100.0 / early_stats["p50"]
    return {
        "expected_count": expected,
        "sampled_rank_count": len(per_rank_durations),
        "max_rank_all": stats(max_inv),
        "min_rank_all": stats(min_inv),
        "drift": {
            "window_rounds": window,
            "early_rounds": [0, window - 1],
            "late_rounds": [rounds - window, rounds - 1],
            "early_mean_us": round(early_stats["mean"], 3),
            "late_mean_us": round(late_stats["mean"], 3),
            "mean_drift_pct": round(drift_mean_pct, 3),
            "early_p50_us": round(early_stats["p50"], 3),
            "late_p50_us": round(late_stats["p50"], 3),
            "p50_drift_pct": round(drift_p50_pct, 3),
        },
        "by_round": by_round,
    }


class Schedule:
    def __init__(self, ctx, cfg, plan, op_map):
        self.ctx = ctx
        self.cfg = cfg
        self.plan = plan
        self.op_map = op_map
        self.npu = ctx.torch.npu

    def sync(self):
        self.npu.synchronize()

    def play_round(self, round_idx, *, pace=True):
        """Execute one full forward round over plan['layer_plan']."""
        ctx = self.ctx
        ctx.round = round_idx
        ctx.last = ctx.x

        for layer_spec in self.plan["layer_plan"]:
            ctx.layer = layer_spec["layer"]
            ctx.block = layer_spec["block"]
            for step_idx, step in enumerate(layer_spec["steps"]):
                sid = step["step_id"]
                ctx.step = step["name"]
                ctx.step_id = sid
                base_ord = layer_spec["step_ordinals"][step_idx]
                op = self.op_map[sid]

                for call in range(step.get("repeat", 1)):
                    ctx.call = call
                    if base_ord is not None:
                        ctx.mode_ordinal = round_idx * self.plan["mode_counts"][step["op"]] + base_ord + call
                    else:
                        ctx.mode_ordinal = 0
                    op.run(ctx)

                if pace:
                    gap = at(step.get("idle_us", 0), round_idx)
                    isync = step.get("idle_sync", "none")
                    if gap > 0:
                        if step["op"] != "idle":
                            self.sync()
                        idle_wait(gap)
                    if isync != "none":
                        self.sync()
                        do_sync(ctx, isync, f"idle r{round_idx} l{ctx.layer} {sid}")

        if pace:
            round_idle = at(self.cfg.get("round_idle_us", 0), round_idx)
            round_sync = self.cfg.get("round_sync", "none")
            if round_idle > 0 or round_sync != "none":
                self.sync()
                if round_idle > 0:
                    idle_wait(round_idle)
                if round_sync != "none":
                    do_sync(ctx, round_sync, f"round_sync r{round_idx}")

    def warmup(self):
        """Warm up every weight set (to populate LL panel caches), then run warmup rounds."""
        ctx = self.ctx
        ctx.phase = "warmup"

        init_passes = 1
        for mode, num_wsets in self.plan["weight_sets_by_mode"].items():
            per_round = max(1, self.plan["mode_counts"].get(mode, 1))
            init_passes = max(init_passes, ceil(num_wsets / per_round))
        for p in range(init_passes):
            self.play_round(p, pace=False)
        self.sync()

        for i in range(self.cfg.get("warmup", 3)):
            self.play_round(i, pace=False)
        self.sync()

    def measure(self, out_dir):
        """Run cfg['rounds'] formal rounds under torch_npu.profiler on selected ranks."""
        ctx = self.ctx
        ctx.phase = "measure"
        rounds = self.cfg["rounds"]
        profile_cfg = self.plan["profile"]
        ranks = profile_cfg["ranks"]
        should_profile = ranks == "all" or ctx.rank in ranks

        def run_loop():
            self.sync()
            ctx.group.barrier("profiler ready")
            t0 = perf_counter_ns()
            for r in range(rounds):
                self.play_round(r, pace=True)
            self.sync()
            return (perf_counter_ns() - t0) / 1000.0

        prof_dir = None
        if should_profile:
            import torch_npu

            profiler = torch_npu.profiler
            prof_dir = Path(out_dir) / "profiler" / f"rank_{ctx.rank}"
            prof_dir.mkdir(parents=True, exist_ok=True)
            experimental = profiler._ExperimentalConfig(
                export_type=profiler.ExportType.Text,
                aic_metrics=getattr(profiler.AiCMetrics, profile_cfg["aic_metrics"]),
                profiler_level=profiler.ProfilerLevel.Level1,
                l2_cache=False,
                data_simplification=False,
            )
            with profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
                on_trace_ready=profiler.tensorboard_trace_handler(str(prof_dir)),
                profile_memory=False,
                with_stack=False,
                with_flops=False,
                with_modules=False,
                experimental_config=experimental,
            ) as prof:
                elapsed_us = run_loop()
                prof.step()
        else:
            elapsed_us = run_loop()

        return elapsed_us, prof_dir
