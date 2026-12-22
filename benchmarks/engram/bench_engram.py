#!/usr/bin/env python3
"""Standard single-node and multi-node accuracy & performance benchmark for EngramBuffer.

Supports:
  1. Offline case-matrix planning without Torch/NPU or disk writes:
       python -I benchmarks/engram/bench_engram.py --plan
       python -I benchmarks/engram/bench_engram.py --suite workloads --plan
  2. Single-node (1P/2P/4P/8P) or multi-node (2x8P=16P, ...) NPU accuracy + profiling
     with zero shared filesystem across nodes:
       torchrun --standalone --nproc_per_node=8 benchmarks/engram/bench_engram.py \
           --label Ours --out ./engram_bench_8p
  3. Offline baseline-vs-candidate comparison & regression check:
       python -I benchmarks/engram/bench_engram.py \
           --compare ./base/summary.json ./cand/summary.json
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
from typing import Any, Callable

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
SUITES: dict[str, Path] = {
    "standard": CONFIG_DIR / "dsv4_1_standard.json",
    "workloads": CONFIG_DIR / "dsv4_1_workloads.json",
}
VALID_DTYPES = {"bfloat16": 2, "float8_e4m3fn": 1}
VALID_PATTERNS = {
    "uniform",
    "cross_host_only",
    "hotspot_remote_host",
    "pad50",
    "zipf_1.1",
    "holes_50pct",
    "all_holes",
    "special_all_ranks",
}


def load_and_validate_config(path: Path) -> dict[str, Any]:
    """Load and strictly validate a frozen Engram benchmark JSON configuration."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: configuration root must be a JSON object")
    if raw.get("schema_version") != 1:
        raise ValueError(f"{path}: unsupported schema_version={raw.get('schema_version')!r}, expected 1")

    model = raw.get("model")
    if not isinstance(model, dict):
        raise ValueError(f"{path}: missing 'model' object")
    epl = model.get("entries_per_layer")
    if not isinstance(epl, list) or not epl or any(not isinstance(x, int) or x <= 0 for x in epl):
        raise ValueError(f"{path}: model.entries_per_layer must be a non-empty list of positive ints")
    for key in ("hidden", "entries_per_token", "num_max_tokens"):
        val = model.get(key)
        if not isinstance(val, int) or val <= 0:
            raise ValueError(f"{path}: model.{key} must be a positive int, got {val!r}")

    configs = raw.get("configs")
    if not isinstance(configs, list) or not configs:
        raise ValueError(f"{path}: configs must be a non-empty list")
    seen_cfg: set[str] = set()
    for cfg in configs:
        if not isinstance(cfg, dict):
            raise ValueError(f"{path}: each config entry must be an object")
        name = cfg.get("name")
        dtype = cfg.get("dtype")
        sf_packs = cfg.get("num_sf_packs")
        col_sf = cfg.get("col_major_sf")
        if not isinstance(name, str) or not name or name in seen_cfg:
            raise ValueError(f"{path}: invalid or duplicate config name {name!r}")
        seen_cfg.add(name)
        if dtype not in VALID_DTYPES:
            raise ValueError(f"{path}: unsupported dtype {dtype!r}")
        if not isinstance(sf_packs, int) or sf_packs < 0:
            raise ValueError(f"{path}: num_sf_packs must be a non-negative int")
        if (dtype == "float8_e4m3fn") != (sf_packs > 0):
            raise ValueError(f"{path}: config {name!r} FP8 requires num_sf_packs > 0, BF16 requires 0")
        if not isinstance(col_sf, bool):
            raise ValueError(f"{path}: config {name!r} col_major_sf must be bool")

    cases = raw.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path}: cases must be a non-empty list")
    seen_case: set[str] = set()
    max_t = int(model["num_max_tokens"])
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError(f"{path}: each case entry must be an object")
        cname = case.get("name")
        ntok = case.get("num_tokens")
        pat = case.get("pattern", "uniform")
        if not isinstance(cname, str) or not cname or cname in seen_case:
            raise ValueError(f"{path}: invalid or duplicate case name {cname!r}")
        seen_case.add(cname)
        if not isinstance(ntok, int) or ntok < 0 or ntok > max_t:
            raise ValueError(f"{path}: case {cname!r} num_tokens={ntok!r} outside [0, {max_t}]")
        if pat not in VALID_PATTERNS:
            raise ValueError(f"{path}: case {cname!r} unknown pattern {pat!r}")

    proto = raw.get("protocol")
    if not isinstance(proto, dict):
        raise ValueError(f"{path}: missing 'protocol' object")
    for key in (
        "rotating_indices",
        "alignment_prefix_iters",
        "alignment_matrix_dim",
        "hot_warmup",
        "hot_iters",
        "cold_warmup",
        "cold_iters",
        "l2_flush_mib",
        "seed",
    ):
        val = proto.get(key)
        if not isinstance(val, int) or val < 0:
            raise ValueError(f"{path}: protocol.{key} must be a non-negative int, got {val!r}")
    if proto["rotating_indices"] < proto["hot_warmup"] + proto["hot_iters"]:
        raise ValueError(
            f"{path}: protocol.rotating_indices ({proto['rotating_indices']}) must be >= "
            f"hot_warmup + hot_iters ({proto['hot_warmup'] + proto['hot_iters']})"
        )
    if proto["hot_iters"] <= 0 or proto["cold_iters"] <= 0:
        raise ValueError(f"{path}: protocol.hot_iters and cold_iters must be positive")
    return raw


def config_fingerprint(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def filter_config(
    config: dict[str, Any],
    *,
    selected_configs: list[str] | None = None,
    selected_cases: list[str] | None = None,
) -> dict[str, Any]:
    out = json.loads(json.dumps(config))
    if selected_configs:
        wanted = set(selected_configs)
        out["configs"] = [c for c in out["configs"] if c["name"] in wanted]
        if not out["configs"]:
            raise ValueError(f"No configs matched --configs={selected_configs}")
    if selected_cases:
        wanted = set(selected_cases)
        out["cases"] = [c for c in out["cases"] if c["name"] in wanted]
        if not out["cases"]:
            raise ValueError(f"No cases matched --cases={selected_cases}")
    return out


def build_plan(
    config: dict[str, Any],
    *,
    mode: str,
    eval_hot: bool,
    eval_cold: bool,
    vec_cores: int = 0,
) -> dict[str, Any]:
    """Build an offline JSON execution plan without touching any NPU or filesystem."""
    model = config["model"]
    num_layers = len(model["entries_per_layer"])
    hidden = int(model["hidden"])
    ept = int(model["entries_per_token"])

    expanded: list[dict[str, Any]] = []
    cid = 0
    for cfg in config["configs"]:
        eb = VALID_DTYPES[cfg["dtype"]]
        for case in config["cases"]:
            t = int(case["num_tokens"])
            data_bytes = num_layers * t * ept * hidden * eb
            expanded.append(
                {
                    "case_id": cid,
                    "tag": f"{cfg['name']}_{case['name']}",
                    "config": cfg["name"],
                    "dtype": cfg["dtype"],
                    "num_sf_packs": int(cfg["num_sf_packs"]),
                    "col_major_sf": bool(cfg["col_major_sf"]),
                    "case": case["name"],
                    "num_tokens": t,
                    "pattern": case["pattern"],
                    "logical_payload_bytes": data_bytes,
                }
            )
            cid += 1

    return {
        "schema_version": 1,
        "status": "planned",
        "suite": config.get("suite", "custom"),
        "config_fingerprint": config_fingerprint(config),
        "mode": mode,
        "eval_hot": bool(eval_hot),
        "eval_cold": bool(eval_cold),
        "vec_cores_override": int(vec_cores),
        "model": model,
        "protocol": config["protocol"],
        "case_count": len(expanded),
        "cases": expanded,
    }


def linear_percentile(sorted_values: list[float], p: float) -> float:
    """Linearly interpolate percentile at 0-based index (N - 1) * p (matches docs/performance.md)."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty sample list")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"Percentile p must be in [0, 1], got {p}")
    n = len(sorted_values)
    idx = (n - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    return sorted_values[lo] + (idx - lo) * (sorted_values[hi] - sorted_values[lo])


def summarize_rounds(
    per_rank: list[list[float]],
    data_bytes: int,
    *,
    trim_extremes: bool = False,
) -> dict[str, Any]:
    """Summarize multi-rank formal profiling rounds using slowest-rank-per-round statistics."""
    if not per_rank or not per_rank[0] or any(len(row) != len(per_rank[0]) for row in per_rank):
        raise ValueError("Missing ranks or mismatched profiling round counts")
    for row in per_rank:
        for val in row:
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Non-finite or non-positive timing sample: {val!r}")

    round_max = [max(vals) for vals in zip(*per_rank)]
    ordered = sorted(round_max)
    untrimmed_mean = statistics.mean(ordered)
    selected = ordered[1:-1] if (trim_extremes and len(ordered) >= 5) else ordered
    mean_us = statistics.mean(selected)
    p50_us = linear_percentile(ordered, 0.50)
    p95_us = linear_percentile(ordered, 0.95)
    p99_us = linear_percentile(ordered, 0.99)

    per_rank_means = [statistics.mean(row) for row in per_rank]
    per_rank_stds = [statistics.pstdev(row) if len(row) > 1 else 0.0 for row in per_rank]
    pr_sorted = sorted(per_rank_means)
    pr_min = pr_sorted[0]
    pr_med = linear_percentile(pr_sorted, 0.50)
    pr_max = pr_sorted[-1]
    gbps = (data_bytes / 1e9) / (mean_us / 1e6) if (data_bytes > 0 and mean_us > 0.0) else 0.0

    return {
        "num_ranks": len(per_rank),
        "num_rounds": len(per_rank[0]),
        "rank_max_mean_us": round(mean_us, 3),
        "rank_max_untrimmed_mean_us": round(untrimmed_mean, 3),
        "rank_max_p50_us": round(p50_us, 3),
        "rank_max_p95_us": round(p95_us, 3),
        "rank_max_p99_us": round(p99_us, 3),
        "rank_max_min_us": round(ordered[0], 3),
        "rank_max_max_us": round(ordered[-1], 3),
        "rank_max_rounds_us": [round(x, 3) for x in round_max],
        "per_rank_mean_us": [round(x, 3) for x in per_rank_means],
        "per_rank_std_us": [round(x, 3) for x in per_rank_stds],
        "per_rank_min_us": round(pr_min, 3),
        "per_rank_median_us": round(pr_med, 3),
        "per_rank_max_us": round(pr_max, 3),
        "per_rank_spread_us": round(pr_max - pr_min, 3),
        "bandwidth_gbps": round(gbps, 2),
        "mean_method": "trimmed_rank_max" if (trim_extremes and len(ordered) >= 5) else "rank_max_mean",
        "percentile_method": "all_formal_rounds_linear",
    }


def compare_summaries(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    fail_on_regression_pct: float | None = None,
) -> dict[str, Any]:
    """Compare two benchmark summary.json dicts (baseline vs candidate)."""
    comparability_errors: list[str] = []

    def _check_equal_field(name: str, b_val: Any, c_val: Any, *, require_present: bool = False) -> None:
        if require_present and (b_val is None or c_val is None):
            comparability_errors.append(f"missing {name}: baseline={b_val!r}, candidate={c_val!r}")
            return
        if (b_val is not None or c_val is not None) and b_val != c_val:
            comparability_errors.append(f"{name} mismatch: baseline={b_val!r} vs candidate={c_val!r}")

    _check_equal_field("world_size", baseline.get("world_size"), candidate.get("world_size"), require_present=True)
    _check_equal_field("num_scaleup_ranks", baseline.get("num_scaleup_ranks"), candidate.get("num_scaleup_ranks"))
    _check_equal_field("num_scaleout_ranks", baseline.get("num_scaleout_ranks"), candidate.get("num_scaleout_ranks"))
    _check_equal_field("suite", baseline.get("suite"), candidate.get("suite"))
    _check_equal_field("model", baseline.get("model"), candidate.get("model"))
    _check_equal_field("protocol", baseline.get("protocol"), candidate.get("protocol"))
    if baseline.get("model") is None and candidate.get("model") is None:
        _check_equal_field(
            "config_fingerprint", baseline.get("config_fingerprint"), candidate.get("config_fingerprint")
        )

    base_acc = {r["case"]: r for r in baseline.get("accuracy_rows", [])}
    cand_acc = {r["case"]: r for r in candidate.get("accuracy_rows", [])}
    missing_accuracy_cases = [case for case in base_acc if case not in cand_acc]
    sha_mismatches: list[str] = []
    sha_checked = 0
    for case, b in base_acc.items():
        row = cand_acc.get(case)
        if row is None:
            continue
        for field in ("config", "num_tokens", "pattern"):
            if (field in b or field in row) and b.get(field) != row.get(field):
                comparability_errors.append(
                    f"accuracy case {case} {field} mismatch: baseline={b.get(field)!r} vs candidate={row.get(field)!r}"
                )
        sha_checked += 1
        if row.get("rank0_data_sha") != b.get("rank0_data_sha") or row.get("rank0_sf_sha") != b.get("rank0_sf_sha"):
            sha_mismatches.append(case)

    base_perf = {r["tag"]: r for r in baseline.get("perf_rows", [])}
    cand_perf = {r["tag"]: r for r in candidate.get("perf_rows", [])}
    missing_perf_tags = [tag for tag in base_perf if tag not in cand_perf]
    missing_perf_modes: list[str] = []
    rows: list[dict[str, Any]] = []
    hot_wins = 0
    hot_total = 0
    cold_wins = 0
    cold_total = 0
    regressions: list[str] = []

    for tag, b in base_perf.items():
        c = cand_perf.get(tag)
        if c is None:
            continue
        row_incomparable = False
        for field in ("config", "case", "num_tokens", "pattern", "dtype", "col_major_sf", "logical_payload_bytes"):
            if field in b or field in c:
                if b.get(field) != c.get(field):
                    comparability_errors.append(
                        f"perf tag {tag} {field} mismatch: baseline={b.get(field)!r} vs candidate={c.get(field)!r}"
                    )
                    row_incomparable = True
        for regime in ("hot", "cold"):
            if regime in b and regime in c:
                for stat_field in ("mean_method", "percentile_method"):
                    bv = b[regime].get(stat_field)
                    cv = c[regime].get(stat_field)
                    if (bv is not None or cv is not None) and bv != cv:
                        comparability_errors.append(
                            f"perf tag {tag}:{regime} {stat_field} mismatch: baseline={bv!r} vs candidate={cv!r}"
                        )
                        row_incomparable = True
        if row_incomparable:
            continue
        rec: dict[str, Any] = {
            "tag": c["tag"],
            "config": c["config"],
            "case": c["case"],
            "num_tokens": c["num_tokens"],
            "pattern": c["pattern"],
        }
        if "hot" in b and "hot" not in c:
            missing_perf_modes.append(f"{tag}:hot")
        if "cold" in b and "cold" not in c:
            missing_perf_modes.append(f"{tag}:cold")
        if "hot" in b and "hot" in c:
            bh = float(b["hot"]["rank_max_mean_us"])
            ch = float(c["hot"]["rank_max_mean_us"])
            bh_p50 = float(b["hot"]["rank_max_p50_us"])
            ch_p50 = float(c["hot"]["rank_max_p50_us"])
            delta_pct = (ch - bh) / bh * 100.0
            speedup = bh / ch
            hot_total += 1
            if ch < bh:
                hot_wins += 1
            if fail_on_regression_pct is not None and delta_pct > fail_on_regression_pct:
                regressions.append(f"{c['tag']}:hot({delta_pct:+.1f}%)")
            rec.update(
                {
                    "base_hot_mean_us": round(bh, 2),
                    "cand_hot_mean_us": round(ch, 2),
                    "hot_delta_pct": round(delta_pct, 1),
                    "hot_speedup": round(speedup, 2),
                    "base_hot_p50_us": round(bh_p50, 2),
                    "cand_hot_p50_us": round(ch_p50, 2),
                    "cand_hot_p95_us": round(float(c["hot"]["rank_max_p95_us"]), 2),
                    "cand_hot_p99_us": round(float(c["hot"]["rank_max_p99_us"]), 2),
                    "cand_hot_spread_us": round(float(c["hot"]["per_rank_spread_us"]), 2),
                    "cand_hot_mte2": round(float(c["hot"].get("aiv_mte2_ratio", 0.0)), 3),
                }
            )
        if "cold" in b and "cold" in c:
            bc = float(b["cold"]["rank_max_mean_us"])
            cc = float(c["cold"]["rank_max_mean_us"])
            bc_p50 = float(b["cold"]["rank_max_p50_us"])
            cc_p50 = float(c["cold"]["rank_max_p50_us"])
            delta_pct = (cc - bc) / bc * 100.0
            speedup = bc / cc
            cold_total += 1
            if cc < bc:
                cold_wins += 1
            if fail_on_regression_pct is not None and delta_pct > fail_on_regression_pct:
                regressions.append(f"{c['tag']}:cold({delta_pct:+.1f}%)")
            rec.update(
                {
                    "base_cold_mean_us": round(bc, 2),
                    "cand_cold_mean_us": round(cc, 2),
                    "cold_delta_pct": round(delta_pct, 1),
                    "cold_speedup": round(speedup, 2),
                    "base_cold_p50_us": round(bc_p50, 2),
                    "cand_cold_p50_us": round(cc_p50, 2),
                    "cand_cold_p95_us": round(float(c["cold"]["rank_max_p95_us"]), 2),
                    "cand_cold_p99_us": round(float(c["cold"]["rank_max_p99_us"]), 2),
                    "cand_cold_gbps": round(float(c["cold"]["bandwidth_gbps"]), 2),
                }
            )
        rows.append(rec)

    base_memo = {m["config"]: m for m in baseline.get("memo", [])}
    memo_diffs: list[dict[str, Any]] = []
    for cm in candidate.get("memo", []):
        bm = base_memo.get(cm["config"])
        if bm is None:
            continue
        saved = round(float(bm["acl_buf_delta_mib"]) - float(cm["acl_buf_delta_mib"]), 2)
        memo_diffs.append(
            {
                "config": cm["config"],
                "base_acl_delta_mib": bm["acl_buf_delta_mib"],
                "cand_acl_delta_mib": cm["acl_buf_delta_mib"],
                "hbm_saved_mib": saved,
            }
        )

    has_comparable_data = bool(rows) or bool(sha_checked)
    return {
        "baseline_label": baseline.get("label", "Baseline"),
        "candidate_label": candidate.get("label", "Candidate"),
        "baseline_revision": baseline.get("revision", ""),
        "candidate_revision": candidate.get("revision", ""),
        "world_size": candidate.get("world_size"),
        "sha_checked": sha_checked,
        "sha_mismatches": sha_mismatches,
        "missing_accuracy_cases": missing_accuracy_cases,
        "missing_perf_tags": missing_perf_tags,
        "missing_perf_modes": missing_perf_modes,
        "comparability_errors": comparability_errors,
        "hot_wins": hot_wins,
        "hot_total": hot_total,
        "cold_wins": cold_wins,
        "cold_total": cold_total,
        "regressions": regressions,
        "memo_diffs": memo_diffs,
        "rows": [] if comparability_errors else rows,
        "passed": (
            has_comparable_data
            and not comparability_errors
            and not sha_mismatches
            and not regressions
            and not missing_accuracy_cases
            and not missing_perf_tags
            and not missing_perf_modes
        ),
    }


def format_compare_markdown(comp: dict[str, Any]) -> str:
    """Render a PR-ready Markdown comparison table (negative % means latency reduction)."""
    b_lbl = comp["baseline_label"]
    c_lbl = comp["candidate_label"]
    lines = [
        f"### EngramBuffer Performance Comparison (`{b_lbl}` vs `{c_lbl}`, world={comp.get('world_size')})",
        "",
        f"- Bitwise SHA-256 parity: checked {comp['sha_checked']}, mismatches {len(comp['sha_mismatches'])}",
        f"- Hot-L2 wins: `{comp['hot_wins']}/{comp['hot_total']}` | Cold-L2 wins: `{comp['cold_wins']}/{comp['cold_total']}`",
    ]
    if comp.get("comparability_errors"):
        lines.append("- Comparability check FAILED (workloads are not comparable):")
        for err in comp["comparability_errors"]:
            lines.append(f"  - {err}")
    if comp.get("missing_accuracy_cases") or comp.get("missing_perf_tags") or comp.get("missing_perf_modes"):
        lines.append(
            f"- Missing candidate entries: accuracy={len(comp.get('missing_accuracy_cases', []))}, "
            f"perf_tags={len(comp.get('missing_perf_tags', []))}, "
            f"perf_modes={len(comp.get('missing_perf_modes', []))}"
        )
    if comp["memo_diffs"]:
        m_str = ", ".join(
            f"`{m['config']}` {m['base_acl_delta_mib']:.1f} -> {m['cand_acl_delta_mib']:.1f} MiB (saved {m['hbm_saved_mib']:+.1f} MiB)"
            for m in comp["memo_diffs"]
        )
        lines.append(f"- Device HBM delta (`aclrtGetMemInfo`): {m_str}")
    lines.extend(
        [
            "",
            f"| Tag | T | {b_lbl} Hot (us) | {c_lbl} Hot (us) | Hot Delta | Hot Speedup | "
            f"{b_lbl} Cold (us) | {c_lbl} Cold (us) | Cold Delta | Cold Speedup | "
            f"{c_lbl} Cold P50/P95/P99 (us) | {c_lbl} Cold GB/s |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in comp["rows"]:
        bh = f"{r['base_hot_mean_us']:.2f}" if "base_hot_mean_us" in r else "-"
        ch = f"{r['cand_hot_mean_us']:.2f}" if "cand_hot_mean_us" in r else "-"
        hd = f"{r['hot_delta_pct']:+.1f}%" if "hot_delta_pct" in r else "-"
        hs = f"{r['hot_speedup']:.2f}x" if "hot_speedup" in r else "-"
        bc = f"{r['base_cold_mean_us']:.2f}" if "base_cold_mean_us" in r else "-"
        cc = f"{r['cand_cold_mean_us']:.2f}" if "cand_cold_mean_us" in r else "-"
        cd = f"{r['cold_delta_pct']:+.1f}%" if "cold_delta_pct" in r else "-"
        cs = f"{r['cold_speedup']:.2f}x" if "cold_speedup" in r else "-"
        p_str = (
            f"{r['cand_cold_p50_us']:.1f}/{r['cand_cold_p95_us']:.1f}/{r['cand_cold_p99_us']:.1f}"
            if "cand_cold_p50_us" in r
            else "-"
        )
        gb = f"{r['cand_cold_gbps']:.2f}" if "cand_cold_gbps" in r else "-"
        lines.append(
            f"| `{r['tag']}` | {r['num_tokens']} | {bh} | {ch} | {hd} | {hs} | {bc} | {cc} | {cd} | {cs} | {p_str} | {gb} |"
        )
    return "\n".join(lines) + "\n"


def gen_indices_cpu(
    epl: list[int],
    num_tokens: int,
    ept: int,
    domain_start: int,
    num_su: int,
    rank: int,
    cross_host_ranks: list[int],
    pattern: str,
    seed: int,
):
    """Generate deterministic [L, T, E] int32 indices strictly inside this rank's Scale-Up domain."""
    import torch

    if num_tokens == 0:
        return torch.empty((len(epl), 0, ept), dtype=torch.int32)

    remote_pool = (
        list(cross_host_ranks)
        if cross_host_ranks
        else [r for r in range(domain_start, domain_start + num_su) if r != rank]
    )
    if not remote_pool:
        remote_pool = [rank]
    remote_pool_t = torch.tensor(remote_pool, dtype=torch.int64)

    layers = []
    for li, n in enumerate(epl):
        g = torch.Generator(device="cpu").manual_seed(seed * 7919 + li * 131 + rank * 37 + 19)
        lo = domain_start * n
        hi = (domain_start + num_su) * n
        if pattern == "cross_host_only":
            sel = torch.randint(0, len(remote_pool), (num_tokens, ept), generator=g)
            dst_r = remote_pool_t[sel]
            row = torch.randint(0, n, (num_tokens, ept), generator=g, dtype=torch.int64)
            idx = (dst_r * n + row).to(torch.int32)
        elif pattern == "hotspot_remote_host":
            hot_r = int(remote_pool[0])
            row = torch.randint(0, min(16, n), (num_tokens, ept), generator=g, dtype=torch.int32)
            idx = hot_r * n + row
        elif pattern == "pad50":
            idx = torch.randint(lo, hi, (num_tokens, ept), generator=g, dtype=torch.int32)
            active = max(1, num_tokens // 2)
            pad_row = torch.tensor(
                [
                    int(remote_pool[(li * 7 + c) % len(remote_pool)]) * n + ((li * 97 + c * 131) % min(64, n))
                    for c in range(ept)
                ],
                dtype=torch.int32,
            )
            idx[active:, :] = pad_row.unsqueeze(0)
        elif pattern == "zipf_1.1":
            total = num_su * n
            u = torch.rand((num_tokens, ept), generator=g, dtype=torch.float64).clamp(1e-9, 1.0 - 1e-9)
            alpha_m1 = 0.1
            denom = 1.0 - (total ** (-alpha_m1))
            k = torch.floor((1.0 - u * denom) ** (-1.0 / alpha_m1)).to(torch.int64).clamp(1, total) - 1
            dst_r = domain_start + (k % num_su)
            dst_l = (k // num_su).clamp(0, n - 1)
            idx = (dst_r * n + dst_l).to(torch.int32)
        elif pattern == "holes_50pct":
            idx = torch.randint(lo, hi, (num_tokens, ept), generator=g, dtype=torch.int32)
            mask = torch.rand((num_tokens, ept), generator=g) < 0.5
            idx[mask] = -1
        elif pattern == "all_holes":
            idx = torch.full((num_tokens, ept), -1, dtype=torch.int32)
        elif pattern == "special_all_ranks":
            idx = torch.randint(lo, hi, (num_tokens, ept), generator=g, dtype=torch.int32)
            for s in range(min(num_su, num_tokens * ept)):
                idx[s // ept, s % ept] = (domain_start + s) * n
            if num_tokens >= 2:
                idx[-1, 0::2] = -1
        elif pattern == "uniform":
            idx = torch.randint(lo, hi, (num_tokens, ept), generator=g, dtype=torch.int32)
        else:
            raise ValueError(f"Unsupported index pattern: {pattern!r}")
        layers.append(idx)
    return torch.stack(layers, dim=0).contiguous()


def _tensor_sha256(tensor) -> str:
    import torch

    u8 = tensor.contiguous().view(torch.uint8).reshape(-1)
    raw = ctypes.string_at(u8.data_ptr(), u8.numel()) if u8.numel() > 0 else b""
    return hashlib.sha256(raw).hexdigest()


def _get_git_revision() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[2],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
            .lower()
        )
    except Exception:
        return ""


def _get_acl_used_bytes() -> int:
    rt = ctypes.CDLL("libascendcl.so")
    free_b = ctypes.c_size_t(0)
    total_b = ctypes.c_size_t(0)
    rt.aclrtGetMemInfo.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    rt.aclrtGetMemInfo.restype = ctypes.c_int
    rc = rt.aclrtGetMemInfo(0, ctypes.byref(free_b), ctypes.byref(total_b))
    if rc != 0:
        raise RuntimeError(f"aclrtGetMemInfo failed with rc={rc}")
    return int(total_b.value - free_b.value)


def _parse_engram_kernel_csv(directory: Path) -> list[tuple[float, float, dict[str, float]]]:
    rows: list[tuple[float, float, dict[str, float]]] = []
    for path in sorted(directory.rglob("kernel_details*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as f:
            for raw in csv.DictReader(f):
                row = {k.strip(): v for k, v in raw.items() if k is not None}
                label = " ".join(row.get(k, "") for k in ("Name", "Op Name", "Type", "Kernel Name", "Task Type"))
                if "engramfetch" not in label.replace("_", "").lower():
                    continue
                dur_str = row.get("Duration(us)") or row.get("Task Duration(us)") or row.get("duration(us)") or ""
                start_str = row.get("Start Time(us)") or "0"
                if not dur_str:
                    continue
                start = float(start_str)
                dur = float(dur_str)
                if not math.isfinite(start) or not math.isfinite(dur) or dur <= 0.0:
                    continue
                pipes: dict[str, float] = {}
                for pk in ("aiv_mte2_ratio", "aiv_mte3_ratio", "aiv_vec_ratio", "aiv_scalar_ratio"):
                    val = row.get(pk, "").strip()
                    if val and val.lower() not in ("n/a", "nan"):
                        try:
                            pipes[pk] = float(val)
                        except ValueError:
                            pass
                rows.append((start, dur, pipes))
    rows.sort(key=lambda x: x[0])
    return rows


def _run_hot_profiled(
    operation: Callable[[int], None],
    profiling_dir: Path,
    group,
    *,
    warmup: int,
    iters: int,
    prefix_iters: int,
    prefix_dim: int,
) -> tuple[list[float], dict[str, float]]:
    import torch
    import torch.distributed as dist
    import torch_npu

    profiler = torch_npu.profiler
    profiling_dir.mkdir(parents=True, exist_ok=True)
    experimental_config = profiler._ExperimentalConfig(
        export_type=profiler.ExportType.Text,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
        profiler_level=profiler.ProfilerLevel.Level1,
        l2_cache=False,
        data_simplification=False,
    )

    prefix = torch.zeros((prefix_dim, prefix_dim), dtype=torch.float32, device="npu")
    if prefix_iters > 0:
        torch.exp(prefix, out=prefix)
    torch.npu.synchronize()
    dist.barrier(group)

    total_launches = warmup + iters
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(profiling_dir)),
        profile_memory=False,
        with_stack=False,
        with_flops=False,
        with_modules=False,
        experimental_config=experimental_config,
    ) as prof:
        torch.npu.synchronize()
        dist.barrier(group)
        for _ in range(prefix_iters):
            torch.exp(prefix, out=prefix)
        for i in range(total_launches):
            operation(i)
        torch.npu.synchronize()
        prof.step()

    rows = _parse_engram_kernel_csv(profiling_dir)
    if len(rows) < total_launches:
        raise RuntimeError(f"{profiling_dir}: expected {total_launches} engram_fetch launches, got {len(rows)}")
    active = rows[-iters:]
    durs = [r[1] for r in active]
    pipe_avg: dict[str, float] = {}
    for pk in ("aiv_mte2_ratio", "aiv_mte3_ratio", "aiv_vec_ratio", "aiv_scalar_ratio"):
        vals = [r[2][pk] for r in active if pk in r[2]]
        if vals:
            pipe_avg[pk] = round(statistics.mean(vals), 4)
    return durs, pipe_avg


def _run_cold_profiled(
    operation: Callable[[int], None],
    l2_flush,
    profiling_dir: Path,
    group,
    *,
    warmup: int,
    iters: int,
) -> list[float]:
    import torch
    import torch.distributed as dist
    import torch_npu

    for i in range(warmup):
        l2_flush.zero_()
        torch.npu.synchronize()
        dist.barrier(group)
        operation(i)
    torch.npu.synchronize()
    dist.barrier(group)

    profiling_dir.mkdir(parents=True, exist_ok=True)
    exp_cfg = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profiling_dir)),
        experimental_config=exp_cfg,
    ):
        for i in range(iters):
            l2_flush.zero_()
            torch.npu.synchronize()
            dist.barrier(group)
            operation(warmup + i)
            torch.npu.synchronize()

    rows = _parse_engram_kernel_csv(profiling_dir)
    if len(rows) < iters:
        raise RuntimeError(f"{profiling_dir}: expected {iters} cold engram_fetch launches, got {len(rows)}")
    return [r[1] for r in rows[-iters:]]


def _make_engram_buf(group, epl: list[int], hidden: int, max_t: int, ept: int, dtype, sf_packs: int):
    import torch.distributed as dist

    from deep_ep import EngramBuffer

    ng, nr = EngramBuffer.get_storage_size_hint(group, epl, hidden, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
    nq, qd, rr = EngramBuffer.get_theoretical_config(group, len(epl), max_t, ept)
    buf = None
    first_err: Exception | None = None
    try:
        buf = EngramBuffer(
            group,
            num_gpu_bytes=ng,
            num_rdma_storage_bytes=nr,
            use_cpu_rdma_storage=False,
            num_allocated_qps=nq,
            qp_depth=qd,
            restrict_rd_atomic=rr,
            explicitly_destroy=True,
            use_huge1g_page=True,
        )
    except Exception as exc:
        first_err = exc

    world = dist.get_world_size(group=group) if group is not None else 1
    if world > 1:
        err_msgs: list[str | None] = [None] * world
        dist.all_gather_object(err_msgs, repr(first_err) if first_err is not None else None, group=group)
    else:
        err_msgs = [repr(first_err) if first_err is not None else None]

    if not any(err_msgs):
        return buf, ng, nr

    if buf is not None:
        # At least one rank failed 1 GiB initialization, so never call collective
        # buf.destroy() (which enters dist.barrier and would deadlock with failed
        # peers). Tear down locally without collective barriers instead.
        dom = getattr(buf, "_domain", None)
        exit_fn = getattr(buf, "__exit__", None)
        if callable(exit_fn):
            exit_fn(RuntimeError, RuntimeError("1 GiB init failed on peer rank"), None)
        if dom is not None and callable(getattr(dom, "destroy", None)):
            dom.destroy(collective=False)
        buf = None

    # Only fall back to 2 MiB pages when every rank failed 1 GiB allocation cleanly;
    # a rank-local failure must raise instead of entering an asymmetric collective constructor.
    if not all(err_msgs):
        if first_err is not None:
            raise first_err
        failed = [r for r, msg in enumerate(err_msgs) if msg]
        raise RuntimeError(f"EngramBuffer 1 GiB init failed on subset of ranks {failed}: {err_msgs[failed[0]]}")

    buf = EngramBuffer(
        group,
        num_gpu_bytes=ng,
        num_rdma_storage_bytes=nr,
        use_cpu_rdma_storage=False,
        num_allocated_qps=nq,
        qp_depth=qd,
        restrict_rd_atomic=rr,
        explicitly_destroy=True,
        use_huge1g_page=False,
    )
    return buf, ng, nr


def _gen_domain_tables_cpu(
    epl: list[int],
    hidden: int,
    dtype,
    sf_packs: int,
    domain_start: int,
    num_su: int,
    rank: int,
    world: int,
    seed: int,
):
    import torch

    use_fp8 = sf_packs > 0
    eb = torch.empty((), dtype=dtype).element_size()
    domain_st_u8 = []
    domain_sf = [] if use_fp8 else None
    local_st_npu = []
    global_sf_npu = [] if use_fp8 else None

    for li, n in enumerate(epl):
        shards_u8 = []
        for r in range(domain_start, domain_start + num_su):
            g = torch.Generator(device="cpu").manual_seed(seed * 1009 + li * 97 + r * 31 + 7)
            if dtype == torch.float8_e4m3fn:
                raw = torch.randint(1, 254, (n, hidden), generator=g, dtype=torch.uint8)
                raw[0, :8] = torch.tensor([0x00, 0x80, 0x7F, 0xFF, 0x7E, 0xFE, 0x01, 0x81], dtype=torch.uint8)
                st_u8 = raw
            else:
                bf = (torch.rand((n, hidden), generator=g, dtype=torch.float32) * 10.0 - 5.0).to(torch.bfloat16)
                bf[0, 0] = float("nan")
                bf[0, 1] = float("inf")
                bf[0, 2] = float("-inf")
                bf[0, 3] = 0.0
                bf[0, 4] = -0.0
                bf[0, 5] = torch.finfo(torch.bfloat16).max
                bf[0, 6] = torch.finfo(torch.bfloat16).min
                bf[0, 7] = torch.finfo(torch.bfloat16).tiny
                st_u8 = bf.view(torch.uint8).reshape(n, hidden * eb)
            shards_u8.append(st_u8)
            if r == rank:
                local_st_npu.append(st_u8.contiguous().view(dtype).to("npu", non_blocking=False))
        domain_st_u8.append(torch.cat(shards_u8, dim=0).contiguous())

        if use_fp8 and domain_sf is not None and global_sf_npu is not None:
            all_sf = []
            for r in range(world):
                g_sf = torch.Generator(device="cpu").manual_seed(seed * 2027 + li * 131 + r * 43 + 11)
                sf_r = torch.randint(-30000, 30000, (n, sf_packs), generator=g_sf, dtype=torch.int16)
                sentinel_k = min(4, sf_packs)
                sf_r[0, :sentinel_k] = torch.tensor([-32768, 32767, 0, -1][:sentinel_k], dtype=torch.int16)
                all_sf.append(sf_r)
            sf_global = torch.cat(all_sf, dim=0).contiguous()
            domain_sf.append(sf_global[domain_start * n : (domain_start + num_su) * n].contiguous())
            global_sf_npu.append(sf_global.to("npu", non_blocking=False))

    return domain_st_u8, domain_sf, local_st_npu, global_sf_npu


def _verify_fetch_0ulp(
    buf,
    indices_cpu,
    domain_st_u8,
    domain_sf,
    domain_start: int,
    epl: list[int],
    hidden: int,
    ept: int,
    dtype,
    sf_packs: int,
    col_sf: bool,
) -> tuple[bool, str, str, list[str]]:
    import torch

    use_fp8 = sf_packs > 0
    eb = torch.empty((), dtype=dtype).element_size()
    t = int(indices_cpu.shape[1])
    indices_npu = indices_cpu.to("npu", non_blocking=False)

    hooks = buf.fetch(indices_npu, 0, col_sf)
    outs = [h() for h in hooks]
    torch.npu.synchronize()

    ok = True
    errs: list[str] = []
    data_digests: list[str] = []
    sf_digests: list[str] = []

    for li, lo in enumerate(outs):
        d_t = lo[0] if use_fp8 else lo
        d_cpu = d_t.contiguous().cpu().view(torch.uint8)
        if t == 0:
            if d_cpu.numel() != 0:
                ok = False
                errs.append(f"L{li}:expected_empty")
            data_digests.append("empty")
            if use_fp8:
                sf_digests.append("empty")
            continue

        d_view = d_cpu.reshape(t, ept, hidden * eb)
        vm = indices_cpu[li] >= 0
        rel_idx = (indices_cpu[li].clamp_min(domain_start * epl[li]) - domain_start * epl[li]).to(torch.long)
        ref_d = domain_st_u8[li][rel_idx]
        if bool(vm.any().item()):
            if not torch.equal(d_view[vm], ref_d[vm]):
                ok = False
                errs.append(f"L{li}:data_0ulp_mismatch")
            data_digests.append(_tensor_sha256(d_view[vm]))
        else:
            data_digests.append("all_holes")

        if use_fp8 and domain_sf is not None:
            sf_t = lo[1]
            exp_stride = (1, t) if col_sf else (ept * sf_packs, 1)
            if t > 1 and tuple(sf_t.stride()) != exp_stride:
                ok = False
                errs.append(f"L{li}:sf_stride_{tuple(sf_t.stride())}!={exp_stride}")
            sf_view = sf_t.contiguous().cpu().reshape(t, ept, sf_packs)
            ref_sf = domain_sf[li][rel_idx]
            if bool(vm.any().item()):
                if not torch.equal(sf_view[vm], ref_sf[vm]):
                    ok = False
                    errs.append(f"L{li}:sf_0ulp_mismatch")
                sf_digests.append(_tensor_sha256(sf_view[vm]))
            else:
                sf_digests.append("all_holes")

    return (
        ok,
        hashlib.sha256("|".join(data_digests).encode("utf-8")).hexdigest()[:16],
        hashlib.sha256("|".join(sf_digests).encode("utf-8")).hexdigest()[:16],
        errs,
    )


def _build_acc_checks(max_t: int) -> list[tuple[str, int, str]]:
    base_checks = [
        ("T0_empty", 0, "uniform"),
        ("B1_T6_cross_host", 6, "cross_host_only"),
        ("B22_T132_special_all_ranks", 132, "special_all_ranks"),
        ("B64_T384_cross_host", 384, "cross_host_only"),
        ("B64_T384_pad50", 384, "pad50"),
        ("B64_T384_holes50", 384, "holes_50pct"),
        ("T64_all_holes", 64, "all_holes"),
        ("Pre1K_zipf1_1", 1024, "zipf_1.1"),
        ("Pre16K_uniform", min(max_t, 16384), "uniform"),
    ]
    return [(tag, t, pat) for tag, t, pat in base_checks if t <= max_t]


def run_npu_benchmark(args: argparse.Namespace, config: dict[str, Any]) -> int:
    """Execute accuracy check and/or Hot/Cold-L2 profiling across single or multiple NPU nodes."""
    if args.vec_cores > 0:
        os.environ["DEEPEP_ENGRAM_NUM_VEC_CORES"] = str(args.vec_cores)

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    import deep_ep

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    group = dist.group.WORLD
    hostname = socket.gethostname()

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)

    # Warm up HCCL before UBMEM domain discovery.
    warmup_t = torch.zeros((1,), dtype=torch.int32, device="npu")
    dist.all_reduce(warmup_t, group=group)
    torch.npu.synchronize()
    dist.barrier(group)
    del warmup_t

    model = config["model"]
    epl = [int(x) for x in model["entries_per_layer"]]
    hidden = int(model["hidden"])
    ept = int(model["entries_per_token"])
    max_t = int(model["num_max_tokens"])
    proto = config["protocol"]
    seed = int(proto["seed"])

    # Stage 0: Topology & cross-host Scale-Up discovery.
    probe_buf, _, _ = _make_engram_buf(group, [4096, 4111], 256, 64, 24, torch.bfloat16, 0)
    try:
        if hasattr(probe_buf, "get_logical_domain_size"):
            num_so, num_su = (int(x) for x in probe_buf.get_logical_domain_size())
        else:
            num_su = int(getattr(probe_buf, "num_scaleup_ranks", world))
            num_so = int(getattr(probe_buf, "num_scaleout_ranks", max(1, world // max(1, num_su))))
        su_idx = rank % num_su
        domain_start = rank - su_idx
        dom = getattr(probe_buf, "_domain", None)
        comm_backend = getattr(dom, "comm_backend", "unknown")
        used_1g = getattr(dom, "used_huge1g_page", None)
        dev_info = getattr(dom, "device_info", None)
        hw_aiv = int(dev_info.vec_cores) if dev_info is not None else -1
        rank_meta = {
            "rank": rank,
            "local_rank": local_rank,
            "hostname": hostname,
            "world_size": world,
            "num_scaleout_ranks": num_so,
            "num_scaleup_ranks": num_su,
            "scaleup_rank_idx": su_idx,
            "domain_start": domain_start,
            "comm_backend": comm_backend,
            "used_huge1g_page": used_1g,
            "hw_aiv": hw_aiv,
            "effective_vec_cores": int(args.vec_cores) if args.vec_cores > 0 else hw_aiv,
            "torch_version": str(getattr(torch, "__version__", "")),
            "torch_npu_version": str(getattr(torch_npu, "__version__", "")),
        }
    finally:
        probe_buf.destroy()
        torch.npu.synchronize()
        dist.barrier(group)

    all_meta: list[Any] = [None] * world
    dist.all_gather_object(all_meta, rank_meta, group=group)
    unique_hosts = sorted({m["hostname"] for m in all_meta})
    cross_host_ranks = [
        m["rank"] for m in all_meta if domain_start <= m["rank"] < domain_start + num_su and m["hostname"] != hostname
    ]
    has_cross_node_su = all(
        any(
            m["domain_start"] <= o["rank"] < m["domain_start"] + m["num_scaleup_ranks"]
            and o["hostname"] != m["hostname"]
            for o in all_meta
        )
        for m in all_meta
    )

    if rank == 0:
        print(
            f"[ENGRAM:{args.label}] suite={config.get('suite')} world={world} hosts={len(unique_hosts)} "
            f"scaleout={num_so} scaleup={num_su} backend={comm_backend} hw_aiv={hw_aiv} "
            f"vec_override={args.vec_cores} cross_node_su={has_cross_node_su} deep_ep={deep_ep.__file__}",
            flush=True,
        )

    if args.require_cross_node_scaleup and not has_cross_node_su:
        if rank == 0:
            print(
                f"ERROR: --require-cross-node-scaleup failed (hosts={unique_hosts}, "
                f"num_scaleup_ranks={num_su}, num_scaleout_ranks={num_so})",
                file=sys.stderr,
                flush=True,
            )
        dist.barrier(group)
        dist.destroy_process_group()
        return 2

    dtype_map = {"bfloat16": torch.bfloat16, "float8_e4m3fn": torch.float8_e4m3fn}

    # Stage 1: Mandatory 0-ULP Accuracy Pre-Check (unless --skip-check or --mode perf with --skip-check).
    acc_rows: list[dict[str, Any]] = []
    acc_failures = 0
    run_acc = args.mode in ("accuracy", "both") and not args.skip_check
    if run_acc:
        max_num_su = max(int(m["num_scaleup_ranks"]) for m in all_meta)
        acc_n = 65536 if max_num_su <= 32 else max(4096, 2097152 // max_num_su)
        acc_epl = [acc_n + li * 21 for li in range(len(epl))]
        acc_checks = _build_acc_checks(max_t)
        for cfg in config["configs"]:
            cname = cfg["name"]
            dtype = dtype_map[cfg["dtype"]]
            sf_packs = int(cfg["num_sf_packs"])
            col_sf = bool(cfg["col_major_sf"])
            buf, _, _ = _make_engram_buf(group, acc_epl, hidden, max_t, ept, dtype, sf_packs)
            try:
                buf.set_config(acc_epl, hidden, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
                dst_u8, dsf, loc_st, glob_sf = _gen_domain_tables_cpu(
                    acc_epl, hidden, dtype, sf_packs, domain_start, num_su, rank, world, seed=seed + 100
                )
                buf.write(loc_st, sfs=glob_sf)
                del loc_st, glob_sf
                torch.npu.synchronize()
                dist.barrier(group)

                for ctag, t, pat in acc_checks:
                    idx_cpu = gen_indices_cpu(
                        acc_epl, t, ept, domain_start, num_su, rank, cross_host_ranks, pat, seed=seed + t
                    )
                    r_ok, d_sha, sf_sha, r_errs = _verify_fetch_0ulp(
                        buf, idx_cpu, dst_u8, dsf, domain_start, acc_epl, hidden, ept, dtype, sf_packs, col_sf
                    )
                    gathered: list[Any] = [None] * world
                    dist.all_gather_object(gathered, (rank, r_ok, d_sha, sf_sha, r_errs), group=group)
                    all_ok = all(g[1] for g in gathered)
                    if not all_ok:
                        acc_failures += 1
                    if rank == 0:
                        rec = {
                            "case": f"{cname}_{ctag}",
                            "config": cname,
                            "num_tokens": t,
                            "pattern": pat,
                            "ranks_passed": f"{sum(g[1] for g in gathered)}/{world}",
                            "status": "PASS" if all_ok else "FAIL",
                            "rank0_data_sha": gathered[0][2],
                            "rank0_sf_sha": gathered[0][3],
                            "errors": [f"r{g[0]}:{g[4]}" for g in gathered if not g[1]][:5],
                        }
                        acc_rows.append(rec)
                        print(
                            f"[ACC:{args.label}] {rec['case']:36s} | {rec['ranks_passed']} {rec['status']}",
                            flush=True,
                        )
            finally:
                buf.destroy()
                torch.npu.synchronize()
                torch.npu.empty_cache()
                dist.barrier(group)

        if acc_failures > 0:
            if rank == 0:
                print(f"ERROR: {acc_failures} accuracy checks failed; aborting profiling.", file=sys.stderr, flush=True)
            dist.barrier(group)
            dist.destroy_process_group()
            return 1

    # Stage 2: Hot-L2 / Cold-L2 Profiling + HBM MEMO.
    perf_rows: list[dict[str, Any]] = []
    memo_rows: list[dict[str, Any]] = []
    rank_csv_rows: list[dict[str, Any]] = []
    run_perf = args.mode in ("perf", "both") and (args.eval_hot or args.eval_cold)
    if run_perf:
        rot_count = int(proto["rotating_indices"])
        hot_warmup = int(proto["hot_warmup"])
        hot_iters = int(proto["hot_iters"])
        prefix_iters = int(proto["alignment_prefix_iters"])
        prefix_dim = int(proto["alignment_matrix_dim"])
        cold_warmup = int(proto["cold_warmup"])
        cold_iters = int(proto["cold_iters"])
        flush_mib = int(proto["l2_flush_mib"])

        l2_flush = (
            torch.empty((flush_mib * 1024 * 1024 // 4,), dtype=torch.int32, device="npu") if args.eval_cold else None
        )
        local_prof_root = Path(tempfile.gettempdir()) / f"deepep_engram_prof_{args.label}_pid{os.getpid()}_r{rank}"
        shutil.rmtree(local_prof_root, ignore_errors=True)

        try:
            for cfg in config["configs"]:
                cname = cfg["name"]
                dtype = dtype_map[cfg["dtype"]]
                sf_packs = int(cfg["num_sf_packs"])
                col_sf = bool(cfg["col_major_sf"])
                use_fp8 = sf_packs > 0
                eb = torch.empty((), dtype=dtype).element_size()

                gc.collect()
                torch.npu.synchronize()
                torch.npu.empty_cache()
                dist.barrier(group)
                acl_pre = _get_acl_used_bytes()
                buf, ng, nr = _make_engram_buf(group, epl, hidden, max_t, ept, dtype, sf_packs)
                try:
                    buf.set_config(epl, hidden, max_t, ept, dtype=dtype, num_sf_packs=sf_packs)
                    torch.npu.synchronize()
                    acl_delta_mib = round((_get_acl_used_bytes() - acl_pre) / 1048576.0, 2)
                    gathered_memo: list[Any] = [None] * world
                    dist.all_gather_object(gathered_memo, acl_delta_mib, group=group)
                    if rank == 0:
                        mrec = {
                            "config": cname,
                            "hint_total_mib": round((ng + nr) / 1048576.0, 2),
                            "acl_buf_delta_mib": round(max(gathered_memo), 2),
                            "acl_per_rank_mib": gathered_memo,
                        }
                        memo_rows.append(mrec)
                        print(
                            f"[MEMO:{args.label}] {cname:8s} hint={mrec['hint_total_mib']:.1f}MiB "
                            f"acl_delta_max={mrec['acl_buf_delta_mib']:.1f}MiB",
                            flush=True,
                        )

                    g_fill = torch.Generator(device="cpu").manual_seed(seed + rank * 71 + sf_packs)
                    local_st = [
                        torch.randint(1, 254, (n, hidden * eb), generator=g_fill, dtype=torch.uint8)
                        .to("npu")
                        .view(dtype)
                        for n in epl
                    ]
                    sfs = (
                        [
                            torch.randint(-30000, 30000, (world * n, sf_packs), generator=g_fill, dtype=torch.int16).to(
                                "npu"
                            )
                            for n in epl
                        ]
                        if use_fp8
                        else None
                    )
                    buf.write(local_st, sfs=sfs)
                    del local_st, sfs
                    torch.npu.synchronize()
                    dist.barrier(group)

                    for case in config["cases"]:
                        case_name = case["name"]
                        t = int(case["num_tokens"])
                        pat = case["pattern"]
                        tag = f"{cname}_{case_name}"
                        data_bytes = len(epl) * t * ept * hidden * eb

                        rot = [
                            gen_indices_cpu(
                                epl, t, ept, domain_start, num_su, rank, cross_host_ranks, pat, seed=seed + t + ri * 997
                            ).to("npu", non_blocking=False)
                            for ri in range(rot_count)
                        ]

                        def _op(step_i: int = 0) -> None:
                            hs_ = buf.fetch(rot[step_i % rot_count], 0, col_sf)
                            for h_ in hs_:
                                h_()

                        for wi in range(5):
                            _op(wi)
                        torch.npu.synchronize()
                        dist.barrier(group)

                        hot_summary: dict[str, Any] | None = None
                        cold_summary: dict[str, Any] | None = None

                        if args.eval_hot:
                            pdir_h = local_prof_root / f"{tag}_hot"
                            shutil.rmtree(pdir_h, ignore_errors=True)
                            hdurs, hpipes = _run_hot_profiled(
                                _op,
                                pdir_h,
                                group,
                                warmup=hot_warmup,
                                iters=hot_iters,
                                prefix_iters=prefix_iters,
                                prefix_dim=prefix_dim,
                            )
                            shutil.rmtree(pdir_h, ignore_errors=True)
                            gh: list[Any] = [None] * world
                            dist.all_gather_object(gh, (hdurs, hpipes), group=group)
                            if rank == 0:
                                hot_summary = summarize_rounds([g[0] for g in gh], data_bytes, trim_extremes=False)
                                for pk in ("aiv_mte2_ratio", "aiv_mte3_ratio", "aiv_vec_ratio", "aiv_scalar_ratio"):
                                    vals = [g[1][pk] for g in gh if pk in g[1]]
                                    if vals:
                                        hot_summary[pk] = round(statistics.mean(vals), 4)

                        if args.eval_cold and l2_flush is not None:
                            pdir_c = local_prof_root / f"{tag}_cold"
                            shutil.rmtree(pdir_c, ignore_errors=True)
                            cdurs = _run_cold_profiled(
                                _op, l2_flush, pdir_c, group, warmup=cold_warmup, iters=cold_iters
                            )
                            shutil.rmtree(pdir_c, ignore_errors=True)
                            gc_: list[Any] = [None] * world
                            dist.all_gather_object(gc_, cdurs, group=group)
                            if rank == 0:
                                cold_summary = summarize_rounds(gc_, data_bytes, trim_extremes=True)

                        del rot
                        if rank == 0:
                            prec: dict[str, Any] = {
                                "tag": tag,
                                "config": cname,
                                "case": case_name,
                                "dtype": cfg["dtype"],
                                "col_major_sf": col_sf,
                                "num_tokens": t,
                                "pattern": pat,
                                "logical_payload_bytes": data_bytes,
                            }
                            if hot_summary is not None:
                                prec["hot"] = hot_summary
                                for ri, (rm, rs) in enumerate(
                                    zip(hot_summary["per_rank_mean_us"], hot_summary["per_rank_std_us"])
                                ):
                                    rank_csv_rows.append(
                                        {
                                            "tag": tag,
                                            "regime": "hot",
                                            "rank": ri,
                                            "mean_us": rm,
                                            "std_us": rs,
                                        }
                                    )
                            if cold_summary is not None:
                                prec["cold"] = cold_summary
                                for ri, (rm, rs) in enumerate(
                                    zip(cold_summary["per_rank_mean_us"], cold_summary["per_rank_std_us"])
                                ):
                                    rank_csv_rows.append(
                                        {
                                            "tag": tag,
                                            "regime": "cold",
                                            "rank": ri,
                                            "mean_us": rm,
                                            "std_us": rs,
                                        }
                                    )
                            perf_rows.append(prec)

                            h_txt = (
                                f"hot={hot_summary['rank_max_mean_us']:7.2f}us "
                                f"(p50={hot_summary['rank_max_p50_us']:7.2f} p95={hot_summary['rank_max_p95_us']:7.2f} "
                                f"spread={hot_summary['per_rank_spread_us']:5.2f} mte2={hot_summary.get('aiv_mte2_ratio', 0.0):.2f})"
                                if hot_summary
                                else ""
                            )
                            c_txt = (
                                f"cold={cold_summary['rank_max_mean_us']:7.2f}us "
                                f"(p50={cold_summary['rank_max_p50_us']:7.2f} p95={cold_summary['rank_max_p95_us']:7.2f} "
                                f"{cold_summary['bandwidth_gbps']:6.2f}GB/s)"
                                if cold_summary
                                else ""
                            )
                            print(f"[PERF:{args.label}] {tag:28s} | {h_txt} | {c_txt}", flush=True)
                        dist.barrier(group)
                finally:
                    buf.destroy()
                    torch.npu.synchronize()
                    torch.npu.empty_cache()
        finally:
            shutil.rmtree(local_prof_root, ignore_errors=True)

    # Write consolidated artifacts on rank 0.
    if rank == 0:
        summary = {
            "schema_version": 1,
            "status": "measured",
            "label": args.label,
            "suite": config.get("suite", "custom"),
            "config_fingerprint": config_fingerprint(config),
            "revision": _get_git_revision(),
            "measured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "world_size": world,
            "num_hosts": len(unique_hosts),
            "hosts": unique_hosts,
            "num_scaleout_ranks": num_so,
            "num_scaleup_ranks": num_su,
            "comm_backend": comm_backend,
            "has_cross_node_scaleup": has_cross_node_su,
            "vec_cores_override": int(args.vec_cores),
            "accuracy_checked": run_acc,
            "accuracy_passed": len(acc_rows) - acc_failures,
            "accuracy_total": len(acc_rows),
            "model": model,
            "protocol": proto,
            "topology_ranks": all_meta,
            "memo": memo_rows,
            "accuracy_rows": acc_rows,
            "perf_rows": perf_rows,
        }
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        if perf_rows:
            flat_rows = []
            for p in perf_rows:
                row = {
                    "tag": p["tag"],
                    "config": p["config"],
                    "case": p["case"],
                    "num_tokens": p["num_tokens"],
                    "pattern": p["pattern"],
                    "logical_payload_bytes": p["logical_payload_bytes"],
                }
                if "hot" in p:
                    h = p["hot"]
                    row.update(
                        {
                            "hot_rank_max_mean_us": h["rank_max_mean_us"],
                            "hot_rank_max_p50_us": h["rank_max_p50_us"],
                            "hot_rank_max_p95_us": h["rank_max_p95_us"],
                            "hot_rank_max_p99_us": h["rank_max_p99_us"],
                            "hot_per_rank_spread_us": h["per_rank_spread_us"],
                            "hot_gbps": h["bandwidth_gbps"],
                            "hot_mte2": h.get("aiv_mte2_ratio", ""),
                        }
                    )
                if "cold" in p:
                    c = p["cold"]
                    row.update(
                        {
                            "cold_rank_max_mean_us": c["rank_max_mean_us"],
                            "cold_rank_max_p50_us": c["rank_max_p50_us"],
                            "cold_rank_max_p95_us": c["rank_max_p95_us"],
                            "cold_rank_max_p99_us": c["rank_max_p99_us"],
                            "cold_per_rank_spread_us": c["per_rank_spread_us"],
                            "cold_gbps": c["bandwidth_gbps"],
                        }
                    )
                flat_rows.append(row)
            with (args.out / "perf.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
                writer.writeheader()
                writer.writerows(flat_rows)

        if rank_csv_rows:
            with (args.out / "ranks.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["tag", "regime", "rank", "mean_us", "std_us"])
                writer.writeheader()
                writer.writerows(rank_csv_rows)

        print(f"=== ENGRAM BENCH [{args.label}] COMPLETE -> {args.out / 'summary.json'} ===", flush=True)

    dist.barrier(group)
    dist.destroy_process_group()
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", action="store_true", help="Print offline JSON case plan without Torch/NPU or file writes")
    p.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        type=Path,
        help="Offline compare two summary.json files (prints Markdown table & optional CSV)",
    )
    p.add_argument("--compare-csv", type=Path, help="Optional CSV output path when using --compare")
    p.add_argument(
        "--fail-on-regression-pct",
        type=float,
        default=None,
        help="Exit non-zero in --compare if any latency increases by more than this percentage",
    )
    p.add_argument("--suite", choices=tuple(SUITES), default="standard", help="Built-in benchmark suite")
    p.add_argument("--config", type=Path, help="Custom JSON benchmark configuration path (overrides --suite)")
    p.add_argument("--configs", nargs="+", help="Filter config names, e.g. fp8_col bf16")
    p.add_argument("--cases", nargs="+", help="Filter case names, e.g. decode_mtp6_B64 prefill_16k")
    p.add_argument("--mode", choices=("accuracy", "perf", "both"), default="both")
    p.add_argument("--skip-check", action="store_true", help="Skip accuracy pre-check (marks accuracy_checked=false)")
    p.add_argument(
        "--eval-hot", action=argparse.BooleanOptionalAction, default=True, help="Measure Hot-L2 (default: on)"
    )
    p.add_argument(
        "--eval-cold", action=argparse.BooleanOptionalAction, default=True, help="Measure Cold-L2 (default: on)"
    )
    p.add_argument("--vec-cores", type=int, default=0, help="Optional DEEPEP_ENGRAM_NUM_VEC_CORES override (0=auto)")
    p.add_argument(
        "--require-cross-node-scaleup",
        action="store_true",
        help="Fail if participating hosts do not form a cross-node UB Scale-Up domain",
    )
    p.add_argument("--label", type=str, default="Ours", help="Result label stored in summary.json")
    p.add_argument("--out", type=Path, help="Output directory for summary.json, perf.csv, ranks.csv")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.compare is not None:
        base = json.loads(args.compare[0].read_text(encoding="utf-8"))
        cand = json.loads(args.compare[1].read_text(encoding="utf-8"))
        comp = compare_summaries(base, cand, fail_on_regression_pct=args.fail_on_regression_pct)
        print(format_compare_markdown(comp))
        if args.compare_csv is not None and comp["rows"]:
            args.compare_csv.parent.mkdir(parents=True, exist_ok=True)
            with args.compare_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(comp["rows"][0].keys()))
                writer.writeheader()
                writer.writerows(comp["rows"])
        return 0 if comp["passed"] else 1

    cfg_path = args.config if args.config is not None else SUITES[args.suite]
    config = filter_config(
        load_and_validate_config(cfg_path),
        selected_configs=args.configs,
        selected_cases=args.cases,
    )

    if args.plan:
        plan = build_plan(
            config,
            mode=args.mode,
            eval_hot=args.eval_hot,
            eval_cold=args.eval_cold,
            vec_cores=args.vec_cores,
        )
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    if args.out is None:
        raise SystemExit("ERROR: --out <dir> is required unless --plan or --compare is specified.")
    return run_npu_benchmark(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
