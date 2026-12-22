"""Offline CPU contract and unit tests for benchmarks/engram/bench_engram.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "benchmarks" / "engram" / "bench_engram.py"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("bench_engram_mod", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BENCH = _load_bench_module()


def test_standard_plan_is_offline_complete_and_read_only(tmp_path):
    before = set(tmp_path.rglob("*"))
    out = subprocess.check_output([sys.executable, "-I", str(SCRIPT), "--plan"], cwd=tmp_path, text=True)
    assert set(tmp_path.rglob("*")) == before

    plan = json.loads(out)
    assert plan["schema_version"] == 1
    assert plan["status"] == "planned"
    assert plan["suite"] == "dsv4_1_standard"
    assert len(plan["config_fingerprint"]) == 64
    assert plan["case_count"] == len(plan["cases"]) == 27
    assert {c["config"] for c in plan["cases"]} == {"fp8_col", "fp8_row", "bf16"}
    assert {c["num_tokens"] for c in plan["cases"]} == {6, 96, 132, 192, 288, 384, 1024, 4096, 16384}
    assert all("rank_max_mean_us" not in c and "bandwidth_gbps" not in c for c in plan["cases"])


def test_workloads_plan_and_filtering():
    out = subprocess.check_output(
        [
            sys.executable,
            "-I",
            str(SCRIPT),
            "--suite",
            "workloads",
            "--configs",
            "fp8_col",
            "bf16",
            "--plan",
        ],
        text=True,
    )
    plan = json.loads(out)
    assert plan["status"] == "planned"
    assert plan["suite"] == "dsv4_1_workloads"
    assert plan["case_count"] == 12
    assert {c["pattern"] for c in plan["cases"]} == {"pad50", "zipf_1.1", "cross_host_only", "holes_50pct"}


def test_reject_invalid_benchmark_config(tmp_path):
    base = json.loads((REPO_ROOT / "benchmarks/engram/configs/dsv4_1_standard.json").read_text(encoding="utf-8"))
    # Duplicate case name must fail fast.
    bad_dup = json.loads(json.dumps(base))
    bad_dup["cases"][-1]["name"] = bad_dup["cases"][0]["name"]
    p1 = tmp_path / "bad_dup.json"
    p1.write_text(json.dumps(bad_dup), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate case"):
        BENCH.load_and_validate_config(p1)

    # Insufficient rotating_indices must fail fast.
    bad_rot = json.loads(json.dumps(base))
    bad_rot["protocol"]["rotating_indices"] = 10
    p2 = tmp_path / "bad_rot.json"
    p2.write_text(json.dumps(bad_rot), encoding="utf-8")
    with pytest.raises(ValueError, match="rotating_indices"):
        BENCH.load_and_validate_config(p2)


def test_summarize_rounds_rank_max_and_linear_percentiles():
    # 2 ranks x 5 rounds: round maxima are [10, 20, 30, 40, 100].
    per_rank = [
        [9.0, 20.0, 28.0, 40.0, 95.0],
        [10.0, 18.0, 30.0, 38.0, 100.0],
    ]
    raw = BENCH.summarize_rounds(per_rank, data_bytes=1_000_000, trim_extremes=False)
    assert raw["num_ranks"] == 2
    assert raw["num_rounds"] == 5
    assert raw["rank_max_mean_us"] == pytest.approx(40.0)
    assert raw["rank_max_p50_us"] == pytest.approx(30.0)
    # (5-1) * 0.95 = 3.8 -> 40 + 0.8 * (100 - 40) = 88.0
    assert raw["rank_max_p95_us"] == pytest.approx(88.0)
    # (5-1) * 0.99 = 3.96 -> 40 + 0.96 * 60 = 97.6
    assert raw["rank_max_p99_us"] == pytest.approx(97.6)
    assert raw["bandwidth_gbps"] == pytest.approx(25.0)
    assert raw["per_rank_spread_us"] == pytest.approx(0.8)

    trimmed = BENCH.summarize_rounds(per_rank, data_bytes=1_000_000, trim_extremes=True)
    # Trimmed removes 10 and 100 -> mean([20, 30, 40]) = 30.0
    assert trimmed["rank_max_mean_us"] == pytest.approx(30.0)
    assert trimmed["rank_max_untrimmed_mean_us"] == pytest.approx(40.0)
    assert trimmed["rank_max_p50_us"] == pytest.approx(30.0)

    with pytest.raises(ValueError, match="Non-finite"):
        BENCH.summarize_rounds([[1.0, float("nan")]], data_bytes=1024)


def test_compare_summaries_and_regression_gate(tmp_path):
    base = {
        "label": "Official",
        "world_size": 8,
        "accuracy_rows": [{"case": "bf16_Pre16K_uniform", "rank0_data_sha": "aaa", "rank0_sf_sha": "000"}],
        "memo": [{"config": "bf16", "acl_buf_delta_mib": 1200.0}],
        "perf_rows": [
            {
                "tag": "bf16_decode_mtp6_B64",
                "config": "bf16",
                "case": "decode_mtp6_B64",
                "num_tokens": 384,
                "pattern": "uniform",
                "hot": {
                    "rank_max_mean_us": 100.0,
                    "rank_max_p50_us": 99.0,
                    "rank_max_p95_us": 102.0,
                    "rank_max_p99_us": 103.0,
                    "per_rank_spread_us": 1.2,
                    "aiv_mte2_ratio": 0.95,
                },
                "cold": {
                    "rank_max_mean_us": 100.0,
                    "rank_max_p50_us": 98.0,
                    "rank_max_p95_us": 101.0,
                    "rank_max_p99_us": 102.0,
                    "bandwidth_gbps": 95.0,
                },
            }
        ],
    }
    cand = json.loads(json.dumps(base))
    cand["label"] = "Ours"
    cand["memo"][0]["acl_buf_delta_mib"] = 942.4
    cand["perf_rows"][0]["hot"]["rank_max_mean_us"] = 60.0
    cand["perf_rows"][0]["cold"]["rank_max_mean_us"] = 50.0
    cand["perf_rows"][0]["cold"]["bandwidth_gbps"] = 190.0

    comp = BENCH.compare_summaries(base, cand, fail_on_regression_pct=5.0)
    assert comp["passed"] is True
    assert comp["hot_wins"] == 1 and comp["cold_wins"] == 1
    assert comp["rows"][0]["hot_delta_pct"] == pytest.approx(-40.0)
    assert comp["rows"][0]["cold_speedup"] == pytest.approx(2.0)
    assert comp["memo_diffs"][0]["hbm_saved_mib"] == pytest.approx(257.6)

    md = BENCH.format_compare_markdown(comp)
    assert "-40.0%" in md and "2.00x" in md

    # SHA-256 mismatch must fail comparison.
    cand_bad = json.loads(json.dumps(cand))
    cand_bad["accuracy_rows"][0]["rank0_data_sha"] = "bbb"
    assert BENCH.compare_summaries(base, cand_bad)["passed"] is False

    # Empty or partial candidate summaries must fail instead of vacuously passing.
    empty_comp = BENCH.compare_summaries(base, {"label": "Empty", "accuracy_rows": [], "perf_rows": []})
    assert empty_comp["passed"] is False
    assert empty_comp["missing_accuracy_cases"] == ["bf16_Pre16K_uniform"]
    assert empty_comp["missing_perf_tags"] == ["bf16_decode_mtp6_B64"]

    cand_no_cold = json.loads(json.dumps(cand))
    del cand_no_cold["perf_rows"][0]["cold"]
    partial_mode = BENCH.compare_summaries(base, cand_no_cold)
    assert partial_mode["passed"] is False
    assert partial_mode["missing_perf_modes"] == ["bf16_decode_mtp6_B64:cold"]

    # CLI --compare end-to-end check.
    b_path = tmp_path / "base.json"
    c_path = tmp_path / "cand.json"
    csv_path = tmp_path / "cmp.csv"
    b_path.write_text(json.dumps(base), encoding="utf-8")
    c_path.write_text(json.dumps(cand), encoding="utf-8")
    rc = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--compare", str(b_path), str(c_path), "--compare-csv", str(csv_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert rc.returncode == 0
    assert csv_path.is_file() and "bf16_decode_mtp6_B64" in csv_path.read_text(encoding="utf-8")


def test_compare_summaries_rejects_mismatched_workloads(tmp_path):
    base = {
        "label": "Base",
        "suite": "dsv4_1_standard",
        "world_size": 8,
        "num_scaleup_ranks": 8,
        "num_scaleout_ranks": 1,
        "model": {"hidden": 256, "num_layers": 2},
        "protocol": {"hot_rounds": 20, "cold_rounds": 15, "rotating_indices": 25},
        "accuracy_rows": [{"case": "bf16_Pre4K_uniform", "rank0_data_sha": "aaa", "rank0_sf_sha": "000"}],
        "memo": [],
        "perf_rows": [
            {
                "tag": "bf16_prefill_4k",
                "config": "bf16",
                "case": "prefill_4k",
                "num_tokens": 4096,
                "pattern": "uniform",
                "dtype": "bfloat16",
                "col_major_sf": False,
                "logical_payload_bytes": 100663296,
                "hot": {
                    "rank_max_mean_us": 400.0,
                    "rank_max_p50_us": 399.0,
                    "rank_max_p95_us": 402.0,
                    "rank_max_p99_us": 403.0,
                    "per_rank_spread_us": 1.0,
                    "mean_method": "trimmed",
                    "percentile_method": "linear",
                },
                "cold": {
                    "rank_max_mean_us": 400.0,
                    "rank_max_p50_us": 398.0,
                    "rank_max_p95_us": 401.0,
                    "rank_max_p99_us": 402.0,
                    "bandwidth_gbps": 250.0,
                    "mean_method": "trimmed",
                    "percentile_method": "linear",
                },
            }
        ],
    }

    # Same tag with different num_tokens must fail both API and CLI gate.
    cand_diff_tokens = json.loads(json.dumps(base))
    cand_diff_tokens["perf_rows"][0]["num_tokens"] = 1024
    cand_diff_tokens["perf_rows"][0]["hot"]["rank_max_mean_us"] = 100.0
    cand_diff_tokens["perf_rows"][0]["cold"]["rank_max_mean_us"] = 100.0
    comp_tok = BENCH.compare_summaries(base, cand_diff_tokens, fail_on_regression_pct=5.0)
    assert comp_tok["passed"] is False
    assert any("num_tokens" in err for err in comp_tok["comparability_errors"])
    assert "Comparability check FAILED" in BENCH.format_compare_markdown(comp_tok)

    b_path = tmp_path / "base_tok.json"
    c_path = tmp_path / "cand_tok.json"
    b_path.write_text(json.dumps(base), encoding="utf-8")
    c_path.write_text(json.dumps(cand_diff_tokens), encoding="utf-8")
    rc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(SCRIPT),
            "--compare",
            str(b_path),
            str(c_path),
            "--fail-on-regression-pct",
            "5",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert rc.returncode == 1

    # Different world_size must fail comparison.
    cand_diff_world = json.loads(json.dumps(base))
    cand_diff_world["world_size"] = 4
    comp_world = BENCH.compare_summaries(base, cand_diff_world)
    assert comp_world["passed"] is False
    assert any("world_size" in err for err in comp_world["comparability_errors"])

    # Different pattern or protocol must fail comparison.
    cand_diff_pat = json.loads(json.dumps(base))
    cand_diff_pat["perf_rows"][0]["pattern"] = "pad50"
    comp_pat = BENCH.compare_summaries(base, cand_diff_pat)
    assert comp_pat["passed"] is False
    assert any("pattern" in err for err in comp_pat["comparability_errors"])

    cand_diff_proto = json.loads(json.dumps(base))
    cand_diff_proto["protocol"]["cold_rounds"] = 5
    comp_proto = BENCH.compare_summaries(base, cand_diff_proto)
    assert comp_proto["passed"] is False
    assert any("protocol" in err for err in comp_proto["comparability_errors"])

    # Stripping top-level or stat metadata from candidate must fail comparability.
    cand_stripped = json.loads(json.dumps(base))
    del cand_stripped["suite"]
    del cand_stripped["protocol"]
    del cand_stripped["perf_rows"][0]["hot"]["mean_method"]
    comp_stripped = BENCH.compare_summaries(base, cand_stripped)
    assert comp_stripped["passed"] is False
    assert any("suite" in err for err in comp_stripped["comparability_errors"])
    assert any("protocol" in err for err in comp_stripped["comparability_errors"])
    assert any("mean_method" in err for err in comp_stripped["comparability_errors"])


def test_gen_indices_cpu_domain_and_cross_host_bounds():
    torch = pytest.importorskip("torch")
    epl = [4096, 4111]
    patterns = (
        "uniform",
        "cross_host_only",
        "hotspot_remote_host",
        "pad50",
        "zipf_1.1",
        "holes_50pct",
        "all_holes",
        "special_all_ranks",
    )

    # Single cross-node UB Scale-Up domain: 2x8P = 16P, rank 0 on host 0, cross-host peers = 8..15.
    cross_peers = list(range(8, 16))
    empty = BENCH.gen_indices_cpu(epl, 0, 24, 0, 16, 0, cross_peers, "uniform", seed=42)
    assert empty.shape == (2, 0, 24) and empty.dtype == torch.int32

    for pat in patterns:
        idx = BENCH.gen_indices_cpu(epl, 64, 24, 0, 16, 0, cross_peers, pat, seed=42)
        assert idx.shape == (2, 64, 24) and idx.dtype == torch.int32 and idx.is_contiguous()
        for li, n in enumerate(epl):
            valid = idx[li][idx[li] >= 0]
            if pat == "all_holes":
                assert valid.numel() == 0
            else:
                assert valid.numel() > 0
                assert int(valid.min()) >= 0 and int(valid.max()) < 16 * n
                if pat == "cross_host_only":
                    owners = set((valid // n).tolist())
                    assert owners.issubset(set(cross_peers))
                if pat == "hotspot_remote_host":
                    assert set((valid // n).tolist()) == {8}

    # Multi-domain Scale-Out: domain_start=8, num_su=8, rank=10, cross_host_ranks=[].
    for pat in ("uniform", "cross_host_only", "pad50", "zipf_1.1"):
        idx = BENCH.gen_indices_cpu(epl, 32, 24, 8, 8, 10, [], pat, seed=99)
        for li, n in enumerate(epl):
            valid = idx[li][idx[li] >= 0]
            assert int(valid.min()) >= 8 * n and int(valid.max()) < 16 * n
            if pat == "cross_host_only":
                assert 10 not in set((valid // n).tolist())


def test_make_engram_buf_partial_1g_failure_aborts_locally_without_collective_destroy(monkeypatch):
    torch = pytest.importorskip("torch")
    import deep_ep
    import torch.distributed as dist

    events: list[str] = []

    class _FakeDomain:
        def destroy(self, *, collective=True):
            events.append(f"domain.destroy(collective={collective})")

    class _FakeEngramBuffer:
        @staticmethod
        def get_storage_size_hint(*args, **kwargs):
            return 2 * 1024 * 1024, 2 * 1024 * 1024

        @staticmethod
        def get_theoretical_config(*args, **kwargs):
            return 0, 0, False

        def __init__(self, *args, **kwargs):
            self._domain = _FakeDomain()

        def destroy(self):
            events.append("buf.destroy(collective)")

        def __exit__(self, exc_type, exc, tb):
            events.append(f"buf.__exit__({exc_type.__name__ if exc_type else None})")
            self._domain = None

    monkeypatch.setattr(deep_ep, "EngramBuffer", _FakeEngramBuffer, raising=False)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)

    def _partial_fail_gather(out_list, obj, group=None):
        out_list[0] = obj  # rank 0 succeeded -> None
        out_list[1] = "RuntimeError('rank 1 1G init failed')"

    monkeypatch.setattr(dist, "all_gather_object", _partial_fail_gather)

    with pytest.raises(RuntimeError, match="subset of ranks \\[1\\]"):
        BENCH._make_engram_buf(object(), [16], 64, 32, 4, torch.bfloat16, 0)

    assert events == ["buf.__exit__(RuntimeError)", "domain.destroy(collective=False)"]


def test_custom_config_acc_checks_and_large_sf_packs(monkeypatch):
    torch = pytest.importorskip("torch")

    # Small max_t filters out checks above num_max_tokens while keeping valid ones.
    checks_64 = BENCH._build_acc_checks(64)
    assert all(0 <= t <= 64 for _, t, _ in checks_64)
    assert [t for _, t, _ in checks_64] == [0, 6, 64, 64]
    assert len(BENCH._build_acc_checks(16384)) == 9

    # num_sf_packs > 4 must not crash when seeding extreme int16 sentinel values.
    orig_to = torch.Tensor.to

    def _cpu_to(self, *args, **kwargs):
        if args and args[0] == "npu":
            return self.clone()
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _cpu_to)
    dst_u8, dsf, loc_st, glob_sf = BENCH._gen_domain_tables_cpu(
        [16], 64, torch.float8_e4m3fn, 8, domain_start=0, num_su=1, rank=0, world=1, seed=7
    )
    assert len(dst_u8) == 1 and len(loc_st) == 1
    assert dsf is not None and glob_sf is not None
    assert tuple(dsf[0].shape) == (16, 8)
    assert dsf[0][0, :4].tolist() == [-32768, 32767, 0, -1]
