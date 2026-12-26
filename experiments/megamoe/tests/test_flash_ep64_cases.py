"""Exercise the EP64 LL suite without a wheel, SSH or accelerators."""

import importlib.util
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from deep_ep_experimental.megamoe.clock import summarize_aligned
from deep_ep_experimental.megamoe.performance import DEFAULT_ALIGNMENT, summarize_rounds

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_flash_ep64.py"
spec = importlib.util.spec_from_file_location("flash_suite", SCRIPT)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_CODE", str(tmp_path))
    monkeypatch.setenv("BS_VALUES", "17")
    for key in ("CONDA_BASE", "ASCEND_ENV", "CONDA_ENV", "MASTER_PORT", "SHMEM_PORT"):
        monkeypatch.delenv(key, raising=False)
    configs = Path("experiments/megamoe/python/deep_ep_experimental/megamoe/configs")
    shutil.copytree(suite.batch_launch.ROOT / configs, tmp_path / configs)
    return tmp_path


def test_plan_is_offline_and_complete(checkout):
    before = set(checkout.rglob("*"))
    plan = json.loads(subprocess.check_output([sys.executable, "-I", SCRIPT, "--plan"], text=True))
    assert set(checkout.rglob("*")) == before
    assert plan["status"] == "planned" and plan["modes"] == ["accuracy", "perf"]
    assert plan["alignment"] == DEFAULT_ALIGNMENT == suite.FLASH_ALIGNMENT
    assert plan["activation"] == "swiglu" and plan["activation_clamp"] == 10.0
    assert plan["capacity"] == 1024 and plan["route_weight_before_quant"] is True
    assert plan["case_count"] == len(plan["cases"]) == 24
    assert {(c["precision"], c["num_experts"], c["bs"]) for c in plan["cases"]} == set(
        itertools.product(("a8w4", "a4w4"), (384, 448), (32, 64, 128, 256, 512, 1024))
    )
    assert all(c["numerics"] == f"deepll-{c['precision']}" for c in plan["cases"])
    assert all(c["config"] == f"ep64_ll_{c['precision']}_e{c['num_experts']}" for c in plan["cases"])
    assert all(c["backend"] == "mte_optimized" for c in plan["cases"])
    assert all("accuracy" not in c and "perf" not in c for c in plan["cases"])


def test_reject_incomplete_config_before_launch(checkout, monkeypatch):
    config = next(checkout.rglob("ep64_ll_a8w4_e448.json"))
    data = json.loads(config.read_text())
    data["bs_values"][-1] = 512
    config.write_text(json.dumps(data))
    monkeypatch.setattr(suite.batch_launch, "main", lambda _: pytest.fail("launch with duplicate BS"))
    with pytest.raises(ValueError, match="e448"):
        suite.main(["--hosts-file", "unused"])


@pytest.mark.parametrize("precision,other", [("a8w4", "a4w4"), ("a4w4", "a8w4")])
def test_ignore_unselected_configs(checkout, capsys, precision, other):
    next(checkout.rglob(f"ep64_ll_{other}_e384.json")).unlink()
    suite.main(["--plan", "--precision", precision])
    cases = json.loads(capsys.readouterr().out)["cases"]
    assert len(cases) == 12 and all(c["precision"] == precision for c in cases)


@pytest.mark.parametrize(
    "override",
    [
        {"activation_clamp": 1.0},
        {"activation_clamp": None},
        {"activation": "swiglu_soft_clamp"},
        {"rms_eps": 1e-6},
        {"routed_mode": "a4w4"},
        {"route_weight_before_quant": False},
    ],
)
def test_reject_nonstandard_numerics(checkout, override):
    path = next(checkout.rglob("ep64_ll_a8w4_e384.json"))
    path.write_text(json.dumps({**json.loads(path.read_text()), **override}))
    with pytest.raises(ValueError, match="e384"):
        suite.main(["--plan", "--mode", "accuracy"])


def write_perf(directory, precision, bs):
    # The slowest rank changes between rounds. Only the second half is in the compact report.
    rounds = [[i + 1 if rank == i else 0.5 for i in range(30)] for rank in range(64)]
    schedule = dict(
        routed_bits=4 if precision == "a4w4" else 8, protocol_bs=1024, local_bs=bs, variable_token_counts=1, uses_ll=1
    )
    name = "mega_moe_panel_kernel"
    for rank, row in enumerate(rounds):
        dest = directory / f"rank_{rank}/bs_{bs}"
        dest.mkdir(parents=True, exist_ok=True)
        samples = [dict(name=name, duration_us=x) for x in row]
        (dest / "kernel_samples.json").write_text(json.dumps(samples))
    case = directory / f"rank_0/bs_{bs}"
    resources = dict(
        numerical_contract=f"deepll_{precision}_pre_quant_v1",
        prepared_bs=bs,
        max_tokens=1024,
        uses_ll=True,
        require_ll=True,
        ll_ranks=[True] * 64,
        schedule=schedule,
    )
    (case / "resources.json").write_text(json.dumps(resources))
    report = summarize_rounds(rounds, 8)
    report.update(
        rank_max_all_rounds=summarize_aligned(rounds),
        alignment=suite.FLASH_ALIGNMENT,
        measurement="full_moe",
        backend="mte_optimized",
        route_weight_before_quant=True,
        last_launched_ll=True,
        schedule=schedule,
        kernel_names=[name],
    )
    (case / "profiling.json").write_text(json.dumps(report))
    return case


@pytest.mark.parametrize(
    "fault",
    [
        "bits",
        "protocol",
        "local_bs",
        "fixed_counts",
        "uses_ll",
        "names",
        "rank_count",
        "tail",
        "early",
        "late",
        "contract",
        "prepared_bs",
        "peer",
        "kernel",
        "missing_sample",
    ],
)
def test_perf_rejects_inconsistent_evidence(tmp_path, fault):
    folder = write_perf(tmp_path / "bs_32", "a4w4", 32)
    path = folder / "profiling.json"
    if fault in ("contract", "prepared_bs", "peer"):
        path = folder / "resources.json"
    if fault in ("kernel", "missing_sample"):
        path = tmp_path / "bs_32/rank_63/bs_32/kernel_samples.json"
    data = json.loads(path.read_text())
    if fault == "bits":
        data["schedule"]["routed_bits"] = 8
    elif fault == "protocol":
        data["schedule"]["protocol_bs"] = 32
    elif fault == "local_bs":
        data["schedule"]["local_bs"] = 1024
    elif fault == "fixed_counts":
        data["schedule"]["variable_token_counts"] = 0
    elif fault == "uses_ll":
        data["schedule"]["uses_ll"] = 0
    elif fault == "names":
        data["kernel_names"] = ["mega_moe_optimized_kernel"]
    elif fault == "rank_count":
        data["rank_max_all_rounds"]["ranks"] = 1
    elif fault == "tail":
        data["per_rank_rounds_us"][0][-1] = 100
    elif fault in ("early", "late"):
        values = data["rank_max_all_rounds"]["rank_max_rounds_us"]
        values[0 if fault == "early" else -1] = 100
        data["rank_max_all_rounds"] = summarize_aligned([values] * 64)
    elif fault == "contract":
        data["numerical_contract"] = "deepll_a8w4_pre_quant_v1"
    elif fault == "prepared_bs":
        data["prepared_bs"] = 1024
    elif fault == "peer":
        data["ll_ranks"][-1] = False
    elif fault == "kernel":
        data[0]["name"] = "mega_moe_optimized_kernel"
    elif fault == "missing_sample":
        data.pop()
    if fault in ("protocol", "local_bs", "fixed_counts"):
        # The two files agree. Only checking the actual schedule can catch this.
        resource_path = folder / "resources.json"
        resources = json.loads(resource_path.read_text())
        resources["schedule"] = data["schedule"]
        resource_path.write_text(json.dumps(resources))
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        suite.read_case(tmp_path, "perf", dict(bs=32, precision="a4w4", backend="mte_optimized"))


@pytest.fixture
def launches(checkout, monkeypatch):
    monkeypatch.setenv("CONDA_BASE", str(checkout / "conda"))
    monkeypatch.setenv("ASCEND_ENV", str(checkout / "set_env.bash"))
    monkeypatch.setenv("CONDA_ENV", "test")
    monkeypatch.setenv("REMOTE_USER", "test")
    monkeypatch.setenv("SSH_AUTH", "key")
    monkeypatch.delenv("SSH_PORT", raising=False)
    hosts = checkout / "hosts.json"
    hosts.write_text(json.dumps({"hosts": [f"192.0.2.{i}" for i in range(1, 9)]}))
    plans = []

    def stage(plan, root, stage, bs=None, **kwargs):
        config = plan["config"]
        if stage == "prepare":
            plans.append(plan)
            assert len(plan["hosts"]) == 8 and not plan["timer"] and plan["input"] == "fp8"
            assert plan["routing"] == "balanced" and plan["require_ll"] is True
            assert config["numerics"] in ("deepll-a8w4", "deepll-a4w4")
            assert config["bs_values"] == [32, 64, 128, 256, 512, 1024]
            assert config.get("alignment", suite.FLASH_ALIGNMENT) == suite.FLASH_ALIGNMENT
            wheel = Path(plan["wheel"]) if plan["wheel"] else checkout / "first build.whl"
            wheel.touch(exist_ok=True)
            (root / "artifacts.json").write_text(json.dumps(dict(commit="abc", wheel=str(wheel), wheel_sha256="def")))
        if stage != "run":
            return
        precision = config["numerics"].removeprefix("deepll-")
        case = root / f"bs_{bs}/rank_0/bs_{bs}"
        case.mkdir(parents=True)
        if plan["mode"] == "accuracy":
            result = dict(
                total_tokens=bs,
                checked_token_count=bs,
                passed=True,
                finite=True,
                counts_equal=True,
                cumulative_counts_equal=True,
                policy="cpu_mixed_error",
                elements=bs * 5120,
                bad_elements=0,
                diff_thd=0.01,
                pct_thd=0.05,
                max_diff=0.1,
                max_mixed_error=0,
                max_abs_error=0,
                relative_rmse=0,
                backend="mte_optimized",
                last_launched_ll=True,
                route_weight_before_quant=True,
                numerical_contract=f"deepll_{precision}_pre_quant_v1",
                ctp_rows=0,
                expected_ctp_rows=0,
            )
            report = [dict(rank=rank, **result) for rank in range(64)]
            (case / "accuracy.json").write_text(json.dumps(report))
        else:
            write_perf(root / f"bs_{bs}", precision, bs)

    # Run the real controller, plan and summaries. Replace only the remote stages
    # and platform-specific lock so this test also runs on a Windows checkout.
    if sys.platform != "linux":
        monkeypatch.setattr(suite.batch_launch, "sys", SimpleNamespace(platform="linux"))
        monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(flock=lambda *_: None, LOCK_EX=2, LOCK_NB=4))
    monkeypatch.setattr(suite.batch_launch, "run_stage", stage)
    monkeypatch.setattr(suite.batch_launch, "verify_nodes", lambda *_: None)
    return ["--hosts-file", str(hosts)], plans


def test_both_modes_share_one_case_identity(launches, checkout):
    args, plans = launches
    path = suite.main([*args, "--timeout", "765"])
    report = json.loads(path.read_text())
    assert len(plans) == 8 and all(p["timeout"] == 765 for p in plans)
    assert [p["mode"] for p in plans] == ["accuracy"] * 4 + ["perf"] * 4
    assert not any(p["skip_build"] for p in plans)
    assert plans[0]["wheel"] is None
    assert all(p["wheel"] == str(checkout / "first build.whl") for p in plans[1:])
    assert report["case_count"] == len(report["cases"]) == 24
    for case in report["cases"]:
        assert case["accuracy"]["passed"]
        assert case["perf"]["rank_max_p50_us"] == 15.5
        assert case["perf"]["alignment"] == report["alignment"] == suite.FLASH_ALIGNMENT
        assert case["precision"] in ("a8w4", "a4w4") and case["numerics"] == f"deepll-{case['precision']}"
        assert case["backend"] == "mte_optimized"


def test_single_precision_and_mode_preserve_explicit_wheel(launches, checkout):
    args, plans = launches
    wheel = checkout / "fixed wheel.whl"
    wheel.touch()
    path = suite.main([*args, "--precision", "a4w4", "--mode", "perf", "--wheel", str(wheel)])
    data = json.loads(path.read_text())
    assert len(plans) == 2 and all(p["wheel"] == str(wheel) for p in plans)
    assert data["case_count"] == 12
    assert all("accuracy" not in c and c["precision"] == "a4w4" for c in data["cases"])


def test_skip_build_resolves_wheel_only_once(launches, checkout):
    args, plans = launches
    suite.main([*args, "--precision", "a8w4", "--mode", "accuracy", "--skip-build"])
    assert [(p["skip_build"], p["wheel"]) for p in plans] == [(True, None), (False, str(checkout / "first build.whl"))]


@pytest.mark.parametrize("fault", ["reuse", "wheel_sha256", "wheel", "commit"])
def test_reject_repeated_run_or_different_wheel(launches, checkout, monkeypatch, fault):
    args, plans = launches
    launch = suite.batch_launch.main

    def stale_run(argv):
        run = launch(argv)
        if len(plans) == 2:
            if fault == "reuse":
                return run.parent / plans[0]["run_id"]
            path = run / "artifacts.json"
            other = checkout / "other.whl"
            other.touch()
            path.write_text(
                json.dumps({**json.loads(path.read_text()), fault: str(other) if fault == "wheel" else "changed"})
            )
        return run

    monkeypatch.setattr(suite.batch_launch, "main", stale_run)
    with pytest.raises(ValueError, match="Duplicate|wheel|commit"):
        suite.main([*args, "--mode", "accuracy", "--skip-build"])
    assert not list((checkout / "benchmark-runs").glob("flash_ep64_*.json"))


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "backend",
        "ll",
        "partial",
        "samples",
        "percentile",
        "rounds",
        "alignment",
        "missing_alignment",
    ],
)
def test_failed_run_never_publishes_summary(launches, checkout, monkeypatch, fault):
    args, _ = launches
    launch = suite.batch_launch.main
    mode = "perf" if fault in ("samples", "percentile", "rounds", "alignment", "missing_alignment") else "accuracy"

    def bad_run(argv):
        run = launch(argv)
        path = run / "bs_256/rank_0/bs_256" / ("profiling.json" if mode == "perf" else "accuracy.json")
        data = json.loads(path.read_text())
        if fault == "missing":
            path.unlink()
            return run
        if fault == "duplicate":
            data[-1]["rank"] = 0
        elif fault == "backend":
            data[-1]["backend"] = "mte_legacy"
        elif fault == "ll":
            data[-1]["last_launched_ll"] = False
        elif fault == "partial":
            data[-1]["checked_token_count"] = 2
        elif fault == "samples":
            data["rank_max_all_rounds"]["rank_max_rounds_us"].pop()
        elif fault == "percentile":
            data["rank_max_all_rounds"]["p95_us"] = 1000
        elif fault == "rounds":
            data["recorded_rounds"] = 29
        elif fault == "alignment":
            data["alignment"] = dict(rows=10000, cols=10000, repeats=2)
        elif fault == "missing_alignment":
            del data["alignment"]
        path.write_text(json.dumps(data))
        return run

    monkeypatch.setattr(suite.batch_launch, "main", bad_run)
    with pytest.raises((ValueError, FileNotFoundError)):
        suite.main([*args, "--mode", mode])
    assert not list((checkout / "benchmark-runs").glob("flash_ep64_*.json"))


@pytest.mark.parametrize("mode", ["perf", "both"])
def test_reject_changed_alignment_only_for_performance(checkout, monkeypatch, mode, capsys):
    path = next(checkout.rglob("ep64_ll_a4w4_e448.json"))
    config = json.loads(path.read_text())
    config["alignment"] = dict(rows=10000, cols=10000, repeats=2)
    path.write_text(json.dumps(config))
    monkeypatch.setattr(suite.batch_launch, "main", lambda _: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError, match="alignment"):
        suite.main(["--mode", mode, "--hosts-file", "unused"])
    suite.main(["--mode", "accuracy", "--plan"])
    assert "alignment" not in json.loads(capsys.readouterr().out)
