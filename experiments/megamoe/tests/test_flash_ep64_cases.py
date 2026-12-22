"""Exercise the EP64 suite without a wheel, SSH or accelerators."""

import importlib.util
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from deep_ep_experimental.megamoe.benchmark import check_execution
from deep_ep_experimental.megamoe.performance import summarize_rounds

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
    assert plan["alignment"] == dict(rows=100000, cols=30000, repeats=20)
    assert plan["case_count"] == len(plan["cases"]) == 24
    assert {(c["precision"], c["num_experts"], c["bs"]) for c in plan["cases"]} == set(
        itertools.product(("a8w4", "a4w4"), (384, 448), (32, 64, 128, 256, 512, 1024))
    )
    assert all("accuracy" not in c and "perf" not in c for c in plan["cases"])


def test_reject_incomplete_config_before_launch(checkout, monkeypatch):
    config = next(checkout.rglob("deepseek_v4_1_flash_ep64_e7.json"))
    data = json.loads(config.read_text())
    data["bs_values"][-1] = 512
    config.write_text(json.dumps(data))
    monkeypatch.setattr(suite.batch_launch, "main", lambda _: pytest.fail("launch with duplicate BS"))
    with pytest.raises(ValueError, match="e7"):
        suite.main(["--hosts-file", "unused"])


@pytest.fixture
def launches(checkout, monkeypatch):
    monkeypatch.setenv("CONDA_BASE", "/opt/conda")
    monkeypatch.setenv("ASCEND_ENV", "/opt/cann/setenv.bash")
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
            assert plan["routing"] == "balanced" and config["verify_flash"]
            assert config["alignment"] == dict(rows=100000, cols=30000, repeats=20)
            assert config["bs_values"] == [32, 64, 128, 256, 512, 1024]
            (root / "artifacts.json").write_text(json.dumps(dict(commit="abc", wheel_sha256="def")))
        if stage != "run":
            return
        if plan["mode"] == "mixed":
            assert bs is None
            modes = ("a8w4", "a4w4", "a8w8")
            transition_counts = {f"{a}->{b}": 36 for a, b in itertools.permutations(modes, 2)}
            result = dict(
                passed=True,
                bitwise_equal=True,
                ranks=64,
                experts=config["model"]["num_experts"],
                bs=suite.BATCHES,
                routing="balanced",
                isolated_cases=18,
                mixed_forwards=252,
                transitions=transition_counts,
            )
            with (root / "mixed.json").open("x") as stream:
                json.dump(result, stream)
            return
        a4 = config["numerics"] == "deepgemm-a4w4"
        buffer = SimpleNamespace(
            num_experts=config["model"]["num_experts"],
            last_launched_backend="ll_a4w4" if a4 else "mte_optimized",
            _plan=SimpleNamespace(flash_ep64=True),
        )
        samples = [{"name": "mega_moe_ll_a4_kernel" if a4 else "mega_moe_optimized_kernel"}]
        route = check_execution(
            buffer, "a4w4" if a4 else "a8w4", config["verify_flash"], samples if plan["mode"] == "perf" else None, bs=bs
        )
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
                **route,
            )
            report = [dict(rank=rank, **result) for rank in range(64)]
            (case / "accuracy.json").write_text(json.dumps(report))
        else:
            report = summarize_rounds([list(range(1, 31))] * 64, 8)
            (case / "profiling.json").write_text(json.dumps(dict(report, alignment=config["alignment"], **route)))

    # Run the real controller, plan and summaries. Replace only the remote stages
    # and platform-specific lock so this test also runs on a Windows checkout.
    if sys.platform != "linux":
        monkeypatch.setattr(suite.batch_launch, "sys", SimpleNamespace(platform="linux"))
        monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(flock=lambda *_: None, LOCK_EX=2, LOCK_NB=4))
    monkeypatch.setattr(suite.batch_launch, "run_stage", stage)
    monkeypatch.setattr(suite.batch_launch, "verify_nodes", lambda *_: None)
    return ["--hosts-file", str(hosts)], plans


def test_both_modes_share_one_case_identity(launches):
    args, plans = launches
    path = suite.main([*args, "--timeout", "765"])
    report = json.loads(path.read_text())
    assert len(plans) == 8 and all(p["timeout"] == 765 for p in plans)
    assert [p["mode"] for p in plans] == ["accuracy"] * 4 + ["perf"] * 4
    assert [p["skip_build"] for p in plans] == [False] + [True] * 7
    assert report["case_count"] == len(report["cases"]) == 24
    for case in report["cases"]:
        assert case["accuracy"]["passed"]
        assert case["perf"]["rank_max_p50_us"] == 15.5
        assert case["perf"]["alignment"] == report["alignment"] == dict(rows=100000, cols=30000, repeats=20)
        assert case["backend"] == ("ll_a4w4" if case["precision"] == "a4w4" else "mte_optimized")


def test_single_precision_and_mode_preserve_explicit_wheel(launches, checkout):
    args, plans = launches
    wheel = checkout / "fixed wheel.whl"
    wheel.touch()
    path = suite.main([*args, "--precision", "a4w4", "--mode", "perf", "--wheel", str(wheel)])
    data = json.loads(path.read_text())
    assert len(plans) == 2 and all(p["wheel"] == str(wheel) for p in plans)
    assert data["case_count"] == 12
    assert all("accuracy" not in c and c["precision"] == "a4w4" for c in data["cases"])


@pytest.mark.parametrize("reuse", [True, False])
def test_reject_repeated_run_or_different_wheel(launches, checkout, monkeypatch, reuse):
    args, plans = launches
    launch = suite.batch_launch.main

    def stale_run(argv):
        run = launch(argv)
        if len(plans) == 2:
            if reuse:
                return run.parent / plans[0]["run_id"]
            (run / "artifacts.json").write_text(json.dumps(dict(commit="abc", wheel_sha256="changed")))
        return run

    monkeypatch.setattr(suite.batch_launch, "main", stale_run)
    with pytest.raises(ValueError, match="Duplicate|wheel_sha256"):
        suite.main([*args, "--mode", "perf", "--skip-build"])
    assert not list((checkout / "benchmark-runs").glob("flash_ep64_*.json"))


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "duplicate",
        "backend",
        "unverified",
        "partial",
        "samples",
        "percentile",
        "bs",
        "experts",
        "alignment",
        "missing_alignment",
    ],
)
def test_failed_run_never_publishes_summary(launches, checkout, monkeypatch, fault):
    args, _ = launches
    launch = suite.batch_launch.main
    mode = (
        "perf" if fault in ("samples", "percentile", "bs", "experts", "alignment", "missing_alignment") else "accuracy"
    )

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
        elif fault == "unverified":
            data[-1]["flash_verified"] = False
        elif fault == "partial":
            data[-1]["checked_token_count"] = 2
        elif fault == "alignment":
            data["alignment"] = dict(rows=10000, cols=10000, repeats=2)
        elif fault == "missing_alignment":
            del data["alignment"]
        elif fault == "samples":
            data["rank_max_all_rounds_us"].pop()
        elif fault == "percentile":
            data["rank_max_p99_us"] = 1000
        elif fault == "bs":
            data["bs"] = 512
        elif fault == "experts":
            data["num_experts"] = 448
        path.write_text(json.dumps(data))
        return run

    monkeypatch.setattr(suite.batch_launch, "main", bad_run)
    with pytest.raises((ValueError, FileNotFoundError)):
        suite.main([*args, "--mode", mode])
    assert not list((checkout / "benchmark-runs").glob("flash_ep64_*.json"))


def test_mixed_one_process_group_per_expert_count(launches, capsys):
    args, plans = launches
    suite.main(["--mode", "mixed", "--plan"])
    preview = json.loads(capsys.readouterr().out)
    assert preview["precisions"] == ["a8w4", "a4w4", "a8w8"]
    assert preview["experts"] == [384, 448] and not plans
    output = suite.main([*args, "--mode", "mixed"])
    result = json.loads(output.read_text())
    assert [p["mode"] for p in plans] == ["mixed", "mixed"]
    assert [p["skip_build"] for p in plans] == [False, True]
    assert [r["experts"] for r in result["runs"]] == [384, 448]
    assert result["status"] == "completed" and len(result["runs"]) == 2
    row = result["runs"][0]
    row["transitions"].pop("a4w4->a8w8")
    with pytest.raises(RuntimeError, match="Incomplete"):
        suite.batch_launch.validate_mixed(row, plans[0])


def test_mixed_rank_command_uses_all_batches(launches, checkout):
    args, plans = launches
    suite.main([*args, "--mode", "mixed"])
    spec = importlib.util.spec_from_file_location("flash_node", SCRIPT.with_name("batch_node.py"))
    node = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(node)
    command = node.benchmark_command(plans[0], checkout, 0, None)
    assert command[command.index("--module") + 1] == "deep_ep_experimental.megamoe.mixed_check"
    assert "--bs-values" not in command and "--timer" not in command
    with pytest.raises(SystemExit):
        suite.main(["--mode", "mixed", "--precision", "a4w4", "--plan"])


@pytest.mark.parametrize("local", [6, 7])
@pytest.mark.parametrize("mode", ["perf", "both"])
def test_reject_changed_alignment_only_for_performance(checkout, monkeypatch, local, mode, capsys):
    path = next(checkout.rglob(f"deepseek_v4_1_flash_ep64_e{local}.json"))
    config = json.loads(path.read_text())
    config["alignment"] = dict(rows=10000, cols=10000, repeats=2)
    path.write_text(json.dumps(config))
    monkeypatch.setattr(suite.batch_launch, "main", lambda _: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError, match="alignment"):
        suite.main(["--mode", mode, "--hosts-file", "unused"])
    for other in ("accuracy", "mixed"):
        suite.main(["--mode", other, "--plan"])
        assert "alignment" not in json.loads(capsys.readouterr().out)
