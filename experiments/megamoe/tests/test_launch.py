# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Validate launch plans and build subprocess environments without SSH or devices."""

import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "experiments/megamoe/scripts"
spec = importlib.util.spec_from_file_location("megamoe_batch_launch", SCRIPTS / "batch_launch.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


@pytest.fixture
def configuration(tmp_path, monkeypatch):
    for key in ("SHARED_CODE", "BS_VALUES", "MASTER_PORT", "SHMEM_PORT", "SSH_PORT", "SSH_AUTH", "REMOTE_USER"):
        monkeypatch.delenv(key, raising=False)
    for key, value in {
        "CONDA_BASE": "/opt/conda",
        "CONDA_ENV": "test env",
        "ASCEND_ENV": "/opt/cann/set_env.sh",
    }.items():
        monkeypatch.setenv(key, value)
    hosts = [f"192.0.2.{i}" for i in range(1, 5)]
    path = tmp_path / "hosts.json"
    path.write_text(json.dumps({"hosts": hosts, "master": hosts[2]}))
    return ["--hosts-file", str(path), "--ep-size", "32"]


def test_explicit_plan_preserves_rank_order_and_has_no_side_effects(configuration, monkeypatch, capsys):
    with monkeypatch.context() as guard:
        guard.setattr(launcher.subprocess, "Popen", lambda *a, **kw: pytest.fail("SSH during plan"))
        guard.setattr(Path, "mkdir", lambda *a, **kw: pytest.fail("write during plan"))
        launcher.main([*configuration, "--plan"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["hosts"] == ["192.0.2.3", "192.0.2.1", "192.0.2.2", "192.0.2.4"]
    assert plan["root"] == str(ROOT)
    script = launcher.remote_script(plan, Path("/tmp/run"), 0, "prepare")
    assert "experiments/megamoe/scripts/batch_node.py" in script
    assert "conda activate 'test env'" in script
    assert subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True).returncode == 0


@pytest.mark.parametrize(
    "hosts", [["192.0.2.1"] * 4, ["192.0.2.1"], ["invalid", "192.0.2.2", "192.0.2.3", "192.0.2.4"]]
)
def test_invalid_hosts_fail_before_launch(hosts):
    with pytest.raises(ValueError):
        launcher.select_hosts({"hosts": hosts}, 32)


def test_missing_environment_is_explicit(configuration, monkeypatch):
    monkeypatch.delenv("ASCEND_ENV")
    with pytest.raises(ValueError, match="ASCEND_ENV"):
        launcher.make_plan(launcher.parse_args(configuration))


def test_master_override_and_default(configuration):
    hosts = [f"192.0.2.{i}" for i in range(1, 5)]
    assert launcher.select_hosts({"hosts": hosts}, 32) == hosts
    plan = launcher.make_plan(launcher.parse_args([*configuration, "--master-ip", hosts[-1]]))
    assert plan["hosts"][0] == hosts[-1]
    with pytest.raises(ValueError, match="Master"):
        launcher.select_hosts({"hosts": hosts}, 32, "192.0.2.99")


@pytest.mark.parametrize("entry", ["build.py", "batch_node.py", "batch_launch.py"])
def test_relocated_entrypoints_work_in_isolated_python(entry):
    result = subprocess.run([sys.executable, "-I", str(SCRIPTS / entry), "--help"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


@pytest.mark.parametrize("world", [4, 8, 16, 32, 64, 128])
def test_worker_ranks_follow_launch_plan(configuration, tmp_path, monkeypatch, world):
    spec = importlib.util.spec_from_file_location("megamoe_batch_node", SCRIPTS / "batch_node.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    monkeypatch.setenv("CONDA_BASE", str(tmp_path))
    monkeypatch.setenv("ASCEND_ENV", str(tmp_path / "set_env.sh"))
    local = min(8, world)
    hosts = [f"192.0.2.{i + 1}" for i in range(world // local)]
    Path(configuration[1]).write_text(json.dumps({"hosts": hosts}))
    plan = launcher.make_plan(launcher.parse_args([*configuration[:3], str(world)]))
    rank = len(hosts) - 1
    command = worker.benchmark_command(plan, tmp_path, rank, 32)
    golden = worker.golden_command(plan, tmp_path, rank, 32)
    assert int(command[command.index("--nproc-per-node") + 1]) == local
    assert command[command.index("--timer-ranks") + 1] == f"0-{local - 1}"
    assert int(golden[golden.index("--ep-size") + 1]) == world
    assert golden[golden.index("--ranks") + 1] == f"{world - local}-{world - 1}"
    assert command[command.index("--bs-values") + 1] == "32"
    assert command[command.index("--capacity") + 1] == str(plan["capacity"])
    assert golden[golden.index("--capacity") + 1] == str(plan["capacity"])
    for flag in ("--route-weight-before-quant", "--no-route-weight-before-quant"):
        assert flag not in command and flag not in golden
        override = launcher.make_plan(launcher.parse_args([*configuration[:3], str(world), flag]))
        assert flag in worker.benchmark_command(override, tmp_path, rank, 32)
        assert flag in worker.golden_command(override, tmp_path, rank, 32)
    required = launcher.make_plan(launcher.parse_args([*configuration[:3], str(world), "--require-ll"]))
    assert "--require-ll" in worker.benchmark_command(required, tmp_path, rank, 32)
    for flag in ("--variable-token-counts", "--no-variable-token-counts"):
        assert flag not in command
        override = launcher.make_plan(launcher.parse_args([*configuration[:3], str(world), flag]))
        assert flag in worker.benchmark_command(override, tmp_path, rank, 32)
        assert flag not in worker.golden_command(override, tmp_path, rank, 32)
    sized = launcher.make_plan(launcher.parse_args([*configuration[:3], str(world), "--capacity", "8192"]))
    assert plan["capacity"] == max(plan["config"]["bs_values"])
    assert sized["capacity"] == 8192
    sized_command = worker.benchmark_command(sized, tmp_path, rank, 32)
    sized_golden = worker.golden_command(sized, tmp_path, rank, 32)
    assert sized_command[sized_command.index("--capacity") + 1] == "8192"
    assert sized_golden[sized_golden.index("--capacity") + 1] == "8192"
    with pytest.raises(ValueError, match="capacity"):
        launcher.make_plan(launcher.parse_args([*configuration[:3], str(world), "--capacity", "32"]))


@pytest.mark.parametrize("world,expected", [(4, 0), (8, 0), (16, 16), (24, 24), (32, 32), (64, 32)])
def test_ctp_rows_follow_available_sender_queues(world, expected):
    import numpy as np
    from deep_ep_experimental.megamoe.benchmark import expected_ctp_rows

    # A full 32-row stripe activates every sender once. At EP16 and EP24,
    # only the available remote queues transmit via CTP, the rest use MTE.
    counts = np.zeros((world, 1), dtype=np.int64)
    counts[-8:] = 4
    assert expected_ctp_rows(counts, rank=0) == expected


@pytest.mark.parametrize("world,experts,topk,expected,expected28", [(16, 352, 8, 2045, 2208), (24, 384, 6, 3074, 3352)])
def test_partial_ctp_planes_follow_multi_panel_order(world, experts, topk, expected, expected28):
    import numpy as np
    from deep_ep_experimental.megamoe.benchmark import expected_ctp_rows

    # Balanced BS1024 at rank zero. The second panel starts at row 192.
    # Inverting the coprime permutation gives multipliers 171 (373 rows)
    # and 253 (372) on EP16, and 113 (384) on EP24.
    routes = np.arange(world * 1024 * topk).reshape(world, -1)
    local = experts // world
    counts = np.array([np.bincount(r[r % world == 0] // world % local, minlength=local) for r in routes])
    assert expected_ctp_rows(counts, 0) == expected
    assert expected_ctp_rows(counts, 0, 28) == expected28


@pytest.mark.parametrize("world", [4, 8, 16, 32, 64])
@pytest.mark.parametrize("mode", ["a8w4", "a4w4"])
def test_benchmark_only_provisions_hccl_for_capable_cross_host_w4(monkeypatch, world, mode):
    from types import SimpleNamespace
    from deep_ep_experimental.megamoe import api, backend, benchmark

    monkeypatch.setattr(api, "_extension", lambda: SimpleNamespace(ll_device_supported=lambda: True))
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: True)
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "auto")
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    policy = dict(
        model=dict(hidden=2560, intermediate_hidden=640, num_topk=10, num_experts=512, num_shared_experts=1),
        routed_mode=mode,
        activation="swiglu",
        activation_clamp=10.0,
        route_weight_before_quant=True,
    )

    def needs_hccl(**changes):
        return benchmark._needs_hccl({**policy, **changes}, world, min(8, world), 1024)

    assert needs_hccl() == (world > 8)
    assert needs_hccl(route_weight_before_quant=False) == (world > 8)
    assert needs_hccl(activation_clamp=None) == (world > 8)
    assert not benchmark._needs_hccl(policy, world, min(8, world), 4096)
    assert not needs_hccl(activation="swiglu_soft_clamp")
    assert not needs_hccl(rms_eps=1e-6)
    monkeypatch.setattr(api, "_extension", lambda: SimpleNamespace(ll_device_supported=lambda: False))
    assert not needs_hccl()


def test_build_isolates_git_libraries_and_preserves_framework_environment(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("megamoe_build", SCRIPTS / "build.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    lock = json.loads((ROOT / "dependencies.lock.json").read_text())
    (tmp_path / "dependencies.lock.json").write_text(json.dumps(lock))
    for name in ("SHMEM_ROOT", "CATLASS_ROOT"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "DEEPEP_NPU_ARCH": lock["target"],
        "DEEPEP_BUILD_MEGAMOE": "ON",
        "DEEPEP_MEGAMOE_TIMER": "ON",
        "LD_LIBRARY_PATH": "/opt/conda/lib:/opt/cann/lib64",
        "LD_PRELOAD": "/opt/conda/lib/libstdc++.so.6",
        "HTTPS_PROXY": "http://proxy.example:8080",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(builder.platform, "system", lambda: "Linux")
    monkeypatch.setattr(builder.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(builder, "cann_version", lambda version: None)
    original_environment = dict(os.environ)
    clones, queries, framework_checks = [], [], []

    class DependenciesPrepared(Exception):
        pass

    def check_environment(command, env):
        assert env["HTTPS_PROXY"] == original_environment["HTTPS_PROXY"]
        if command[0] == "git":
            assert "LD_LIBRARY_PATH" not in env
            assert "LD_PRELOAD" not in env
        else:
            for name in ("LD_LIBRARY_PATH", "LD_PRELOAD"):
                assert env[name] == original_environment[name]

    def run(command, *, cwd, env, check):
        check_environment(command, env)
        assert check
        if command[0] == "git":
            assert command[1:6] == ["submodule", "update", "--init", "--recursive", "--"]
            clones.append(command[-1])
        elif command[1:4] == ["-m", "pip", "install"]:
            # Stop before package installation or compilation; only dependency preparation is exercised.
            raise DependenciesPrepared
        else:
            assert command[:2] == [sys.executable, "-c"]
            framework_checks.append(command)

    def check_output(command, *, env, text):
        check_environment(command, env)
        assert command[:2] == ["git", "-C"] and text
        queries.append(command)
        if command[3:] == ["rev-parse", "HEAD"]:
            return (
                lock["shmem"]["revision"] if Path(command[2]).name == "shmem" else lock["megamoe"]["catlass_revision"]
            )
        assert command[3:] == ["status", "--porcelain", "--untracked-files=normal"]
        return ""

    monkeypatch.setattr(builder.subprocess, "run", run)
    monkeypatch.setattr(builder.subprocess, "check_output", check_output)
    with pytest.raises(DependenciesPrepared):
        builder.build(tmp_path)
    assert clones == ["third-party/shmem", "third-party/catlass"]
    assert len(queries) == 4
    assert len(framework_checks) == 1
    assert dict(os.environ) == original_environment


@pytest.mark.parametrize("git_exit", [0, 7])
def test_shmem_nested_git_preserves_compiler_environment_and_cleans_up(tmp_path, monkeypatch, git_exit):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("shmem_build", ROOT / "scripts/build_shmem.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    lock = json.loads((ROOT / "dependencies.lock.json").read_text())
    (tmp_path / "dependencies.lock.json").write_text(json.dumps(lock))
    source = tmp_path / "third-party/shmem"
    (source / "scripts").mkdir(parents=True)
    (source / ".git").touch()
    tools = tmp_path / "tools with spaces"
    tools.mkdir()
    q = shlex.quote
    probe = (
        "import json, os, pathlib, sys; "
        "pathlib.Path(sys.argv[1]).write_text(json.dumps(dict(env=dict(os.environ), args=sys.argv[2:])))"
    )
    git = tools / "git"
    git.write_text(
        '#!/bin/sh\nif [ "$1" = "-C" ]; then\n'
        '  if [ "$3" = "rev-parse" ]; then\n'
        f'    if [ "$4" = "HEAD" ]; then echo {q(lock["shmem"]["revision"])}; else echo {q(str(source))}; fi\n'
        "  fi\n  exit 0\nfi\n"
        f'{q(sys.executable)} -c {q(probe)} git-env.json "$@"\nexit {git_exit}\n'
    )
    git.chmod(0o700)
    (source / "scripts/build.sh").write_text(
        'git clone --branch v3.11.3 --depth 1 https://example.invalid/json.git "json target"\n'
        f"{q(sys.executable)} -c {q(probe)} compiler-env.json\n"
    )
    for name, value in {
        "PATH": str(tools) + os.pathsep + os.defpath,
        "LD_LIBRARY_PATH": "/fixture/conda/lib:/fixture/cann/lib64",
        "LD_PRELOAD": "libm.so.6",
        "https_proxy": "http://proxy.example:8080",
        "CMAKE_BUILD_PARALLEL_LEVEL": "2",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(builder, "cann_version", lambda expected: {"Version": expected})
    monkeypatch.setattr(builder.platform, "system", lambda: "Linux")
    recorded = []

    def record(sdk, revision, **kwargs):
        recorded.append((sdk, revision))
        return sdk / "deepep-sdk.json"

    monkeypatch.setattr(builder, "record", record)
    original_environment = dict(os.environ)
    if git_exit:
        with pytest.raises(subprocess.CalledProcessError) as error:
            builder.prepare(tmp_path)
        assert error.value.returncode == git_exit
        assert not recorded
        assert not (source / "compiler-env.json").exists()
    else:
        builder.prepare(tmp_path)
        assert recorded == [(source / "install/shmem", lock["shmem"]["revision"])]
        compiler_env = json.loads((source / "compiler-env.json").read_text())["env"]
        for name in ("LD_LIBRARY_PATH", "LD_PRELOAD", "https_proxy", "CMAKE_BUILD_PARALLEL_LEVEL"):
            assert compiler_env[name] == original_environment[name]
    report = json.loads((source / "git-env.json").read_text())
    git_env = report["env"]
    assert "LD_LIBRARY_PATH" not in git_env and "LD_PRELOAD" not in git_env
    assert git_env["https_proxy"] == original_environment["https_proxy"]
    assert report["args"] == [
        "clone",
        "--branch",
        "v3.11.3",
        "--depth",
        "1",
        "https://example.invalid/json.git",
        "json target",
    ]
    assert not Path(git_env["PATH"].split(os.pathsep)[0]).exists()
    assert dict(os.environ) == original_environment


@pytest.mark.parametrize("local_experts", [6, 7])
@pytest.mark.parametrize("mode", ["accuracy", "perf"])
def test_flash_ep64_plan(configuration, monkeypatch, tmp_path, local_experts, mode):
    from deep_ep_experimental.megamoe.benchmark import load_config

    monkeypatch.setenv("ASCEND_ENV", str(tmp_path / "set_env.sh"))
    monkeypatch.setenv("CONDA_BASE", str(tmp_path))
    hosts = [f"192.0.2.{i}" for i in range(1, 9)]
    Path(configuration[1]).write_text(json.dumps({"hosts": hosts}), encoding="utf-8")
    name = f"deepseek_v4_1_flash_ep64_e{local_experts}"
    args = [*configuration[:2], "--ep-size", "64", "--config", name, "--mode", mode]
    if mode == "perf":
        args.append("--measure-timer")
    plan = launcher.make_plan(launcher.parse_args(args))
    config = load_config(name)
    assert plan["hosts"] == hosts
    assert (
        plan["config"]["model"]
        == config["model"]
        == dict(
            hidden=5120,
            intermediate_hidden=2304,
            num_experts=64 * local_experts,
            num_topk=6,
            num_shared_experts=1,
        )
    )
    assert config["shared_weight_bits"] == 8
    assert plan["config"]["bs_values"] == config["bs_values"] == [32, 64, 128, 256, 512, 1024]
    assert plan["routing"] == "balanced" and plan["input"] == "fp8"
    assert plan["measure_timer"] == (mode == "perf")


def test_paired_timer_rejects_accuracy(configuration):
    args = launcher.parse_args([*configuration, "--mode", "accuracy", "--measure-timer"])
    with pytest.raises(ValueError, match="requires --mode perf"):
        launcher.make_plan(args)


def test_paired_timer_summary_requires_full_ep64(tmp_path):
    from deep_ep_experimental.megamoe.performance import summarize_timer_pair

    case = tmp_path / "bs_32/rank_0/bs_32"
    case.mkdir(parents=True)
    path = case / "timer_pair.json"
    phases = [
        dict(timer=enabled, duration_us=[101.0 if enabled else 100.0] * 30) for enabled in (False, True, True, False)
    ]
    report = summarize_timer_pair([phases] * 64)
    path.write_text(json.dumps(report), encoding="utf-8")
    launcher.summarize(tmp_path, [32], 64, measure_timer=True)
    assert "timer0=100.000us timer1=101.000us" in (tmp_path / "summary.txt").read_text(encoding="utf-8")
    for invalid in [{"ranks": 63}, {"samples_per_mode": 59}, {"overhead_pct": 0.0}]:
        path.write_text(json.dumps(report | invalid), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid paired timer report"):
            launcher.summarize(tmp_path, [32], 64, measure_timer=True)
