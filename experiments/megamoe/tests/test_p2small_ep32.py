"""Offline coverage of the four-host launcher and its statistics."""

import json
import sys
from types import SimpleNamespace

import pytest

from experiments.megamoe.scripts import run_p2small_ep32 as launch
from experiments.megamoe.tests.w8a8 import run_training


NODES = ["10.0.0.4", "10.0.0.2", "10.0.0.1", "10.0.0.3"]


def options(tmp_path, *extra):
    return launch.arguments(
        ["--nodes", *NODES, "--output", str(tmp_path), "--perf-wheel", "perf.whl", "--timer-wheel", "timer.whl", *extra]
    )


@pytest.mark.parametrize("capability", [None, True, False])
def test_worker_checks_w8a8_before_device_access(tmp_path, monkeypatch, capability):
    extension = SimpleNamespace(
        __file__=tmp_path / "_C.so", timer_enabled=False, api_protocol=16, training_udma_qps=True
    )
    if capability is not None:
        extension.w8a8_training_enabled = capability
    monkeypatch.setenv("P2_WHEEL_ROOT", str(tmp_path))
    monkeypatch.setenv("WORLD_SIZE", "32")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setattr(sys, "argv", ["worker", "run_training.py"])
    monkeypatch.setitem(sys.modules, "ascend_deepep", SimpleNamespace(__file__=tmp_path / "ascend_deepep.py"))
    monkeypatch.setitem(sys.modules, "deep_ep_experimental.megamoe", SimpleNamespace(_C=extension))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=SimpleNamespace(device_count=lambda: 0)))
    error = "W8A8 training is disabled" if capability is False else "Expected 8 visible NPUs"
    with pytest.raises(RuntimeError, match=error):
        exec(launch.WORKER, {})
    extension.build_mode = "bf16_train"
    with pytest.raises(RuntimeError, match="W8A8 training|Native EP32"):
        exec(launch.WORKER, {})


def test_plan_uses_real_training_parser(monkeypatch, tmp_path):
    phases = launch.plan(options(tmp_path, "--check", "--event", "--trace-ranks", "0,8,16,24"))
    assert list(phases) == ["kernel", "event", "capture"]
    for phase, args in phases.items():
        monkeypatch.setattr(sys, "argv", ["run_training.py", *args, "--output", str(tmp_path)])
        config = run_training.arguments()
        assert (config.seq, config.hidden, config.ffn, config.topk, config.expert_per_rank) == (4096, 3584, 1792, 8, 8)
        assert (config.topk_weight_dtype, config.topk_weight_values) == ("fp32", "full")
        assert config.save_gmm1_output == config.shared_gmm1_save_type == "bf16"
        assert config.shared_expert == config.shared_backward == "fused"
        assert config.weight_grad_dtype == "fp32" and config.weight_grad_out and not config.save_dispatched_x
        assert config.swiglu_limit == 10 and config.routed_scaling_factor == 2.5
        assert all(getattr(config, stage.replace("-", "_")) == "udma" for stage in launch.STAGES)
        assert config.kernel_benchmark == (None if phase == "event" else "device")
        assert config.timer == (phase == "capture")
        assert config.skip == ("precision" if phase == "event" else None)


def test_route_precision_override(tmp_path):
    legacy = options(tmp_path, "--topk-weight-dtype", "bf16")
    for argv in launch.plan(legacy).values():
        assert argv[argv.index("--topk-weight-dtype") + 1] == "bf16"
        assert argv[argv.index("--topk-weight-values") + 1] == "bf16-rounded"
    with pytest.raises(SystemExit):
        options(tmp_path, "--topk-weight-dtype", "bf16", "--topk-weight-values", "full")


def test_topology_and_ports(tmp_path, monkeypatch):
    a = options(tmp_path, "--event", "--save-gmm1-output", "mxfp8", "--swiglu-limit", "0")
    monkeypatch.setattr(launch.subprocess, "check_output", lambda *args, **kw: "2: eth2@if0 inet 10.0.0.1/24")
    node, iface = launch.local_node(a.nodes)
    assert (node, iface) == (2, "eth2")
    for i, (phase, args) in enumerate(launch.plan(a).items()):

        def probe(cmd, env, **kw):
            assert "--node-rank=2" in cmd and "--nnodes=4" in cmd
            assert f"--master-port={29571 + 2 * i}" in cmd
            assert env["DEEPEP_SHMEM_ENDPOINT"] == f"tcp://10.0.0.4:{29572 + 2 * i}"
            assert env["DEEPEP_MEGAMOE_LAUNCH_BARRIER"] == "0"
            assert env["HCCL_IF_IP"] == a.nodes[2] and env["GLOO_SOCKET_IFNAME"] == iface
            assert cmd[cmd.index("--save-gmm1-output") + 1] == "mxfp8"
            assert float(cmd[cmd.index("--swiglu-limit") + 1]) == 0

        monkeypatch.setattr(launch.subprocess, "run", probe)
        launch.launch(a, phase, args, node, iface, tmp_path, tmp_path / "worker.py", {})


def test_same_rank_pairing_and_event_boundaries():
    rows = [
        {"rank": 0, "kernel_ms": {"forward": [3, 2], "backward": [1, 2]}},
        {"rank": 1, "kernel_ms": {"forward": [1, 1], "backward": [4, 2]}},
    ]
    for row in rows:
        row["event_ms"] = dict(row["kernel_ms"], complete=[6, 7])
    stats = launch.metrics(rows, "kernel_ms", 2)
    assert stats["paired"]["p50_ms"] == 4.5
    assert stats["paired"]["mfu_pct"] == pytest.approx(100 * 4.932501504 / 4.5)
    assert launch.metrics(rows, "event_ms", 2)["paired"]["p50_ms"] == 6.5
    with pytest.raises(ValueError):
        launch.metrics(rows, "kernel_ms", 3)


def test_replay_32_ranks_and_reject_bad_reports(tmp_path):
    a = options(tmp_path, "--check", "--warmup", "0", "--loops", "1")
    phases = launch.plan(a)
    for phase in phases:
        path = tmp_path / phase
        (path / "timer").mkdir(parents=True)
        rows = []
        for rank in range(32):
            row = dict(
                rank=rank,
                udma_stages=31,
                timer_exact=True,
                entry_exact=True,
                kernel_alignment="device",
                kernel_ms={"forward": [2], "backward": [4.1 if rank == 9 else 4]},
                bitwise_equal=dict.fromkeys(launch.OUTPUTS, True),
                output_sha256=dict.fromkeys(launch.OUTPUTS, "aa"),
                weight_grad_dtypes={k: "torch.float32" for k in launch.OUTPUTS if "dw" in k},
            )
            rows.append(row)
            events = []
            for _ in range(2 if phase == "capture" else 1):
                for direction, name in (
                    ("forward", "mega_moe_w8a8_training_forward"),
                    ("backward", "mega_moe_w8a8_backward"),
                ):
                    (path / "timer" / f"rank_{rank}_{direction}_time.bin").write_bytes(b"data")
                    for kernel, duration in (
                        ("barrier_on_stream_kernel", 5),
                        (name, row["kernel_ms"][direction][0] * 1000),
                    ):
                        events.append(
                            dict(ph="X", args={"Task Type": "KERNEL"}, name=kernel, ts=len(events) * 5000, dur=duration)
                        )
            (path / f"rank_{rank}_profiler.json").write_text(json.dumps(events))
        report = dict(
            passed=True,
            ep=32,
            ranks=rows[::-1],
            config=dict(
                topk_weight_dtype="fp32",
                topk_weight_values="full",
                save_gmm1_output="bf16",
                shared_gmm1_save_type="bf16",
                swiglu_limit=10,
                weight_grad_dtype="fp32",
            ),
        )
        (path / "report.json").write_text(json.dumps(report))
    summary = launch.summarize(a, phases, {})
    assert summary["trace_ranks"] == "0,9" and summary["reference_checks"] == 256
    assert summary["kernel"]["paired"]["p50_ms"] == 6.1
    rows[1]["entry_exact"] = False
    (path / "report.json").write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match="launch barrier changed"):
        launch.summarize(a, phases, {})
    rows[1]["entry_exact"] = True
    rows[1]["output_sha256"]["dw1"] = "bb"
    (path / "report.json").write_text(json.dumps(report))
    with pytest.raises(RuntimeError, match="output hashes"):
        launch.summarize(a, phases, {})
    (path / "rank_4_profiler.json").write_text(json.dumps(events[1:]))
    with pytest.raises(RuntimeError, match="rank 4.*device barrier"):
        launch.summarize(a, phases, {})
