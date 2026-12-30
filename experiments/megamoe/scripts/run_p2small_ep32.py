"""Run this command on each of four hosts. See the MegaMoE README for wheel setup."""

import argparse
import hashlib
from ipaddress import IPv4Address
import json
import math
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[3]
TRAIN = ROOT / "experiments/megamoe/tests/w8a8/run_training.py"
EP = 32
SEQ, HIDDEN, FFN, TOPK = 4096, 3584, 1792, 8
FORWARD_MS = 6 * SEQ * HIDDEN * FFN * (TOPK + 1) / (864 * 1e9)
STAGES = ("forward-dispatch", "forward-combine", "backward-redispatch", "backward-dispatch", "backward-combine")
OUTPUTS = {"y", "dx", "dtopk_weights", "dw1", "dw2", "shared_dw1", "shared_dw2", "counts"}


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--nodes",
        nargs=4,
        required=True,
        type=IPv4Address,
        metavar="IP",
        help="Four data-network IPv4 addresses in rank order, starting with the master",
    )
    p.add_argument("--master-port", type=int, default=29571)
    p.add_argument("--output", type=Path, required=True, help="Same fresh shared directory on all four hosts")
    p.add_argument("--perf-wheel", type=Path, help="TIMER=OFF wheel for kernel P50 and MFU")
    p.add_argument("--timer-wheel", type=Path, help="TIMER=ON wheel for separate forward/backward Perfetto traces")
    p.add_argument("--event", action="store_true", help="Also measure end-to-end Events without launch barriers")
    p.add_argument("--check", action="store_true", help="Also compare all outputs with the NPU reference")
    p.add_argument("--trace-ranks", help="e.g. 0,8,16,24 or 0-7. Default: rank 0 and near-P50 slow ranks")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--loops", type=int, default=30)
    p.add_argument("--save-gmm1-output", choices=("bf16", "mxfp8"), default="bf16", help="Routed Gate/Up")
    p.add_argument("--swiglu-limit", type=float, default=10)
    p.add_argument("--routed-scaling-factor", type=float, default=2.5)
    p.add_argument("--topk-weight-dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument(
        "--topk-weight-values",
        choices=("full", "bf16-rounded"),
        help="Default to full FP32 values, or BF16-rounded values for BF16 routing",
    )
    p.add_argument("--weight-grad-dtype", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--dry-run", action="store_true", help="Print the plan without importing torch or touching devices")
    a = p.parse_args(argv)
    if len(set(a.nodes)) != 4 or not 1024 <= a.master_port <= 65530:
        p.error("Use four distinct IPv4 addresses and a base port in 1024..65530")
    a.nodes = list(map(str, a.nodes))
    if not (a.perf_wheel or a.timer_wheel) or (a.event and not a.perf_wheel):
        p.error("Provide --perf-wheel and/or --timer-wheel; --event requires --perf-wheel")
    if a.trace_ranks:
        if not a.timer_wheel:
            p.error("--trace-ranks requires --timer-wheel")
        sys.path[:0] = [str(ROOT / "experiments/megamoe/python"), str(ROOT)]
        from deep_ep_experimental.megamoe.timer import parse_rank_list

        try:
            parse_rank_list(a.trace_ranks, EP)
        except ValueError as exc:
            p.error(str(exc))
    if a.loops < 1 or a.warmup < 0 or not math.isfinite(a.swiglu_limit) or a.swiglu_limit < 0:
        p.error("Require loops > 0, warmup >= 0 and a finite nonnegative SwiGLU limit")
    if not math.isfinite(a.routed_scaling_factor):
        p.error("Invalid routed scaling factor")
    if a.topk_weight_values is None:
        a.topk_weight_values = "full" if a.topk_weight_dtype == "fp32" else "bf16-rounded"
    if a.topk_weight_dtype == "bf16" and a.topk_weight_values != "bf16-rounded":
        p.error("BF16 routing requires BF16-rounded values")
    a.output = a.output.resolve()
    return a


def plan(a):
    common = [
        "--seq",
        str(SEQ),
        "--hidden",
        str(HIDDEN),
        "--ffn",
        str(FFN),
        "--topk",
        str(TOPK),
        "--expert-per-rank",
        "8",
        "--seed",
        "20260825",
        "--routing-mode",
        "balanced",
        "--max-recv-tokens",
        str(SEQ * TOPK),
        "--runtime-timeout",
        "300",
        "--weight-quant",
        "2d",
        "--no-save-dispatched-x",
        "--shared-expert",
        "fused",
        "--shared-backward",
        "fused",
        "--shared-precision",
        "mxfp8",
        "--save-gmm1-output",
        a.save_gmm1_output,
        "--shared-gmm1-save-type",
        "bf16",
        "--topk-weight-dtype",
        a.topk_weight_dtype,
        "--topk-weight-values",
        a.topk_weight_values,
        "--weight-grad-out",
        "--weight-grad-dtype",
        a.weight_grad_dtype,
        "--swiglu-limit",
        str(a.swiglu_limit),
        "--routed-scaling-factor",
        str(a.routed_scaling_factor),
    ]
    for stage in STAGES:
        common += ["--" + stage, "udma"]
    perf = ["--warmup", str(a.warmup), "--loops", str(a.loops)]
    check = [] if a.check else ["--skip", "precision"]
    phases = {}
    if a.perf_wheel:
        phases["kernel"] = common + perf + check + ["--kernel-benchmark", "device"]
        if a.event:
            phases["event"] = common + perf + ["--skip", "precision"]
    if a.timer_wheel:
        phases["capture"] = (
            common + check + ["--kernel-benchmark", "device", "--timer", "--warmup", "1", "--loops", "1"]
        )
    return phases


def local_node(nodes):
    text = subprocess.check_output(["ip", "-o", "-4", "addr", "show"], text=True)
    ips = {row[3].split("/")[0]: row[1].split("@")[0] for row in map(str.split, text.splitlines())}
    matches = [(i, ips[ip]) for i, ip in enumerate(nodes) if ip in ips]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one local data IP in {nodes}, found {matches}")
    return matches[0]


def metrics(rows, kind, loops):
    # Pair on the same rank and iteration before reducing across ranks.
    records = [r[kind] for r in rows]
    times = {}
    for direction in ("forward", "backward", "paired"):
        if direction == "paired" and kind == "kernel_ms":
            values = [[x + y for x, y in zip(r["forward"], r["backward"], strict=True)] for r in records]
        else:
            values = [r["complete" if direction == "paired" else direction] for r in records]
        if any(len(v) != loops or not all(math.isfinite(t) and t > 0 for t in v) for v in values):
            raise ValueError(f"Invalid {kind} {direction} samples")
        maxima = list(map(max, zip(*values, strict=True)))
        p50 = median(maxima)
        i = min(range(loops), key=lambda j: abs(maxima[j] - p50))
        slow = max(range(len(rows)), key=lambda j: values[j][i])
        scale = {"forward": 1, "backward": 2, "paired": 3}[direction]
        times[direction] = dict(
            p50_ms=p50, mfu_pct=100 * FORWARD_MS * scale / p50, near_p50_sample=i, slow_rank=rows[slow]["rank"]
        )
    return times


def validate(directory, phase, a):
    report = json.loads((directory / "report.json").read_bytes())
    expected = dict(
        topk_weight_dtype=a.topk_weight_dtype,
        topk_weight_values=a.topk_weight_values,
        save_gmm1_output=a.save_gmm1_output,
        shared_gmm1_save_type="bf16",
        swiglu_limit=a.swiglu_limit,
        weight_grad_dtype=a.weight_grad_dtype,
    )
    if any(report.get("config", {}).get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"{phase}: numerical configuration differs from launch arguments")
    rows = sorted(report["ranks"], key=lambda r: r["rank"])
    if not report["passed"] or report["ep"] != EP or [r["rank"] for r in rows] != list(range(EP)):
        raise RuntimeError(f"{phase}: incomplete or failed EP32 run")
    if phase != "event":
        verify_barriers(directory, 1 if phase == "capture" else a.warmup, 1 if phase == "capture" else a.loops)
    for row in rows:
        rank = row["rank"]
        if phase != "event" and row["kernel_alignment"] != "device":
            raise RuntimeError(f"{phase} rank {rank}: expected device entry alignment")
        if row["udma_stages"] != 31:
            raise RuntimeError(f"{phase} rank {rank}: expected UDMA mask 31")
        if a.check and phase != "event":
            exact = row["bitwise_equal"]
            dtype = "torch.float32" if a.weight_grad_dtype == "fp32" else "torch.bfloat16"
            if (
                set(exact) != OUTPUTS
                or not all(exact.values())
                or set(row["output_sha256"]) != OUTPUTS
                or row["weight_grad_dtypes"] != {k: dtype for k in OUTPUTS if "dw" in k}
            ):
                raise RuntimeError(f"{phase} rank {rank}: failed reference or dW dtype check")
        if phase == "capture":
            if not row["entry_exact"]:
                raise RuntimeError(f"rank {rank}: launch barrier changed the outputs")
            if not row["timer_exact"]:
                raise RuntimeError(f"rank {rank}: Timer changed the outputs")
            for direction in ("forward", "backward"):
                raw = directory / "timer" / f"rank_{rank}_{direction}_time.bin"
                if not raw.stat().st_size:
                    raise RuntimeError(f"Empty timer data: {raw}")
    return rows


def summarize(a, phases, config):
    summary = dict(config=config, ep=EP, udma_mask=31, peak_tflops_per_rank=864, reference_checks=0)
    hashes = None
    slow = {0}
    for phase in phases:
        rows = validate(a.output / phase, phase, a)
        if a.check and phase != "event":
            current = [r["output_sha256"] for r in rows]
            if hashes is not None and current != hashes:
                raise RuntimeError("Timer and performance wheels disagree on output hashes")
            hashes = current
            summary["reference_checks"] = EP * len(OUTPUTS)
        if phase == "capture":
            summary["timer_exact_ranks"] = EP
            summary["trace_ranks"] = a.trace_ranks or ",".join(map(str, sorted(slow)))
            continue
        summary[phase] = metrics(rows, phase + "_ms", a.loops)
        for direction, stats in summary[phase].items():
            print(
                f"{phase} {direction:8}  P50 {stats['p50_ms']:.4f} ms  MFU {stats['mfu_pct']:.2f}%"
                f"  slow rank {stats['slow_rank']}"
            )
            if phase == "kernel":
                slow.add(stats["slow_rank"])
    return summary


# Load the wheel before run_training.py adds the checkout to sys.path for tests.
WORKER = """
import os, runpy, sys
from pathlib import Path
import torch
import torch_npu
import ascend_deepep
from deep_ep_experimental.megamoe import _C as primary
if (os.environ["WORLD_SIZE"], os.environ["LOCAL_WORLD_SIZE"]) != ("32", "8"):
    raise RuntimeError("Expected 4 nodes x 8 ranks")
mode = getattr(primary, "build_mode", None)
if mode is None:
    # Historical single-extension Native wheels predate selective builds.
    _C = primary
else:
    if mode not in ("full", "train", "w8a8_train"):
        raise RuntimeError("Native EP32 requires a Native-capable wheel, e.g. w8a8_train")
    from deep_ep_experimental.megamoe._native.api import _extension
    _C = _extension()
    if _C.build_mode != mode:
        raise RuntimeError("Native EP32 and primary modules disagree on build mode")
for module in (ascend_deepep, primary, _C):
    if not Path(module.__file__).resolve().is_relative_to(Path(os.environ["P2_WHEEL_ROOT"])):
        raise RuntimeError(f"Wrong wheel: {module.__file__}")
if bool(_C.timer_enabled) != ("--timer" in sys.argv):
    raise RuntimeError("Wrong Timer setting, check the selected wheel")
if not getattr(_C, "w8a8_training_enabled", True):
    raise RuntimeError("W8A8 training is disabled in this wheel. Use full, train or w8a8_train")
if getattr(_C, "api_protocol", 0) < 16 or not hasattr(_C, "training_udma_qps"):
    raise RuntimeError("Use a matching W8A8 wheel with UDMA and shared GMM1 save support")
if torch.npu.device_count() != 8:
    raise RuntimeError("Expected 8 visible NPUs on this host")
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def install(wheel, dest):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-index",
            "--no-compile",
            "--target",
            str(dest),
            str(wheel.resolve()),
        ],
        cwd=dest.parent,
        check=True,
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(dest), env.get("PYTHONPATH"))))
    libs = [dest / "deep_ep_experimental/megamoe", dest / "ascend_deepep/.libs", dest / "ascend_deepep"]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [*map(str, libs), env.get("LD_LIBRARY_PATH")]))
    env["P2_WHEEL_ROOT"] = str(dest)
    return env


def rendezvous(root, node, config):
    # A unique per-node reservation prevents stale reports from being reused.
    out = root / f"node-{node}"
    out.mkdir(parents=True, exist_ok=False)
    tmp = out / "config.tmp"
    tmp.write_text(json.dumps(config, indent=2) + "\n")
    tmp.rename(out / "config.json")
    pending = set(range(4))
    deadline = time.monotonic() + 300
    while pending:
        for peer in sorted(pending):
            path = root / f"node-{peer}/config.json"
            if path.is_file():
                if json.loads(path.read_bytes()) != config:
                    raise RuntimeError(f"Different wheel, checkout or arguments on node {peer}: {path}")
                pending.remove(peer)
        if pending:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Missing nodes {sorted(pending)}. Check launches and shared directory {root}")
            time.sleep(1)
    return out


def verify_barriers(directory, warmup, loops):
    # Check archived raw traces independently of the worker summaries.
    from experiments.megamoe.tests.training_kernel_benchmark import extract_intervals

    names = {"forward": "mega_moe_w8a8_training_forward", "backward": "mega_moe_w8a8_backward"}
    for rank in range(EP):
        path = directory / f"rank_{rank}_profiler.json"
        try:
            extract_intervals(json.loads(path.read_bytes()), names, warmup, loops, "device")
        except ValueError as exc:
            raise RuntimeError(f"{directory.name} rank {rank}: {exc}") from exc


def launch(a, phase, args, node, iface, out, worker, env):
    port = a.master_port + {"kernel": 0, "event": 2, "capture": 4}[phase]
    directory = a.output / phase
    env = dict(
        env,
        HCCL_IF_IP=a.nodes[node],
        GLOO_SOCKET_IFNAME=iface,
        PYTHONUNBUFFERED="1",
        DEEPEP_SHMEM_ENDPOINT=f"tcp://{a.nodes[0]}:{port + 1}",
        DEEPEP_MEGAMOE_W8A8_UDMA_TUNING="1",
        DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE="1",
        DEEPEP_MEGAMOE_LAUNCH_BARRIER="0",
    )
    env.pop("HCCL_SOCKET_IFNAME", None)
    env.setdefault("HCCL_CONNECT_TIMEOUT", "3600")
    env.setdefault("TORCH_GLOO_LAZY_INIT", "1")
    env.setdefault("SHMEM_UDMA_CONNECT_TIMEOUT_MS", "3600000")
    env.setdefault("OMP_NUM_THREADS", "1")
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=4",
        "--nproc-per-node=8",
        f"--node-rank={node}",
        f"--master-addr={a.nodes[0]}",
        f"--master-port={port}",
        "--max-restarts=0",
        str(worker),
        str(TRAIN),
        *args,
        "--output",
        str(directory),
    ]
    log = out / f"{phase}.log"
    print(f"node {node} {iface} {phase} -> {log}", flush=True)
    with log.open("w") as stream:
        print(shlex.join(cmd), file=stream, flush=True)
        subprocess.run(cmd, cwd=worker.parent, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    a = arguments()
    phases = plan(a)
    if a.dry_run:
        print(json.dumps(dict(nodes=a.nodes, phases=phases, output=str(a.output)), indent=2))
        return
    node, iface = local_node(a.nodes)
    sys.path.insert(0, str(ROOT))
    wheels = {k: path for k, path in (("perf", a.perf_wheel), ("timer", a.timer_wheel)) if path}
    config = dict(
        nodes=a.nodes,
        port=a.master_port,
        phases=phases,
        trace_ranks=a.trace_ranks,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        wheel_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in wheels.items()},
    )
    out = rendezvous(a.output, node, config)
    with tempfile.TemporaryDirectory(prefix="p2small-ep32-") as temp:
        worker = Path(temp).resolve() / "worker.py"
        worker.write_text(WORKER)
        envs = {key: install(path, worker.parent / key) for key, path in wheels.items()}
        for phase, args in phases.items():
            launch(a, phase, args, node, iface, out, worker, envs["timer" if phase == "capture" else "perf"])
        if node == 0:
            summary = summarize(a, phases, config)
            if "capture" in phases:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "deep_ep_experimental.megamoe.timer.bf16",
                        str(a.output / "capture/timer"),
                        "--ranks",
                        summary["trace_ranks"],
                        "--include-wait",
                        "--output-dir",
                        str(a.output / "perfetto"),
                    ],
                    env=envs["timer"],
                    cwd=temp,
                    check=True,
                )
            path = a.output / "summary.json"
            path.write_text(json.dumps(summary, indent=2) + "\n")
            print(f"EP32 P2 Small results: {path}")


if __name__ == "__main__":
    main()
