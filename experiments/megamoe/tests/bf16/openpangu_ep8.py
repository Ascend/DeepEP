"""Compare fixed homes and online MoonEP+ on frozen OpenPangu EP8 routes.

Launch with torchrun and an independent DEEPEP_SHMEM_ENDPOINT. The input npz
contains logical_ids, physical_ids, source_counts, copies, quota and execution_counts.
Each invocation owns one output directory; gate precedes profiling.
"""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time

from ep8_shape import OPENPANGU

import numpy as np
import torch
import torch.distributed as dist


@contextmanager
def measure_plan_frontend(buf, arm, diagnostics, timed):
    """Measure admission + online plan in a separate synchronized pass."""
    from unittest.mock import patch
    import deep_ep_experimental.megamoe.balancing as balancing

    started = None

    def begin():
        nonlocal started
        torch.npu.synchronize()
        started = time.perf_counter()

    method = "_rank_plan" if arm in ("rank", "proportional") else "_plan"
    measured = timed("online_plan", getattr(buf, method))

    def finish(*a, **kw):
        result = measured(*a, **kw)
        diagnostics.setdefault("plan_with_admission", []).append((time.perf_counter() - started) * 1000)
        return result

    with ExitStack() as stack:
        if arm in ("rank", "proportional"):
            validate = buf._validate_inputs

            def admission(*a, **kw):
                begin()
                return validate(*a, **kw)

            stack.enter_context(patch.object(buf, "_validate_inputs", admission))
        else:
            check = balancing.collective_check

            def admission(group, stage, *a, **kw):
                if stage == "balanced call":
                    begin()
                return check(group, stage, *a, **kw)

            stack.enter_context(patch.object(balancing, "collective_check", admission))
        stack.enter_context(patch.object(buf, method, finish))
        yield


def fingerprint(tensor):
    return hashlib.sha256(memoryview(tensor.contiguous().view(torch.uint8).numpy())).hexdigest()


def redispatch(x, p, ids, slots, capacity, hccl):
    """Rebuild expert-major, source-major, stable source-token rows on the caller stream."""
    ranks = dist.get_world_size(hccl)
    flat = ids.flatten().long()
    order = torch.argsort(flat, stable=True)
    slots_sorted = flat[order].to(torch.int32)
    send = torch.bincount(flat // slots, minlength=ranks).int()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=hccl)
    send_sizes, recv_sizes = send.cpu().tolist(), recv.cpu().tolist()
    n = sum(recv_sizes)
    if n > capacity:
        raise ValueError("insufficient redispatch capacity")

    def exchange(data):
        received = data.new_empty((n, *data.shape[1:]))
        dist.all_to_all_single(received, data.contiguous(), recv_sizes, send_sizes, group=hccl)
        return received

    local = exchange(slots_sorted) % slots
    permutation = torch.argsort(local, stable=True)
    received_x = exchange(x[order // ids.shape[1]])
    received_p = exchange(p.flatten()[order])

    def align(size):
        return ((size + 511) // 512) * 512

    offset = align(capacity * x.shape[1] * x.element_size())
    packed = torch.empty(offset + align(capacity * p.element_size()), device=x.device, dtype=torch.uint8)
    packed[: n * x.shape[1] * x.element_size()].view(x.dtype).reshape(n, x.shape[1]).copy_(received_x[permutation])
    packed[offset : offset + n * p.element_size()].view(p.dtype).copy_(received_p[permutation])
    return packed


def error_metrics(expected, actual):
    # Bound temporary FP32 memory when comparing owner weights.
    delta2, norm2, maximum = 0.0, 0.0, 0.0
    for a, b in zip(expected.reshape(-1).split(1 << 20), actual.reshape(-1).split(1 << 20)):
        delta = a.float() - b.float()
        if not torch.isfinite(delta).all():
            raise ValueError("nonfinite output")
        delta2 += delta.square().sum(dtype=torch.float64).item()
        norm2 += a.float().square().sum(dtype=torch.float64).item()
        maximum = max(maximum, delta.abs().max().item())
    rms = (delta2 / expected.numel()) ** 0.5
    scale = (norm2 / expected.numel()) ** 0.5
    return dict(
        rrmse=rms / max(scale, 1e-12),
        scaled_max=maximum / max(scale, 1e-12),
        passed=rms <= 0.03 * scale + 1e-7 and maximum <= 0.25 * scale + 1e-6,
    )


def run(args, diagnostic=None):
    import torch_npu  # noqa: F401 - register NPU and HCCL
    from deep_ep_experimental.megamoe import BalancedBF16Buffer, SymmBuffer, balanced_bf16_mega_moe, bf16_mega_moe
    from deep_ep_experimental.megamoe.api import _extension
    from deep_ep_experimental.megamoe.balancing import remap_routes_device

    rank = int(os.environ["RANK"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    _C = _extension()
    timeout = timedelta(seconds=150)
    dist.init_process_group("gloo", timeout=timeout)
    if dist.get_world_size() != 8 or _C.bf16_forward_schedule != 0:
        raise ValueError("requires EP8 and unified interleaved BF16 forward schedule 0")
    hccl = dist.new_group(backend="hccl", timeout=timeout)
    route = np.load(args.routes)
    xids = torch.from_numpy(route["logical_ids"][rank])
    m, k = xids.shape
    assert (m, k) == (OPENPANGU.seq, OPENPANGU.topk)
    h, f, home = OPENPANGU.hidden, OPENPANGU.ffn, OPENPANGU.home
    gen = torch.Generator().manual_seed(20260825 + rank)

    def random(*shape, scale=1):
        return (torch.randn(*shape, generator=gen) * scale).bfloat16()

    weights = (random(home, 2 * f, h, scale=h**-0.5), random(home, h, f, scale=f**-0.5))
    p = torch.rand(m, k, generator=gen)
    data = [random(m, h), (p / p.sum(1, keepdim=True)).bfloat16(), *weights, random(m, h)]
    hashes = {key: fingerprint(value) for key, value in zip(("x", "p", "w1", "w2", "dy", "ids"), [*data, xids])}
    x, p, w1, w2, dy = [value.npu() for value in data]
    leaves = (x, p, w1, w2)
    for value in leaves:
        value.requires_grad_(True)
    ids = xids.npu()
    args.out.mkdir(parents=True, exist_ok=True)
    expected = {}
    for arm in (
        getattr(args, "gate_arms", ("off", "on"))
        if args.phase == "gate"
        else (getattr(args, "arms", None) or [args.arm])
    ):
        on = arm != "off"
        slots = home * (2 if on else 1)
        common = dict(
            num_experts=home * OPENPANGU.ep,
            num_max_tokens_per_rank=m,
            num_topk=k,
            hidden=h,
            intermediate_hidden=f,
            need_grad=True,
            gmm1_save_type="bf16",
            save_dispatched_x=False,
            max_recv_tokens=OPENPANGU.capacity,
        )
        group = dist.group.WORLD
        gradient_return = getattr(args, "gradient_return", "tile")
        buf = (
            BalancedBF16Buffer(
                group,
                **common,
                replica_slots=home,
                gradient_return=gradient_return,
                planner="moonep_rank_proportional"
                if arm == "proportional"
                else "moonep_rank"
                if arm == "rank"
                else "moonep_plus",
            )
            if on
            else SymmBuffer(group, **common, mma_type="bf16xbf16")
        )
        report = dict(
            rank=rank,
            arm=arm,
            phase=args.phase,
            gradient_return=gradient_return if on else "off",
            input_sha256=hashes,
            forward_schedule=_C.bf16_forward_schedule,
        )
        buf.x, buf.topk_idx, buf.topk_weights = x, ids, p

        def rebuild(physical_ids):
            with torch.profiler.record_function("framework_redispatch_xp"):
                return redispatch(x, p, physical_ids, slots, OPENPANGU.capacity, hccl)

        buf.dispatch_rebuilder = rebuild if on else lambda: rebuild(ids)

        def forward(verify):
            y = torch.empty_like(x, requires_grad=False)
            if on:
                balanced_bf16_mega_moe(y, w1, w2, buf, activation_clamp=10.0)
                if verify:
                    report["execution_rows"] = buf.last_counts.cpu().tolist()
                    plan = buf.last_plan
                    if arm in ("rank", "proportional"):
                        physical = plan.physical_ids.cpu().numpy()
                        plan = plan.snapshot
                    else:
                        physical = remap_routes_device(ids, plan, rank).cpu().numpy()
                    expected_quota = route["quota"]
                    expected_ids = route["physical_ids"][rank]
                    if arm == "proportional":
                        from deep_ep_experimental.megamoe.balancing_plan import (
                            _proportional_source_quota,
                            plan_from_quota,
                            remap_physical_ids,
                        )

                        expected_quota = _proportional_source_quota(route["source_counts"], expected_quota.sum(axis=0))
                        oracle = plan_from_quota(
                            route["source_counts"],
                            route["copies"],
                            expected_quota,
                            home_experts=home,
                            max_recv_tokens=OPENPANGU.capacity,
                        )
                        expected_ids = remap_physical_ids(oracle, rank, xids.numpy())
                    assert np.array_equal(physical, expected_ids)
                    assert np.array_equal(plan.source_quota, expected_quota)
                    assert np.array_equal(plan.copies, route["copies"])
                    assert np.array_equal(report["execution_rows"], route["execution_counts"][rank])
            else:
                counts = torch.zeros(home, device=x.device, dtype=torch.int32) if verify else None
                bf16_mega_moe(y, w1, w2, buf, cumulative_local_expert_recv_stats=counts, activation_clamp=10.0)
                if verify:
                    report["execution_rows"] = counts.cpu().tolist()
                    assert np.array_equal(
                        report["execution_rows"], route["source_counts"].sum(0).reshape(OPENPANGU.ep, home)[rank]
                    )
            return y

        def step(verify=False, wall=False, profile=False):
            for tensor in leaves:
                tensor.grad = None
            if wall or profile:
                torch.npu.synchronize()
                dist.barrier()
            t = time.perf_counter()
            y = forward(verify)
            if wall or profile:
                torch.npu.synchronize()
            if profile:
                dist.barrier()
            s = time.perf_counter()
            y.backward(dy)
            torch.npu.synchronize()
            stop = time.perf_counter()
            return y, [(s - t) * 1000, (stop - s) * 1000]

        from openpangu_ep8_control import control_protocol

        protocol = control_protocol("typed_all") if arm == "typed" else nullcontext()
        try:
            with protocol:
                if diagnostic is not None:
                    diagnostic(args, rank, buf, on, step, leaves, report)
                    continue
                y, _ = step(verify=True)
                if args.phase == "gate":
                    values = dict(y=y, dx=x.grad, dp=p.grad, dw1=w1.grad, dw2=w2.grad)
                    if on:
                        metrics = {}
                        for key, tensor in values.items():
                            actual = tensor.detach().cpu()
                            metrics[key] = error_metrics(expected[key], actual)
                            if key in ("dw1", "dw2"):
                                for expert in range(home):
                                    metrics[f"{key}/home{expert}"] = error_metrics(
                                        expected[key][expert], actual[expert]
                                    )
                        report["metrics"] = metrics
                    else:
                        expected = {name: t.detach().cpu() for name, t in values.items()}
                else:
                    for _ in range(3):
                        step()
                    report["wall_ms"] = [step(wall=True)[1] for _ in range(6)]
                    import torch_npu.profiler as prof

                    with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU]) as trace:
                        # Prevent an early rank from charging the tail of the previous backward
                        # to its next forward collective. Both barriers are outside the kernels.
                        for _ in range(6):
                            step(profile=True)
                    trace.export_chrome_trace(str(args.out / f"rank{rank}-{arm}.json"))
                    # Synchronizations deliberately isolate cost only in this diagnostic pass.
                    diagnostics = {}

                    def timed(name, fn):
                        def measure(*a, **kw):
                            torch.npu.synchronize()
                            start = time.perf_counter()
                            result = fn(*a, **kw)
                            torch.npu.synchronize()
                            diagnostics.setdefault(name, []).append((time.perf_counter() - start) * 1000)
                            return result

                        return measure

                    buf.dispatch_rebuilder = timed("redispatch", buf.dispatch_rebuilder)
                    if on:
                        native_balance = buf._balance

                        class MeasuredBalance:
                            def __getattr__(self, name):
                                value = getattr(native_balance, name)
                                return timed(name, value) if name in ("publish_weights", "reduce_gradients") else value

                        buf._balance = MeasuredBalance()
                    admission = measure_plan_frontend(buf, arm, diagnostics, timed) if on else nullcontext()
                    # Ranks finish exporting the previous profiler trace at different times.
                    dist.barrier()
                    with admission:
                        for _ in range(6):
                            step()
                    report["isolated_ms"] = diagnostics
        finally:
            buf.destroy()
        (args.out / f"{arm}-{rank}.json").write_text(json.dumps(report, indent=2))
        if not all(v["passed"] for v in report.get("metrics", {}).values()):
            raise ValueError(f"rank {rank} failed owner/output accuracy")
    dist.destroy_process_group(hccl)
    dist.destroy_process_group()


if __name__ == "__main__":
    config = argparse.ArgumentParser(add_help=False)
    config.add_argument("--config", choices=("openpangu", "p1_1t_ep8"), default="openpangu")
    selected, remaining = config.parse_known_args()
    if selected.config == "p1_1t_ep8":
        from p1_ep8 import main

        main(remaining)
        raise SystemExit(0)
    parser = argparse.ArgumentParser(parents=[config])
    parser.add_argument("--routes", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("gate", "performance"))
    parser.add_argument("--arm", choices=("on", "off", "typed", "rank", "proportional"), default="off")
    parser.add_argument("--arms", nargs="+", choices=("on", "off", "typed", "rank", "proportional"))
    parser.add_argument("--gradient-return", choices=("tile", "staged"), default="tile")
    parser.add_argument(
        "--gate-arms", nargs="+", choices=("off", "on", "typed", "rank", "proportional"), default=["off", "on"]
    )
    args = parser.parse_args()
    if args.phase == "gate" and args.gate_arms[0] != "off":
        parser.error("gate requires off as the reference arm")
    run(args)
