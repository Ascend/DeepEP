# Copyright (c) 2026, Lu Lu

"""torchrun integration check for externally quantized MXFP8 planes on Ascend.

Use --routes with a frozen [EP,4096 or 8192,8] int32/int64 .npy file (EP8/16/32).
Check two live layers against their own serial references, including single-slot
FlexBal, a separate weight producer stream, and backward recompute.
"""

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

from deep_ep_experimental.megamoe import (
    SymmBuffer,
    fp8_fp4_mega_moe,
    prepare_quantized_w8a8_weights,
    prepare_shared_w8a8_weights,
)

H, F, E, K = 3584, 1792, 256, 8
CAPACITY = {4096: 78080, 8192: 156160}
OUTPUTS = ("y", "counts", "dx", "dp", "dw1", "dw2", "shared_dw1", "shared_dw2")
CASES = ("flexbal", "flexbal_recompute", "native", "native_recompute")


def validate_routes(routes, ep):
    if (
        ep not in (8, 16, 32)
        or routes.ndim != 3
        or routes.shape[0] != ep
        or routes.shape[1] not in CAPACITY
        or routes.shape[2] != K
        or routes.dtype not in (np.int32, np.int64)
    ):
        raise ValueError("Expected int32/int64 [EP,4096 or 8192,8] routes for EP8/16/32")
    if routes.min() < 0 or routes.max() >= E or (np.diff(np.sort(routes, axis=-1), axis=-1) == 0).any():
        raise ValueError("Expected eight distinct expert IDs in [0,256) per token")
    capacity = CAPACITY[routes.shape[1]]
    if np.bincount(routes.ravel() // (E // ep)).max() > capacity:
        raise ValueError(f"Native routed rows exceed receive capacity {capacity}")
    return capacity


def quantize(w):
    import torch_npu

    q, row, col = torch_npu.npu_dynamic_block_mx_quant(w.detach(), dst_type=torch.float8_e4m3fn, round_mode="rint")
    return (q, row.view(torch.float8_e8m0fnu)), (q, col.view(torch.float8_e8m0fnu))


class Layer(NamedTuple):
    weights: tuple
    raw: tuple
    x: torch.Tensor
    ids: torch.Tensor
    p: torch.Tensor
    dy: torch.Tensor


def make_layer(ids, ep):
    # Keep the frozen route and advance the RNG for every other layer input.
    x = torch.randn(ids.shape[0], H, device=ids.device, dtype=torch.bfloat16, requires_grad=True)
    p = torch.rand(*ids.shape, device=ids.device).softmax(-1).requires_grad_()
    dy = torch.randn_like(x)
    shapes = [(E // ep, H, 2 * F), (E // ep, F, H), (1, 2 * F, H), (1, H, F)]
    weights = tuple(
        (torch.randn(*shape, device=ids.device, dtype=torch.bfloat16) * 0.015625).requires_grad_() for shape in shapes
    )
    return Layer(weights, tuple(map(quantize, weights)), x, ids, p, dy)


def transpose(pair):
    return tuple(x.view(torch.uint8).transpose(1, 2).contiguous().view(x.dtype) for x in pair)


def old_weights(kind, phase, pairs, first):
    # Only the reference recreates the old framework's private construction.
    from deep_ep_experimental.megamoe._w8a8 import PreparedW8A8Weight

    fwd = phase == "forward"
    stream = torch.npu.current_stream()
    if kind == "shared" and not fwd:
        pairs = tuple(map(transpose, pairs))
    ready = stream.record_event()
    result = tuple(
        PreparedW8A8Weight(
            x if fwd else (first if i == 0 else None),
            None if fwd else x,
            stream,
            ready,
            forward_row_major=kind == "routed" and (fwd or (i == 0 and first is not None)),
        )
        for i, x in enumerate(pairs)
    )
    return result if kind == "routed" else prepare_shared_w8a8_weights(*result)


def snapshot(raw, phase, old):
    result = []
    for kind, tensors in (("routed", raw[:2]), ("shared", raw[2:])):
        direction = int(kind == "routed")
        pairs = [t[direction if phase == "forward" else 1 - direction] for t in tensors]
        first = tensors[0][direction] if phase == "backward_recompute" else None
        if old:
            result.append(old_weights(kind, phase, pairs, first))
        else:
            result.append(prepare_quantized_w8a8_weights(*pairs, expert_kind=kind, phase=phase, forward_w1=first))
    return tuple(result)


def gap():
    torch.npu.synchronize()
    time.sleep(0.002)
    dist.barrier(group=control_group)
    torch.npu.synchronize()


def timed(fn):
    gap()
    a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
    a.record()
    value = fn()
    b.record()
    b.synchronize()
    return value, a.elapsed_time(b)


class Copies(TorchDispatchMode):
    """Logical ATen copies; this is not a hardware traffic counter."""

    def __init__(self):
        super().__init__()
        self.copies = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func in (torch.ops.aten.clone.default, torch.ops.aten.cat.default, torch.ops.aten.copy_.default):
            self.copies.append([str(func), list(out.shape), out.numel() * out.element_size()])
        return out


def profile_shared(raw):
    w1, w2 = [t[1] for t in raw[2:]]
    for h, f in ((H, F), (256, 192)):
        if h == H:
            a, b = w1, w2
        else:
            a, b = (
                quantize(torch.randn(*shape, device="npu", dtype=torch.bfloat16))[1]
                for shape in ((1, 2 * f, h), (1, h, f))
            )
        packed = prepare_quantized_w8a8_weights(a, b, expert_kind="shared", phase="backward")
        for src, dst in zip(a, packed.dgrad[:2], strict=True):
            expected = src[0].view(torch.uint8).transpose(0, 1).contiguous().flatten(1)
            for part, truth in zip(dst.view(torch.uint8).chunk(2), expected.chunk(2, 1), strict=True):
                assert torch.equal(part.contiguous(), truth.contiguous())
    for phase in ("forward", "backward", "backward_recompute"):
        routed, shared = snapshot(raw, phase, False)
        for value, source in zip(routed, raw[:2], strict=True):
            for pair, plane in ((value.forward_pair, source[1]), (value.dgrad_pair, source[0])):
                if pair is not None:
                    assert all(x.data_ptr() == y.data_ptr() for x, y in zip(pair, plane, strict=True))
        if shared.forward:
            planes = (*raw[2][0], *raw[3][0])
            assert all(x.data_ptr() == y.data_ptr() for x, y in zip(shared.forward, planes[: len(shared.forward)]))

    def reference():
        return tuple(torch.cat(x[0].view(torch.uint8).flatten(1).chunk(2, 1), 0) for x in transpose(w1))

    def current():
        return old_weights("shared", "backward", (w1, w2), None).dgrad

    def direct():
        return prepare_quantized_w8a8_weights(w1, w2, expert_kind="shared", phase="backward").dgrad

    stats = {}
    for label, fn in (("historical_w1_only", reference), ("legacy_group", current), ("public_group", direct)):
        with Copies() as trace:
            value = fn()
        if label == "historical_w1_only":
            expected = value
        if label == "public_group":
            for a, b in zip(expected, value[:2], strict=True):
                assert torch.equal(a, b.view(torch.uint8))
        samples = [timed(fn)[1] for _ in range(12)]
        stats[label] = dict(copies=trace.copies, median_ms=statistics.median(samples[2:]))
    return stats


def run_case(case, layers, capacity, loops):
    m = layers[0].x.shape[0]
    flex = case.startswith("flexbal")
    save = "none" if case.endswith("recompute") else "bf16"
    phase = "backward_recompute" if save == "none" else "backward"
    op = SymmBuffer(
        dist.group.WORLD,
        E,
        m,
        K,
        H,
        F,
        mma_type="fp8xfp8",
        ranks_per_node=8,
        need_grad=True,
        num_shared_experts=1,
        shared_precision="mxfp8",
        shared_weight_quant="2d" if flex else "1d",
        shared_gmm1_save_type=save,
        max_recv_tokens=capacity,
        gmm1_save_type=save,
        symmetric_weight_layers=int(flex),
        save_dispatched_x=False,
        dispatch_bf16=False,
        flexbal=flex,
        flexbal_proportional=flex,
        fuse_shared_and_redispatch=flex,
        forward_dispatch="udma",
        forward_combine="udma",
        backward_redispatch="udma",
        backward_dispatch="udma",
        backward_combine="udma",
    )
    try:
        op.x, op.topk_idx, op.topk_weights = layers[0].x, layers[0].ids, layers[0].p
        op.prepare(m)
        producer = torch.npu.Stream()
        producer.wait_stream(torch.npu.current_stream())
        report = dict(case=case, udma=op._udma_stages, matches={}, samples={})
        calls = []
        # Framework-owned buffers stay live across consumer streams. Enqueue real
        # producer writes after gap(), not just a ready event on an idle stream.
        produced = []

        def forward(label, dest, index=0):
            weights, raw, x, ids, p, _ = layers[index]
            op.x, op.topk_idx, op.topk_weights = x, ids, p
            stream = producer if label == "cross" else torch.npu.current_stream()

            def prepare(stage):
                with torch.npu.stream(stream):
                    if label == "cross":

                        def copy(t):
                            return t.view(torch.uint8).clone().view(t.dtype)

                        planes = tuple(tuple(tuple(copy(t) for t in pair) for pair in weight) for weight in raw)
                        produced.append(planes)
                        return snapshot(planes, stage, False)
                    return snapshot(raw, stage, label == "old")

            def provider():
                calls.append((label, index))
                return prepare(phase)

            routed, shared = prepare("forward")
            y = torch.empty_like(x)
            counts = torch.zeros(E // dist.get_world_size(), dtype=torch.int32, device=x.device)
            fp8_fp4_mega_moe(
                y,
                *weights[:2],
                op,
                *weights[2:],
                cumulative_local_expert_recv_stats=counts,
                activation_clamp=10.0,
                prepared_weights=routed,
                prepared_shared_weights=shared,
                backward_weights_provider=provider,
                weight_grad_dtype=torch.float32,
                weight_grad_out=dest,
            )
            return y, counts

        def backward(output, dest, index=0):
            layer = layers[index]
            dx, dp = torch.autograd.grad(output[0], (layer.x, layer.p), layer.dy)
            return (*output, dx, dp, *dest)

        def allocate():
            # A missing write must not pass because both outputs reused the same allocation.
            return tuple(torch.full_like(w, float("nan"), dtype=torch.float32) for w in layers[0].weights)

        refs = []
        for index in range(2):
            ref_dw = allocate()
            gap()
            ref = forward("old", ref_dw, index)
            gap()
            refs.append(backward(ref, ref_dw, index))
        del ref, ref_dw
        # F1, F2, B2, B1. Neither version may borrow the other graph's weights
        # or inputs, even though both layers reuse the same physical slot.
        pending = []
        for index, label in enumerate(("same", "cross")):
            dest = allocate()
            gap()
            pending.append((index, label, forward(label, dest, index), dest))
        while pending:
            index, label, output, dest = pending.pop()
            gap()
            value = backward(output, dest, index)
            checks = {}
            for key, a, b in zip(OUTPUTS, refs.pop(), value, strict=True):
                if a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(b).all().item():
                    checks[key] = False
                elif a.dtype == torch.bfloat16:
                    checks[key] = bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))
                else:
                    checks[key] = bool(torch.equal(a, b))
            report["matches"][label] = checks
        report["providers"] = list(calls)
        if calls != [("old", 0), ("old", 1), ("cross", 1), ("same", 0)]:
            raise RuntimeError(f"Unexpected backward provider order {calls}")
        if flex:
            report["physical"] = bool(op.last_plan.uses_physical)
        produced.clear()
        del output, value, a, b
        if case == "flexbal" and loops:
            new_dw = dest
            report["samples"] = {"old": [], "same": []}
            for i in range(5 + loops):
                for label in ("old", "same") if i % 2 == 0 else ("same", "old"):
                    fw, f = timed(lambda: forward(label, new_dw))
                    _, b = timed(lambda: backward(fw, new_dw))
                    if i >= 5:
                        report["samples"][label].append([f, b, f + b])
        gap()
        return report
    finally:
        op.destroy()


def main():
    global control_group
    job_path = Path("/runbench-job.json")
    job = json.loads(job_path.read_text()) if job_path.exists() else {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=Path)
    parser.add_argument("--output", type=Path, default=Path("report.json"))
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--loops", type=int, default=30)
    args = parser.parse_args([] if job else None)
    if job:
        m = int(job.get("m", job.get("bs", 4096)))
        if m not in CAPACITY:
            parser.error("Expected m=4096 or 8192")
        args.routes = Path(f"/runbench/routes/source-hotspot-{m // 1024}k-ep{job['ep']}.npy")
        args.output = Path("/out/report.json")
        args.cases = job.get("cases") or CASES
        args.loops = int(job.get("loops", args.loops))
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != job["test_sha256"]:
            raise ValueError("Worker script digest mismatch")
    if args.routes is None or args.loops < 0 or not set(args.cases) <= set(CASES):
        parser.error("Pass --routes, nonnegative --loops and valid test cases")
    digest = hashlib.sha256(args.routes.read_bytes()).hexdigest()
    if job and digest != job["route_sha256"]:
        raise ValueError("Frozen route digest mismatch")
    import torch_npu  # noqa: F401 - register torch.npu before device setup

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        rank, ep = dist.get_rank(), dist.get_world_size()
        control_group = dist.new_group(backend="gloo")
        routes = np.load(args.routes, allow_pickle=False)
        capacity = validate_routes(routes, ep)
        if job and (int(job["ep"]) != ep or routes.shape[1] != m):
            raise ValueError("Route shape does not match the requested job")
        ids = torch.from_numpy(routes[rank].astype(np.int32)).npu()
        torch.manual_seed(1234 + rank)
        layers = (make_layer(ids, ep), make_layer(ids, ep))
        local = dict(rank=rank, profile=profile_shared(layers[0].raw), cases={})
        for case in args.cases:
            if rank == 0:
                print("START", case, flush=True)
            local["cases"][case] = run_case(case, layers, capacity, args.loops)
            torch.npu.empty_cache()
        ranks = [None] * ep
        dist.all_gather_object(ranks, local, group=control_group)
        passed = all(
            case["udma"] == 31
            and case.get("physical", True)
            and all(case["matches"][label][name] for label in ("same", "cross") for name in OUTPUTS)
            for item in ranks
            for case in item["cases"].values()
        )
        if rank == 0:
            summary = {}
            if "flexbal" in args.cases and args.loops:
                for label in ("old", "same"):
                    data = np.array([r["cases"]["flexbal"]["samples"][label] for r in ranks])
                    summary[label] = np.median(data.max(axis=0), axis=0).tolist()
            report = dict(
                runner="flexbal",
                commit=job.get("commit"),
                route_sha256=digest,
                passed=passed,
                config=dict(
                    ep=ep,
                    m=routes.shape[1],
                    max_recv_tokens=capacity,
                    cases=args.cases,
                    loops=args.loops,
                    gap_ms=2,
                    layers=2,
                    order=["F1", "F2", "B2", "B1"],
                ),
                summary=summary,
                ranks=ranks,
            )
            args.output.write_text(json.dumps(report, indent=2))
            print("RESULT", passed, summary, flush=True)
        if not passed:
            raise RuntimeError("See per-rank checks")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
