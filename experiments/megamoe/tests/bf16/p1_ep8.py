"""1T P1 BF16 layer with paired framework and native shared/replay cases."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
import gc
import faulthandler
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ep8_shape import P1
from openpangu_ep8 import error_metrics, fingerprint, redispatch


def span(name, enabled):
    return torch.profiler.record_function("P1/" + name) if enabled else nullcontext()


class Shared(torch.autograd.Function):
    """Run the shared MLP with framework ops; retain BF16 Gate/Up for backward."""

    @staticmethod
    def forward(ctx, x, w1, w2, diagnostic):
        with span("shared_forward", diagnostic):
            gu = F.linear(x, w1)
            gate, up = gu.float().chunk(2, dim=1)
            a = (F.silu(gate.clamp_max(10)) * up.clamp(-10, 10)).bfloat16()
            y = F.linear(a, w2)
        ctx.save_for_backward(x, w1, w2, gu, a)
        ctx.diagnostic = diagnostic
        return y

    @staticmethod
    def backward(ctx, dy):
        with span("shared_backward", ctx.diagnostic):
            x, w1, w2, gu, a = ctx.saved_tensors
            gate, up = gu.float().chunk(2, dim=1)
            g = gate.clamp_max(10)
            sig = g.sigmoid()
            da = (dy @ w2).float()
            dg = da * up.clamp(-10, 10) * sig * (1 + g * (1 - sig)) * (gate <= 10)
            du = da * F.silu(g) * ((up >= -10) & (up <= 10))
            dgu = torch.cat((dg, du), dim=1).bfloat16()
            return dgu @ w1, dgu.T @ x, dy.T @ a, None


def checked_shared(x, sw1, sw2, dy):
    # Independent autograd check on a small token slice with the same layer widths.
    x = x[:32].detach().requires_grad_()
    dy = dy[:32]
    gate, up = F.linear(x, sw1).float().chunk(2, dim=1)
    ref = F.linear((F.silu(gate.clamp_max(10)) * up.clamp(-10, 10)).bfloat16(), sw2)
    got = Shared.apply(x, sw1, sw2, False)
    params = (x, sw1, sw2)
    a = (ref, *torch.autograd.grad(ref, params, dy))
    b = (got, *torch.autograd.grad(got, params, dy))
    return {k: error_metrics(i.detach().cpu(), j.detach().cpu()) for k, i, j in zip(("y", "dx", "dw1", "dw2"), a, b)}


def inputs(rank, layer=P1):
    rng = torch.Generator().manual_seed(20260825 + rank)
    shared_rng = torch.Generator().manual_seed(20260825 + 1024)
    hashes = {}

    def value(name, shape, scale=1, generator=rng, grad=True):
        cpu = torch.randn(shape, generator=generator).mul_(scale).bfloat16()
        hashes[name] = fingerprint(cpu)
        return cpu.npu().requires_grad_(grad)

    h, f = layer.hidden, layer.ffn
    weights = (
        value("W1", (layer.home, 2 * f, h), h**-0.5),
        value("W2", (layer.home, h, f), f**-0.5),
        value("shared_W1", (2 * f, h), h**-0.5, shared_rng),
        value("shared_W2", (h, f), f**-0.5, shared_rng),
    )
    batches = []
    for i in range(3):
        x = value(f"X{i}", (4096, h))
        dy = value(f"dY{i}", (4096, h), grad=False)
        p = torch.rand((4096, 8), generator=rng)
        p = (p / p.sum(1, keepdim=True)).bfloat16()
        hashes[f"p{i}"] = fingerprint(p)
        batches.append((x, p.npu().requires_grad_(), dy))
    return weights, batches, hashes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("gate", "quick", "performance", "trace"), required=True)
    parser.add_argument(
        "--arms", choices=("A", "B", "C", "C-fused", "fixed-fused", "tile-fused"), nargs="+", required=True
    )
    parser.add_argument(
        "--planner",
        choices=("moonep_rank_proportional", "moonep_rank_prefix_proportional"),
        default="moonep_rank_proportional",
    )
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.phase == "gate" and any(a not in ("A", "B") for a in args.arms) and args.arms[0] != "B":
        parser.error("balanced gate arms require the paired B reference first")
    import torch_npu  # noqa: F401
    import torch_npu.profiler as prof
    from deep_ep_experimental.megamoe import BalancedBF16Buffer, SymmBuffer, balanced_bf16_mega_moe, bf16_mega_moe
    from deep_ep_experimental.megamoe.api import _extension

    local_rank = int(os.environ["LOCAL_RANK"])
    if args.phase == "gate":
        faulthandler.dump_traceback_later(65, repeat=True)
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    hccl = dist.group.WORLD
    rank, world = dist.get_rank(), dist.get_world_size()
    if world not in (8, 32, 64) or _extension().bf16_forward_schedule != 0:
        raise ValueError("P1 requires EP8/32/64 and unified interleaved BF16 forward schedule 0")
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.routes) as archive:
        frozen = dict(archive)
    if frozen["skew"].shape != (3, world, P1.seq, P1.topk):
        raise ValueError("route fixture dimensions disagree with the launched EP group")
    layer = replace(P1, ep=world, home=64 // world, capacity=int(frozen.get("capacity", P1.capacity)))
    weights, batches, hashes = inputs(rank, layer)
    w1, w2, sw1, sw2 = weights
    reference = {}
    for arm in args.arms:
        on = arm not in ("A", "B")
        online = arm.startswith("C")
        fused = arm.endswith("-fused")
        out = args.out / arm
        out.mkdir(exist_ok=True)
        logical = frozen["balanced" if arm == "A" else "skew"][:, rank]
        ids = [torch.from_numpy(np.ascontiguousarray(a)).npu() for a in logical]
        replicas = layer.home if on and arm != "fixed-fused" else 0
        slots = layer.home + replicas
        common = dict(
            num_experts=64,
            num_max_tokens_per_rank=layer.seq,
            num_topk=layer.topk,
            hidden=layer.hidden,
            intermediate_hidden=layer.ffn,
            need_grad=True,
            gmm1_save_type="bf16",
            save_dispatched_x=False,
            max_recv_tokens=layer.capacity,
            ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
        )
        buf = (
            BalancedBF16Buffer(
                dist.group.WORLD,
                **common,
                replica_slots=replicas,
                planner=args.planner if online else "tile",
                gradient_return="tile",
                fuse_shared_and_redispatch=fused,
            )
            if on
            else SymmBuffer(dist.group.WORLD, **common, mma_type="bf16xbf16")
        )
        report = dict(
            arm=arm,
            rank=rank,
            world=world,
            arm_order=args.arms,
            phase=args.phase,
            planner=args.planner if online else "tile" if on else "fixed_owner",
            input_sha256={**hashes, **{f"ids{i}": fingerprint(torch.from_numpy(a)) for i, a in enumerate(logical)}},
            checks={},
            routes={},
        )
        diagnostic = False
        if rank == 0:
            print("begin", args.phase, arm, flush=True)

        def forward(i, check=False):
            x, p, _ = batches[i]
            current = ids[i]
            buf.x, buf.topk_idx, buf.topk_weights = x, current, p

            def rebuild(physical=current):
                if check and rank == 0:
                    print("rebuild", arm, i, flush=True)
                with span("redispatch_xp", diagnostic):
                    return redispatch(x, p, physical, slots, layer.capacity, hccl)

            if not fused:
                buf.dispatch_rebuilder = rebuild
                sy = Shared.apply(x, sw1, sw2, diagnostic)
            y = torch.empty_like(x)
            counts = None
            with span("routed_forward", diagnostic):
                if fused:
                    balanced_bf16_mega_moe(
                        y,
                        w1,
                        w2,
                        buf,
                        activation_clamp=10.0,
                        shared_l1_weights=sw1.unsqueeze(0),
                        shared_l2_weights=sw2.unsqueeze(0),
                    )
                elif on:
                    balanced_bf16_mega_moe(y, w1, w2, buf, activation_clamp=10.0)
                else:
                    if check:
                        counts = torch.zeros(layer.home, dtype=torch.int32, device=x.device)
                    bf16_mega_moe(y, w1, w2, buf, activation_clamp=10.0, cumulative_local_expert_recv_stats=counts)
            combined = y
            if not fused:
                with span("add_outputs", diagnostic):
                    combined = sy + y
            if check:
                if online or arm == "tile-fused":
                    prefix = "" if online else "tile_"
                    actual = buf._buffer.topk_idx.cpu().numpy()
                    plan = buf.last_plan.snapshot if online else buf.last_plan
                    np.testing.assert_array_equal(actual, frozen[prefix + "physical"][i, rank])
                    np.testing.assert_array_equal(plan.source_quota, frozen[prefix + "quota"])
                    np.testing.assert_array_equal(plan.copies, frozen[prefix + "copies"])
                    recv = buf.last_counts.cpu().numpy()
                    np.testing.assert_array_equal(recv, frozen[prefix + "execution"][rank])
                else:
                    actual = buf._buffer.topk_idx.cpu().numpy() if on else logical[i]
                    np.testing.assert_array_equal(actual, logical[i])
                    all_ids = frozen["balanced" if arm == "A" else "skew"][i]
                    recv = (buf.last_counts if on else counts).cpu().numpy()
                    np.testing.assert_array_equal(
                        recv, np.bincount(all_ids.ravel(), minlength=64).reshape(world, layer.home)[rank]
                    )
                report["routes"][i] = dict(
                    received=recv.tolist(), to_rank=np.bincount(actual.ravel() // slots, minlength=world).tolist()
                )
            return combined

        def round_(kind, indices=(0, 1, 2)):
            graphs, samples = {}, {}
            for v in (*weights, *(v for x, p, _ in batches for v in (x, p))):
                v.grad = None

            def timed(fn, i, side):
                if kind not in ("wall", "prof"):
                    return fn()
                torch.npu.synchronize()
                dist.barrier()
                torch.npu.synchronize()
                if kind == "prof":
                    with span("full_" + side, True):
                        result = fn()
                        torch.npu.synchronize()
                    return result
                start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                tick = time.perf_counter_ns()
                start.record()
                result = fn()
                end.record()
                torch.npu.synchronize()
                elapsed = (time.perf_counter_ns() - tick) / 1e6
                samples.setdefault(i, {})[side] = dict(wall=elapsed, event=start.elapsed_time(end))
                return result

            for i in indices:
                if kind == "gate" and rank == 0:
                    print("forward", arm, i, flush=True)
                graphs[i] = timed(lambda: forward(i, kind == "gate"), i, "fwd")
            for i in reversed(indices):
                if kind == "gate" and rank == 0:
                    print("backward", arm, i, flush=True)
                x, p, dy = batches[i]
                if kind == "gate":
                    for w in weights:
                        w.grad = None
                y = graphs.pop(i)
                timed(lambda: y.backward(dy), i, "bwd")
                if kind == "gate" and arm != "A":
                    vals = dict(
                        y=y, dx=x.grad, dp=p.grad, dw1=w1.grad, dw2=w2.grad, shared_dw1=sw1.grad, shared_dw2=sw2.grad
                    )
                    if on:
                        for name, v in vals.items():
                            expected = reference[i, name]
                            if expected.shape != v.shape:
                                raise ValueError(
                                    f"{arm} rank {rank}: {name} shape {tuple(v.shape)} != {tuple(expected.shape)}"
                                )
                            value = v.detach().cpu()
                            if name in ("dw1", "dw2"):
                                for expert in range(layer.home):
                                    report["checks"][f"{i}/{name}/{expert}"] = error_metrics(
                                        expected[expert], value[expert]
                                    )
                            report["checks"][f"{i}/{name}"] = error_metrics(expected, value)
                    else:
                        for name, v in vals.items():
                            reference[i, name] = v.detach().cpu()
            torch.npu.synchronize()
            return [samples[i] for i in indices] if samples else []

        try:
            if args.phase == "gate":
                if arm == "B":
                    report["shared_reference"] = checked_shared(batches[0][0], sw1, sw2, batches[0][2])
                round_("gate")
            else:
                round_("warm")
                if args.phase == "quick":
                    report["samples"] = round_("wall")
                elif args.phase == "performance":
                    torch.npu.reset_peak_memory_stats()
                    report["samples"] = round_("wall") + round_("wall")
                    report["peak_bytes"] = dict(
                        allocated=torch.npu.max_memory_allocated(), reserved=torch.npu.max_memory_reserved()
                    )
                    if world == 8:
                        with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU]) as trace:
                            round_("prof")
                            round_("prof")
                        trace.export_chrome_trace(str(out / f"prof-{rank}.json"))
                else:
                    diagnostic = True
                    if world == 8:
                        from p1_ep8_trace import capture

                        capture(out, rank, buf, online, lambda **kw: round_("prof", (0,)), report)
                    else:
                        with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU]) as trace:
                            round_("prof", (0,))
                        trace.export_chrome_trace(str(out / f"linked-{rank}.json"))
            (out / f"rank{rank}.json").write_text(json.dumps(report))
            failed = [
                k for k, v in {**report["checks"], **report.get("shared_reference", {})}.items() if not v["passed"]
            ]
            if failed:
                raise ValueError(f"{arm} rank {rank} failed: {failed}")
        finally:
            buf.destroy()
        dist.barrier()
        gc.collect()
        torch.npu.empty_cache()
    dist.destroy_process_group()
    if args.phase == "gate":
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
