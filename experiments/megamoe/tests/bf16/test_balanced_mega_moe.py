#!/usr/bin/env python3
# Copyright (c) 2026, FlexBal contributors

"""NPU acceptance: ordinary MegaMoE versus fixed-owner balanced forward/backward.

Run explicitly with torchrun on Ascend950. Importing this module needs neither
Torch nor torch_npu, so a CPU pytest collection cannot accidentally launch it.
CPU semantic tests live in test_balancing_semantics.py. This entry checks real
dispatch, AIV1 replica copies and owner reduction, including queued microbatches.
"""

import argparse
import json
import os
import statistics
import time


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, default=257)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--ffn", type=int, default=256)
    parser.add_argument(
        "--online-moonep-plus", action="store_true", help="Exercise the online planner and external X/p redispatch"
    )
    parser.add_argument("--proportional", action="store_true", help="Exercise source-proportional rank planning")
    parser.add_argument("--gradient-return", choices=("tile", "staged"), default="tile")
    parser.add_argument("--fuse-shared-and-redispatch", action="store_true")
    parser.add_argument("--rank-planner", action="store_true", help="Run online MoonEP rank planning")
    parser.add_argument("--home", type=int, default=2)
    parser.add_argument("--replica-slots", type=int, default=2)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--save", choices=("bf16", "mxfp8", "none"), default="bf16")
    parser.add_argument("--probability-dtype", choices=("bf16", "fp32"), default="fp32")
    parser.add_argument("--expect-schedule", type=int, choices=(0,), default=0)
    parser.add_argument("--tile-rows", type=int, default=256)
    parser.add_argument("--min-transfer-rows", type=int, default=256)
    parser.add_argument("--clamp", type=float, default=0.0)
    parser.add_argument("--rrmse", type=float, default=0.03)
    parser.add_argument("--scaled-max", type=float, default=0.25)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--loops", type=int, default=0, help="Optional synchronized full public forward+backward wall time"
    )
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--ranks-per-node", type=int, default=0)
    parser.add_argument("--routes-npy", help="Frozen [world, seq, topk] integer routes for proportional replay")
    parser.add_argument("--capacity", type=int, help="Receive capacity for both ordinary and balanced buffers")
    args = parser.parse_args()
    if args.routes_npy and not (args.proportional and args.fuse_shared_and_redispatch and args.capacity):
        parser.error("frozen replay requires proportional fused execution and explicit capacity")
    if args.capacity is not None and (not args.routes_npy or args.capacity < args.seq * args.topk):
        parser.error("capacity applies to frozen replay and must cover average rows")
    args.rank_planner |= args.proportional
    args.online_moonep_plus |= args.rank_planner
    max_topk = min(32, int(os.environ.get("WORLD_SIZE", 1)) * args.home)
    if not (1 <= args.topk <= max_topk and 1 <= args.home <= 32 and 0 <= args.replica_slots <= 32):
        parser.error("require 1 <= topk <= min(32, world * home), 1 <= home <= 32 and 0 <= replica-slots <= 32")
    if args.seq < 1 or args.hidden % 256 or args.ffn % 256 or args.hidden < 256 or args.ffn < 256:
        parser.error("seq must be positive; H/F must be positive multiples of 256")
    if args.loops < 0 or args.warmup < 0 or args.rrmse <= 0 or args.scaled_max <= 0:
        parser.error("timing counts must be nonnegative and accuracy limits positive")
    return args


def source_ids(torch, args, rank, world, kind, microbatch):
    if kind in ("identity", "at-bypass", "above-bypass"):
        ids = (
            (torch.arange(args.seq)[:, None] * args.topk + torch.arange(args.topk)[None, :] + rank * args.home)
            .remainder(world * args.home)
            .to(torch.int32)
        )
        if kind != "identity" and rank == 0:
            # With S*K divisible by E each source initially has uniform counts.
            # Only source zero changes: move exactly 15% of a rank's load (+1
            # for the strict side) into owner zero, preserving distinct TopK.
            n = args.seq * args.topk
            remaining = 15 * n // 100 + int(kind == "above-bypass")
            for row in ids:
                for slot in range(args.topk):
                    candidates = [e for e in range(args.home) if e not in row.tolist()]
                    if remaining and int(row[slot]) >= args.home and candidates:
                        row[slot] = candidates[0]
                        remaining -= 1
                if not remaining:
                    break
            assert remaining == 0
        return ids
    hot_owner = (0, world - 1, world // 2)[microbatch] if kind == "microbatches" else 0
    return ((torch.arange(args.topk) + hot_owner * args.home) % (world * args.home)).repeat(args.seq, 1).to(torch.int32)


def placement(args, counts, kind):
    import numpy as np
    from deep_ep_experimental.megamoe import identity_plan, plan_expert_balance, plan_from_quota

    capacity = counts.sum().item()
    base = identity_plan(counts, home_experts=args.home, replica_slots=args.replica_slots, max_recv_tokens=capacity)
    if kind == "identity" or args.replica_slots == 0:
        return base
    if kind == "empty-owner":
        copies = np.full_like(base.copies, -1)
        quota = base.source_quota.copy()
        destination = counts.shape[0] - 1 if counts.shape[0] > 8 else 1
        copies[destination, 0] = 0
        quota[:, 0, 0] = 0
        quota[:, 0, destination] = counts[:, 0]
        return plan_from_quota(counts, copies, quota, home_experts=args.home, max_recv_tokens=capacity)
    return plan_expert_balance(
        counts,
        home_experts=args.home,
        replica_slots=args.replica_slots,
        max_recv_tokens=capacity,
        tile_rows=args.tile_rows,
        min_transfer_rows=args.min_transfer_rows,
    )


def run_path(torch, group, args, balanced, payloads, weights, hccl):
    from deep_ep_experimental.megamoe import BalancedBF16Buffer, SymmBuffer, balanced_bf16_mega_moe, bf16_mega_moe

    common = dict(
        num_experts=group.size() * args.home,
        num_max_tokens_per_rank=args.seq,
        num_topk=args.topk,
        hidden=args.hidden,
        intermediate_hidden=args.ffn,
        need_grad=True,
        gmm1_save_type=args.save,
        max_recv_tokens=args.capacity or group.size() * args.seq * args.topk,
        timeout=args.timeout,
        ranks_per_node=args.ranks_per_node,
        save_dispatched_x=not args.online_moonep_plus,
    )
    fused = balanced and args.fuse_shared_and_redispatch
    if balanced:
        buffer = BalancedBF16Buffer(
            group,
            **common,
            replica_slots=args.replica_slots,
            tile_rows=args.tile_rows,
            gradient_return=args.gradient_return,
            fuse_shared_and_redispatch=fused,
            planner="moonep_rank_proportional"
            if args.proportional
            else "moonep_rank"
            if args.rank_planner
            else ("moonep_plus" if args.online_moonep_plus else "tile"),
            min_transfer_rows=args.min_transfer_rows,
        )
    else:
        buffer = SymmBuffer(group, **common, mma_type="bf16xbf16")
    device = torch.device(f"npu:{int(os.environ['LOCAL_RANK'])}")
    results, loads, timings = {}, {}, []
    shared = ()
    if args.fuse_shared_and_redispatch:
        generator = torch.Generator().manual_seed(867 + group.rank())
        shared = tuple(
            (torch.randn(shape, generator=generator) / shape[-1] ** 0.5).to(device, torch.bfloat16).requires_grad_()
            for shape in ((1, 2 * args.ffn, args.hidden), (1, args.hidden, args.ffn))
        )

    def invoke(y, w1, w2, plan):
        if fused:
            balanced_bf16_mega_moe(
                y,
                w1,
                w2,
                buffer,
                plan=plan,
                activation_clamp=args.clamp,
                shared_l1_weights=shared[0],
                shared_l2_weights=shared[1],
            )
        elif balanced:
            balanced_bf16_mega_moe(y, w1, w2, buffer, plan=plan, activation_clamp=args.clamp)
        else:
            bf16_mega_moe(y, w1, w2, buffer, activation_clamp=args.clamp)
            if shared:
                from torch.nn import functional as F

                gate, up = F.linear(buffer.x, shared[0][0]).float().chunk(2, dim=-1)
                if args.clamp > 0:
                    gate, up = gate.clamp_max(args.clamp), up.clamp(-args.clamp, args.clamp)
                y = y + F.linear((F.silu(gate) * up).bfloat16(), shared[1][0])
        return y

    try:
        if balanced and buffer.forward_schedule != args.expect_schedule:
            raise RuntimeError(
                f"Expected schedule {args.expect_schedule}, installed {buffer.forward_schedule}; rebuild wheel"
            )
        for kind, batches in payloads.items():
            for tensor in shared:
                tensor.grad = None
            w1, w2 = [weight.to(device).requires_grad_(True) for weight in weights]
            pending = []
            for data, plan in batches:
                x, p = [data[name].to(device).requires_grad_(True) for name in ("x", "p")]
                buffer.x, buffer.topk_idx, buffer.topk_weights = x, data["ids"].to(device), p
                y, dy = torch.empty_like(x, requires_grad=False), data["dy"].to(device)
                if args.online_moonep_plus and not fused:
                    from openpangu_ep8 import redispatch

                    slots = args.home + (args.replica_slots if balanced else 0)

                    def rebuild(physical_ids, x=x, p=p):
                        return redispatch(x, p, physical_ids, slots, common["max_recv_tokens"], hccl)

                    buffer.dispatch_rebuilder = (
                        rebuild if balanced else (lambda ids=buffer.topk_idx, fn=rebuild: fn(ids))
                    )
                y = invoke(y, w1, w2, None if args.online_moonep_plus else plan)
                pending.append((y, x, p, dy))
                if balanced:
                    if args.proportional and group.size() > 8:
                        from deep_ep_experimental.megamoe.balancing_plan import remap_physical_ids
                        import numpy as np

                        expected_ids = remap_physical_ids(plan, group.rank(), data["ids"].numpy())
                        np.testing.assert_array_equal(buffer.last_plan.physical_ids.cpu().numpy(), expected_ids)
                        np.testing.assert_array_equal(buffer.last_plan.snapshot.source_quota, plan.source_quota)
                    if args.online_moonep_plus:
                        plan = buffer.last_plan.snapshot if args.rank_planner else buffer.last_plan
                        replicas = (plan.copies >= 0).any()
                        if kind != "frozen" and bool(replicas) != (kind not in ("identity", "at-bypass")):
                            raise AssertionError(f"unexpected MoonEP+ placement for {kind}")
                    if buffer.last_counts.cpu().tolist() != plan.execution_counts[group.rank()].tolist():
                        raise AssertionError(f"physical slot counts disagree for {kind}")
                    loads[kind] = dict(
                        identity=[
                            int(v) for v in plan.source_counts.sum(axis=0).reshape(group.size(), args.home).sum(axis=1)
                        ],
                        balanced=plan.receive_counts.tolist(),
                        replicas=int((plan.copies >= 0).sum()),
                        digest=plan.digest,
                    )
                    if kind == "empty-owner" and plan.execution_counts[0, 0] != 0:
                        raise AssertionError("forced empty-owner case did not empty the owner's execution slot")
            # Keep three forward maps and weight allocations alive until reverse-order backward.
            for y, _, _, dy in reversed(pending):
                y.backward(dy)
            torch.npu.synchronize()
            snapshots = []
            for y, x, p, _ in pending:
                snapshots.append(
                    {name: value.detach().float().cpu() for name, value in (("y", y), ("dx", x.grad), ("dp", p.grad))}
                )
            results[kind] = dict(batches=snapshots, dw1=w1.grad.float().cpu(), dw2=w2.grad.float().cpu())
            if shared:
                results[kind].update(shared_dw1=shared[0].grad.float().cpu(), shared_dw2=shared[1].grad.float().cpu())

        if args.loops:
            data, plan = payloads["frozen" if args.routes_npy else "skew"][0]
            w1, w2 = [weight.to(device).requires_grad_(True) for weight in weights]
            x, p = [data[name].to(device).requires_grad_(True) for name in ("x", "p")]
            buffer.x, buffer.topk_idx, buffer.topk_weights = x, data["ids"].to(device), p
            dy = data["dy"].to(device)
            if args.routes_npy and not balanced:
                # Bind the replay callback to the tensors used for timing.
                buffer.dispatch_rebuilder = lambda: redispatch(
                    x, p, buffer.topk_idx, args.home, common["max_recv_tokens"], hccl
                )
            buffer.prepare(args.seq)
            for iteration in range(args.warmup + args.loops):
                for tensor in (x, p, w1, w2, *shared):
                    tensor.grad = None
                y = torch.empty_like(x, requires_grad=False)
                torch.npu.synchronize()
                group.barrier("balanced smoke timing start")
                if args.routes_npy:
                    begin, middle, end = [torch.npu.Event(enable_timing=True) for _ in range(3)]
                    begin.record()
                start = time.perf_counter()
                # Include the dynamic planner in balanced public-call timing.
                y = invoke(y, w1, w2, None)
                if args.routes_npy:
                    middle.record()
                y.backward(dy)
                if args.routes_npy:
                    end.record()
                torch.npu.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                per_rank = group.all_gather(elapsed, "balanced smoke wall milliseconds")
                if iteration >= args.warmup:
                    if args.routes_npy:
                        events = group.all_gather(
                            [begin.elapsed_time(middle), middle.elapsed_time(end), begin.elapsed_time(end)],
                            "per-rank events",
                        )
                        timings.append(dict(wall=max(per_rank), event_ms=[max(col) for col in zip(*events)]))
                    else:
                        timings.append(max(per_rank))
    finally:
        buffer.destroy()
    return results, loads, timings


def compare(torch, reference, actual, args):
    metrics = {}

    def check(name, expected, observed):
        if (
            expected.shape != observed.shape
            or not bool(torch.isfinite(expected).all())
            or not bool(torch.isfinite(observed).all())
        ):
            raise AssertionError(f"{name}: wrong shape or nonfinite result")
        scale = expected.square().mean().sqrt().item()
        difference = (observed - expected).abs()
        rms = difference.square().mean().sqrt().item()
        maximum = difference.max().item()
        metrics[name] = dict(rrmse=rms / max(scale, 1e-12), scaled_max=maximum / max(scale, 1e-12))
        if rms > args.rrmse * scale + 1e-7 or maximum > args.scaled_max * scale + 1e-6:
            raise AssertionError(f"{name}: {metrics[name]} exceeds rrmse={args.rrmse}, scaled_max={args.scaled_max}")

    for kind, expected in reference.items():
        observed = actual[kind]
        for index, (first, second) in enumerate(zip(expected["batches"], observed["batches"])):
            for key in ("y", "dx", "dp"):
                check(f"{kind}/{index}/{key}", first[key], second[key])
        for key in ("dw1", "dw2", "shared_dw1", "shared_dw2"):
            if key in expected:
                check(f"{kind}/{key}", expected[key], observed[key])
    return metrics


def main():
    args = arguments()
    import numpy as np
    import torch
    import torch_npu  # noqa: F401
    from deep_ep_experimental.megamoe import StoreGroup
    from deep_ep_experimental.megamoe.balancing import _PROPORTIONAL_EP_SIZES, _SUPPORTED_EP_SIZES

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env(timeout=args.timeout, bf16=True)
    hccl = None
    if args.online_moonep_plus:
        from datetime import timedelta
        import torch.distributed as dist

        allowed = _PROPORTIONAL_EP_SIZES if args.proportional else (8,)
        if group.size() not in allowed or args.replica_slots != args.home or (args.loops and not args.routes_npy):
            raise ValueError(
                f"online correctness requires EP in {allowed}, replica slots == home and timing requires frozen routes"
            )
        dist.init_process_group("hccl", timeout=timedelta(seconds=args.timeout))
        hccl = dist.group.WORLD
    try:
        if group.size() not in _SUPPORTED_EP_SIZES:
            raise ValueError("Run with EP2/4/8/16/32/64/128")
        generator = torch.Generator().manual_seed(20261130 + group.rank())
        weights = (
            (torch.randn(args.home, 2 * args.ffn, args.hidden, generator=generator) / args.hidden**0.5).bfloat16(),
            (torch.randn(args.home, args.hidden, args.ffn, generator=generator) / args.ffn**0.5).bfloat16(),
        )
        kinds = ["identity", "skew", "microbatches"]
        if (
            args.rank_planner
            and args.seq * args.topk % 20 == 0
            and args.seq * args.topk % (group.size() * args.home) == 0
        ):
            kinds.extend(["at-bypass", "above-bypass"])
        if args.replica_slots and not args.online_moonep_plus:
            kinds.append("empty-owner")
        if args.routes_npy:
            routes = np.load(args.routes_npy, allow_pickle=False)
            if routes.shape != (group.size(), args.seq, args.topk) or routes.dtype.kind not in "iu":
                raise ValueError("unexpected route shape or dtype")
            if (
                routes.min() < 0
                or routes.max() >= group.size() * args.home
                or (np.diff(np.sort(routes), axis=-1) == 0).any()
            ):
                raise ValueError("invalid or repeated expert ID")
            kinds = ["frozen"]
        payloads = {}
        for kind in kinds:
            payloads[kind] = []
            for index in range(3 if kind == "microbatches" else 1):
                if kind == "frozen":
                    ids = torch.from_numpy(routes[group.rank()].astype(np.int32))
                else:
                    ids = source_ids(torch, args, group.rank(), group.size(), kind, index)
                local = torch.bincount(ids.reshape(-1).long(), minlength=group.size() * args.home).tolist()
                counts = np.asarray(group.all_gather(local, f"counts/{kind}/{index}"), dtype=np.int64)
                p = torch.rand(args.seq, args.topk, generator=generator)
                p = p / p.sum(dim=1, keepdim=True)
                data = dict(
                    ids=ids,
                    p=p.bfloat16() if args.probability_dtype == "bf16" else p,
                    x=torch.randn(args.seq, args.hidden, generator=generator).bfloat16(),
                    dy=torch.randn(args.seq, args.hidden, generator=generator).bfloat16(),
                )
                if args.proportional and group.size() > 8:
                    from deep_ep_experimental.megamoe.balancing_plan import proportional_rank_plan

                    if (
                        args.capacity
                        and counts.sum(axis=0).reshape(group.size(), args.home).sum(axis=1).max() > args.capacity
                    ):
                        raise ValueError("ordinary rank load exceeds capacity")
                    plan = proportional_rank_plan(
                        counts, home_experts=args.home, max_recv_tokens=args.capacity or int(counts.sum())
                    )
                else:
                    plan = None if args.online_moonep_plus else placement(args, counts, kind)
                payloads[kind].append((data, plan))
        # Runtime allows one SHMEM owner per process: release the baseline
        # collectively before constructing the balanced buffer.
        reference, _, original_times = run_path(torch, group, args, False, payloads, weights, hccl)
        actual, loads, balanced_times = run_path(torch, group, args, True, payloads, weights, hccl)
        metrics, error = None, None
        try:
            metrics = compare(torch, reference, actual, args)
        except Exception as failure:
            error = str(failure)
        reports = group.all_gather(dict(rank=group.rank(), error=error, metrics=metrics), "acceptance")
        if any(report["error"] for report in reports):
            raise AssertionError(json.dumps(reports, indent=2))
        if group.rank() == 0:
            print(
                json.dumps(
                    dict(
                        status="PASS",
                        config=vars(args),
                        world=group.size(),
                        loads=loads,
                        ranks=reports,
                        full_public_fwd_bwd_wall_ms=dict(
                            ordinary_median=statistics.median(
                                t["wall"] if args.routes_npy else t for t in original_times
                            )
                            if original_times
                            else None,
                            balanced_median=statistics.median(
                                t["wall"] if args.routes_npy else t for t in balanced_times
                            )
                            if balanced_times
                            else None,
                            ordinary=original_times,
                            balanced=balanced_times,
                        ),
                        note="Includes host planning/coordination, route validation/remap, replica publication/copy and owner SUM; no MFU claim",
                    ),
                    indent=2,
                ),
                flush=True,
            )
    except Exception as failure:
        group.abort(str(failure))
        raise
    finally:
        group.close()
        if hccl is not None:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
