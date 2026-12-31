# Copyright (c) 2026, Lu Lu

"""Run W8A8 training precision, timing and optional Timer capture with torchrun."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for field, default in (
        ("seq", 4096),
        ("hidden", 7168),
        ("ffn", 3072),
        ("topk", 6),
        ("expert-per-rank", 4),
        ("seed", 20260825),
        ("warmup", 5),
        ("loops", 20),
    ):
        parser.add_argument("--" + field, type=int, default=default)
    parser.add_argument(
        "--routing-mode",
        choices=(
            "balanced",
            "random",
            "imbalanced",
            "rank-balanced-random",
            "rank-balanced-empty",
            "rank-balanced-tails",
        ),
        default="balanced",
    )
    parser.add_argument(
        "--weight-quant",
        choices=("2d", "1d"),
        default="2d",
        help="MXFP8 weight scale per 32x32 block (2d) or per 32 values along K (1d)",
    )
    parser.add_argument(
        "--check-row-major-routed",
        action="store_true",
        help="Bitwise-check raw Megatron FP8 data and scales against canonical routed weights",
    )
    parser.add_argument(
        "--routed-weight-layout",
        choices=("canonical", "row-major"),
        default="canonical",
        help="Routed forward weight layout used for warmup, precision, timing and Timer sampling",
    )
    parser.add_argument("--routed-master-dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument(
        "--weight-grad-dtype",
        choices=("bf16", "fp32"),
        default="fp32",
        help="Native weight gradient dtype (defaults to fp32)",
    )
    parser.add_argument("--weight-grad-out", action="store_true", help="Write into a reusable framework gradient slab")
    parser.add_argument("--data-profile", choices=("random", "normal", "equal_weights"), default="random")
    parser.add_argument("--routed-scaling-factor", type=float, default=1.0)
    parser.add_argument("--save-gmm1-output", choices=("bf16", "mxfp8", "none"), default="bf16")
    parser.add_argument("--save-dispatched-x", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dispatch-bf16", action="store_true", help="Derive both MXFP8 directions directly from BF16")
    for stage in (
        "forward-dispatch",
        "forward-combine",
        "backward-redispatch",
        "backward-dispatch",
        "backward-combine",
    ):
        parser.add_argument("--" + stage, choices=("mte", "udma"))
    parser.add_argument("--shared-expert", choices=("off", "fused", "separate"), default="off")
    parser.add_argument("--shared-precision", choices=("mxfp8", "bf16"), default="mxfp8")
    parser.add_argument("--shared-backward", choices=("fused", "framework"), default="framework")
    parser.add_argument(
        "--shared-dx-reference",
        choices=("split", "merged"),
        default=argparse.SUPPRESS,
        help="Compare both MXFP8 shared dX oracles and require bitwise agreement with the selected one. "
        "Only affects precision checks, never the kernel.",
    )
    parser.add_argument(
        "--zero-routed-w2",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Zero only routed W2 before quantization to isolate shared dX. Requires --skip performance.",
    )
    parser.add_argument(
        "--shared-activation",
        choices=("swiglu", "fsdpturbo-clipped"),
        default="swiglu",
        help="Shared small-op reference for the model's use_fused_clipped_swiglu setting",
    )
    parser.add_argument("--save-shared-gate-up", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shared-gmm1-save-type", choices=("bf16", "mxfp8", "none"))
    parser.add_argument(
        "--framework-rebuild",
        action="store_true",
        help="Rebuild X and p in the selected wire format with the framework callback",
    )
    parser.add_argument("--swiglu-limit", type=float, default=0.0)
    parser.add_argument("--max-recv-tokens", type=int)
    parser.add_argument("--runtime-timeout", type=int, default=120, help="SymmBuffer bootstrap timeout in seconds")
    parser.add_argument("--topk-weight-dtype", choices=("bf16", "fp32"), default="fp32")
    parser.add_argument("--topk-weight-values", choices=("bf16-rounded", "full"))
    parser.add_argument("--skip", choices=("precision", "performance"))
    parser.add_argument(
        "--kernel-benchmark",
        choices=("host", "device"),
        help="Measure individual training kernels after host rendezvous; device adds a barrier on the launch stream",
    )
    parser.add_argument("--timer", action="store_true")
    parser.add_argument(
        "--reverse-check",
        action="store_true",
        help="Bitwise-check three distinct microbatches in reverse backward order",
    )
    parser.add_argument(
        "--microbatches",
        type=int,
        default=0,
        help="Grouped performance run with prepared weights: N forwards, then N backwards in reverse",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if getattr(args, "zero_routed_w2", False):
        if args.skip != "performance" or args.timer or args.shared_expert == "off":
            parser.error("--zero-routed-w2 requires --skip performance, a shared expert and no --timer")
    if hasattr(args, "shared_dx_reference"):
        if args.shared_expert == "off" or args.shared_precision != "mxfp8" or args.shared_backward != "fused":
            parser.error("--shared-dx-reference requires MXFP8 shared experts and fused backward")
        if args.skip == "precision":
            parser.error("--shared-dx-reference requires precision validation")
    if args.shared_gmm1_save_type is None:
        args.shared_gmm1_save_type = "bf16" if args.save_shared_gate_up else "none"
    elif not args.save_shared_gate_up and args.shared_gmm1_save_type != "none":
        parser.error("--no-save-shared-gate-up conflicts with saving shared GMM1")
    args.save_shared_gate_up = args.shared_gmm1_save_type != "none"
    if (
        args.shared_expert == "separate"
        and args.shared_backward == "framework"
        and args.shared_gmm1_save_type == "mxfp8"
    ):
        parser.error("Use an operator-managed shared forward or backward to test shared MXFP8 saving")
    if args.kernel_benchmark and args.microbatches:
        parser.error("--kernel-benchmark uses one independent forward/backward pair")
    if args.timer and not args.microbatches and not args.kernel_benchmark:
        args.microbatches = 3
    if args.check_row_major_routed and (args.skip == "precision" or args.weight_quant != "2d"):
        parser.error("--check-row-major-routed requires precision validation and 2D weight quantization")
    if args.routed_weight_layout == "row-major" and args.weight_quant != "2d":
        parser.error("--routed-weight-layout row-major requires 2D weight quantization")
    if args.check_row_major_routed and args.routed_weight_layout == "row-major":
        parser.error("--check-row-major-routed compares row-major against a canonical baseline")
    if args.reverse_check and args.skip == "precision":
        parser.error("--reverse-check requires precision validation")
    if args.microbatches < 0:
        parser.error("--microbatches must be nonnegative")
    if args.framework_rebuild and args.save_dispatched_x:
        parser.error("--framework-rebuild requires --no-save-dispatched-x")
    if args.topk_weight_values is None:
        args.topk_weight_values = "bf16-rounded" if args.topk_weight_dtype == "bf16" else "full"
    if args.topk_weight_dtype == "bf16" and args.topk_weight_values != "bf16-rounded":
        parser.error("BF16 TopK weights require bf16-rounded values")
    if min(args.loops, args.seq, args.topk, args.expert_per_rank) < 1 or args.warmup < 0:
        parser.error("Shape and sample counts must be positive; warmup may be zero")
    return args


def dx_error_summary(actual, split):
    """Compare final BF16 dX against the split oracle, counting raw BF16 bit differences."""
    import math
    import torch

    if actual.shape != split.shape or actual.dtype != torch.bfloat16 or split.dtype != torch.bfloat16:
        raise ValueError("Expected two matching BF16 input gradients")
    a, b = (x.detach().contiguous().cpu().view(-1) for x in (actual, split))
    changed = int((a.view(torch.int16) != b.view(torch.int16)).sum())
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Nonfinite final dX in shared projection comparison")
    sum_abs = sum_sq = ref_sq = max_abs = max_rel = 0.0
    zero_changes = 0
    for x, y in zip(a.split(1 << 20), b.split(1 << 20)):
        ref = y.double().abs()
        err = (x.double() - y.double()).abs()
        nz = ref != 0
        zero_changes += int(((~nz) & (err != 0)).sum())
        sum_abs += err.sum().item()
        sum_sq += err.square().sum().item()
        ref_sq += ref.square().sum().item()
        max_abs = max(max_abs, err.max().item())
        max_rel = max(max_rel, torch.where(nz, err / ref, 0.0).max().item())
    return dict(
        numel=a.numel(),
        different_elements=changed,
        different_fraction=changed / a.numel(),
        max_abs=max_abs,
        mean_abs=sum_abs / a.numel(),
        rmse=math.sqrt(sum_sq / a.numel()),
        max_rel_nonzero=max_rel,
        changed_from_zero=zero_changes,
        relative_l2=math.sqrt(sum_sq / ref_sq) if ref_sq else None,
        sum_abs=sum_abs,
        sum_sq_error=sum_sq,
        sum_sq_reference=ref_sq,
    )


def clip_shared_inputs(gate, up, limit):
    """Only strict overflows block derivatives, including for rounded MXFP8 input."""
    import torch

    if limit > 0:
        gate = torch.where(gate > limit, limit, gate)
        up = torch.where(up > limit, limit, torch.where(up < -limit, -limit, up))
    return gate, up


def kernel_samples(step, warmup, loops, path, microbatches=1):
    import torch
    import torch.distributed as dist
    from torch_npu import profiler

    with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU]) as prof:
        dist.barrier()
        for _ in range(warmup + loops):
            step()
            torch.npu.synchronize()
    prof.export_chrome_trace(str(path))
    data = json.loads(path.read_bytes())
    events = data if isinstance(data, list) else data["traceEvents"]
    samples = {}
    for scope, name in (("forward", "mega_moe_w8a8_training_forward"), ("backward", "mega_moe_w8a8_backward")):
        launches = [
            ev
            for ev in events
            if ev.get("ph") == "X"
            and name in ev.get("name", "")
            and ev.get("args", {}).get("Task Type", "").startswith("KERNEL")
        ]
        if len(launches) != (warmup + loops) * microbatches:
            raise ValueError(f"{path}: unexpected number of {name} launches: {len(launches)}")
        ordered = sorted(launches, key=lambda ev: float(ev["ts"]))
        durations = [float(ev["dur"]) / 1000 for ev in ordered[warmup * microbatches :]]
        if scope == "backward" and microbatches > 1:
            durations = [
                t for i in range(0, len(durations), microbatches) for t in reversed(durations[i : i + microbatches])
            ]
        samples[scope] = durations
    samples["complete"] = [a + b for a, b in zip(samples["forward"], samples["backward"], strict=True)]
    return samples


def regression_routes(inputs, args, world):
    """Random expert counts with a provable per-rank receive bound.

    One selected expert per rank preserves EP8/TopK8 and the frozen32768-row
    receive allocation while exercising expert skew, empty experts and tails.
    """
    import torch

    if args.topk != world or args.expert_per_rank != 8:
        raise ValueError("Rank-balanced regression routes require TopK=EP and8 local experts")
    rows = world * args.seq
    generator = torch.Generator().manual_seed(args.seed + 81273)
    local = torch.randint(8, (rows, world), generator=generator)
    if args.routing_mode == "rank-balanced-empty":
        local.remainder_(7)
    elif args.routing_mode == "rank-balanced-tails":
        counts = [0, 1, 31, 32, 63, 64, 127, rows - 318]
        if counts[-1] < 0:
            raise ValueError("Tail routing requires at least318 global tokens")
        values = torch.repeat_interleave(torch.arange(8), torch.tensor(counts))
        for peer in range(world):
            local[:, peer] = values[torch.randperm(rows, generator=generator)]
    ids = local + torch.arange(world)[None, :] * args.expert_per_rank
    order = torch.rand((rows, world), generator=generator).argsort(1)
    ids = ids.gather(1, order).to(torch.int32)
    counts = torch.bincount(ids.long().flatten(), minlength=world * args.expert_per_rank)
    received = counts.reshape(world, args.expert_per_rank).sum(1)
    if args.max_recv_tokens is not None and int(received.max()) > args.max_recv_tokens:
        raise ValueError("Regression routes exceed the declared receive allocation")
    inputs["ids"] = ids
    inputs["all_counts"] = counts
    inputs["source_to_destination_rows"] = torch.stack(
        [torch.bincount(part.long().flatten() // args.expert_per_rank, minlength=world) for part in ids.split(args.seq)]
    )
    return inputs


def main():
    args = arguments()
    # Run the public wheel with the same CPU input snapshots and route combine as the BF16 device suite.
    test_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(test_dir.parents[2]))
    sys.path.insert(0, str(test_dir / "bf16"))
    import torch
    import torch.distributed as dist
    from deep_ep_experimental.megamoe import SymmBuffer, fp8_fp4_mega_moe, prepare_w8a8_weights
    from experiments.megamoe.tests.bf16.test_mega_moe import make_inputs
    from experiments.megamoe.tests.bf16.accuracy import combine_baseline
    from experiments.megamoe.tests.bf16.npu_baseline import run_shared_bf16_reference, shared_bf16_activation
    from experiments.megamoe.tests.bf16.perf_compare import event_stats
    from experiments.megamoe.tests.w8a8.dispatch_rebuild import digest, make_rebuilder
    from experiments.megamoe.tests.w8a8.training_reference import (
        SharedMXLinear,
        run_reference,
        run_shared_mx_reference,
        weight_quantizer,
    )
    from experiments.megamoe.tests.w8a8.grouped_timing import BranchTimers, aligned_native_launches, grouped_samples
    from experiments.megamoe.tests.w8a8.block_weights import (
        BlockWeights,
        routed_layout_info,
        row_major_operands,
        w8a8_module,
    )

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    group = dist.group.WORLD
    report_group = dist.new_group(backend="gloo")
    rank, world = group.rank(), group.size()
    args.output.mkdir(exist_ok=True, parents=True)
    args.inference = False
    precision = args.skip != "precision"
    branch = BranchTimers()
    op = None
    weight_hooks = ExitStack()
    try:
        regression_routing = args.routing_mode.startswith("rank-balanced-")
        routing_mode = args.routing_mode
        if regression_routing:
            args.routing_mode = "balanced"
        inputs = make_inputs(args, rank, world, global_tokens=precision)
        if getattr(args, "zero_routed_w2", False):
            inputs["w2"].zero_()
        args.routing_mode = routing_mode
        if regression_routing:
            if not precision:
                raise ValueError("Rank-balanced regression requires precision mode")
            regression_routes(inputs, args, world)
        selection = slice(rank * args.seq, (rank + 1) * args.seq) if precision else slice(None)
        x, ids, p, dy = (inputs[name][selection].npu() for name in ("x", "ids", "p", "dy"))
        master_dtype = torch.float32 if args.routed_master_dtype == "fp32" else torch.bfloat16
        w1, w2 = (inputs[name].to(device=x.device, dtype=master_dtype) for name in ("w1", "w2"))
        shared_weights = ()
        if args.shared_expert != "off":
            g = torch.Generator().manual_seed(args.seed + 758)
            shared_weights = tuple(
                (torch.randn(shape, generator=g) / (shape[-1] ** 0.5)).bfloat16().npu()
                for shape in ((1, 2 * args.ffn, args.hidden), (1, args.hidden, args.ffn))
            )
        leaves = (x, p, w1, w2, *shared_weights)
        for tensor in leaves:
            tensor.requires_grad_()
        shared_blocks = None
        reference_weight_quant = weight_quantizer(args.weight_quant)
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        prepared_weights = prepare_w8a8_weights(w1, w2, weight_quant=args.weight_quant)
        if args.weight_quant == "2d":
            if shared_weights and args.shared_precision == "mxfp8":
                shared_blocks = BlockWeights()
                with torch.no_grad():
                    shared_blocks.prepare(shared_weights[0], shared_gate_up=True)
                    shared_blocks.prepare(shared_weights[1])
        end.record()
        end.synchronize()
        prepare_ms = start.elapsed_time(end)

        external_forward = args.shared_expert == "separate" and args.shared_backward == "fused"
        operator_shared = args.shared_expert == "fused" or external_forward
        op = SymmBuffer(
            group,
            world * args.expert_per_rank,
            args.seq,
            args.topk,
            args.hidden,
            args.ffn,
            mma_type="fp8xfp8",
            ranks_per_node=int(os.environ.get("LOCAL_WORLD_SIZE", "8")),
            timeout=args.runtime_timeout,
            need_grad=True,
            num_shared_experts=int(operator_shared),
            shared_precision=args.shared_precision,
            shared_gmm1_save_type=args.shared_gmm1_save_type,
            max_recv_tokens=args.max_recv_tokens,
            gmm1_save_type=args.save_gmm1_output,
            save_dispatched_x=args.save_dispatched_x,
            dispatch_bf16=args.dispatch_bf16,
            forward_dispatch=args.forward_dispatch,
            forward_combine=args.forward_combine,
            backward_redispatch=args.backward_redispatch,
            backward_dispatch=args.backward_dispatch,
            backward_combine=args.backward_combine,
        )
        _w8a8 = w8a8_module(op)
        if shared_blocks is not None:
            shared_blocks.install(weight_hooks, op)
        elif shared_weights and args.shared_precision == "mxfp8":
            # Preserve the explicit 1D profiling and precision control on newer wheels.
            if hasattr(_w8a8, "_shared_weight_operand"):
                weight_hooks.enter_context(patch.object(_w8a8, "_shared_weight_operand", _w8a8._shared_operand))
        op.x, op.topk_idx, op.topk_weights = x, ids, p
        if args.framework_rebuild:
            replay_stream = torch.npu.Stream()
            rebuild, _ = make_rebuilder(group, x, ids, p, args.expert_per_rank, dispatch_bf16=args.dispatch_bf16)

        def activate(gate, up, limit=args.swiglu_limit):
            import torch_npu

            if args.shared_activation == "fsdpturbo-clipped" and limit > 0:
                from fsdp_turbo.ops.clipped_swiglu import clipped_swiglu

                return clipped_swiglu(torch.cat((gate, up), dim=-1), limit)
            gate, up = clip_shared_inputs(gate, up, limit)
            return torch_npu.npu_swiglu(torch.cat((gate, up), dim=-1), dim=-1)

        shared_stream = torch.npu.Stream() if shared_weights else None
        if external_forward:
            enqueue_shared_forward = _w8a8.enqueue_shared_forward

            if args.shared_precision != "mxfp8":
                raise ValueError("Independent shared forward uses MXFP8")

            def framework_forward(xx, a, b, save, limit):
                with branch.on_stream("framework_shared_forward", shared_stream):
                    return enqueue_shared_forward(shared_stream, lambda g, u: activate(g, u, limit), xx, a, b, save)

            op.shared_forward = framework_forward
        if args.shared_expert == "fused" and args.shared_backward == "framework":
            enqueue_shared_backward = _w8a8.enqueue_shared_backward

            if args.shared_precision != "mxfp8":
                raise ValueError("Use --shared-backward fused for the BF16 shared baseline")

            def framework_backward(xx, a, b, z, grad, limit):
                with branch.on_stream("framework_shared_backward", shared_stream):
                    return enqueue_shared_backward(shared_stream, lambda g, u: activate(g, u, limit), xx, a, b, z, grad)

            op.shared_backward = framework_backward
        op.prepare(args.seq)

        grad_dtype = torch.float32 if args.weight_grad_dtype == "fp32" else torch.bfloat16
        fused_shared = operator_shared and args.shared_backward == "fused"

        def make_grad_destinations():
            weights = (w1, w2, *shared_weights) if fused_shared else (w1, w2)
            sizes = [w.numel() for w in weights]
            slab = torch.empty(sum(sizes), dtype=grad_dtype, device=x.device)
            return tuple(dest.view(w.shape) for dest, w in zip(slab.split(sizes), weights, strict=True))

        grad_destinations = make_grad_destinations() if args.weight_grad_out else ()

        def get_gradients(output, params, grad, destinations=grad_destinations):
            if not destinations:
                return torch.autograd.grad(output, params, grad)
            skip = 2 + len(destinations)
            dx, dp, *remaining = torch.autograd.grad(output, (*params[:2], *params[skip:]), grad)
            return dx, dp, *destinations, *remaining

        def local_mlp(local_x, local_w1, local_w2, *, reference=False):
            import torch.nn.functional as F

            gate_weight, up_weight = local_w1[0].chunk(2)
            if args.shared_precision == "mxfp8":
                quant = reference_weight_quant if reference else (shared_blocks.get if shared_blocks else None)

                def project(x, w):
                    return SharedMXLinear.apply(x, w, quant)
            else:
                project = F.linear
            activation = activate(project(local_x, gate_weight).float(), project(local_x, up_weight).float())
            return project(activation.bfloat16(), local_w2[0])

        class SharedBackwardOrder(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, routed, caller, shared_stream):
                ctx.caller, ctx.shared_stream = caller, shared_stream
                return x.view_as(x)

            @staticmethod
            def backward(ctx, grad):
                ctx.caller.wait_stream(ctx.shared_stream)
                return grad, None, None, None

        if args.routed_weight_layout == "row-major":
            active_routed = (w1.transpose(1, 2), w2.transpose(1, 2))
            active_operands = row_major_operands(prepared_weights)

            def active_provider():
                recompute = op.gmm1_save_type == "none"
                return row_major_operands(prepared_weights, backward=True, recompute=recompute), None

            active_destinations = (
                tuple(d.view(w.shape) for d, w in zip(grad_destinations[:2], active_routed, strict=True))
                + grad_destinations[2:]
                if grad_destinations
                else ()
            )
            active_leaves = (x, p, *active_routed, *shared_weights)
        else:
            active_routed = (w1, w2)
            active_operands = prepared_weights
            active_provider = None
            active_destinations = grad_destinations
            active_leaves = leaves

        def forward(
            with_counts=False,
            *,
            destinations=active_destinations,
            routed=active_routed,
            operands=active_operands,
            provider=active_provider,
        ):
            y = torch.empty_like(x)
            counts = torch.zeros(args.expert_per_rank, dtype=torch.int32, device=x.device) if with_counts else None
            if args.framework_rebuild:
                rebuilt = completion = None

                def prefetch(grad=None):
                    nonlocal rebuilt, completion
                    if rebuilt is None:
                        replay_stream.wait_stream(torch.npu.current_stream())
                        with torch.npu.stream(replay_stream), branch.on_stream("redispatch", replay_stream):
                            rebuilt = rebuild()
                            completion = replay_stream.record_event()
                    return grad

                def consume():
                    prefetch()
                    caller = torch.npu.current_stream()
                    caller.wait_event(completion)
                    for tensor in rebuilt:
                        tensor.record_stream(caller)
                    return rebuilt

                op.dispatch_rebuilder = consume
            if shared_weights and not operator_shared:
                caller = torch.npu.current_stream()
                shared_stream.wait_stream(caller)
            fp8_fp4_mega_moe(
                y,
                *routed,
                op,
                *(shared_weights if operator_shared else ()),
                cumulative_local_expert_recv_stats=counts,
                activation_clamp=args.swiglu_limit,
                prepared_weights=operands,
                backward_weights_provider=provider,
                weight_grad_dtype=grad_dtype,
                weight_grad_out=destinations or None,
            )
            if shared_weights and not operator_shared:
                with torch.npu.stream(shared_stream), branch.on_stream("framework_shared_forward", shared_stream):
                    # The framework accumulates the two shared input gradients before the routed residual.
                    shared_x = SharedBackwardOrder.apply(x, y, caller, shared_stream)
                    sw = tuple(w.view_as(w) for w in shared_weights) if args.microbatches else shared_weights
                    if args.save_shared_gate_up:
                        sy = local_mlp(shared_x, *sw)
                    else:
                        from torch.utils.checkpoint import checkpoint

                        sy = checkpoint(local_mlp, shared_x, *sw, use_reentrant=False)
                    if args.microbatches:
                        branch.watch_shared_backward(sy, (shared_x, *sw), shared_stream)
                caller.wait_stream(shared_stream)
                sy.record_stream(caller)
                y = (y.float() + sy.float()).bfloat16()
            if args.framework_rebuild:
                y.register_hook(prefetch)
                op.dispatch_rebuilder = None
            return y, counts

        names = ("y", "dx", "dtopk_weights", "dw1", "dw2") + (("shared_dw1", "shared_dw2") if shared_weights else ())

        def step(with_counts=False, *, destinations=active_destinations):
            y, counts = forward(with_counts, destinations=destinations)
            result = dict(zip(names, (y, *get_gradients(y, active_leaves, dy, destinations)), strict=True))
            if with_counts:
                result["counts"] = counts
            return result

        report = {
            "rank": rank,
            "symmetric_window_bytes": op._runtime.native.capacity,
            "udma_stages": op._udma_stages,
            "routed_weight_layout": routed_layout_info(
                args.routed_weight_layout,
                op.gmm1_save_type,
                active_operands,
                prepared_weights,
            ),
        }
        if regression_routing:
            report["regression_expert_counts"] = (
                inputs["all_counts"].reshape(world, args.expert_per_rank)[rank].tolist()
            )
            report["regression_receive_bound"] = world * args.seq
        report["weight_quant_ms"] = {"prepare_both_directions": [prepare_ms]}

        def comparable(name, value, expected):
            # The older BF16 shared projection reference writes BF16 wgrad.
            if (
                args.shared_precision == "bf16"
                and name.startswith("shared_dw")
                and value.dtype == torch.float32
                and expected.dtype == torch.bfloat16
            ):
                return value.bfloat16()
            return value

        def matches(name, value, expected, raw_hash=None):
            converted = comparable(name, value, expected)
            return (
                converted.dtype == expected.dtype
                and converted.shape == expected.shape
                and (
                    (raw_hash if raw_hash is not None and converted is value else digest(converted)) == digest(expected)
                )
            )

        dx_reference = getattr(args, "shared_dx_reference", None)
        dx_mode = "split"
        if precision and fused_shared and args.shared_precision == "mxfp8":
            dx_mode = "both" if dx_reference else "merged"
            report["shared_dx_reference"] = dx_reference or dx_mode

        def make_reference(cpu_inputs, local_x, local_dy):
            partial = run_reference(
                cpu_inputs,
                x.device,
                rank * args.expert_per_rank,
                args.save_gmm1_output,
                args.swiglu_limit,
                x_wire="bf16" if args.dispatch_bf16 else "mxfp8",
                weight_quant=reference_weight_quant,
                weight_grad_dtype=grad_dtype,
            )
            reference = combine_baseline(partial, args, rank, world, x.device, group=report_group)
            if getattr(args, "zero_routed_w2", False):
                report["zero_routed_w2"] = True
                report["routed_dx_nonzero"] = int(torch.count_nonzero(reference["dx"].float()))
                if report["routed_dx_nonzero"]:
                    raise AssertionError("Zeroed routed W2 produced nonzero reference dX")
            reference["counts"] = partial["counts"].int()
            if shared_weights:
                if operator_shared and args.shared_precision == "bf16":
                    sy, sdx, sdw1, sdw2 = run_shared_bf16_reference(
                        local_x,
                        *shared_weights,
                        local_dy,
                        lambda g, u: shared_bf16_activation(g, u, args.swiglu_limit, w8a8=True),
                        save_mode=args.shared_gmm1_save_type,
                        limit=args.swiglu_limit,
                    )
                elif operator_shared:
                    sy, sdx, sdw1, sdw2 = run_shared_mx_reference(
                        local_x,
                        *shared_weights,
                        local_dy,
                        args.swiglu_limit,
                        weight_quant=reference_weight_quant,
                        weight_grad_dtype=grad_dtype if fused_shared else torch.bfloat16,
                        forward_activation=activate if external_forward else None,
                        backward_activation=None if fused_shared else activate,
                        save_mode=args.shared_gmm1_save_type,
                        dx_mode=dx_mode,
                    )
                else:
                    sy = local_mlp(local_x, *shared_weights, reference=True)
                    sdx, sdw1, sdw2 = torch.autograd.grad(sy, (local_x, *shared_weights), local_dy)
                reference["y"] = (reference["y"].float() + sy.detach().cpu().float()).bfloat16()
                if dx_reference is None:
                    reference["dx"] = (reference["dx"].float() + sdx.cpu().float()).bfloat16()
                else:
                    # Both alternatives use exactly the same routed residual and shared dZ.
                    routed = reference["dx"].float()
                    for mode, shared_dx in sdx.items():
                        reference["dx_" + mode] = (routed + shared_dx.cpu().float()).bfloat16()
                    reference["dx"] = reference["dx_" + dx_reference]
                reference["shared_dw1"], reference["shared_dw2"] = sdw1.cpu(), sdw2.cpu()
                del sy, sdx, sdw1, sdw2
            return reference

        if precision:
            # Native destinations preserve dW dtype through autograd in precision runs.
            validation_destinations = grad_destinations or make_grad_destinations()
            active_val_dest = (
                tuple(d.view(w.shape) for d, w in zip(validation_destinations[:2], active_routed, strict=True))
                + validation_destinations[2:]
                if args.routed_weight_layout == "row-major"
                else validation_destinations
            )
            reference = make_reference(inputs, x, dy)
            values = step(with_counts=True, destinations=active_val_dest)
            if args.routed_weight_layout == "row-major":
                for name in ("dw1", "dw2"):
                    values[name] = values[name].transpose(1, 2)
            report["output_sha256"] = {name: digest(value) for name, value in values.items()}
            report["weight_grad_dtypes"] = {name: str(value.dtype) for name, value in values.items() if "dw" in name}
            report["reference_weight_grad_dtypes"] = {
                name: str(reference[name].dtype) for name in report["weight_grad_dtypes"]
            }
            report["bitwise_equal"] = {
                name: matches(name, value, reference[name], report["output_sha256"][name])
                for name, value in values.items()
            }
            if dx_reference is not None:
                split, merged = reference["dx_split"], reference["dx_merged"]
                actual = values["dx"].detach().cpu()
                split_hash, merged_hash = digest(split), digest(merged)
                actual_hash = report["output_sha256"]["dx"]
                oracle_delta = dx_error_summary(merged, split)
                report["shared_dx_comparison"] = dict(
                    required=dx_reference,
                    split_sha256=split_hash,
                    merged_sha256=merged_hash,
                    matches_split=actual_hash == split_hash,
                    matches_merged=actual_hash == merged_hash,
                    merged_vs_split=oracle_delta,
                    actual_vs_split=oracle_delta if actual_hash == merged_hash else dx_error_summary(actual, split),
                )
                del split, merged, actual
            for name, same in report["bitwise_equal"].items():
                if same:
                    continue
                actual = comparable(name, values[name], reference[name]).detach().contiguous().cpu()
                expected = reference[name].detach().contiguous().cpu()
                if actual.dtype != expected.dtype or actual.shape != expected.shape:
                    report.setdefault("mismatch", {})[name] = {
                        "actual": str((actual.shape, actual.dtype)),
                        "expected": str((expected.shape, expected.dtype)),
                    }
                    continue
                width = actual.element_size()
                a, b = actual.view(torch.uint8).reshape(-1, width), expected.view(torch.uint8).reshape(-1, width)
                count, first = 0, None
                for start in range(0, len(a), 1 << 20):
                    end = start + (1 << 20)
                    different = (a[start:end] != b[start:end]).any(dim=1)
                    n = int(different.sum())
                    if n and first is None:
                        first = start + int(different.nonzero()[0].item())
                    count += n
                report.setdefault("mismatch", {})[name] = {
                    "elements": count,
                    "first_flat_index": first,
                    "actual": actual.flatten()[first].item(),
                    "expected": expected.flatten()[first].item(),
                }
            if args.check_row_major_routed:

                def provide_routed():
                    recompute = op.gmm1_save_type == "none"
                    return row_major_operands(prepared_weights, backward=True, recompute=recompute), None

                # The canonical run is already hashed. Reuse its dW slab with the Megatron master shapes.
                masters = (w1.transpose(1, 2), w2.transpose(1, 2))
                raw_dest = tuple(d.view(w.shape) for d, w in zip(validation_destinations[:2], masters, strict=True))
                raw_dest += validation_destinations[2:]
                output, counts = forward(
                    with_counts=True,
                    destinations=raw_dest,
                    routed=masters,
                    operands=row_major_operands(prepared_weights),
                    provider=provide_routed,
                )
                grads = get_gradients(output, (x, p, *masters, *shared_weights), dy, raw_dest)
                raw = dict(zip(names, (output, *grads), strict=True), counts=counts)
                for name in ("dw1", "dw2"):
                    raw[name] = raw[name].transpose(1, 2)
                report["row_major_bitwise_equal"] = {
                    name: digest(value) == report["output_sha256"][name] for name, value in raw.items()
                }
                del output, counts, raw, raw_dest, grads, masters
            if args.reverse_check:
                # Different X/p/dY make a stale source-replay generation visible.
                # Keep all three autograd states alive, then reverse the backward order.
                original = x, p, dy, leaves
                pending = []
                for microbatch in range(3):
                    case = dict(inputs)
                    if microbatch == 1:
                        case["x"] = -inputs["x"]
                        case["p"] = inputs["p"].flip(1)
                        case["dy"] = -inputs["dy"]
                    elif microbatch == 2:
                        case["x"] = (inputs["x"].roll(17, 0).float() * 32).bfloat16()
                        case["p"] = inputs["p"].roll(1, 1)
                        case["dy"] = inputs["dy"].roll(5, 0)
                    x, p, dy = (case[name][selection].npu().detach() for name in ("x", "p", "dy"))
                    x.requires_grad_()
                    p.requires_grad_()
                    leaves = (x, p, *active_routed, *shared_weights)
                    op.x, op.topk_weights = x, p
                    expected = reference if microbatch == 0 else make_reference(case, x, dy)
                    output, counts = forward(with_counts=True, destinations=active_val_dest)
                    pending.append((microbatch, output, counts, leaves, dy, expected))
                report["reverse_microbatches"] = []
                for microbatch, output, counts, case_leaves, grad, expected in reversed(pending):
                    grads = get_gradients(output, case_leaves, grad, active_val_dest)
                    values = dict(zip(names, (output, *grads), strict=True))
                    if args.routed_weight_layout == "row-major":
                        for name in ("dw1", "dw2"):
                            values[name] = values[name].transpose(1, 2)
                    values["counts"] = counts
                    checks = {name: matches(name, value, expected[name]) for name, value in values.items()}
                    report["reverse_microbatches"].append(
                        dict(
                            index=microbatch,
                            bitwise_equal=checks,
                            output_sha256={name: digest(value) for name, value in values.items()},
                        )
                    )
                report["reverse_microbatches_passed"] = all(
                    all(r["bitwise_equal"].values()) for r in report["reverse_microbatches"]
                )
                x, p, dy, leaves = original
                op.x, op.topk_weights = x, p
                del pending, case, expected, output, counts, case_leaves, grad, grads
            del values, reference, validation_destinations, active_val_dest
        del inputs
        if args.kernel_benchmark:
            from experiments.megamoe.tests.training_kernel_benchmark import device_entry, finish_previous, profile_calls

            def bench_forward():
                return forward()[0]

            def bench_backward(y):
                return get_gradients(y, active_leaves, dy, active_destinations)

            if args.skip != "performance":
                names = {"forward": "mega_moe_w8a8_training_forward", "backward": "mega_moe_w8a8_backward"}
                report["kernel_ms"] = profile_calls(
                    bench_forward, bench_backward, names, args, args.output / f"rank_{rank}_profiler.json", report_group
                )
                report["kernel_alignment"] = args.kernel_benchmark
            if args.timer:
                from deep_ep_experimental.megamoe.timer.bf16.capture import TimerCapture

                def snapshot():
                    finish_previous(report_group)
                    y, counts = forward(with_counts=True)
                    finish_previous(report_group)
                    return tuple(digest(t) for t in (y, counts, *bench_backward(y)))

                if args.kernel_benchmark == "device":
                    with device_entry("host"):
                        host_result = snapshot()
                with device_entry(args.kernel_benchmark):
                    plain = snapshot()
                    if args.kernel_benchmark == "device":
                        report["entry_exact"] = plain == host_result
                    with TimerCapture(op) as capture:
                        timed = snapshot()
                capture.export(args.output / "timer")
                report["timer_exact"] = plain == timed
        elif args.microbatches and (args.skip != "performance" or args.timer):
            grouped_samples(
                args,
                report,
                forward,
                lambda y: get_gradients(y, active_leaves, dy, active_destinations),
                shared_weights,
                branch,
                report_group,
                kernel_samples,
                op,
            )
        elif args.skip != "performance":
            for _ in range(args.warmup):
                step()
                torch.npu.synchronize()
            dist.barrier()
            torch.npu.reset_peak_memory_stats()
            samples = {scope: [] for scope in ("forward", "backward", "complete")}
            for _ in range(args.loops):
                start, mid, end = (torch.npu.Event(enable_timing=True) for _ in range(3))
                start.record()
                y, _ = forward()
                mid.record()
                get_gradients(y, active_leaves, dy, active_destinations)
                end.record()
                end.synchronize()
                for scope, a, b in (("forward", start, mid), ("backward", mid, end), ("complete", start, end)):
                    samples[scope].append(a.elapsed_time(b))
            stats = torch.npu.memory_stats()
            report["peak_bytes"] = {
                k: stats[k] for k in ("allocated_bytes.all.peak", "active_bytes.all.peak", "reserved_bytes.all.peak")
            }
            report["event_ms"] = samples
            with aligned_native_launches(op, report_group):
                report["kernel_ms"] = kernel_samples(
                    step, args.warmup, args.loops, args.output / f"rank_{rank}_profiler.json"
                )
            report["kernel_alignment"] = "native_launch_after_rank_barrier"
        reports = [None] * world
        dist.all_gather_object(reports, report, group=report_group)
        passed = all(
            all(r.get("bitwise_equal", {}).values())
            and all(r.get("row_major_bitwise_equal", {}).values())
            and r.get("timer_exact", True)
            and r.get("entry_exact", True)
            and r.get("reverse_microbatches_passed", True)
            for r in reports
        )
        if rank == 0:
            summary = {}
            for kind in ("event_ms", "kernel_ms", "weight_quant_ms"):
                if kind in report:
                    summary[kind] = {
                        scope: event_stats([max(v) for v in zip(*(r[kind][scope] for r in reports), strict=True)])
                        for scope in report[kind]
                    }
            if "peak_bytes" in report:
                summary["peak_bytes"] = {k: max(r["peak_bytes"][k] for r in reports) for k in report["peak_bytes"]}
            output = dict(passed=passed, ep=world, config=vars(args), rank_max_rounds=summary, ranks=reports)
            (args.output / "report.json").write_text(json.dumps(output, default=str, indent=2) + "\n")
            print(
                json.dumps(
                    dict(
                        passed=passed,
                        rank_max_p50_ms={
                            key: {scope: st["median"] for scope, st in scopes.items()}
                            for key, scopes in summary.items()
                            if key.endswith("_ms")
                        },
                    )
                ),
                flush=True,
            )
        if not passed:
            raise AssertionError(f"W8A8 validation failed: see {args.output / 'report.json'}")
    finally:
        weight_hooks.close()
        if op is not None:
            op.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
