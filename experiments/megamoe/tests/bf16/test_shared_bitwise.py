#!/usr/bin/env python3
# Copyright (c) 2026, Lu Lu

"""Compare fused or framework BF16 shared forward with independent NPU small ops."""

import argparse
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--ffn", type=int, default=3072)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--expert-per-rank", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--routing-mode", choices=("balanced", "random"), default="balanced")
    parser.add_argument("--save-gmm1-output", choices=("bf16", "mxfp8", "none"), default="bf16")
    parser.add_argument("--save-shared-gate-up", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shared-gmm1-save-type", choices=("bf16", "mxfp8", "none"))
    parser.add_argument("--shared-forward", choices=("fused", "framework"), default="fused")
    parser.add_argument("--save-dispatched-x", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--swiglu-limit", type=float, default=10.0)
    parser.set_defaults(
        data_profile="random",
        inference=False,
        topk_weight_dtype="bf16",
        topk_weight_values="bf16-rounded",
        routed_scaling_factor=1.5,
    )
    args = parser.parse_args()
    if args.shared_gmm1_save_type is None:
        args.shared_gmm1_save_type = "bf16" if args.save_shared_gate_up else "none"
    elif not args.save_shared_gate_up and args.shared_gmm1_save_type != "none":
        parser.error("--no-save-shared-gate-up conflicts with saving shared GMM1")
    args.save_shared_gate_up = args.shared_gmm1_save_type != "none"
    return args


def run_check(args, group, report_group, device):
    import torch
    from deep_ep_experimental.megamoe import SymmBuffer, bf16_mega_moe

    from accuracy import combine_baseline
    from npu_baseline import run_baseline, run_shared_bf16_reference, shared_bf16_activation
    from precision_metrics import compare_bits
    from test_mega_moe import make_inputs

    def activate(gate, up):
        return shared_bf16_activation(gate, up, args.swiglu_limit)

    rank, world = group.rank(), group.size()
    inputs = make_inputs(args, rank, world)
    partial = run_baseline(inputs, device, rank * args.expert_per_rank, args.save_gmm1_output, args.swiglu_limit)
    reference = combine_baseline(partial, args, rank, world, device, group=report_group)
    reference["counts"] = partial["counts"].int()
    capacity = int(inputs["all_counts"].reshape(world, args.expert_per_rank).sum(dim=1).max())
    rows = slice(rank * args.seq, (rank + 1) * args.seq)
    x, ids, p, dy = (inputs[name][rows].to(device) for name in ("x", "ids", "p", "dy"))
    w1, w2 = (inputs[name].to(device) for name in ("w1", "w2"))
    del inputs, partial
    rng = torch.Generator().manual_seed(args.seed + 758)
    shared_w1, shared_w2 = (
        (torch.randn(shape, generator=rng) / shape[-1] ** 0.5).bfloat16().to(device)
        for shape in ((1, 2 * args.ffn, args.hidden), (1, args.hidden, args.ffn))
    )
    leaves = (x, p, w1, w2, shared_w1, shared_w2)
    for tensor in leaves:
        tensor.requires_grad_()

    sy, sdx, sdw1, sdw2 = run_shared_bf16_reference(
        x,
        shared_w1,
        shared_w2,
        dy,
        activate,
        save_mode=args.shared_gmm1_save_type,
        limit=args.swiglu_limit,
    )
    reference["y"] = (reference["y"].float() + sy.cpu().float()).bfloat16()
    reference["dx"] = (reference["dx"].float() + sdx.cpu().float()).bfloat16()
    reference.update(shared_dw1=sdw1.cpu(), shared_dw2=sdw2.cpu())

    buffer = SymmBuffer(
        group,
        args.expert_per_rank * world,
        args.seq,
        args.topk,
        args.hidden,
        args.ffn,
        mma_type="bf16xbf16",
        need_grad=True,
        max_recv_tokens=capacity,
        num_shared_experts=1,
        gmm1_save_type=args.save_gmm1_output,
        shared_gmm1_save_type=args.shared_gmm1_save_type,
        save_dispatched_x=args.save_dispatched_x,
        ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
    )
    buffer.x, buffer.topk_idx, buffer.topk_weights = x, ids, p
    if args.shared_forward == "framework":
        stream = torch.npu.Stream()

        def shared_forward(source, a, down, save, *, limit):
            caller = torch.npu.current_stream(source.device)
            stream.wait_stream(caller)
            with torch.npu.stream(stream):
                for tensor in (source, a, down):
                    tensor.record_stream(stream)
                gate, up = (torch.nn.functional.linear(source, w) for w in a[0].chunk(2))
                hp = shared_bf16_activation(gate.float(), up.float(), limit).bfloat16()
                output = torch.nn.functional.linear(hp, down[0])
                raw = torch.stack((gate, up)) if save else None
                ready = stream.record_event()

            def finish():
                caller.wait_event(ready)
                output.record_stream(caller)
                if raw is not None:
                    raw.record_stream(caller)
                return output, raw

            return finish

        buffer.shared_forward = shared_forward
    y = torch.empty_like(x)
    counts = torch.zeros(args.expert_per_rank, dtype=torch.int32, device=device)
    bf16_mega_moe(
        y,
        w1,
        w2,
        buffer,
        shared_w1,
        shared_w2,
        cumulative_local_expert_recv_stats=counts,
        activation_clamp=args.swiglu_limit,
    )
    grads = torch.autograd.grad(y, leaves, dy)
    names = ("dx", "dtopk_weights", "dw1", "dw2", "shared_dw1", "shared_dw2")
    outputs = dict(y=y, counts=counts, **dict(zip(names, grads, strict=True)))
    checks = {name: compare_bits(value, reference[name]) for name, value in outputs.items()}
    buffer.destroy()
    return {"rank": rank, "bitwise": checks, "passed": all(check["passed"] for check in checks.values())}


def main():
    args = parse_args()
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    from precision_metrics import write_report

    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    try:
        report_group = dist.new_group(backend="gloo")
        result = run_check(args, dist.group.WORLD, report_group, device)
        ranks = [None] * dist.get_world_size()
        dist.all_gather_object(ranks, result, group=report_group)
        passed = all(rank["passed"] for rank in ranks)
        if dist.get_rank() == 0:
            args.output.mkdir(parents=True, exist_ok=True)
            config = {key: value for key, value in vars(args).items() if key != "output"}
            path = args.output / "report.json"
            write_report(path, {"passed": passed, "world_size": len(ranks), "config": config, "ranks": ranks})
            print(f"BF16 shared bitwise {'PASS' if passed else 'FAIL'} {path}", flush=True)
    finally:
        dist.destroy_process_group()
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
