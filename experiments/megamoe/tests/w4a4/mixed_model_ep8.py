"""EP8 serial A8W4 main/draft accuracy and NPU-event latency check.

Run with torchrun --nproc-per-node=8 and a DEEPEP_SHMEM_ENDPOINT. Run --case mte
first, then --case auto and --case ll with the same --output on a UDMA host.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import StoreGroup, SymmBuffer, fp8_fp4_mega_moe
from npu_cascade import build_batches, forward, prepare_weights, raw_weights, relative_errors


def timed(group, call, label, samples):
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for _ in range(8):
        call()
    torch.npu.synchronize()
    group.barrier(label)
    times = []
    for _ in range(samples):
        start.record()
        for _ in range(4):
            call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / 4)
    return times


def run(group, args):
    assert group.size() == 8
    rank = group.rank()
    models = {}
    batches, weights = {}, {}
    sizes = [512, 2048, 2304, 4096, 8192, 512]
    for role, experts, k, seed in (("main", 384, 6, 1234), ("draft", 128, 3, 177)):
        model = dict(num_experts=experts, num_topk=k, hidden=5120, intermediate_hidden=2304, num_shared_experts=1)
        models[role] = model
        cfg = dict(model=model, seed=seed, bs_values=sorted(set(sizes)) if role == "main" else [128])
        batches[role] = build_batches(group, cfg, "balanced")
        weights[role] = prepare_weights(raw_weights(cfg, rank, "a8w4", 8), "a8w4")
    cap = 256 if args.case == "ll" else 2048
    # URMA and MTE use different rounding and scale rules for preweighted
    # activations. Isolate the effect of sharing by replaying each role alone.
    standalone = {}
    for role, capacity in (("main", 8192), ("draft", cap)):
        single = SymmBuffer(
            dist.group.WORLD,
            **models[role],
            num_max_tokens_per_rank=capacity,
            ranks_per_node=8,
            route_weight_before_quant=True,
            variable_token_counts=True,
        )
        try:
            for rows, batch in batches[role].items():
                single.prepare(rows)
                output, status = forward(single, "a8w4", batch, weights[role], 10.0, preflight=False)
                assert status["passed"], status
                selected = "ll" if status["last_launched_ll"] else status["backend"]
                standalone[role, rows] = (selected, output)
        finally:
            single.destroy()
        group.barrier("standalone " + role)
    owner = SymmBuffer.mixed_model(
        dist.group.WORLD,
        **models["main"],
        num_max_tokens_per_rank=8192,
        modes=("a8w4",),
        draft=dict(**models["draft"], num_max_tokens_per_rank=cap),
        ranks_per_node=8,
    )
    try:
        for step, bs in enumerate(sizes):
            for role, rows in (("main", bs), ("draft", 128)):
                label = f"{step}-{role}-{rows}"
                model = getattr(owner, role)
                view = model.a8w4
                batch = batches[role][rows]
                model.prepare(rows)
                ref, report = forward(view, "a8w4", batch, weights[role], 10.0, preflight=False)
                path = "ll" if report["last_launched_ll"] else report["backend"]
                expected = "mte_optimized"
                if role == "draft" and args.case == "ll":
                    expected = "ll"
                if role == "main" and args.case != "mte" and rows >= 2304:
                    expected = "urma"
                assert report["passed"] and path == expected, (expected, report)
                assert view._plan.workspace_tensor.data_ptr() == owner.a8w4._shared_workspace.data_ptr()
                y = torch.empty((rows, view.hidden), device="npu", dtype=torch.bfloat16)
                routed, shared = weights[role]

                def call():
                    fp8_fp4_mega_moe(y, *routed, view, activation_clamp=10.0, **shared)

                times = timed(group, call, label, args.samples)
                actual = y.cpu()
                repeat = relative_errors(actual, ref)
                assert repeat["passed"], repeat
                file = args.output / f"{rank}-{role}-{rows}.bin"
                if args.case == "mte" and step != len(sizes) - 1 and (role == "main" or step == 0):
                    ref.view(torch.int16).numpy().tofile(file)
                baseline = torch.from_numpy(np.fromfile(file, np.int16)).view(torch.bfloat16).reshape(ref.shape)
                cross = relative_errors(actual, baseline)
                selected, isolated = standalone[role, rows]
                assert path == selected, (path, selected)
                check = relative_errors(actual, isolated)
                assert check["passed"], check
                if path == "mte_optimized":
                    assert cross["passed"], cross
                digest = hashlib.sha256()
                for tensor in (*batch.x8, batch.ids, batch.weights):
                    digest.update(tensor.tobytes())
                result = dict(
                    label=label,
                    backend=path,
                    times=times,
                    inputs=digest.hexdigest(),
                    max_token=check["worst_relative_rmse"],
                    same=bool(torch.equal(actual.view(torch.int16), isolated.view(torch.int16))),
                    vs_mte=cross["worst_relative_rmse"],
                    isolated_vs_mte=relative_errors(isolated, baseline)["worst_relative_rmse"],
                    repeat=repeat["worst_relative_rmse"],
                    heap=owner.symmetric_buffer_bytes,
                    workspace=view.workspace_bytes,
                )
                records = group.all_gather(result, label)
                if rank == 0:
                    slowest = np.max([r["times"] for r in records], axis=0)
                    print(label, path, np.percentile(slowest, [50, 95]), flush=True)
                    with (args.output / (args.tag + ".jsonl")).open("a") as stream:
                        print(json.dumps(records), file=stream)
    finally:
        owner.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("mte", "auto", "ll"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tag", default="results")
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if args.samples < 1 or not args.tag or Path(args.tag).name != args.tag:
        parser.error("Use a positive sample count and a simple run name")
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["DEEPEP_MEGAMOE_BACKEND"] = "mte" if args.case == "mte" else "auto"
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env(timeout=200)
    try:
        dist.init_process_group("gloo")
        with torch.no_grad():
            run(group, args)
        dist.destroy_process_group()
        group.close()
        if group.rank() == 0:
            print("SUCCESS", args.tag, flush=True)
    except BaseException as exc:
        group.abort(str(exc))
        raise
