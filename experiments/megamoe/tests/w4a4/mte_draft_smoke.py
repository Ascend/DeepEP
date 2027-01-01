"""Exercise ordinary MTE epoch wrap and segmented W4 returns with two models.

Run with torchrun and a reachable DEEPEP_SHMEM_ENDPOINT. For example use
--bs 64 --capacity 256 for cross-host Decode or --bs 8192 for Prefill.
"""

import argparse
import json
import os
from contextlib import ExitStack

import torch
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import StoreGroup, SymmBuffer
from npu_cascade import build_batches, forward, prepare_weights, raw_weights, relative_errors, standalone


def config(experts, k, seed, rows):
    model = dict(num_experts=experts, num_topk=k, hidden=5120, intermediate_hidden=2304, num_shared_experts=1)
    return dict(model=model, seed=seed, bs_values=[rows], route_weight_before_quant=True)


def exercise(group, rows, capacity, modes):
    configs = {"main": config(384, 6, 1234, rows), "draft": config(128, 3, 177, rows)}
    batches = {name: build_batches(group, cfg, "balanced")[rows] for name, cfg in configs.items()}
    weights, expected = {}, {}
    # Standalone runs use independent communication and scratch allocations.
    for name, cfg in configs.items():
        for mode in modes:
            key = name, mode
            weights[key] = prepare_weights(raw_weights(cfg, group.rank(), mode, group.size()), mode)
            with ExitStack() as stack:
                view = standalone(group, cfg, mode)
                stack.callback(view.destroy)
                out, report = forward(view, mode, batches[name], weights[key], 10.0)
                assert report["passed"] and not report["last_launched_ll"], report
                expected[key] = out
            group.barrier(f"standalone {name} {mode} released")

    owner = SymmBuffer.mixed_model(
        group,
        **configs["main"]["model"],
        num_max_tokens_per_rank=capacity,
        variable_token_counts=False,
        ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
        modes=modes,
        draft=configs["draft"]["model"],
    )
    try:
        owner.prepare(rows)
        views = {k: getattr(getattr(owner, k[0]), k[1]) for k in expected}
        end = 0
        workspace = next(iter(views.values()))._shared_workspace
        for view in sorted(views.values(), key=lambda v: v._ll_heap_offset):
            assert not view.uses_ll and view._ll_heap_offset >= end
            end = view._ll_heap_offset + view.symmetric_buffer_bytes
            assert view._plan.workspace_tensor.data_ptr() == workspace.data_ptr()
        assert end <= owner.symmetric_buffer_bytes <= 1 << 30
        # Count headers carry a seven-bit launch epoch. Cross its wrap in both views.
        repeats = 130 if rows <= 256 else 2
        different = 0
        for i in range(repeats):
            for key, view in views.items():
                name, mode = key
                out, report = forward(view, mode, batches[name], weights[key], 10.0, preflight=False)
                assert report["passed"] and report["backend"] == "mte_optimized", report
                if not torch.equal(out, expected[key]):
                    different += 1
                    errors = relative_errors(out, expected[key])
                    assert errors["passed"], (group.rank(), name, mode, rows, i, errors)
        mismatches = group.all_gather(different, "bitwise differences")
        if group.rank() == 0:
            print(
                json.dumps(
                    dict(
                        ep=group.size(),
                        bs=rows,
                        repeats=repeats,
                        workspace=workspace.numel(),
                        windows=end,
                        bitwise_differences=sum(mismatches),
                        passed=True,
                    )
                ),
                flush=True,
            )
    finally:
        owner.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--mode", choices=("a8w4", "a4w4", "both"), default="both")
    args = parser.parse_args()
    if not 1 <= args.bs <= (args.capacity or args.bs) <= 65536:
        parser.error("Require 1 <= bs <= capacity <= 65536")
    os.environ["DEEPEP_MEGAMOE_BACKEND"] = "mte"
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    try:
        with torch.no_grad():
            exercise(
                group, args.bs, args.capacity or args.bs, ("a8w4", "a4w4") if args.mode == "both" else (args.mode,)
            )
    except BaseException as error:
        group.abort(error)
        raise
    group.close()
