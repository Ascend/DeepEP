"""Run with torchrun on one host or full eight-card hosts.

Use --case combined --large for H5120/E384/K6 and H4096/E256/K4.
Set DEEPEP_SHMEM_ENDPOINT to a shared TCP address for multiple hosts.
"""

import argparse
import json
import os
import socket
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import StoreGroup, SymmBuffer
from npu_cascade import build_batches, forward, prepare_weights, raw_weights, standalone


# On odd ranks 65 and 257 become 64 and 256, respectively.
BATCHES = (1, 65, 257)
CAPACITY = 512
W4 = ("a8w4", "a4w4")
CASES = {
    "hidden": (("hidden",), ("a8w4",), ("a8w4",)),
    "experts": (("num_experts",), ("a4w4",), ("a4w4",)),
    "topk": (("num_topk",), ("a8w4",), ("a4w4",)),
    "combined": (("hidden", "num_experts", "num_topk"), W4, W4),
}


def run(view, mode, batch, weights, *, preflight):
    output, report = forward(view, mode, batch, weights, 10.0, preflight=preflight)
    # forward independently checks the expert histogram, cross-host return
    # count, finite outputs and executed backend for every rank.
    assert report["passed"] and report["last_launched_ll"] and report["variable_token_counts"], report
    assert report["schedule"]["local_bs"] == len(batch.ids) and report["schedule"]["protocol_bs"] == CAPACITY
    return output.view(torch.int16)


def reference(group, model, mode, seed):
    config = dict(model=model, seed=seed, bs_values=BATCHES, variable_ll_capacity=CAPACITY)
    batches = build_batches(group, config, "balanced")
    weights = prepare_weights(raw_weights(config, group.rank(), mode, group.size()), mode)
    view = standalone(group, config, mode)
    try:
        assert view.uses_ll
        expected = {b: run(view, mode, batch, weights, preflight=True) for b, batch in batches.items()}
    finally:
        view.destroy()
    # The next independent reference reuses this SHMEM bootstrap endpoint.
    # Wait for all ranks to finish teardown, outside the model-switch loop.
    group.barrier(f"standalone {mode} released")
    return SimpleNamespace(batches=batches, weights=weights, expected=expected)


def reject_collective(*args, **kwargs):
    raise AssertionError(f"Host collective during model switch: {args[1:]}")


def check(group, case, main, draft, main_refs):
    fields, main_modes, draft_modes = CASES[case]
    overrides = {key: draft[key] for key in fields}
    draft_model = dict(main, **overrides)
    draft_refs = {mode: reference(group, draft_model, mode, 177) for mode in draft_modes}
    if draft_modes != main_modes:
        overrides = dict(overrides, modes=draft_modes)
    owner = SymmBuffer.mixed_ll(
        group,
        **main,
        num_max_tokens_per_rank=CAPACITY,
        modes=main_modes,
        draft=overrides,
        ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
    )
    layers = ((owner.main, main_modes, main_refs), (owner.draft, draft_modes, draft_refs))
    views = [getattr(model, mode) for model, modes, _ in layers for mode in modes]

    def replay(model, mode, refs, b):
        ref = refs[mode]
        batch = ref.batches[b]
        actual = run(getattr(model, mode), mode, batch, ref.weights, preflight=False)
        assert torch.equal(actual, ref.expected[b]), (group.rank(), case, mode, b, model is owner.draft)
        return batch.ctp_rows

    try:
        assert all(getattr(owner, mode) is getattr(owner.main, mode) for mode in main_modes)
        assert all(view._runtime is owner._runtime and view.uses_ll for view in views)
        assert len({view.topk_idx.data_ptr() for view in views}) == len(views)
        owner.prepare(1)
        # Prepare each model once, with different local counts. Preparing
        # the draft must leave the main model's live plans unchanged.
        for (model, modes, refs), b in zip(layers, BATCHES[1:], strict=True):
            model.prepare(len(refs[modes[0]].batches[b].ids))
            for mode in modes:
                replay(model, mode, refs, b)
        for (model, modes, refs), b in zip(layers, BATCHES[1:], strict=True):
            for mode in modes:
                assert getattr(model, mode).flash_schedule["local_bs"] == len(refs[mode].batches[b].ids)
        rows = 0
        with patch.multiple(
            group, all_gather=reject_collective, barrier=reject_collective, reduce_sum=reject_collective
        ):
            # Visit all four W4 mode pairs and all three BS per view.
            for i in range(12):
                rows += replay(owner.main, main_modes[i % len(main_modes)], main_refs, BATCHES[i % 3])
                rows += replay(owner.draft, draft_modes[(i // 2) % len(draft_modes)], draft_refs, BATCHES[(i + 1) % 3])
    finally:
        owner.destroy()
    assert all(view._registered is None and view._plan is None for view in views)
    totals = group.all_gather(rows, f"{case} return rows")
    assert (sum(totals) > 0) == (group.size() > 8)
    if group.rank() == 0:
        result = dict(
            case=case,
            ep=group.size(),
            main=main,
            draft=draft_model,
            main_modes=main_modes,
            draft_modes=draft_modes,
            calls_per_rank=24,
            ctp_rows=sum(totals),
            passed=True,
        )
        print(json.dumps(result), flush=True)


def run_cases(group, args):
    world = group.size()
    if args.large:
        main = dict(hidden=5120, num_experts=384, num_topk=6, intermediate_hidden=2304, num_shared_experts=1)
        draft = dict(hidden=4096, num_experts=256, num_topk=4)
    else:
        main = dict(hidden=2048, num_experts=4 * world, num_topk=4, intermediate_hidden=512, num_shared_experts=1)
        draft = dict(hidden=1024, num_experts=2 * world, num_topk=2)
    cases = list(CASES) if args.case == "all" else [args.case]
    main_refs = {m: reference(group, main, m, 131) for m in W4 if any(m in CASES[c][1] for c in cases)}
    for case in cases:
        check(group, case, main, draft, main_refs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    try:
        if group.size() > local:
            if local != 8 or group.size() % local or not os.environ.get("DEEPEP_SHMEM_ENDPOINT"):
                raise ValueError("Use full 8-device hosts and set DEEPEP_SHMEM_ENDPOINT to a shared TCP address")
            dist.init_process_group("hccl")
        elif not os.environ.get("DEEPEP_SHMEM_ENDPOINT"):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = group.all_gather(sock.getsockname()[1], "SHMEM port")[0]
            os.environ["DEEPEP_SHMEM_ENDPOINT"] = f"tcp://127.0.0.1:{port}"
        with torch.no_grad():
            run_cases(group, args)
    except BaseException as error:
        group.abort(error)
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    group.close()
