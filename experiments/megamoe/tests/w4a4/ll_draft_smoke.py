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

from deep_ep_experimental.megamoe import StoreGroup, SymmBuffer, fp4_fp4_mega_moe, fp8_fp4_mega_moe
from npu_cascade import build_batches, forward, prepare_weights, raw_weights, standalone


BATCHES = (1, 65, 257)
# Unequal inputs use one fewer row on odd ranks.
RAGGED = (65, 257)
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
    schedule = report["schedule"]
    assert schedule["aic_num"] in (28, 32)
    assert len(batch.ids) <= schedule["max_bs"] <= schedule["protocol_bs"] <= CAPACITY, schedule
    return output.view(torch.int16), report


def reference(group, model, mode, seed, *, masked=False):
    config = dict(model=model, seed=seed, bs_values=BATCHES)
    batches = build_batches(group, config, "balanced")
    if masked:
        # Exercise the dispatch-side synthetic completion on a reused bank.
        batches.update(build_batches(group, dict(config, bs_values=[257], mask_routes=True), "balanced"))
    config.update(bs_values=RAGGED, variable_ll_capacity=CAPACITY)
    ragged = build_batches(group, config, "balanced")
    weights = prepare_weights(raw_weights(config, group.rank(), mode, group.size()), mode)
    view = standalone(group, config, mode)
    try:
        assert view.uses_ll
        expected = {b: run(view, mode, batch, weights, preflight=True)[0] for b, batch in batches.items()}
        unequal = {b: run(view, mode, batch, weights, preflight=True)[0] for b, batch in ragged.items()}
    finally:
        view.destroy()
    # The next independent reference reuses this SHMEM bootstrap endpoint.
    # Wait for all ranks to finish teardown, outside the model-switch loop.
    group.barrier(f"standalone {mode} released")
    return SimpleNamespace(batches=batches, weights=weights, expected=expected, ragged=ragged, unequal=unequal)


def check_storage(views, capacity):
    workspace = views[0]._shared_workspace
    assert workspace is not None and workspace.numel() > 0
    assert all(view._shared_workspace is workspace for view in views)
    for name in ("x", "x_sf", "topk_idx", "topk_weights"):
        assert len({getattr(view, name).data_ptr() for view in views}) == len(views), name
    # Registered input and scale pairs point into each view's own LL window.
    assert len({ptr for view in views for ptr in view._wire_pair}) == 2 * len(views)
    end = 0
    for view in sorted(views, key=lambda v: v._ll_heap_offset):
        assert view._registered is not None and view._ll_heap_offset >= end
        end = view._ll_heap_offset + view.symmetric_buffer_bytes
        assert end <= capacity
    stride = max(1024 * v.hidden * v.num_topk * 2 for v in views)
    assert capacity == end + 2 * stride
    for view in views:
        assert view._ll_heap_offset + view._ll_results_offset == end
        assert view._ll_bank_stride == stride
    return workspace.data_ptr()


def reject_collective(*args, **kwargs):
    raise AssertionError(f"Host collective during model switch: {args[1:]}")


def check(group, case, main, draft, main_refs):
    fields, main_modes, draft_modes = CASES[case]
    overrides = {key: draft[key] for key in fields}
    draft_model = dict(main, **overrides)
    draft_refs = {mode: reference(group, draft_model, mode, 177, masked=True) for mode in draft_modes}
    if draft_modes != main_modes:
        overrides = dict(overrides, modes=draft_modes)
    owner = SymmBuffer.mixed_model(
        group,
        **main,
        num_max_tokens_per_rank=CAPACITY,
        modes=main_modes,
        draft=overrides,
        ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
    )
    layers = ((owner.main, main_modes, main_refs), (owner.draft, draft_modes, draft_refs))
    views = [getattr(model, mode) for model, modes, _ in layers for mode in modes]

    def replay(model, mode, refs, b, *, ragged=False):
        ref = refs[mode]
        batch = ref.ragged[b] if ragged else ref.batches[b]
        expected = ref.unequal[b] if ragged else ref.expected[b]
        view = getattr(model, mode)
        actual, report = run(view, mode, batch, ref.weights, preflight=False)
        assert torch.equal(actual, expected), (group.rank(), case, mode, b, model is owner.draft, ragged)
        schedule = report["schedule"]
        assert bool(schedule["all_equal"]) == (not ragged) and schedule["max_bs"] == b, schedule
        assert view._plan.workspace_tensor.data_ptr() == workspace_ptr
        return report["ctp_rows"]

    try:
        assert all(getattr(owner, mode) is getattr(owner.main, mode) for mode in main_modes)
        assert all(view._runtime is owner._runtime and view.uses_ll for view in views)
        workspace_ptr = check_storage(views, owner.symmetric_buffer_bytes)
        owner.prepare(1)
        # Each model negotiates its own local count. Changing the draft's
        # protocol must leave the active main plans intact, and conversely.
        for (model, modes, refs), b in zip(layers, RAGGED, strict=True):
            sibling = owner.draft if model is owner.main else owner.main
            plans = [v._plan for v in sibling._layers]
            model.prepare(len(refs[modes[0]].ragged[b].ids))
            assert all(v._plan is plan for v, plan in zip(sibling._layers, plans, strict=True))
        for (model, modes, refs), b in zip(layers, RAGGED, strict=True):
            for mode in modes:
                replay(model, mode, refs, b, ragged=True)

        # Return both models to the equal-size protocol before alternating
        # cached sizes without any further host coordination.
        for b in BATCHES:
            owner.prepare(b)
            for model, modes, refs in layers:
                for mode in modes:
                    replay(model, mode, refs, b)
        rows = 0
        with patch.multiple(
            group, all_gather=reject_collective, barrier=reject_collective, reduce_sum=reject_collective
        ):
            # Visit all four W4 mode pairs and all three BS per view.
            for i in range(12):
                rows += replay(owner.main, main_modes[i % len(main_modes)], main_refs, BATCHES[i % 3])
                rows += replay(owner.draft, draft_modes[(i // 2) % len(draft_modes)], draft_refs, BATCHES[(i + 1) % 3])
            # The checks above copy each output to the host. Also queue an
            # uneven number of calls per view without reading intermediate
            # results, so a host wait cannot mask hazards between launches.
            ready = []
            for model, modes, refs in layers:
                for index, mode in enumerate(modes):
                    b = 257 if (index == 0) == (model is owner.main) else 1
                    replay(model, mode, refs, b)
                    view = getattr(model, mode)
                    fn = fp4_fp4_mega_moe if mode == "a4w4" else fp8_fp4_mega_moe
                    routed, shared = refs[mode].weights
                    ready.append((fn, view, routed, shared, refs[mode].expected[b]))
            sequence = [*ready, ready[0], ready[-1], ready[-1]] * 5
            outputs = [torch.empty(ref.shape, dtype=torch.bfloat16, device="npu") for *_, ref in sequence]
            for (fn, view, routed, shared, _), y in zip(sequence, outputs, strict=True):
                fn(y, *routed, view, activation_clamp=10.0, **shared)
            for (*_, expected), y in zip(sequence, outputs, strict=True):
                assert torch.equal(y.cpu().view(torch.int16), expected)
        assert check_storage(views, owner.symmetric_buffer_bytes) == workspace_ptr
        capacity = owner.symmetric_buffer_bytes
        ctp = any(view.flash_schedule["ctp_planes"] for view in views)
        aic = views[0].flash_schedule["aic_num"]
    finally:
        owner.destroy()
    assert owner._runtime.closed
    assert all(view._registered is None and view._plan is None and view._shared_workspace is None for view in views)
    totals = group.all_gather(rows, f"{case} return rows")
    # FullMesh and local SHMEM both use zero CTP planes.
    assert (sum(totals) > 0) == ctp
    if group.rank() == 0:
        result = dict(
            case=case,
            ep=group.size(),
            main=main,
            draft=draft_model,
            main_modes=main_modes,
            draft_modes=draft_modes,
            calls_per_rank=24,
            aic_num=aic,
            shared_workspace=True,
            distinct_private_windows=True,
            shared_results=True,
            queued_calls_per_rank=len(sequence),
            symmetric_bytes=capacity,
            ragged_max_bs=RAGGED,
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
