"""Verify 613 LL calls against 18 standalone BF16 outputs.

Launch the same torchrun command on each host. Script arguments
are --experts 384 --output-dir results. Repeat with --experts 448.
All three views share a serial runtime. The W4 views use S1 and Hybrid LL,
and A8W8 uses S0, post-projection routing weights and MTE.
"""

from collections import Counter
from itertools import pairwise, permutations
import json
import os

import numpy as np

from deep_ep_experimental.megamoe import SymmBuffer
from npu_cascade import (
    BATCHES,
    MODES,
    arguments,
    build_batches,
    forward,
    launch,
    prepare_weights,
    raw_weights,
    standalone,
)


def schedule():
    # One closed tour of the six directed edges. Stagger the three views'
    # size progressions so an intervening layer can have a different BS.
    tour = ("a8w4", "a4w4", "a8w8", "a4w4", "a8w4", "a8w8")
    sizes = (1024, 32, 512, 64, 256, 128)
    cursor = {"a8w4": 0, "a4w4": 2, "a8w8": 4}
    cycle = []
    for mode in tour * 3:
        cycle.append((mode, sizes[cursor[mode] % len(sizes)]))
        cursor[mode] += 1
    if set(cycle) != {(mode, bs) for mode in MODES for bs in BATCHES}:
        raise AssertionError("Incomplete mode/BS coverage")
    return cycle * 34 + cycle[:1]


def identity(view):
    """Take a snapshot with no tensor references that might defeat teardown."""
    return (
        id(view._runtime),
        id(view._registered),
        id(view._plan),
        view._plan.workspace_tensor.data_ptr(),
        view.x.data_ptr(),
        view.x_sf.data_ptr(),
        view.topk_idx.data_ptr(),
        view.topk_weights.data_ptr(),
        view.x_fp4.data_ptr() if view.x_fp4 is not None else None,
    )


def run_mixed(group, args, config, path):
    import torch

    batches = build_batches(group, config, args.routing)
    calls = schedule()
    reference, layers, cases = {}, {}, []
    for mode in MODES:
        layers[mode] = prepare_weights(raw_weights(config, group.rank(), mode, group.size()), mode)
        view = standalone(group, config, mode)
        for bs in BATCHES:
            y, case = forward(view, mode, batches[bs], layers[mode], args.activation_clamp)
            reference[mode, bs] = y.view(torch.int16)
            cases.append(case)
        view.destroy()
        group.barrier(f"single-mode {mode} released")
    (path / "standalone.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    owner = SymmBuffer.mixed_model(
        group,
        **config["model"],
        num_max_tokens_per_rank=max(BATCHES),
        ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
    )
    views = {name: getattr(owner, name) for name in MODES}
    identities = {}
    for bs in BATCHES:
        owner.prepare(bs)
        for mode, view in views.items():
            identities[mode, bs] = identity(view)
    ranges = sorted((v._ll_heap_offset, v._ll_heap_offset + v.symmetric_buffer_bytes) for v in views.values())
    shared_runtime = all(v._runtime is owner._runtime for v in views.values())
    ll = [v for v in views.values() if v.uses_ll]
    stride = max(1024 * v.hidden * v.num_topk * 2 for v in ll)
    start = max(v._ll_heap_offset + v.symmetric_buffer_bytes for v in ll)
    ranges = sorted([*ranges, (start, start + 2 * stride)])
    windows = (
        all(a[1] <= b[0] for a, b in pairwise(ranges))
        and ranges[-1][1] == owner.symmetric_buffer_bytes
        and all(v._ll_heap_offset + v._ll_results_offset == start and v._ll_bank_stride == stride for v in ll)
    )
    workspaces = [{identities[name, bs][3] for bs in BATCHES} for name in views]
    isolated = all(not a.intersection(b) for a, b in permutations(workspaces, 2))
    valid = shared_runtime and windows and isolated and all(case["passed"] for case in cases)
    capacity = owner.symmetric_buffer_bytes
    local = args.experts // group.size()
    counters = {mode: torch.full((local,), 7, dtype=torch.int32, device="npu") for mode in MODES}
    cumulative = {mode: np.full(local, 7, dtype=np.int64) for mode in MODES}
    failed, edges = [], Counter()
    previous = None
    with (path / "calls.jsonl").open("w", encoding="utf-8") as log:
        for step, (mode, bs) in enumerate(calls, start=1):
            if previous is not None:
                edges[f"{previous}->{mode}"] += 1
            view = views[mode]
            y, report = forward(
                view,
                mode,
                batches[bs],
                layers[mode],
                args.activation_clamp,
                preflight=False,
                counter=counters[mode],
                prior=cumulative[mode],
            )
            cumulative[mode] += batches[bs].local_counts
            bitwise = torch.equal(y.view(torch.int16), reference[mode, bs])
            reused = identity(view) == identities[mode, bs]
            report.update(step=step, previous=previous, bitwise=bitwise, reused=reused)
            report["passed"] &= bitwise and reused and report["last_launched_ll"] == (mode != "a8w8")
            if not report["passed"]:
                failed.append(step)
            log.write(json.dumps(report) + "\n")
            previous = mode
            if step % 18 == 0:
                log.flush()
    owner.destroy()
    released = owner._runtime.closed and all(
        v._registered is None and v._plan is None and v.x is None and not v._plans_by_key for v in views.values()
    )
    expected = {f"{a}->{b}": 102 for a, b in permutations(MODES, 2)}
    passed = valid and not failed and dict(edges) == expected and released
    return dict(
        passed=passed,
        rank=group.rank(),
        standalone=len(reference),
        calls=len(calls),
        switches=dict(edges),
        shared_runtime=shared_runtime,
        isolated_workspaces=isolated,
        isolated_windows=windows,
        released=released,
        symmetric_bytes=capacity,
        failed_steps=failed,
    )


if __name__ == "__main__":
    launch(arguments(mixed=True), run_mixed)
