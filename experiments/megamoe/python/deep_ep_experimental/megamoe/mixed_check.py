# Copyright (c) 2026, Lu Lu
"""Run isolated and alternating EP64 forwards on the same ranks, inputs and prepared weights."""

import argparse
from collections import Counter
from itertools import permutations
import json
import os
from pathlib import Path

import numpy as np

from . import api, benchmark, reference

MODES = {"a8w4": "fp8xfp4", "a4w4": "fp4xfp4", "a8w8": "fp8xfp8"}
ORDER = ("a8w4", "a4w4", "a8w8", "a4w4", "a8w4", "a8w8", "a8w4")


def make_weights(config, rank, mode):
    import torch

    model = config["model"]
    local = model["num_experts"] // 64

    def prepare(shared):
        # Generate the seven-expert FP8 weights directly as finite E4M3
        # bytes. Avoid large float64 rounding temporaries on each host.
        if mode == "a8w8":
            rng = np.random.default_rng(config["seed"] + 42000 + rank)

            def projection(n, k):
                w = rng.integers(0, 0x4D, (local, n, k), dtype=np.uint8)
                w |= rng.integers(0, 2, w.shape, dtype=np.uint8) << 7
                sf = rng.integers(117, 121, (local, n, k // 64, 2), dtype=np.uint8)
                return torch.from_numpy(w).npu().view(torch.float8_e4m3fn), torch.from_numpy(sf).npu().view(
                    torch.float8_e8m0fnu
                )

            return api.transform_weights_for_mega_moe(projection(4608, 5120), projection(5120, 2304))
        fp8 = shared
        raw = reference.make_weights(
            1 if shared else local,
            model["hidden"],
            model["intermediate_hidden"],
            config["seed"] + (100000 if shared else rank),
            weight_bits=8 if fp8 else 4,
        )
        pairs = []
        for data, scales in raw:
            weight = torch.from_numpy(data).npu()
            if fp8:
                weight = weight.view(torch.float8_e4m3fn)
            pairs.append((weight, torch.from_numpy(scales).npu().view(torch.float8_e8m0fnu)))
        return api.transform_weights_for_mega_moe(*pairs, shared=shared, layout="a4w4_nd" if mode == "a4w4" else "auto")

    return prepare(False), (() if mode == "a8w8" else prepare(True))


def make_case(config, group, bs, routing):
    import torch

    experts = config["model"]["num_experts"]
    x, ids, weights = benchmark.inputs(config, group.rank(), bs, routing, world=64)
    histogram = np.bincount(ids.ravel(), minlength=experts)
    counts = np.sum(group.all_gather(histogram.tolist(), f"mixed counts {bs}"), axis=0)

    def pair(values, dtype):
        data, scales = values
        return torch.from_numpy(data).npu().view(dtype), torch.from_numpy(scales).npu().view(torch.float8_e8m0fnu)

    fp8 = pair(reference.quantize_input(x), torch.float8_e4m3fn)
    shared = pair(reference.quantize_deepgemm(x), torch.float8_e4m3fn)
    fp4 = pair(reference.quantize_deepgemm(x, fp4=True), torch.uint8)
    return dict(
        bs=bs,
        ids=torch.from_numpy(ids).npu(),
        weights=torch.from_numpy(weights).npu(),
        counts=counts.reshape(64, -1)[group.rank()],
        fp8=fp8,
        shared=shared,
        fp4=fp4,
    )


def stage(view, mode, case):
    bs = case["bs"]
    view.topk_idx[:bs].copy_(case["ids"])
    view.topk_weights[:bs].copy_(case["weights"])
    x, sf = case["shared" if mode == "a4w4" else "fp8"]
    view.x[:bs].copy_(x)
    view.x_sf[:bs].copy_(sf)
    if mode == "a4w4":
        view.x_fp4[:bs].copy_(case["fp4"][0])
        view.x_fp4_sf[:bs].copy_(case["fp4"][1])


def submit(view, mode, case, weights):
    import torch

    routed, shared = weights
    bs = case["bs"]
    out = torch.full((bs, view.hidden), float("nan"), device="npu", dtype=torch.bfloat16)
    stats = torch.full((view.num_experts // 64,), 7, device="npu", dtype=torch.int32)
    forward = api.fp4_fp4_mega_moe if mode == "a4w4" else api.fp8_fp4_mega_moe
    forward(out, *routed, view, *shared, cumulative_local_expert_recv_stats=stats)
    if mode == "a8w8":
        if view.last_launched_backend != "mte_optimized" or view.mma_type != "fp8xfp8":
            raise RuntimeError("A8W8 did not launch its optimized MTE plan")
    else:
        benchmark.check_execution(view, mode, True, bs=bs)
    return out, stats


def verify(snapshot, case, mode, expected=None):
    import torch

    out, stats = snapshot
    label = f"{mode} B={case['bs']}"
    np.testing.assert_array_equal(stats.cpu().numpy(), 7 + case["counts"], err_msg=label)
    raw = out.view(torch.int16).cpu().numpy().view(np.uint16)
    if np.any((raw & 0x7F80) == 0x7F80) or np.any(np.all((raw & 0x7FFF) == 0, axis=1)):
        raise AssertionError(f"{label}: nonfinite or empty output row")
    if expected is not None:
        np.testing.assert_array_equal(raw, expected, err_msg=f"{label}: mixed vs isolated BF16 bits")
    return raw


def identity(owner):
    layers = tuple(getattr(owner, key) for key in MODES)
    return (
        id(owner._runtime),
        id(owner._runtime.stream),
        id(owner.a4w4._a4_runtime.transport),
        tuple(
            (id(v.x), id(v.topk_idx), tuple((key, id(plan)) for key, plan in v._plans_by_key.items())) for v in layers
        ),
    )


def run(config, group, routing):
    import torch

    model = config["model"]
    common = dict(group=group, **model, num_max_tokens_per_rank=max(config["bs_values"]), ranks_per_node=8)
    cases = [make_case(config, group, bs, routing) for bs in config["bs_values"]]
    weights, baseline = {}, {}
    for mode, mma_type in MODES.items():
        weights[mode] = make_weights(config, group.rank(), mode)
        options = dict(
            common, mma_type=mma_type, num_shared_experts=int(mode != "a8w8"), route_weight_before_quant=mode == "a4w4"
        )
        view = api.SymmBuffer(**options)
        for i, case in enumerate(cases):
            stage(view, mode, case)
            view.validate_inputs(case["bs"])
            view.prepare(case["bs"])
            baseline[mode, i] = verify(submit(view, mode, case, weights[mode]), case, mode)
        group.barrier(f"isolated {mode} done")
        view.destroy()
        del view

    owner = api.SymmBuffer.mixed_ll(**common)
    for case in cases:
        owner.prepare(case["bs"])
    if (
        any(v._runtime is not owner._runtime for v in owner._layers)
        or owner.a4w4._a4_runtime.stream is not owner._runtime.stream
    ):
        raise AssertionError("Mixed layers must share their SHMEM session and work stream")
    state = identity(owner)
    transitions = Counter()
    seen = Counter()
    # The default six sizes give at least 72 launches per mode, exercising
    # epoch reuse. No CPU readback or group barrier inside a seven-layer block.
    for _ in range(6):
        for i in range(len(cases)):
            pending = []
            for j, mode in enumerate(ORDER):
                index = (i + j % 2) % len(cases)
                view = getattr(owner, mode)
                stage(view, mode, cases[index])
                pending.append((mode, index, submit(view, mode, cases[index], weights[mode])))
                if j:
                    transitions[f"{ORDER[j - 1]}->{mode}"] += 1
            torch.npu.synchronize()
            if identity(owner) != state:
                raise AssertionError("Mixed launch changed a stream, window, input or prepared plan")
            for mode, index, snapshot in pending:
                verify(snapshot, cases[index], mode, baseline[mode, index])
                seen[mode, index] += 1
    if len(seen) != len(cases) * 3 or set(transitions) != {f"{a}->{b}" for a, b in permutations(MODES, 2)}:
        raise AssertionError("Incomplete mixed layer coverage")
    group.barrier("mixed results verified")
    owner.destroy()
    if (
        not owner._runtime.closed
        or not owner.a4w4._a4_runtime.closed
        or any(v.x is not None or v._plans_by_key for v in owner._layers)
    ):
        raise AssertionError("Mixed layer resources remain active after destroy")
    report = dict(
        experts=model["num_experts"],
        bs=config["bs_values"],
        routing=routing,
        bitwise_equal=True,
        isolated_cases=len(baseline),
        mixed_forwards=sum(seen.values()),
        transitions=dict(transitions),
    )
    peers = group.all_gather(report, "mixed summary")
    if len(peers) != 64 or any(row != report for row in peers):
        raise RuntimeError("Inconsistent mixed results across ranks")
    return dict(report, ranks=64, passed=True)


def main():
    import torch
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--routing", choices=("balanced", "random"), default="balanced")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    config = benchmark.load_config(args.config)
    if int(os.environ["WORLD_SIZE"]) != 64 or int(os.environ["LOCAL_WORLD_SIZE"]) != 8:
        raise ValueError("Expected eight hosts with eight ranks each")
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = api.StoreGroup.from_env()
    rank = group.rank()
    try:
        from .validation import collective_check

        collective_check(group, "mixed arguments", None, (config, args.routing))
        torch.distributed.init_process_group("hccl")
        report = run(config, group, args.routing)
        torch.distributed.destroy_process_group()
        if rank == 0:
            with (args.output_dir / "mixed.json").open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2)
        group.close()
    except BaseException as error:
        group.abort(f"mixed EP64 rank {rank}: {error}")
        raise


if __name__ == "__main__":
    main()
