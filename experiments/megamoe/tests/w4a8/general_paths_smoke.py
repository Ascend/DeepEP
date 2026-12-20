"""Ascend950: DEEPEP_MEGAMOE_BACKEND=mte torchrun --standalone --nproc-per-node=2 general_paths_smoke.py."""

from dataclasses import dataclass
import os

import numpy as np

from deep_ep_experimental.megamoe import (
    StoreGroup,
    SymmBuffer,
    fp8_fp4_mega_moe,
    golden,
    transform_weights_for_mega_moe,
)
from deep_ep_experimental.megamoe.benchmark import inputs
from deep_ep_experimental.megamoe.reference import make_weights, quantize_input
from deep_ep_experimental.megamoe.timer.w4a8.protocol import KernelPath as Path, path_words


@dataclass(frozen=True)
class Case:
    bs: int
    intermediate: int
    shared: int
    kind: str
    writers: int
    capacity: int = 0
    topk: int = 2
    tagged: bool = True
    routing: str = "balanced"


# Explicit writer counts for the 32-block test platform, independent of the kernel policy.
CASES = (
    Case(129, 768, 1, "fp8", 3),
    Case(256, 1024, 1, "bf16", 4),
    Case(257, 768, 2, "fp8", 6),
    Case(769, 2048, 1, "fp8", 32),
    Case(17, 256, 1, "fp8", 1, routing="skewed"),
    Case(17, 256, 0, "fp8", 0, capacity=8193, topk=8, tagged=False),
)


def check_paths(words, case, *, received=True, replay=False):
    """Require evidence on each relevant engine, including the absence of conflicting paths."""
    if len(words) != 96:
        raise AssertionError("Expected 32 groups of AIC, AIV0 and AIV1")
    route = Path.TaggedRoute if case.tagged else Path.PlainRoute
    observed_routes = 0
    for block in range(32):
        aic, aiv0, aiv1 = map(int, words[3 * block : 3 * block + 3])
        expected_input = 0
        activation = 0
        if case.shared:
            expected_input = Path.DirectInput if case.kind == "fp8" else Path.CopiedInput
            activation = Path.GroupedActivation if case.writers >= 4 else Path.ScalarActivation
        expected_aic = (case.writers << 16) | expected_input | activation
        expected_aiv1 = Path.GroupedGmm1 if block < case.writers else 0
        if replay:
            expected_aiv1 |= Path.GlobalCounts
        elif received:
            expected_aiv1 |= Path.ResidentPrefix
            # Empty dispatch partitions issue no rows. At least one writer is required per receiving rank.
            observed_routes |= aiv1 & route
            expected_aiv1 |= aiv1 & route
        actual = (aic, aiv0, aiv1)
        expected = (expected_aic, expected_input, expected_aiv1)
        if actual != expected:
            raise AssertionError(f"{case} block={block} paths={actual}, expected={expected}")
    if received and not replay and not observed_routes:
        raise AssertionError(f"{case} missing dispatch writes")


def run(group, case):
    import torch

    rank, world = group.rank(), group.size()
    local = max(2, (case.topk + world - 1) // world)
    model = dict(
        hidden=1024,
        intermediate_hidden=case.intermediate,
        num_experts=local * world,
        num_topk=case.topk,
        num_shared_experts=case.shared,
    )
    config = dict(model=model, seed=812, shared_weight_bits=8)
    spec = golden.contract(config, world, case.bs, case.kind, case.routing, check_tokens=0)
    expected, counts, selected = golden.generate(config, spec, [rank], workers=1)[rank]
    x, ids, weights = inputs(config, rank, case.bs, case.routing, world=world)

    def prepare(count, seed, shared=False):
        raw = make_weights(count, model["hidden"], case.intermediate, seed, weight_bits=8 if shared else 4)
        dtype = torch.float8_e4m3fn if shared else torch.uint8
        pairs = [
            (torch.from_numpy(w).npu().view(dtype), torch.from_numpy(s).npu().view(torch.float8_e8m0fnu))
            for w, s in raw
        ]
        return transform_weights_for_mega_moe(*pairs, shared=shared, layout="auto" if shared else "tiled")

    routed = prepare(local, config["seed"] + rank)
    shared = prepare(case.shared, config["seed"] + 100000, True) if case.shared else ()
    buf = SymmBuffer(
        group,
        num_max_tokens_per_rank=case.capacity or case.bs,
        ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
        **model,
    )
    activation = None
    if case.kind == "fp8":
        data, scales = quantize_input(x)
        buf.x[: case.bs].copy_(torch.from_numpy(data).npu().view(torch.float8_e4m3fn))
        buf.x_sf[: case.bs].copy_(torch.from_numpy(scales).npu().view(torch.float8_e8m0fnu))
    else:
        activation = torch.from_numpy(x).to(device="npu", dtype=torch.bfloat16)
    buf.topk_idx[: case.bs].copy_(torch.from_numpy(ids))
    buf.topk_weights[: case.bs].copy_(torch.from_numpy(weights))
    buf.validate_inputs(case.bs, x=activation)
    buf.prepare(case.bs)
    stats = torch.full((local,), 7, dtype=torch.int32, device="npu")
    out = torch.empty((case.bs, model["hidden"]), device="npu", dtype=torch.bfloat16)

    def forward(timer=None, replay=False):
        out.fill_(float("nan"))
        fp8_fp4_mega_moe(
            out,
            *routed,
            buf,
            *shared,
            x=activation,
            timer=timer,
            cumulative_local_expert_recv_stats=None if replay else stats,
        )
        if buf.last_launched_backend != "mte_optimized" or buf._plan.flash_ep64:
            raise AssertionError(f"{case} expected non-Flash mte_optimized, got {buf.last_launched_backend}")
        actual = out.float().cpu().numpy()
        if replay:
            if not np.isnan(actual).all():
                raise AssertionError("Compute replay overwrote the output")
        else:
            report = golden.compare(actual[selected], expected)
            if not report["passed"]:
                raise AssertionError(f"{case} rank={rank} {report}")
        if timer is not None:
            check_paths(path_words(timer.cpu().numpy()), case, received=bool(counts.sum()), replay=replay)

    forward()
    np.testing.assert_array_equal(stats.cpu().numpy(), 7 + counts)
    forward(buf.allocate_timer())
    np.testing.assert_array_equal(stats.cpu().numpy(), 7 + 2 * counts)
    if not case.shared:
        buf.enable_compute_replay()
        forward(buf.allocate_timer(), replay=True)
        buf.disable_compute_replay()
    group.barrier(f"verified {case}")
    buf.destroy()
    if rank == 0:
        print(f"PASS EP{world} {case}", flush=True)


def main():
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    try:
        for case in CASES:
            run(group, case)
        group.close()
    except BaseException as error:
        group.abort(f"A8W4 path regression: {error}")
        raise


if __name__ == "__main__":
    main()
