r"""Ascend950 regression for FP8 inputs, FP4 routed experts and one FP8 shared expert.

Run on each of eight nodes with the installed wheel and distinct master and SHMEM ports.

    export DEEPEP_SHMEM_ENDPOINT="tcp://${MASTER_ADDR}:${SHMEM_PORT}"
    OPENBLAS_NUM_THREADS=1 torchrun --nnodes=8 --nproc-per-node=8 --node-rank="$NODE_RANK" \
        --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" experiments/megamoe/tests/w4a8/flash_ep64_smoke.py
"""

import os

import numpy as np

from deep_ep_experimental.megamoe import StoreGroup, SymmBuffer, fp8_fp4_mega_moe, transform_weights_for_mega_moe
from deep_ep_experimental.megamoe import golden
from deep_ep_experimental.megamoe.benchmark import inputs
from deep_ep_experimental.megamoe.reference import make_weights, quantize_input

CAPACITY = 1025
SEED = 20261214


def batches(rank):
    # The first launch is just outside the Flash range. SwiGLU and expert projections
    # are token-local, so subsets and permutations must retain the same output rows.
    yield np.arange(CAPACITY)
    # Balanced prefixes include empty, single, paired and longer peer/expert routes.
    for bs in (1, 32, 33, 64, 96, 128, 129, 256, 257, 512, 513, 1024):
        yield np.arange(bs)
    # Change the per-peer counts and row order while reusing the same plans and windows.
    rng = np.random.default_rng(SEED + rank)
    for bs in (CAPACITY, 1024, 256, 257, 256):
        yield rng.permutation(CAPACITY)[:bs]


def run(group, experts):
    import torch

    rank, world = group.rank(), group.size()
    local = experts // world
    model = dict(hidden=5120, intermediate_hidden=2304, num_experts=experts, num_topk=6, num_shared_experts=1)
    config = dict(model=model, seed=SEED, shared_weight_bits=8)
    spec = golden.contract(config, world, CAPACITY, "fp8", "balanced", check_tokens=2)
    expected, _, selected = golden.generate(config, spec, [rank], workers=1)[rank]
    x, ids, weights = inputs(config, rank, CAPACITY, world=world)
    data, scales = quantize_input(x)

    def prepare_weights(count, seed, shared=False):
        raw = make_weights(count, model["hidden"], model["intermediate_hidden"], seed, weight_bits=8 if shared else 4)
        pairs = []
        for value, scale in raw:
            weight = torch.from_numpy(value).npu()
            if shared:
                weight = weight.view(torch.float8_e4m3fn)
            pairs.append((weight, torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu)))
        return transform_weights_for_mega_moe(*pairs, shared=shared)

    routed = prepare_weights(local, SEED + rank)
    shared = prepare_weights(1, SEED + 100000, shared=True)

    def new_buffer(capacity):
        return SymmBuffer(
            group, num_max_tokens_per_rank=capacity, ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]), **model
        )

    buffer = new_buffer(CAPACITY)
    stats = torch.zeros(local, dtype=torch.int32, device="npu")
    cumulative = np.zeros(local, dtype=np.int64)
    baseline = None

    def check(step, rows):
        nonlocal baseline
        bs = len(rows)
        case = f"EP64 E={experts} step={step} BS={bs}"
        buffer.x[:bs].copy_(torch.from_numpy(data[rows]).npu().view(torch.float8_e4m3fn))
        buffer.x_sf[:bs].copy_(torch.from_numpy(scales[rows]).npu().view(torch.float8_e8m0fnu))
        buffer.topk_idx[:bs].copy_(torch.from_numpy(ids[rows]))
        buffer.topk_weights[:bs].copy_(torch.from_numpy(weights[rows]))
        buffer.validate_inputs(bs)
        buffer.prepare(bs)
        out = torch.full((bs, model["hidden"]), float("nan"), dtype=torch.bfloat16, device="npu")
        fp8_fp4_mega_moe(out, *routed, buffer, *shared, cumulative_local_expert_recv_stats=stats)
        assert buffer.last_launched_backend == "mte_optimized", (case, buffer.last_launched_backend)
        actual = out.float().cpu().numpy()
        if baseline is None:
            baseline = actual
            report = golden.compare(actual[selected], expected)
            assert report["passed"], (case, rank, report)
        else:
            # Check each token separately: dropping one route can be hidden by
            # a batch-wide tolerance, especially for small-magnitude outputs.
            reference = baseline[rows]
            error = np.linalg.norm(actual - reference, axis=1) / np.maximum(np.linalg.norm(reference, axis=1), 1e-12)
            worst = int(np.argmax(error))
            assert error[worst] < 0.02, (case, rank, worst, error[worst])

        counts = np.bincount(ids[rows].ravel(), minlength=experts)
        by_source = group.all_gather(counts.tolist(), case)
        cumulative[:] += np.sum(by_source, axis=0).reshape(world, local)[rank]
        np.testing.assert_array_equal(stats.cpu().numpy(), cumulative, err_msg=f"{case} rank={rank}")

    for step, rows in enumerate(batches(rank)):
        check(step, rows)
    buffer.destroy()

    # Switch between two- and four-position records at the allocation
    # boundary. Each buffer must retain its format when the input shrinks.
    threshold = experts * 5 // 12
    for capacity in (128, threshold, threshold + 1, 256, 640):
        buffer = new_buffer(capacity)
        for bs in (1, 32, 96, capacity, 128):
            check(f"capacity-{capacity}-{bs}", np.arange(bs))
        buffer.destroy()
    group.barrier(f"E={experts} verified")
    if rank == 0:
        print(f"PASS EP64 E={experts} alternating batches, outputs and cumulative counts", flush=True)


def main():
    import torch
    import torch_npu  # noqa: F401

    if int(os.environ["WORLD_SIZE"]) != 64:
        raise ValueError("Flash EP64 requires 64 ranks")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    try:
        for experts in (384, 448):
            run(group, experts)
        group.close()
    except BaseException as error:
        group.abort(f"Flash EP64: {error}")
        raise


if __name__ == "__main__":
    main()
