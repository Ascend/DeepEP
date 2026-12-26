"""Single-node A5 accuracy check for the seven quantized MTE Wave launches.

DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:29631 OPENBLAS_NUM_THREADS=1 \
    torchrun --standalone --nproc-per-node=4 experiments/megamoe/tests/mte_quantized_accuracy.py
"""

import argparse
import hashlib
import os

import numpy as np
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import SymmBuffer, fp8_fp4_mega_moe, transform_weights_for_mega_moe
from deep_ep_experimental.megamoe.reference import (
    bf16,
    dequantize_input,
    error_metrics,
    expert_forward,
    local_reference,
    make_weights,
    quantize_input,
    unpack_weight,
)

HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, TOPK = 1024, 256, 4, 4
# BS, routed bits, shared bits (0 means no shared expert), routed layout.
# Auto + FP4 shared must fall back to the corresponding legacy layout.
CASES = {
    "L1": (256, 4, 8, "legacy"),
    "L2": (257, 4, 8, "legacy"),
    "L3": (256, 4, 4, "auto"),
    "L4": (257, 4, 4, "auto"),
    "L5": (257, 8, 0, "auto"),
    "O1": (256, 4, 8, "tiled"),
    "O2": (257, 8, 0, "auto"),
}


def prepare_weights(raw, bits, **kwargs):
    def to_device(pair):
        weight, scale = pair
        dtype = torch.uint8 if bits == 4 else torch.float8_e4m3fn
        return torch.from_numpy(weight).npu().view(dtype), torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu)

    return transform_weights_for_mega_moe(*map(to_device, raw), **kwargs)


def reference(x, ids, weights, routed, bits, shared, shared_bits):
    expected = np.zeros_like(x)
    for owner, pair in enumerate(routed):
        l1, l2 = (unpack_weight(p, weight_bits=bits) for p in pair)
        expected += local_reference(x, ids, weights, l1, l2, owner * LOCAL_EXPERTS, routed_mode=f"a8w{bits}")
    if shared:
        l1, l2 = (unpack_weight(p, weight_bits=shared_bits)[0] for p in shared)
        expected += expert_forward(x, l1, l2, shared=True)
    return bf16(expected)


def run_case(label):
    bs, bits, shared_bits, layout = CASES[label]
    rank, world = dist.get_rank(), dist.get_world_size()
    experts = LOCAL_EXPERTS * world
    routed = [make_weights(LOCAL_EXPERTS, HIDDEN, INTERMEDIATE, 800 + r, weight_bits=bits) for r in range(world)]
    shared = make_weights(1, HIDDEN, INTERMEDIATE, 700, weight_bits=shared_bits) if shared_bits else None
    l1, l2 = prepare_weights(routed[rank], bits, layout=layout, legacy_batch_size=bs)
    sl1, sl2 = prepare_weights(shared, shared_bits, shared=True) if shared else (None, None)
    rng = np.random.default_rng(900 + rank)
    xq, xs = quantize_input(rng.normal(0, 0.25, (bs, HIDDEN)).astype(np.float32))
    ids = np.array([rng.choice(experts, TOPK, replace=False) for _ in range(bs)], dtype=np.int32)
    weights = rng.uniform(0.1, 1.0, size=(bs, TOPK)).astype(np.float32)
    weights /= weights.sum(axis=1, keepdims=True)
    counts = torch.bincount(torch.from_numpy(ids.ravel()).long(), minlength=experts)
    dist.all_reduce(counts)
    expected_counts = counts.view(world, LOCAL_EXPERTS)[rank].tolist()
    expected = reference(dequantize_input(xq, xs), ids, weights, routed, bits, shared, shared_bits)

    # Capacity > 1024 keeps the low-latency Panel kernel out of this Wave test.
    buf = SymmBuffer(
        dist.group.WORLD,
        experts,
        2048,
        TOPK,
        HIDDEN,
        INTERMEDIATE,
        num_shared_experts=int(bool(shared_bits)),
        mma_type=f"fp8xfp{bits}",
        ranks_per_node=world,
        route_weight_before_quant=False,
        variable_token_counts=False,
    )
    try:
        buf.x[:bs].copy_(torch.from_numpy(xq).npu().view(torch.float8_e4m3fn))
        buf.x_sf[:bs].copy_(torch.from_numpy(xs).npu().view(torch.float8_e8m0fnu))
        buf.topk_idx[:bs].copy_(torch.from_numpy(ids))
        buf.topk_weights[:bs].copy_(torch.from_numpy(weights))
        buf.validate_inputs(bs)
        buf.prepare(bs)
        y = torch.full((bs, HIDDEN), float("nan"), dtype=torch.bfloat16, device="npu")
        if label == "L5":
            # Public A8W8 selects O2 when an optimized plan is available.
            # Call the real legacy Plan directly on a synchronized stream.
            torch.npu.synchronize()
            y, stats = buf._plan.forward(
                buf.x[:bs],
                buf.x_sf[:bs],
                buf.topk_idx[:bs],
                buf.topk_weights[:bs],
                l1[0],
                l2[0],
                l1[1],
                l2[1],
                None,
                None,
                None,
                None,
                None,
                y,
                use_optimized=False,
            )
        else:
            stats = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device="npu")
            fp8_fp4_mega_moe(y, l1, l2, buf, sl1, sl2, cumulative_local_expert_recv_stats=stats)
        torch.npu.synchronize()
        actual = y.float().cpu().numpy()
        backend, panel = buf.last_launched_backend, buf.last_launched_ll
        observed_counts = stats.cpu().tolist()
    finally:
        buf.destroy()

    metrics = error_metrics(actual, expected)
    wanted = "mte_legacy" if label.startswith("L") else "mte_optimized"
    limit = 0.025 if shared_bits else 0.02
    rmse = metrics["relative_rmse"] if metrics["finite"] else float("inf")
    ok = backend == wanted and not panel and expected_counts == observed_counts and rmse < limit
    digest = hashlib.sha256(actual.tobytes()).hexdigest()
    reports = [None] * world
    dist.all_gather_object(reports, (ok, rmse, digest, backend, panel, expected_counts, observed_counts))
    if not all(row[0] for row in reports):
        raise AssertionError(f"{label} expected {wanted} Wave, RMSE < {limit}, exact counts. Rank results {reports}")
    if rank == 0:
        signature = hashlib.sha256("".join(row[2] for row in reports).encode()).hexdigest()
        entry = "Plan.forward" if label == "L5" else "fp8_fp4_mega_moe"
        print(
            f"PASS {label} EP={world} BS={bs} {entry} {backend} counts=exact "
            f"worst_relative_rmse={max(row[1] for row in reports):.8f} output_sha256={signature}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    os.environ["DEEPEP_MEGAMOE_BACKEND"] = "mte"
    os.environ.setdefault("DEEPEP_SHMEM_ENDPOINT", "tcp://127.0.0.1:29631")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    try:
        if dist.get_world_size() != int(os.environ["LOCAL_WORLD_SIZE"]):
            raise ValueError("Launch all ranks on the same host")
        for label in args.cases:
            if dist.get_rank() == 0:
                print(f"Running {label}", flush=True)
            run_case(label)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
