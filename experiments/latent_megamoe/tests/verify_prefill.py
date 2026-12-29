"""Kimi prefill, synthetic inputs. Compare fused MTE to the composed forward for every row."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import socket
from unittest.mock import patch

import torch


BATCHES = (160, 400, 560, 8192, 16384, 32768)
H, D, ROUTED_FFN, SHARED_FFN, K, E, S = 4352, 2048, 2048, 2048, 16, 576, 2


def chunks(batch, capacity):
    if batch < 1 or not 1 <= capacity <= 8192:
        raise ValueError("Expected a positive BS and 1..8192 rows per launch")
    return [(start, min(batch, start + capacity)) for start in range(0, batch, capacity)]


def routes(rank, world, batch):
    # Every global slot has exactly one owner. Each row has K distinct experts.
    ids = (torch.arange(batch * K, dtype=torch.int32) + rank * batch * K).reshape(batch, K) % E
    weights = torch.rand((batch, K), generator=torch.Generator().manual_seed(rank + 892))
    weights /= weights.sum(1, keepdim=True)
    local = E // world
    n, rem = divmod(batch * K * world, E)
    counts = n + (torch.arange(rank * local, (rank + 1) * local) < rem).int()
    return ids, weights, counts


def router_reference(x, gate, bias):
    scores = torch.sigmoid(x.float() @ gate.float().T)
    ids = torch.argsort(scores + bias, dim=1, descending=True, stable=True)[:, :K]
    weights = scores.gather(1, ids)
    return ids.int().contiguous(), weights / weights.sum(1, keepdim=True).clamp_min(1e-20)


def router_inputs(rank, batch):
    # Exactly representable dot products exercise ties without rank changes from GEMM rounding.
    def signs(shape, seed):
        gen = torch.Generator().manual_seed(seed)
        return torch.randint(2, shape, generator=gen).bfloat16().mul_(2).sub_(1)

    x = signs((batch, H), 333 + rank)
    gate = signs((E, H), 1743) / 256
    bias = (torch.arange(E) % 64).float() * 1e-5
    return x, gate, bias


def weights(rank, world, mode, capacity):
    import torch_npu
    from deep_ep_experimental import latent_megamoe as lm

    gen = torch.Generator().manual_seed(2031)

    def dense(n, k):
        x = (torch.randn(n, k, generator=gen) * (k**-0.5)).bfloat16().npu()
        q, s = torch_npu.npu_dynamic_mx_quant(x, block_size=32, dst_type=torch.float8_e4m3fn)
        return q, s.view(torch.float8_e8m0fnu).reshape(n, k // 64, 2)

    def shared(n, k):
        q, s = dense(S * n, k)
        return q.view(S, n, k), s.view(S, n, k // 64, 2)

    down, up = dense(D, H), dense(H, D)
    first, second = lm.transform_weights_for_latent_mega_moe(
        shared(2 * SHARED_FFN, H), shared(H, SHARED_FFN), shared=True
    )
    gen.manual_seed(129 + rank)

    def packed(n, k):
        data = torch.randint(256, (E // world, n, k // 2), dtype=torch.uint8, generator=gen)
        scales = torch.randint(119, 122, (E // world, n, k // 64, 2), dtype=torch.uint8, generator=gen)
        return data.npu(), scales.npu().view(torch.float8_e8m0fnu)

    w1, w2 = lm.transform_weights_for_latent_mega_moe(
        packed(2 * ROUTED_FFN, D),
        packed(D, ROUTED_FFN),
        layout="mxfp4" if mode == "w4a4" else "auto",
        legacy_batch_size=capacity,
    )
    return (
        w1,
        w2,
        dict(
            shared_l1_weights=first,
            shared_l2_weights=second,
            routed_expert_down_proj=down,
            routed_expert_up_proj=up,
            routed_expert_norm=torch.linspace(0.25, 1.5, D).bfloat16().npu(),
            rms_norm_eps=1e-5,
        ),
    )


def run_case(buf, group, params, batch, args):
    from deep_ep_experimental import latent_megamoe as lm
    from deep_ep_experimental.latent_megamoe import api

    rank, world = group.rank(), group.size()
    spans = chunks(batch, buf.num_max_tokens_per_rank)
    w1, w2, kwargs = params
    router = {}
    if args.fused_router:
        x, gate, bias = router_inputs(rank, batch)
        ids, prob = router_reference(x, gate, bias)
        hist = torch.bincount(ids.flatten(), minlength=E)
        counts = torch.tensor(group.all_gather(hist.tolist(), f"routes-{batch}")).sum(0).view(world, -1)[rank].int()
        router = dict(router_weight=gate.npu(), router_bias=bias.npu())
    else:
        ids, prob, counts = routes(rank, world, batch)
        x = torch.randn((batch, H), generator=torch.Generator().manual_seed(333 + rank), dtype=torch.bfloat16)
    idx, prob, x = ids.npu(), prob.npu(), x.npu()
    y = torch.empty_like(x)

    def bind(start, end):
        size = end - start
        buf.topk_idx[:size].copy_(idx[start:end])
        buf.topk_weights[:size].copy_(prob[start:end])

    for start, end in spans:
        bind(start, end)
        buf.validate_inputs(end - start, x=x[start:end])
        if start == 0 or end - start != spans[0][1]:
            buf.prepare(end - start)

    if router:
        # Do not leave the expected routes in the output slots.
        buf.topk_idx[:batch].copy_((idx + 1) % E)
        buf.topk_weights[:batch].zero_()

    def forward(out, stats=None, *, explicit=False):
        for start, end in spans:
            if len(spans) > 1:
                bind(start, end)
            lm.fp8_fp4_latent_mega_moe(
                out[start:end], w1, w2, buf, x=x[start:end], cumulative_local_expert_recv_stats=stats,
                **kwargs, **({} if explicit else router)
            )
        return out

    stats = torch.zeros_like(counts, device="npu")
    if args.profile:
        from queued_profile import profile_operator
        import torch.distributed as dist

        temp = torch.ones(1, device="npu")
        dist.all_reduce(temp, async_op=True).wait()
        profile_operator(lambda: forward(y), args.output_dir / str(batch) / f"rank_{rank}", group=dist.group.WORLD)
    # Reuse the workspace and check both launches. A stale tile may surface
    # only when the allocator recycles storage on the second call.
    first = None
    if not args.profile:
        first = torch.empty_like(y)
        forward(first, stats)
    forward(y, stats)
    torch.npu.synchronize()
    fused = buf.last_projection_fused
    shared = buf.last_shared_fused
    backend = buf.last_launched_backend
    ids_match = weight_error = None
    if router:
        ids_match = torch.equal(buf.topk_idx[:batch].cpu(), ids)
        weight_error = (buf.topk_weights[:batch] - prob).abs().max().item()
        bind(0, batch)
    exact = True
    rmse = 0.0
    if not args.profile:
        other = torch.empty_like(y)
        reference_stats = torch.zeros_like(stats)
        with patch.object(api, "_can_fuse", return_value=False):
            forward(other, reference_stats, explicit=True)
        torch.npu.synchronize()
        if buf.last_projection_fused or buf.last_shared_fused:
            raise AssertionError("Composed control unexpectedly used fusion")
        exact = torch.equal(y, other)
        denominator = other.float().norm().clamp_min(1e-20)
        rmse = float((y.float() - other.float()).norm() / denominator)
        repeat_rmse = float((first.float() - y.float()).norm() / denominator)
    finite = bool(torch.isfinite(y.float()).all()) and (args.profile or math.isfinite(rmse + repeat_rmse))
    counts_ok = torch.equal(stats.cpu(), counts if args.profile else 2 * counts)
    if not args.profile:
        counts_ok &= torch.equal(reference_stats.cpu(), counts)
    expected = "mte_mxfp4" if args.mode == "w4a4" else "mte_optimized"
    schedule_ok = backend == expected and (shared or args.baseline)
    passed = finite and counts_ok and fused and schedule_ok and rmse < 0.005
    if args.fused_router:
        passed &= ids_match and weight_error < 1e-6
    if not args.profile:
        passed &= repeat_rmse < 0.005
    report = dict(
        rank=rank,
        ep=world,
        mode=args.mode,
        batch=batch,
        launches=len(spans),
        capacity=buf.num_max_tokens_per_rank,
        shared_fused=shared,
        projection_fused=fused,
        backend=backend,
        counts_ok=counts_ok,
        finite=finite,
        exact=None if args.profile else exact,
        relative_rmse=None if args.profile or not math.isfinite(rmse) else rmse,
        repeat_relative_rmse=None if args.profile or not math.isfinite(repeat_rmse) else repeat_rmse,
        router_ids_match=ids_match,
        router_max_weight_error=weight_error,
        passed=passed,
    )
    reports = group.all_gather(report, f"results-{batch}")
    if rank == 0:
        directory = args.output_dir / str(batch)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "parity.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
        print(
            "PREFILL",
            batch,
            "passed",
            all(r["passed"] for r in reports),
            "max_rRMSE",
            max((r["relative_rmse"] for r in reports if r["relative_rmse"] is not None), default=None),
            "exact",
            None if args.profile else sum(r["exact"] for r in reports),
            flush=True,
        )
    return all(r["passed"] for r in reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("w4a4", "w4a8"), default="w4a4")
    parser.add_argument("--batches", type=int, nargs="+", default=BATCHES)
    parser.add_argument("--chunk-rows", type=int, default=8192)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true", help="Allow independent shared FFN in the old build")
    parser.add_argument("--profile", action="store_true", help="Requires megamoe-perf queued_profile on PYTHONPATH")
    parser.add_argument("--fused-router", action="store_true", help="Check in-kernel sigmoid Top16 against CPU routes")
    args = parser.parse_args()
    if args.fused_router and (args.mode != "w4a4" or max(args.batches) > args.chunk_rows):
        parser.error("--fused-router requires w4a4 and one launch per batch (use --batches 17 560 8192)")
    if any(b <= 0 or b > 65536 for b in args.batches) or not 1 <= args.chunk_rows <= 8192:
        parser.error("Invalid batch or chunk size")
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from deep_ep_experimental import latent_megamoe as lm
    from deep_ep_experimental.latent_megamoe import api

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    os.environ["DEEPEP_MEGAMOE_BACKEND"] = "mte"

    if args.profile:
        kernel = Path(api._extension().__file__).resolve().with_name("liblatent_megamoe_kernel.so")
        mapped = {
            Path(line.split(maxsplit=5)[5]).resolve()
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "liblatent_megamoe_kernel.so" in line
        }
        if mapped != {kernel.resolve(strict=True)}:
            raise RuntimeError(f"Expected {kernel}, loaded {mapped}")
        print("MAPPED_KERNEL", os.environ["LOCAL_RANK"], hashlib.sha256(kernel.read_bytes()).hexdigest(), kernel)

    group = lm.StoreGroup.from_env(timeout=300)
    world, rank = group.size(), group.rank()
    try:
        if world not in (8, 32):
            raise ValueError("The 576-expert case needs EP8 or EP32")
        if "DEEPEP_SHMEM_ENDPOINT" not in os.environ:
            with socket.socket() as s:
                s.bind(("", 0))
                port = s.getsockname()[1]
            port = group.all_gather(port, "SHMEM endpoint")[0]
            os.environ["DEEPEP_SHMEM_ENDPOINT"] = f"tcp://{socket.gethostbyname(os.environ['MASTER_ADDR'])}:{port}"
        if args.profile:
            dist.init_process_group("hccl")
        capacity = min(args.chunk_rows, max(args.batches))
        buf = lm.LatentSymmBuffer(
            group,
            E,
            capacity,
            K,
            D,
            ROUTED_FFN,
            num_shared_experts=S,
            mma_type="fp4xfp4" if args.mode == "w4a4" else "fp8xfp4",
            ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
            timeout=300,
        )
        try:
            params = weights(rank, world, args.mode, capacity)
            if rank == 0:
                print("Loaded", api._extension().__file__, "EP", world, "capacity", capacity, flush=True)
            failed = [bs for bs in args.batches if not run_case(buf, group, params, bs, args)]
            if failed:
                raise AssertionError(f"Failed batches {failed}")
        finally:
            buf.destroy()
    finally:
        group.close()
        if args.profile and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    with torch.no_grad():
        main()
