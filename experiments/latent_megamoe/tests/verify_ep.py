"""Verify LatentMegaMoE with per-rank cached CPU Golden and optional projection parity."""

import argparse
import json
import os
from pathlib import Path
import socket
from unittest.mock import patch

import numpy as np
import torch

from deep_ep_experimental import latent_megamoe as lm
from deep_ep_experimental.latent_megamoe import api, golden, reference as mx
import latent_golden as lg
from latent_golden import make_case, routed_weights, routes
from projection_utils import projection_pair


def pack(pair, bits):
    w, sf = map(np.stack, zip(*pair))
    data = torch.from_numpy(w)
    if bits == 8:
        data = data.view(torch.float8_e4m3fn)
    return data.npu(), torch.from_numpy(sf).npu().view(torch.float8_e8m0fnu)


def compare_native(group, rank, world, batch, h, d, i, n, k, bits, check_fusion):
    """Compare actual projections with explicit MXFP8 -> MegaMoE -> MXFP8, sharing prepared weights."""
    from deep_ep_experimental import megamoe as mm
    from deep_ep_experimental.latent_megamoe.api import _mx_linear as linear

    # Load the wheel's bundled SHMEM before importing either device library.
    native = mm.api._extension()
    latent_native = api._extension()
    if hasattr(native, "_Projection") or not hasattr(latent_native, "_Projection"):
        raise AssertionError("Only LatentMegaMoE should register the native projection type")
    if hasattr(latent_native, "BF16Plan") or latent_native.bf16_enabled:
        raise AssertionError("LatentMegaMoE should register only quantized plans")
    for plan in (native.Plan, native.BF16Plan):
        if "projection" in (plan.forward.__doc__ or ""):
            raise AssertionError(f"Unexpected projection argument in MegaMoE {plan.__name__}.forward")

    e = n * world
    ids, prob = routes(rank, batch, e, k)
    case = make_case(rank, batch, h, d)

    def device(value):
        return torch.from_numpy(value).to(device="npu", dtype=torch.bfloat16)

    x = device(case["x"])
    down, up = (projection_pair(case[f"routed_expert_{side}_proj"]) for side in ("down", "up"))
    raw = [routed_weights(ex, d, i, bits) for ex in range(rank * n, (rank + 1) * n)]
    weights = mm.transform_weights_for_mega_moe(*(pack(pair, bits) for pair in zip(*raw)))
    del raw
    # MegaMoE defaults to pre-quant weighting for small batches. Compare
    # projections with identical routing arithmetic in both operators.
    config = dict(
        mma_type="fp8xfp4",
        route_weight_before_quant=False,
        ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
    )
    results = []
    for latent in (False, True):
        # SHMEM has one owner per process. Destroy it before opening the other extension.
        if latent:
            buf = lm.LatentSymmBuffer(group, e, batch, k, d, i, activation="swiglu", **config)
        else:
            buf = mm.SymmBuffer(group, e, batch, k, d, i, **config)
        try:
            buf.topk_idx.copy_(torch.from_numpy(ids))
            buf.topk_weights.copy_(torch.from_numpy(prob))
            if latent:
                opts = dict(x=x, routed_expert_down_proj=down, routed_expert_up_proj=up)
                call = lm.fp8_fp4_latent_mega_moe
                y = torch.empty_like(x)
            else:
                z = linear(x, down)
                opts = dict(x=z)
                call = mm.fp8_fp4_mega_moe
                y = torch.empty_like(z)
            buf.validate_inputs(batch, x=opts.get("x"))
            buf.prepare(batch)
            counts = torch.zeros(n, dtype=torch.int32, device="npu")
            call(y, *weights, buf, cumulative_local_expert_recv_stats=counts, **opts)
            if latent and check_fusion:
                assert buf.last_projection_fused
            if not latent:
                y = linear(y, up)
            torch.npu.synchronize()
            results.append((y.cpu(), counts.cpu()))
        finally:
            buf.destroy()
        group.barrier("completed LatentMegaMoE" if latent else "completed MegaMoE")
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print(f"PASS projected parity {rank=} {bits=} {batch=} {h=} {d=} {i=} {k=}", flush=True)


def run(args):
    import torch_npu  # noqa: F401

    local = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local)
    bits = lg.BITS[args.mode]
    group = lm.StoreGroup.from_env(bf16=False)
    rank, world = group.rank(), group.size()
    if world == int(os.environ["LOCAL_WORLD_SIZE"]) and "DEEPEP_SHMEM_ENDPOINT" not in os.environ:
        port = None
        if rank == 0:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
        port = group.all_gather(port, "local SHMEM port")[0]
        os.environ["DEEPEP_SHMEM_ENDPOINT"] = f"tcp://127.0.0.1:{port}"
    try:
        if args.compare_megamoe:
            model = lg.contract(args, world, rank)["model"]
            compare_native(
                group,
                rank,
                world,
                args.batch,
                model["hidden"],
                model["latent_hidden"],
                model["intermediate_hidden"],
                args.local_experts,
                args.topk,
                bits,
                args.check_fusion,
            )
            return
        run_accuracy(args, group, rank, world, bits)
    finally:
        group.close()


def outlier_report(actual, cached, report):
    """Locate bad tokens without changing the shared acceptance policy."""
    expected, _, selected = cached
    limit = report["diff_thd"]
    outliers = []
    for i in range(0, len(selected), 512):
        rows = selected[i : i + 512]
        a, b = actual[rows], expected[i : i + len(rows)]
        diff = np.abs(a - b)
        denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), (1.0 / (1 << 14)) / limit) + 1e-9
        mixed = np.where(diff < limit, diff, diff / denom)
        over = (~np.isfinite(mixed) | (mixed > report["max_diff"])).any(axis=1)
        outliers.extend(rows[over].tolist())
    return outliers


def run_accuracy(args, group, rank, world, bits):
    error = None
    try:
        spec = lg.prepare(args, world, rank)
        cached = golden.load(args.golden_dir, spec, rank)
    except Exception as exc:
        error = f"rank {rank}: {exc}"
    errors = group.all_gather(error, "validate LatentMegaMoE CPU Golden")
    if any(errors):
        raise RuntimeError(str(errors))

    model = spec["model"]
    a4w4 = args.mode == "w4a4"
    d, i = model["latent_hidden"], model["intermediate_hidden"]
    n, k, batch, bs = args.local_experts, args.topk, args.batch, spec["bs"]
    e, shared = model["num_experts"], model["num_shared_experts"]
    case, ids, prob = lg.inputs(spec, rank)
    raw = [routed_weights(ex, d, i, bits) for ex in range(rank * n, (rank + 1) * n)]

    def device(x):
        return torch.from_numpy(x).to(device="npu", dtype=torch.bfloat16)

    inputs = {name: device(value) for name, value in case.items() if isinstance(value, np.ndarray)}
    for key in ("routed_expert_down_proj", "routed_expert_up_proj"):
        inputs[key] = projection_pair(case[key])
    if shared:

        def shared_pair(key):
            w, sf = case[key]
            weight, scales = pack(zip(w, sf), model["shared_weight_bits"])
            if args.shared_list:
                return list(zip(weight.unbind(), scales.unbind()))
            return (weight[0], scales[0]) if shared == 1 else (weight, scales)

        inputs["shared_l1_weights"], inputs["shared_l2_weights"] = lm.transform_weights_for_latent_mega_moe(
            shared_pair("shared_l1_weights"),
            shared_pair("shared_l2_weights"),
            shared=True,
        )
    if args.activation_clamp is not None:
        inputs["activation_clamp"] = args.activation_clamp
    buf = lm.LatentSymmBuffer(
        group,
        e,
        batch,
        k,
        latent_hidden=d,
        intermediate_hidden=i,
        num_shared_experts=shared,
        variable_token_counts=args.masked,
        route_weight_before_quant=args.preweight,
        mma_type="fp4xfp4" if a4w4 else "fp8xfp4",
        ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
    )
    try:
        weights = lm.transform_weights_for_latent_mega_moe(
            *(pack(pair, bits) for pair in zip(*raw)),
            activation=buf.activation,
            layout="mxfp4" if a4w4 else ("legacy" if args.legacy else "auto"),
            legacy_batch_size=batch,
        )
        del raw
        buf.topk_idx[:bs].copy_(torch.from_numpy(ids))
        buf.topk_weights[:bs].copy_(torch.from_numpy(prob))
        buf.validate_inputs(bs, x=inputs["x"])
        buf.prepare(bs)
        out = torch.empty_like(inputs["x"])
        stats = torch.full((n,), 7, dtype=torch.int32, device="npu")
        call = lm.fp8_fp4_latent_mega_moe
        call(out, *weights, buf, cumulative_local_expert_recv_stats=stats, **inputs)
        counts = stats - 7
        call(out, *weights, buf, cumulative_local_expert_recv_stats=stats, **inputs)
        torch.npu.synchronize()
        actual = out.float().cpu().numpy()
        counts = counts.cpu().numpy()
        if getattr(args, "capture_dir", None) is not None:
            args.capture_dir.mkdir(parents=True, exist_ok=True)
            key = args.capture_dir / f"{args.mode}_{bs}_{rank}"
            np.save(key.with_suffix(".npy"), (actual.view(np.uint32) >> 16).astype(np.uint16))
            metadata = dict(
                spec=spec,
                rank=rank,
                counts=counts.tolist(),
                cumulative=stats.cpu().tolist(),
                fused=buf.last_projection_fused,
                shared=buf.last_shared_fused,
                backend=buf.last_launched_backend,
            )
            key.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
        report = golden.rank_report(spec, rank, args.golden_dir, cached, actual, counts, stats.cpu().numpy())
        report.update(
            mode=args.mode,
            model=model,
            routing=args.routing,
            backend=buf.last_launched_backend,
            projection_fused=buf.last_projection_fused,
            shared_fused=buf.last_shared_fused,
            legacy=args.legacy,
            norm=spec["norm"],
            masked=args.masked,
            preweight=args.preweight,
            activation_clamp=args.activation_clamp,
        )
        if a4w4:
            report["passed"] &= report["backend"] == "mte_mxfp4"
        if args.legacy:
            report["passed"] &= report["backend"] == "mte_legacy"
        if args.check_shared_fusion:
            expected_backend = "mte_mxfp4" if a4w4 else "mte_optimized"
            report["passed"] &= report["shared_fused"] and report["backend"] == expected_backend
        if args.check_fusion or args.check_shared_fusion:
            reference = torch.empty_like(out)
            reference_stats = torch.zeros_like(stats)
            with patch.object(api, "_can_fuse", return_value=False):
                call(reference, *weights, buf, cumulative_local_expert_recv_stats=reference_stats, **inputs)
            torch.npu.synchronize()
            parity = mx.error_metrics(actual, reference.cpu().float().numpy())
            parity["counts_equal"] = bool(np.array_equal(counts, reference_stats.cpu().numpy()))
            parity["passed"] = (
                report["projection_fused"]
                and not buf.last_projection_fused
                and parity["counts_equal"]
                and parity["finite"]
                and parity["relative_rmse"] < 0.005
            )
            report["parity"] = parity
            report["passed"] &= parity["passed"]
        if args.diagnose:
            outliers = outlier_report(actual, cached, report)
            report["outlier_tokens"] = outliers
            if outliers:
                # Independent, unfused down projection on identical inputs. This
                # diagnostic never feeds the Golden or changes the verdict.
                down = api._mx_linear(inputs["x"], inputs["routed_expert_down_proj"])
                device_rows = down.float().cpu().numpy()[outliers]
                host_rows = lg.project(mx.bf16(case["x"][outliers]), case["routed_expert_down_proj"])
                dtype = "fp4" if a4w4 else "fp8"
                different = mx.round_activation(device_rows, dtype) != mx.round_activation(host_rows, dtype)
                report["outliers_with_down_requant_diff"] = np.asarray(outliers)[different.any(1)].tolist()
    finally:
        buf.destroy()

    reports = group.all_gather(report, "LatentMegaMoE accuracy reports")
    if rank == 0:
        directory = args.output_dir or Path("benchmark-runs/latent") / os.environ.get("TORCHELASTIC_RUN_ID", "local")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "accuracy.json"
        path.write_text(json.dumps(reports, indent=2, allow_nan=False), encoding="utf-8")
        print(f"[ACCURACY] {args.mode} {path}", flush=True)
        for item in reports:
            print(
                f"rank={item['rank']} passed={item['passed']} bad={item['bad_elements']}/{item['elements']} "
                f"max_mixed={item['max_mixed_error']} relative_rmse={item['relative_rmse']}",
                flush=True,
            )
    if not all(item["passed"] for item in reports):
        raise AssertionError(f"LatentMegaMoE {args.mode} failed, see accuracy.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    lg.add_arguments(parser)
    parser.add_argument("--shared-list", action="store_true", help="Prepare quantized shared weights per expert")
    parser.add_argument("--output-dir", type=Path, help="Directory for the global accuracy.json")
    parser.add_argument("--capture-dir", type=Path, help="Save BF16 outputs and counts for score_small.py")
    parser.add_argument("--check-shared-fusion", action="store_true", help="Require in-kernel shared MXFP8 and parity")
    parser.add_argument("--check-fusion", action="store_true", help="Require fused MTE projections and verify parity")
    parser.add_argument("--diagnose", action="store_true", help="Report outlier tokens and down-projection differences")
    parser.add_argument("--compare-megamoe", action="store_true", help="Requires both extensions in the wheel")
    parser.add_argument("--legacy", action="store_true", help="Exercise the W4A8 legacy MTE weight layout")
    args = parser.parse_args()
    if args.check_shared_fusion and (
        args.legacy
        or args.masked
        or args.preweight
        or args.no_shared
        or args.shared_weight_bits not in (None, 8)
        or args.compare_megamoe
    ):
        parser.error("--check-shared-fusion needs W4A4 or optimized W4A8 prefill and MXFP8 shared weights")
    if args.compare_megamoe and args.routing != "latent":
        parser.error("--compare-megamoe uses the original Latent routes")
    if args.activation_clamp is not None and (args.compare_megamoe or args.legacy):
        parser.error("--activation-clamp requires quantized SwiGLU without --compare-megamoe or --legacy")
    if args.compare_megamoe and args.mode == "w4a4":
        parser.error("The original MegaMoE does not provide native A4W4 in both layers")
    if args.compare_megamoe and (args.no_norm or args.no_shared or args.preweight or args.masked or args.legacy):
        parser.error("--compare-megamoe uses dense routes, automatic layout, no RMSNorm and no shared experts")
    if args.preweight and (args.mode != "w4a8" or args.topk > 8 or args.legacy):
        parser.error("--preweight requires optimized A8W4 and K <= 8")
    if args.masked and (args.mode != "w4a8" or args.batch < 2 or args.legacy):
        parser.error("--masked requires optimized A8W4 and batch >= 2")
    if args.legacy and (args.mode != "w4a8" or args.compare_megamoe):
        parser.error("--legacy requires --mode w4a8 without --compare-megamoe")
    run(args)
