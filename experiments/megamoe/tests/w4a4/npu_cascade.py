"""Independent NPU cascade for the W4 acceptance matrix.

Launch once per expert count and precision with torchrun.
Example arguments: npu_cascade.py --experts 448 --mode a4w4 --output-dir results
Add --check-route-switch --bs-values 32,64,128 to change IDs on the same
plan. Add --variable-ll-capacity 1024 for unequal local sizes.
Use --require-mte --variable-capacity 4097 --bs-values 1025,4097
to check ordinary MTE with unequal sizes beyond the LL window.
Use --bs-values 32,63,64,65 --repeat-batches 20 to exercise bank reuse
when ranks have equal counts but the next launch changes the batch size.

The public Wave forward runs first. Only after freeing its SHMEM runtime
does the reference use HCCL all-to-all, BF16 GEMMs on decoded planar operands,
FP32 SwiGLU and MX rounding. No Wave kernel, dispatch metadata, transformed
weights or measured output participates in computing the reference.
"""

import argparse
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path

import numpy as np

from deep_ep_experimental.megamoe import StoreGroup, SymmBuffer, fp4_fp4_mega_moe, fp8_fp4_mega_moe
from deep_ep_experimental.megamoe import transform_weights_for_mega_moe
from deep_ep_experimental.megamoe.backend import default_preweight, ll_eligible
from deep_ep_experimental.megamoe.benchmark import expected_ctp_rows, inputs, load_config
from deep_ep_experimental.megamoe.reference import dequantize_input, make_weights, quantize_deepgemm, unpack_weight
from deep_ep_experimental.megamoe.validation import collective_check

BATCHES = (32, 64, 128, 256, 512, 1024)
MODES = {"a8w4": "fp8xfp4", "a4w4": "fp4xfp4", "a8w8": "fp8xfp8"}
LIMIT = 0.02


def arguments(mixed=False):
    parser = argparse.ArgumentParser(description="LL mixed precision replay" if mixed else __doc__)
    parser.add_argument("--experts", type=int, required=True)
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--intermediate-hidden", type=int)
    parser.add_argument("--topk", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--routing", choices=("balanced", "random"), default="balanced")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--activation-clamp", type=float, default=10.0)
    if not mixed:
        parser.add_argument("--mode", choices=("a8w4", "a4w4"), required=True)
        parser.add_argument("--bs-values", default=",".join(map(str, BATCHES)))
        parser.add_argument(
            "--repeat-batches",
            type=int,
            default=1,
            help="Replay the same BS sequence and require identical results on the requested path",
        )
        parser.add_argument(
            "--variable-ll-capacity",
            "--variable-capacity",
            type=int,
            help="Exercise unequal local BS and require LL unless --require-mte is set",
        )
        parser.add_argument(
            "--require-mte",
            action="store_true",
            help="Force ordinary optimized MTE Wave and reject LL or legacy launches",
        )
        parser.add_argument(
            "--check-queue-overflow",
            action="store_true",
            help="On LL, inject duplicate and out-of-range IDs after validation, then verify both banks recover",
        )
        parser.add_argument("--no-shared", action="store_true", help="Run W4 without a shared expert")
        masks = parser.add_mutually_exclusive_group()
        masks.add_argument("--mask-routes", action="store_true", help="Mask whole tokens and individual slots")
        masks.add_argument(
            "--check-route-switch",
            action="store_true",
            help="Reuse one plan for valid, partially masked, all masked and valid IDs",
        )
        parser.add_argument("--route-weight-before-quant", action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    if args.seed < 0 or not np.isfinite(args.activation_clamp) or args.activation_clamp <= 0:
        parser.error("Use a nonnegative seed and positive finite activation clamp")
    if not mixed and args.mask_routes and not args.variable_ll_capacity:
        parser.error("--mask-routes requires --variable-capacity")
    if not mixed and (
        args.repeat_batches < 1 or (args.repeat_batches > 1 and (args.check_route_switch or args.check_queue_overflow))
    ):
        parser.error("Use a positive repeat count. Repeats cannot combine with route switches or overflow checks")
    return args


def launch(args, run):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env(timeout=600)
    try:
        world = group.size()
        per_host = int(os.environ["LOCAL_WORLD_SIZE"])
        config = load_config("deepseek_v4_1", getattr(args, "bs_values", None) or ",".join(map(str, BATCHES)))
        model = config["model"]
        model["num_experts"] = args.experts
        for key, value in (
            ("hidden", args.hidden),
            ("intermediate_hidden", args.intermediate_hidden),
            ("num_topk", args.topk),
        ):
            if value is not None:
                model[key] = value
        config["seed"] = args.seed
        kind = getattr(args, "mode", "mixed")
        if kind != "mixed":
            if args.route_weight_before_quant is None:
                args.route_weight_before_quant = default_preweight(
                    MODES[kind], args.variable_ll_capacity or max(config["bs_values"])
                )
            config["route_weight_before_quant"] = args.route_weight_before_quant
            if args.repeat_batches > 1:
                config["repeat_batches"] = args.repeat_batches
            if args.check_queue_overflow:
                if args.require_mte or model["num_topk"] < 2 or args.mask_routes or args.check_route_switch:
                    raise ValueError("Queue overflow checks require LL, K >= 2 and unmasked test batches")
                config["check_queue_overflow"] = True
            if args.require_mte:
                os.environ["DEEPEP_MEGAMOE_BACKEND"] = "mte"
                config["require_mte"] = True
            if args.no_shared:
                model["num_shared_experts"] = 0
            if args.check_route_switch:
                config["check_route_switch"] = True
            if args.variable_ll_capacity is not None:
                config["variable_ll_capacity"] = args.variable_ll_capacity
                config["mask_routes"] = args.mask_routes
        capacity = config.get("variable_ll_capacity", max(config["bs_values"]))
        limit = 65536 if config.get("require_mte") else 1024
        if config.get("check_route_switch") and not max(config["bs_values"]) <= capacity <= limit:
            raise ValueError(f"Route switch checks require capacity in [largest BS, {limit}]")
        hccl = world > per_host and ll_eligible(
            world,
            per_host,
            args.experts,
            model["num_shared_experts"],
            model["hidden"],
            model["intermediate_hidden"],
            model["num_topk"],
            capacity,
            MODES.get(kind, MODES["a8w4"]),
            config.get("route_weight_before_quant", True),
        )
        collective_check(group, "acceptance", None, (config, kind, args.routing, args.activation_clamp, per_host, hccl))
        if args.experts <= 0 or args.experts % world:
            raise ValueError("Positive expert count must divide evenly across ranks")
        suffix = "" if config.get("route_weight_before_quant", True) else "_post"
        if config.get("require_mte"):
            suffix += "_mte"
        if not model["num_shared_experts"]:
            suffix += "_s0"
        if "variable_ll_capacity" in config:
            suffix += f"_variable{capacity}" + ("_masked" if args.mask_routes else "")
        if config.get("check_route_switch"):
            suffix += "_switch"
        if config.get("check_queue_overflow"):
            suffix += "_overflow"
        if "repeat_batches" in config:
            suffix += f"_repeat{config['repeat_batches']}"
        root = args.output_dir / f"e{args.experts}_{kind}_{args.routing}{suffix}"
        path = root / f"rank_{group.rank()}"
        path.mkdir(parents=True, exist_ok=False)
        manifest = dict(config=config, ep=world, kind=kind, routing=args.routing, clamp=args.activation_clamp)
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if hccl:
            dist.init_process_group(backend="hccl")
            dist.barrier()
        with torch.no_grad():
            report = run(group, args, config, path)
        if dist.is_initialized():
            dist.destroy_process_group()
        (path / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        reports = group.all_gather(report, "acceptance reports")
        passed = all(item["passed"] for item in reports)
        if group.rank() == 0:
            summary = dict(passed=passed, **manifest, reports=reports)
            (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
            print(f"{kind} E{args.experts} passed={passed} {root / 'summary.json'}", flush=True)
        group.close()
        if not passed:
            raise AssertionError("One or more ranks failed acceptance")
    except BaseException as error:
        group.abort(f"{type(error).__name__}: {error}")
        raise


@dataclass
class Batch:
    x8: tuple
    x4: tuple
    ids: np.ndarray
    weights: np.ndarray
    histogram: np.ndarray
    local_counts: np.ndarray


# EP32 reproductions preserve the global token count. Other sizes alternate
# across ranks so --bs-values 1,65,257 also exercises tails and bank reuse.
EP32_SIZES = {
    32: (
        35,
        30,
        35,
        34,
        32,
        31,
        32,
        30,
        33,
        33,
        33,
        34,
        33,
        35,
        34,
        29,
        31,
        33,
        32,
        31,
        29,
        29,
        32,
        30,
        32,
        29,
        35,
        31,
        31,
        29,
        35,
        32,
    ),
    64: (
        63,
        63,
        61,
        63,
        63,
        65,
        66,
        63,
        61,
        61,
        59,
        63,
        64,
        64,
        69,
        65,
        63,
        62,
        65,
        65,
        67,
        66,
        62,
        65,
        65,
        65,
        65,
        65,
        67,
        67,
        63,
        63,
    ),
}


def build_batches(group, config, routing):
    result = {}
    rank, world = group.rank(), group.size()
    experts = config["model"]["num_experts"]
    for bs in config["bs_values"]:
        variable = "variable_ll_capacity" in config
        sizes = [bs] * world
        if variable:
            sizes = EP32_SIZES.get(bs) if world == 32 else None
            if sizes is None:
                sizes = [max(1, bs - (r % 2)) for r in range(world)]
            limit = 65536 if config.get("require_mte") else 1024
            if not max(sizes) <= config["variable_ll_capacity"] <= limit:
                raise ValueError(f"Each local BS must fit the test capacity in [1, {limit}]")
        x, ids, probs = inputs(config, rank, sizes[rank], routing, world=world)
        if variable and routing == "balanced":
            k = ids.shape[1]
            q = np.arange(ids.size) + sum(sizes[:rank]) * k
            ids[:] = ((q % world) * (experts // world) + (q // world) % (experts // world)).reshape(ids.shape)
        if config.get("mask_routes"):
            ids[::4] = -1
            ids[1::4, 0] = -1
            ids[2::4, -1] = -1
            probs[ids < 0] = 0
        result[bs] = routed_batch(group, bs, experts, quantize_deepgemm(x), quantize_deepgemm(x, fp4=True), ids, probs)
    return result


def routed_batch(group, bs, experts, x8, x4, ids, probs):
    rank, world = group.rank(), group.size()
    histogram = np.bincount(ids[ids >= 0], minlength=experts)
    counts = np.asarray(group.all_gather(histogram.tolist(), f"route histogram BS={bs}"))
    local = counts.reshape(world, world, -1)[:, rank, :]
    return Batch(x8, x4, ids, probs, counts, local.sum(axis=0))


def route_cases(group, config, batches):
    for bs, batch in batches.items():
        yield str(bs), batch, True
        if config.get("check_route_switch"):
            # Only the last source has a missing slot. The last ID may be
            # beyond the first 512 threads. The other sources stay unmasked.
            for label in ("partial", "empty"):
                ids, probs = batch.ids.copy(), batch.weights.copy()
                if label == "empty":
                    ids.fill(-1)
                elif group.rank() == group.size() - 1:
                    ids[-1, -1] = -1
                probs[ids < 0] = 0
                case = routed_batch(group, bs, config["model"]["num_experts"], batch.x8, batch.x4, ids, probs)
                yield f"{bs}_{label}", case, False
            yield f"{bs}_restored", batch, False


def raw_weights(config, rank, mode, world):
    model = config["model"]
    h, inner = model["hidden"], model["intermediate_hidden"]
    seed = config["seed"]
    routed = make_weights(model["num_experts"] // world, h, inner, seed + rank, weight_bits=8 if mode == "a8w8" else 4)
    shared = None
    if mode != "a8w8" and model["num_shared_experts"]:
        shared = make_weights(1, h, inner, seed + 100000, weight_bits=8)
    return routed, shared


def prepare_weights(raw, mode):
    import torch

    def pair(projection, fp8):
        weight, scale = projection
        dtype = torch.float8_e4m3fn if fp8 else torch.uint8
        return torch.from_numpy(weight).npu().view(dtype), torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu)

    routed, shared = raw
    layout = "a4w4_nd" if mode == "a4w4" else "auto"
    prepared = transform_weights_for_mega_moe(
        *(pair(p, mode == "a8w8") for p in routed), layout=layout, keep_planar=False
    )
    shared_kw = {}
    if shared:
        sw1, sw2 = transform_weights_for_mega_moe(*(pair(p, True) for p in shared), shared=True, layout=layout)
        shared_kw = dict(shared_l1_weights=sw1, shared_l2_weights=sw2)
    return prepared, shared_kw


def standalone(group, config, mode):
    pre = mode != "a8w8" and config.get("route_weight_before_quant", True)
    model = dict(config["model"])
    if mode == "a8w8":
        model["num_shared_experts"] = 0
    variable = bool(config.get("check_route_switch")) or "variable_ll_capacity" in config
    return SymmBuffer(
        group,
        **model,
        num_max_tokens_per_rank=config.get("variable_ll_capacity", max(config["bs_values"])),
        variable_token_counts=variable,
        ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
        mma_type=MODES[mode],
        route_weight_before_quant=pre,
    )


def forward(view, mode, batch, weights, clamp, *, preflight=True, counter=None, prior=7, initial=float("nan")):
    import torch

    bs = len(batch.ids)

    def upload(dst, src):
        dst[:bs].view(torch.uint8).copy_(torch.from_numpy(src).view(torch.uint8))

    upload(view.x, batch.x8[0])
    upload(view.x_sf, batch.x8[1])
    if mode == "a4w4":
        upload(view.x_fp4, batch.x4[0])
        upload(view.x_fp4_sf, batch.x4[1])
    view.topk_idx[:bs].copy_(torch.from_numpy(batch.ids))
    view.topk_weights[:bs].copy_(torch.from_numpy(batch.weights))
    if preflight:
        view.validate_inputs(bs)
        view.prepare(bs)
    y = torch.full((bs, view.hidden), initial, device="npu", dtype=torch.bfloat16)
    counts = (
        counter if counter is not None else torch.full((len(batch.local_counts),), 7, device="npu", dtype=torch.int32)
    )
    fn = fp4_fp4_mega_moe if mode == "a4w4" else fp8_fp4_mega_moe
    routed, shared = weights
    fn(y, *routed, view, activation_clamp=clamp, cumulative_local_expert_recv_stats=counts, **shared)
    actual = y.cpu()
    observed = counts.cpu().numpy() - prior
    backend = view.last_launched_backend
    ll = view.last_launched_ll
    rows = int(view.ctp_rows) if ll else 0
    expected = 0
    if ll and view.flash_schedule["ctp_planes"]:
        rank, world = view.group.rank(), view.group.size()
        incoming = batch.histogram.reshape(world, world, -1)[:, rank, :]
        expected = expected_ctp_rows(incoming, rank, view.flash_schedule["aic_num"])
    correct_path = backend in ("mte_optimized", "mte_legacy") or (mode == "a8w4" and backend == "urma")
    if ll:
        correct_path = mode != "a8w8" and backend == "mte_optimized"
    report = dict(
        mode=mode,
        bs=bs,
        backend=backend,
        uses_ll=view.uses_ll,
        last_launched_ll=ll,
        variable_token_counts=view.variable_token_counts,
        schedule=view.flash_schedule,
        route_weight_before_quant=view.route_weight_before_quant,
        observed=observed.tolist(),
        expected=batch.local_counts.tolist(),
        finite=bool(torch.isfinite(actual).all()),
        ctp_rows=rows,
        expected_ctp_rows=expected,
        counts_equal=bool(np.array_equal(observed, batch.local_counts)),
        backend_equal=correct_path and view.routed_mode == mode,
    )
    report["passed"] = report["finite"] and report["counts_equal"] and report["backend_equal"] and rows == expected
    return actual, report


def _operand(array):
    import torch

    # Decoded MX values (half integers or E4M3 with power-of-two scales)
    # fit BF16 exactly for this finite input generator.
    return torch.from_numpy(array).to(device="npu", dtype=torch.bfloat16)


def _mx_roundtrip(values, fp4, *, native_fp8=False):
    """Round FP32 groups of 32 on device, independently of the Wave quantizer."""
    import torch

    groups = values.reshape(-1, 32)
    if native_fp8:
        groups = groups.bfloat16().float()
    peak = groups.abs().amax(dim=1, keepdim=True)
    if native_fp8:
        # Ordinary post-weighted A8W4 and URMA use BF16/MaxExp.
        scale = torch.exp2(torch.floor(torch.log2(torch.where(peak > 0, peak, 1.0))) - 8)
    else:
        target = peak * (1 / 7.25) if fp4 else peak.clamp_min(1e-4) / 448
        # Compare against a power of two to avoid log2 rounding just above a boundary.
        scale = torch.exp2(torch.round(torch.log2(target.clamp_min(2.0**-100))))
        scale = torch.where(scale < target, scale * 2, scale)
    mag = (groups.abs() / scale).clamp_max(6 if fp4 else 448)
    if fp4:
        # E2M1 has steps of 0.5, 1 and 2. torch.round resolves ties to even.
        step = torch.where(mag >= 4, 2.0, torch.where(mag >= 2, 1.0, 0.5))
    else:
        step = torch.exp2(torch.floor(torch.log2(mag.clamp_min(2.0**-6))) - 3)
    rounded = torch.round(mag / step) * step
    return (groups.sign() * rounded * scale).reshape_as(values).to(torch.bfloat16)


def _expert(x, weights, index, mode, clamp, pre, prob=None, *, panel=False, urma=False):
    import torch

    bits = 8 if prob is None else 4

    def matrix(pair):
        data, scale = pair
        return _operand(unpack_weight((data[index], scale[index]), weight_bits=bits))

    gate, up = (x @ matrix(weights[0]).T).float().chunk(2, dim=-1)
    hidden = torch.nn.functional.silu(gate.clamp_max(clamp)) * up.clamp(-clamp, clamp)
    if pre and prob is not None:
        hidden = hidden * prob
    packed = mode == "a4w4" and prob is not None
    return (
        _mx_roundtrip(hidden, packed, native_fp8=mode == "a8w4" and (urma or (not pre and not panel)))
        @ matrix(weights[1]).T
    )


def _exchange(tensor):
    import torch
    import torch.distributed as dist

    target = torch.empty_like(tensor)
    dist.all_to_all_single(target, tensor)
    return target


def cascade(batch, raw, mode, rank, clamp, pre, *, panel=False, urma=False):
    """Use fixed-size pairwise blocks for HCCL, even on empty peer edges."""
    import torch

    routed, shared = raw
    bs, topk = batch.ids.shape
    fp4 = mode == "a4w4"
    x8 = dequantize_input(*batch.x8)
    x = unpack_weight(batch.x4) if fp4 else x8
    h = x.shape[1]
    world = len(batch.histogram)
    counts = batch.histogram.reshape(world, world, -1)
    lengths = counts.sum(axis=2)
    width = max(1, int(lengths.max()))
    # Stable destination/expert order is reversible and does not require
    # the production kernel's dispatch indices or result layout.
    active = np.flatnonzero(batch.ids.ravel() >= 0)
    order = active[np.argsort(batch.ids.ravel()[active], kind="stable")]
    valid = np.arange(width)[None, :] < lengths[rank, :, None]
    send = np.zeros((world, width, h + 8), dtype=np.float32)
    send[:, :, :h][valid] = x[order // topk]
    send[:, :, h][valid] = batch.weights.ravel()[order]
    recv = _exchange(torch.from_numpy(send).npu()).reshape(-1, h + 8)

    # Each incoming peer block consists of contiguous local expert runs.
    # Send padding to the end so empty runs never enter a GEMM.
    local = len(batch.local_counts)
    expert = np.full((world, width), local, dtype=np.int32)
    for peer, split in enumerate(counts[:, rank, :]):
        expert[peer, : int(split.sum())] = np.repeat(np.arange(local), split)
    permutation = np.argsort(expert.ravel(), kind="stable")
    grouped = recv.index_select(0, torch.from_numpy(permutation).npu())
    reply = torch.zeros((world * width, h), dtype=torch.bfloat16, device="npu")
    start = 0
    for idx, length in enumerate(batch.local_counts.tolist()):
        if length:
            stop = start + length
            block = grouped[start:stop]
            reply[start:stop] = _expert(
                block[:, :h].to(torch.bfloat16),
                routed,
                idx,
                mode,
                clamp,
                pre,
                block[:, h : h + 1],
                panel=panel,
                urma=urma,
            )
            start = stop
    reply = reply.index_select(0, torch.from_numpy(np.argsort(permutation)).npu())
    returned = _exchange(reply.reshape(world, width, h))
    indices = np.flatnonzero(valid)[np.argsort(order)]
    routes = torch.zeros((bs * topk, h), device="npu", dtype=torch.bfloat16)
    if active.size:
        replies = returned.reshape(-1, h).index_select(0, torch.from_numpy(indices).npu())
        routes.index_copy_(0, torch.from_numpy(active).npu(), replies)
    routes = routes.reshape(bs, topk, h)
    weights = None if pre else torch.from_numpy(batch.weights).npu()
    result = torch.zeros((bs, h), device="npu", dtype=torch.float32)
    for slot in range(topk):
        value = routes[:, slot].float()
        if weights is not None:
            value = value * weights[:, slot : slot + 1]
        result.add_(value)
    if shared is not None:
        result.add_(_expert(_operand(x8), shared, 0, mode, clamp, pre, panel=panel, urma=urma).float())
    return result.to(torch.bfloat16).cpu()


def relative_errors(actual, expected):
    a, b = actual.float().numpy(), expected.float().numpy()
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return dict(passed=False, reason="nonfinite output")
    diff = np.sum((a - b) ** 2, axis=-1, dtype=np.float64)
    norm = np.sum(b**2, axis=-1, dtype=np.float64)
    tokens = np.sqrt(diff / np.maximum(norm, 1e-30))
    overall = float(np.sqrt(diff.sum() / max(norm.sum(), 1e-30)))
    worst = int(np.argmax(tokens))
    return dict(
        passed=max(overall, float(tokens[worst])) <= LIMIT,
        relative_rmse=overall,
        worst_token=worst,
        worst_relative_rmse=float(tokens[worst]),
        threshold=LIMIT,
    )


def matches_path(config, item):
    if config.get("require_mte"):
        if item["mode"] == "a4w4":
            schedule = item["schedule"]
            if schedule["routed_bits"] != 4 or schedule["dispatch_ub_bytes"] > 112 * 1024:
                return False
            variable = bool(config.get("check_route_switch")) or "variable_ll_capacity" in config
            if (
                item["variable_token_counts"] != variable
                or item["route_weight_before_quant"] != config["route_weight_before_quant"]
            ):
                return False
        return item["backend"] == "mte_optimized" and not item["last_launched_ll"]
    if "variable_ll_capacity" in config or config.get("check_route_switch") or "repeat_batches" in config:
        return item["last_launched_ll"]
    return True


def run_cascade(group, args, config, path):
    import torch

    batches = build_batches(group, config, args.routing)
    raw = raw_weights(config, group.rank(), args.mode, group.size())
    prepared = prepare_weights(raw, args.mode)
    view = standalone(group, config, args.mode)
    observed = {}
    for name, batch, preflight in route_cases(group, config, batches):
        actual, item = forward(view, args.mode, batch, prepared, args.activation_clamp, preflight=preflight)
        if config.get("check_queue_overflow"):
            if not item["last_launched_ll"]:
                raise RuntimeError("Duplicate route injection requires LL")
            # Bypass host validation only for this intentionally malformed launch.
            # All slots target expert zero. Each source can publish at most its BS.
            bad = replace(batch, ids=np.zeros_like(batch.ids))
            invalid, overflow = forward(
                view, args.mode, bad, prepared, args.activation_clamp, preflight=False, initial=0.0
            )
            expected = np.zeros_like(batch.local_counts)
            if group.rank() == 0:
                expected[0] = batch.histogram.sum() // batch.ids.shape[1]
            item["overflow_detected"] = (
                overflow["last_launched_ll"]
                and bool(torch.isnan(invalid).any())
                and np.array_equal(overflow["observed"], expected)
            )
            item["passed"] &= item["overflow_detected"]
            # Change just the last slot after warmup, including slots beyond
            # the first SIMT pass. A missing producer must not stall Combine.
            for label, expert in (
                ("positive_oob", view.num_experts),
                ("negative_oob", -2 if view.variable_token_counts else -1),
            ):
                ids = batch.ids.copy()
                ids[-1, -1] = expert
                invalid, check = forward(
                    view,
                    args.mode,
                    replace(batch, ids=ids),
                    prepared,
                    args.activation_clamp,
                    preflight=False,
                    initial=0.0,
                )
                item[label] = (
                    check["last_launched_ll"]
                    and bool(torch.isnan(invalid[-1]).all())
                    and torch.equal(actual[:-1], invalid[:-1])
                )
                item["passed"] &= item[label]
            for bank in range(2):
                restored, check = forward(view, args.mode, batch, prepared, args.activation_clamp, preflight=False)
                item[f"restored_{bank}"] = (
                    check["last_launched_ll"] and check["passed"] and torch.equal(actual, restored)
                )
                item["passed"] &= item[f"restored_{bank}"]
        observed[name] = batch, actual, item
    # Repeat in the original order on the same registered window. Consecutive
    # repeats of one size cannot reveal stale rows left by a different size.
    for iteration in range(1, config.get("repeat_batches", 1)):
        for batch, actual, item in observed.values():
            repeated, check = forward(view, args.mode, batch, prepared, args.activation_clamp)
            if not (matches_path(config, check) and check["passed"] and torch.equal(actual, repeated)):
                item.setdefault("failed_repeats", []).append(iteration + 1)
                item["passed"] = False
    torch.npu.synchronize()
    view.destroy()
    del view, prepared
    group.barrier("release Wave before reference all-to-all")
    # The independent reference always uses HCCL, including on a single host.
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="hccl")
        torch.distributed.barrier()
    reports = []
    for name, (batch, actual, item) in observed.items():
        if config.get("check_route_switch"):
            item["case"] = name
        item["passed"] &= matches_path(config, item)
        reference = cascade(
            batch,
            raw,
            args.mode,
            group.rank(),
            args.activation_clamp,
            args.route_weight_before_quant,
            panel=item["last_launched_ll"],
            urma=item["backend"] == "urma",
        )
        item["cascade"] = relative_errors(actual, reference)
        item["passed"] &= item["cascade"]["passed"]
        reports.append(item)
        (path / f"bs_{name}.json").write_text(json.dumps(item, indent=2), encoding="utf-8")
    return dict(rank=group.rank(), passed=all(x["passed"] for x in reports), cases=reports)


if __name__ == "__main__":
    launch(arguments(), run_cascade)
