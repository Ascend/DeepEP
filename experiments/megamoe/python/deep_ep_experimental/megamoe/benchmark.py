# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Installed-package accuracy/performance runner. Launch with torchrun, not st/run.sh."""

import argparse
from datetime import datetime, timezone
from importlib.resources import files
import json
import os
from pathlib import Path

from .timer.w4a8.__main__ import parse_ranks
from .performance import alignment_config, collect_profile, enqueue_batch, summarize_rounds


def load_config(name, bs_values=None):
    path = Path(name)
    if not path.is_file():
        path = files(__package__).joinpath("configs", name + ".json")
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "model", "bs_values", "warmup", "iters", "seed"}
    supported = required | {
        "alignment", "shared_weight_bits", "numerics", "activation", "activation_clamp", "rms_eps",
        "route_weight_before_quant", "routed_mode",
    }
    if not required <= set(config) <= supported or config["schema_version"] != 1:
        raise ValueError("Invalid config schema; see the packaged smoke.json")
    config.setdefault("shared_weight_bits", 8)
    if type(config["shared_weight_bits"]) is not int or config["shared_weight_bits"] not in (4, 8):
        raise ValueError("shared_weight_bits must be 4 or 8")
    if set(config["model"]) != {"hidden", "intermediate_hidden", "num_experts", "num_topk", "num_shared_experts"}:
        raise ValueError("Model must specify H, intermediate width, global experts, top-k and shared experts")
    if bs_values is not None:
        config["bs_values"] = [int(part) for part in bs_values.split(",")]
    batches = config["bs_values"]
    if (
        not batches
        or len(set(batches)) != len(batches)
        or any(type(b) is not int or not 0 < b <= 65536 for b in batches)
    ):
        raise ValueError("BS values must be distinct integers in [1,65536]")
    for name, minimum in (("warmup", 0), ("iters", 1), ("seed", 0)):
        if type(config[name]) is not int or config[name] < minimum:
            raise ValueError(f"Invalid {name}")
    config["alignment"] = alignment_config(config)
    return config


def inputs(config, rank, bs, routing="balanced", *, world):
    import numpy as np
    from .reference import bf16

    model = config["model"]
    if world <= 0 or model["num_experts"] <= 0 or model["num_experts"] % world:
        raise ValueError("Global experts must divide positive EP size")
    if not 0 <= rank < world or bs <= 0 or not 0 < model["num_topk"] <= model["num_experts"]:
        raise ValueError("Invalid rank, BS or top-k for input generation")
    rng = np.random.default_rng(config["seed"] + rank * 1009 + bs)
    x = bf16(rng.normal(0, 0.2, (bs, model["hidden"])).astype(np.float32))
    if routing == "balanced":
        # Enumerate destinations rank-first, then advance the local expert. Each source
        # takes its own slice of the global [token, top-k] route stream.
        local_experts = model["num_experts"] // world
        route_start = rank * bs * model["num_topk"]
        routes = np.arange(route_start, route_start + bs * model["num_topk"], dtype=np.int64)
        ids = ((routes % world) * local_experts + (routes // world) % local_experts).reshape(bs, model["num_topk"])
    elif routing == "skewed":
        ids = np.broadcast_to(np.arange(model["num_topk"]), (bs, model["num_topk"]))
    elif routing == "random":
        ids = np.array([rng.choice(model["num_experts"], model["num_topk"], replace=False) for _ in range(bs)])
    else:
        raise ValueError(f"Unknown routing pattern: {routing}")
    weights = rng.random(ids.shape, dtype=np.float32)
    if routing == "random":
        weights = 2 * weights - 1  # 精度覆盖负权重；不能隐含依赖概率非负。
    weights /= np.abs(weights).sum(axis=1, keepdims=True)
    return x, ids.astype(np.int32), weights


def accuracy(
    config,
    rank,
    world,
    bs,
    output,
    counts,
    check_tokens,
    routing="balanced",
    cumulative_stats=None,
    *,
    group,
    golden_dir,
    input_kind,
):
    import numpy as np
    from .golden import cache_path, compare, contract, load
    from .reference import error_metrics

    spec = contract(config, world, bs, input_kind, routing, check_tokens)
    expected, expected_local, selected = load(golden_dir, spec, rank)
    actual = output.float().cpu().numpy()[selected]
    report = compare(actual, expected)
    report.update(error_metrics(actual, expected))
    if spec["route_weight_before_quant"] or spec["routed_mode"] != "a8w4":
        from .reference import row_relative_rmse
        report["worst_token_relative_rmse"] = row_relative_rmse(actual, expected)
        report["passed"] &= report["finite"] and report["relative_rmse"] <= 0.02 and report["worst_token_relative_rmse"] <= 0.02
        if not np.isfinite(report["worst_token_relative_rmse"]):
            report["worst_token_relative_rmse"] = None
    report.update(
        rank=rank,
        checked_token_count=len(selected),
        total_tokens=bs,
        check_tokens=check_tokens,
        golden_path=str(cache_path(golden_dir, spec, rank)),
        counts_equal=bool(np.array_equal(counts.cpu().numpy(), expected_local)),
        policy="cpu_mixed_error",
        reference="cached_numpy_quantization_aware_not_bitwise",
    )
    report["passed"] &= report["counts_equal"]
    if cumulative_stats is not None:
        report["cumulative_counts_equal"] = bool(np.array_equal(cumulative_stats.cpu().numpy(), 7 + 2 * expected_local))
        report["passed"] &= report["cumulative_counts_equal"]
    # 仅交换小报告，不把 [BS,H] 矩阵或全量 token 索引放进 Store。
    return group.all_gather(report, f"accuracy reports BS={bs}")


def _use_ll(args, policy, world, per_host, capacity):
    """Resolve benchmark-only constraints before any rank enters HCCL."""
    from .backend import ll_eligible

    required = args.hybrid_ll or args.mixed_ll
    if args.hybrid_ll is False or args.combine_transport == "mte":
        return False
    model = policy["model"]
    mode = policy["routed_mode"]
    supported = (
        args.input == "fp8" and policy["route_weight_before_quant"] and mode in ("a8w4", "a4w4")
        and policy["activation"] == "swiglu" and policy["activation_clamp"] is not None
        and "rms_eps" not in policy and args.early_reduce is None
        and not (args.wave_groups or args.dispatch_slots or args.hybrid_schedule or args.a4_mte_schedule)
        and ll_eligible(world, per_host, model["num_experts"], model["num_shared_experts"],
                        model["hidden"], model["intermediate_hidden"], model["num_topk"], capacity,
                        "fp4xfp4" if mode == "a4w4" else "fp8xfp4", True,
                        automatic=not required and args.combine_transport == "auto")
    )
    if required and not supported:
        raise ValueError("LL requires a supported topology, buffered W4, hard-clamped pre-quant SwiGLU and no RMSNorm")
    return supported


def expected_ctp_rows(incoming, rank):
    """Predict this expert rank's CTP writes from source-by-local-expert counts."""
    import numpy as np

    world = len(incoming)
    if world <= 8:
        return 0
    incoming = np.asarray(incoming)
    peers = np.arange(world)
    # At 24 or more remote ranks all 32 senders have an SQ on their plane.
    if world >= 32:
        return int(incoming[peers // 8 != rank // 8].sum())

    # At EP16/24 the remaining senders use MTE even for some remote rows.
    # Match ll/routes.hpp's peer ordering and M16-aligned cuts, then invert
    # the return stripe in ll/returns.hpp to identify each row's SQ owner.
    phase = rank // 2 + 2 * (rank // 8) + 3
    block = sent = 0
    for expert, counts in enumerate(incoming.T):
        order = (rank + 13 * expert + (9 if world % 3 else 1) * peers) % world
        sources = np.repeat(order, counts[order])
        rows = len(sources)
        panels, units = (rows + 255) // 256, (rows + 15) // 16
        first = 0
        for j in range(1, panels + 1):
            end = rows if j == panels else ((units * j + panels - 1) // panels) * 16
            lanes = (np.arange(end - first) - 7 * block + phase + rank // 8) % 32
            slots = np.where(lanes % 4 == 3, lanes // 4, lanes // 4 * 3 + lanes % 4)
            remote = sources[first:end] // 8 != rank // 8
            sent += int(np.count_nonzero(remote & (slots < world - 8)))
            first, block = end, block + 1
    return sent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="smoke", help="Packaged name or JSON path")
    parser.add_argument("--bs-values", help="Only model config override, e.g. 96,4096")
    parser.add_argument("--mode", choices=("accuracy", "perf"), default="accuracy")
    parser.add_argument("--input", choices=("bf16", "fp8"), help="Defaults to fp8 for pre-quant routing, bf16 otherwise")
    parser.add_argument(
        "--routing",
        choices=("balanced", "random", "skewed"),
        default="balanced",
        help="Reproducible accuracy stress pattern; record the same pattern for performance comparisons",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="New run directory; must not already exist")
    parser.add_argument("--timer", action="store_true", help="One separate instrumented call per case")
    parser.add_argument("--timer-ranks", type=parse_ranks, help="Default: global ranks 0..min(7,EP-1)")
    parser.add_argument("--check-tokens", type=int, default=0, help="Accuracy samples per rank; default 0 checks all")
    parser.add_argument(
        "--golden-dir", type=Path, default=Path("benchmark-golden"), help="Precomputed CPU Golden cache"
    )
    parser.add_argument("--relative-rmse", type=float, default=0.02, help="Timer on/off output tolerance only")
    ll = parser.add_mutually_exclusive_group()
    ll.add_argument("--mixed-ll", action="store_true", help="Use the registered mixed-precision views")
    ll.add_argument("--hybrid-ll", action=argparse.BooleanOptionalAction,
                    help="Require or disable LL for W4 (default: auto)")
    parser.add_argument("--clock-align", choices=(0, 1), type=int, default=0)
    parser.add_argument("--clock-align-lead-us", type=int, default=200000)
    parser.add_argument("--combine-transport", choices=("hybrid", "mte", "auto"), default="auto")
    parser.add_argument("--early-reduce", action="store_true", default=None)
    for key in ("wave-groups", "dispatch-slots", "hybrid-schedule", "a4-mte-schedule"):
        parser.add_argument("--" + key, type=lambda value: int(value, 0), default=0)
    args = parser.parse_args()
    config = load_config(args.config, args.bs_values)
    if args.input is None:
        pre = config.get("route_weight_before_quant", config.get("numerics", "").startswith("deepgemm-"))
        args.input = "fp8" if pre else "bf16"
    if (args.hybrid_ll or args.mixed_ll) and (args.input != "fp8" or args.combine_transport == "mte"
            or args.early_reduce or args.wave_groups or args.dispatch_slots or args.hybrid_schedule or args.a4_mte_schedule):
        parser.error("LL expects buffered MX input (--input fp8) and owns its scheduling policy")
    if args.check_tokens < 0 or not 0 < args.relative_rmse < 1:
        parser.error("Invalid accuracy sample count or tolerance")
    import torch
    import torch_npu  # noqa: F401 - Registers NPU dtype/device/stream support.
    from .api import StoreGroup

    torch.set_num_threads(1)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    group = StoreGroup.from_env()
    try:
        run(args, config, group)
    except BaseException as error:
        group.abort(f"benchmark: {type(error).__name__}: {error}")
        # 异常 rank 不再进入 SHMEM 全体清理屏障；保留根因，由启动器终止本次作业。
        raise


def run(args, config, group):
    import torch
    from .api import SymmBuffer, fp4_fp4_mega_moe, fp8_fp4_mega_moe, transform_weights_for_mega_moe
    from .clock import ClockGate, summarize_aligned
    from .golden import contract
    from .reference import quantize_deepgemm, rms_weight_data
    from .reference import make_weights, quantize_input
    from .validation import collective_check

    rank, world = group.rank(), group.size()
    policy = contract(config, world, config["bs_values"][0], args.input, args.routing, args.check_tokens)
    packed = policy["routed_mode"] == "a4w4"
    eight = policy["routed_mode"] == "a8w8"
    pre = policy["route_weight_before_quant"]
    per_host = int(os.environ["LOCAL_WORLD_SIZE"])
    registered = _use_ll(args, policy, world, per_host, max(config["bs_values"]))
    hccl = registered and world > per_host
    if pre and args.input != "fp8":
        raise ValueError("Use --input fp8 for independently quantized FP4 routed and FP8 shared inputs")
    if eight and (config["model"]["num_shared_experts"] or pre):
        raise ValueError("A8W8 requires a post-weighted S0 plan")
    forward = fp4_fp4_mega_moe if packed else fp8_fp4_mega_moe
    collective_check(
        group,
        "benchmark configuration",
        None,
        (
            config,
            args.mode,
            args.input,
            args.routing,
            args.timer,
            args.timer_ranks,
            args.check_tokens,
            args.relative_rmse, args.mixed_ll, args.hybrid_ll, args.clock_align, args.clock_align_lead_us,
            args.combine_transport, args.early_reduce, args.wave_groups, args.dispatch_slots, args.hybrid_schedule,
            args.a4_mte_schedule, registered, per_host,
        ),
    )
    timer_ranks = args.timer_ranks if args.timer_ranks is not None else list(range(min(world, 8)))
    if any(value >= world for value in timer_ranks):
        raise ValueError("timer rank exceeds EP world size")
    if config["model"]["num_experts"] % world:
        raise ValueError("Global experts must divide EP")
    if args.mode == "accuracy":
        from .golden import contract, load

        error = None
        try:
            for bs in config["bs_values"]:
                load(args.golden_dir, contract(config, world, bs, args.input, args.routing, args.check_tokens), rank)
        except Exception as failure:
            error = f"rank={rank} Golden validation: {failure}"
        collective_check(group, "accuracy Golden cache", error)
    # 每台机器可使用独立输出盘；rank 子目录防止共享盘写冲突，不收集机器凭据。
    output_error = None
    try:
        rank_dir = args.output_dir / f"rank_{rank}"
        rank_dir.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        output_error = str(error)
    errors = group.all_gather(output_error, "output directory")
    if any(errors):
        raise RuntimeError(f"Output creation failed; choose a new output directory: {errors}")
    manifest = dict(
        config=config,
        input=args.input,
        mode=args.mode,
        routing=args.routing,
        ep_size=world,
        rank=rank,
        local_rank=int(os.environ["LOCAL_RANK"]),
        timer_ranks=timer_ranks,
        host_coordination="tcpstore",
        device_communication=("mte_ctp" if hccl else "mte") if registered else args.combine_transport,
        api=forward.__name__,
        numerical_contract=policy["numerical_contract"],
        measurement="full_moe",
        weight_storage=policy["weight_storage"],
        clock_align=bool(args.clock_align),
        mixed_ll=args.mixed_ll,
        hybrid_ll=registered and not args.mixed_ll,
        hybrid_ll_requested=args.hybrid_ll,
        created_utc=datetime.now(timezone.utc).isoformat(),
        build=json.loads(files("deep_ep").joinpath("_build_info.json").read_text()),
    )
    (rank_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    model = config["model"]
    shape = dict(model, num_max_tokens_per_rank=max(config["bs_values"]), ranks_per_node=per_host)
    if hccl:
        torch.distributed.init_process_group("hccl")
        torch.distributed.barrier()
    if args.mixed_ll:
        owner = SymmBuffer.mixed_ll(group, **shape)
        buffer = owner.a4w4 if packed else owner.a8w4
    else:
        owner = buffer = SymmBuffer(
            group, **shape, mma_type="fp4xfp4" if packed else "fp8xfp8" if eight else "fp8xfp4",
            activation=policy["activation"], route_weight_before_quant=pre,
            hybrid_ll=args.hybrid_ll if registered else False,
            combine_transport=args.combine_transport, early_reduce=args.early_reduce,
            wave_groups=args.wave_groups, dispatch_slots=args.dispatch_slots, hybrid_schedule=args.hybrid_schedule,
            a4_mte_schedule=args.a4_mte_schedule,
        )
    if registered and not buffer.hybrid_ll:
        registered = False
        manifest.update(hybrid_ll=False, device_communication="mte")
        (rank_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    layout = "a4w4_nd" if packed else "auto"
    extra = dict(activation=policy["activation"], activation_clamp=policy["activation_clamp"])
    if "rms_eps" in policy:
        extra.update(rms_eps=policy["rms_eps"],
                     rms_weight=torch.from_numpy(rms_weight_data(model["hidden"], config["seed"])).npu())

    def device_pair(pair, *, fp8=False):
        data, scale = pair
        weight = torch.from_numpy(data).npu()
        if fp8:
            weight = weight.view(torch.float8_e4m3fn)
        return weight, torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu)

    if args.timer and not buffer.timer_enabled:
        raise RuntimeError("Timer requires a W4A8 wheel built with DEEPEP_MEGAMOE_TIMER=ON")
    raw = make_weights(
        model["num_experts"] // world, model["hidden"], model["intermediate_hidden"], config["seed"] + rank,
        weight_bits=8 if eight else 4,
    )
    # Registered A8W4 consumes only the tiled projection. Avoid materializing
    # unused URMA and planar copies, especially for large local expert counts.
    prepared = transform_weights_for_mega_moe(
        *(device_pair(p, fp8=eight) for p in raw),
        layout="tiled" if registered and not packed else layout,
        keep_planar=not registered,
    )
    shared_raw, shared_kwargs = None, {}
    if model["num_shared_experts"]:
        shared_raw = make_weights(
            model["num_shared_experts"],
            model["hidden"],
            model["intermediate_hidden"],
            config["seed"] + 100000,
            weight_bits=config["shared_weight_bits"],
        )
        shared = transform_weights_for_mega_moe(
            *(device_pair(pair, fp8=config["shared_weight_bits"] == 8) for pair in shared_raw), shared=True, layout=layout
        )
        shared_kwargs = dict(shared_l1_weights=shared[0], shared_l2_weights=shared[1])
    for bs in config["bs_values"]:
        case = rank_dir / f"bs_{bs}"
        case.mkdir()
        x, ids, weights = inputs(config, rank, bs, args.routing, world=world)
        if args.input == "bf16":
            activation = torch.from_numpy(x).to(device="npu", dtype=torch.bfloat16)
        else:
            data, scale = quantize_deepgemm(x) if pre else quantize_input(x)
            if packed:
                encoded, sf4 = quantize_deepgemm(x, fp4=True)
                buffer.x_fp4[:bs].copy_(torch.from_numpy(encoded))
                buffer.x_fp4_sf[:bs].copy_(torch.from_numpy(sf4).npu().view(torch.float8_e8m0fnu))
            buffer.x[:bs].copy_(torch.from_numpy(data).npu().view(torch.float8_e4m3fn))
            buffer.x_sf[:bs].copy_(torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu))
            activation = None
        buffer.topk_idx[:bs].copy_(torch.from_numpy(ids))
        buffer.topk_weights[:bs].copy_(torch.from_numpy(weights))
        buffer.validate_inputs(bs, x=activation)
        owner.prepare(bs)
        (case / "resources.json").write_text(
            json.dumps(
                dict(
                    workspace_bytes=buffer.workspace_bytes,
                    symmetric_buffer_bytes=owner.symmetric_buffer_bytes,
                    schedule=buffer.flash_schedule,
                    prepared_bs=bs,
                    max_tokens=buffer.num_max_tokens_per_rank,
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        result = torch.empty((bs, model["hidden"]), device="npu", dtype=torch.bfloat16)

        def call(timer=None, stats=None):
            forward(
                result,
                *prepared,
                buffer,
                cumulative_local_expert_recv_stats=stats,
                x=activation,
                timer=timer,
                **shared_kwargs, **extra,
            )

        prefix = None
        if not args.clock_align and (args.mode == "perf" or args.timer):
            error = None
            try:
                alignment = config["alignment"]
                prefix = torch.zeros((alignment["rows"], alignment["cols"]), dtype=torch.float32, device="npu")
                torch.exp(prefix, out=prefix)  # 预热 Exp，不能把懒初始化带入采集批次。
            except Exception as failure:
                error = f"rank={rank} BS={bs} alignment={config['alignment']}: {failure}"
            collective_check(group, f"alignment allocation BS={bs}", error)
            if rank == 0:
                print(
                    f"[PROFILE] BS={bs} alignment={alignment} "
                    f"temporary_bytes={alignment['rows'] * alignment['cols'] * 4} "
                    f"batch_iterations={config['iters']}",
                    flush=True,
                )
        # LL's first call prepares the device weight streams and verifies the actual
        # launch backend. Keep that one-time work outside profiling, even at warmup=0.
        for _ in range(max(config["warmup"], int(registered))):
            call()
        torch.npu.synchronize()
        if registered and buffer.last_launched_backend != "hybrid_ll":
            raise RuntimeError(f"Expected LL, got {buffer.last_launched_backend}")
        group.barrier(f"warmup BS={bs}")
        gate = ClockGate(group, torch, case, bs, lead_us=args.clock_align_lead_us) if args.clock_align else None
        if args.mode == "accuracy":
            stats = torch.full((model["num_experts"] // world,), 7, dtype=torch.int32, device="npu")
            call(stats=stats)
            counts = stats - 7
            call(stats=stats)  # 非零初值和重复累加，验证公开接口而非内部 forward。
            torch.npu.synchronize()
            reports = accuracy(
                config,
                rank,
                world,
                bs,
                result,
                counts,
                args.check_tokens,
                args.routing,
                stats,
                group=group,
                golden_dir=args.golden_dir,
                input_kind=args.input,
            )
            if registered:
                # Preserve per-expert counts for the partial CTP planes.
                import numpy as np
                hist = np.bincount(ids.ravel(), minlength=model["num_experts"])
                counts = np.asarray(group.all_gather(hist.tolist(), f"routes BS={bs}")).reshape(world, world, -1)
                expected = expected_ctp_rows(counts[:, rank, :], rank)
                sent = group.all_gather((buffer.ctp_rows, expected), f"CTP rows BS={bs}")
                for row in reports:
                    row["ctp_rows"], row["expected_ctp_rows"] = sent[row["rank"]]
                    row["passed"] &= row["ctp_rows"] == row["expected_ctp_rows"]
            (case / "accuracy.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
            if not all(item["passed"] for item in reports):
                raise AssertionError(f"BS={bs}: accuracy FAILED; see {case / 'accuracy.json'}")
            if rank == 0:
                print(
                    f"[ACCURACY] BS={bs} backend={buffer.last_launched_backend} "
                    f"all {world} ranks passed ({args.input}, sampled={args.check_tokens})",
                    flush=True,
                )
        else:
            samples = collect_profile(call, group, torch, config, prefix, case / "profiler", bs, gate=gate)
            (case / "kernel_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
            timings = [sample["duration_us"] for sample in samples]
            per_rank = group.all_gather(timings, f"profiling BS={bs}")
            report = summarize_rounds(per_rank, int(os.environ["LOCAL_WORLD_SIZE"]))
            report["rank_max_all_rounds"] = summarize_aligned(per_rank)
            report["alignment"] = {"device_clock": True} if gate else config["alignment"]
            report["measurement"] = "full_moe"
            report["backend"] = buffer.last_launched_backend
            report["kernel_names"] = sorted({sample["name"] for sample in samples})
            (case / "profiling.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if rank == 0:
                print(
                    f"[PERF] BS={bs} backend={buffer.last_launched_backend} MegaMoe E2E={report['mean_us']:.3f}us "
                    f"rank-max-mean={report['rank_max_mean_us']:.3f}us "
                    f"rounds={report['rounds']}/{report['recorded_rounds']} "
                    f"(last ceil(iters/2); kernel Duration; rank-min mean; timer off)",
                    flush=True,
                )
        if args.timer:
            uninstrumented = result.float().cpu().numpy() if args.mode == "accuracy" else None
            timer, error = None, None
            try:
                timer = buffer.allocate_timer() if rank in timer_ranks else None
            except Exception as failure:
                error = str(failure)
            collective_check(group, f"timer allocation BS={bs}", error)
            torch.npu.synchronize()
            group.barrier(f"timer before warmup BS={bs}")
            for _ in range(config["warmup"]):
                call()
            torch.npu.synchronize()
            group.barrier(f"timer batch BS={bs}")
            enqueue_batch(call, torch, prefix, config["alignment"], config["iters"], timer, gate=gate)
            torch.npu.synchronize()
            if gate:
                gate.finish("timer")
            if uninstrumented is not None:
                from .reference import error_metrics

                metrics = error_metrics(result.float().cpu().numpy(), uninstrumented)
                comparisons = group.all_gather(dict(rank=rank, **metrics), f"timer accuracy BS={bs}")
                (case / "timer_accuracy.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
                if any(not item["finite"] or item["relative_rmse"] > args.relative_rmse for item in comparisons):
                    raise AssertionError(f"BS={bs}: timer-on/off output mismatch")
            timer_dir = args.output_dir / f"bs_{bs}" / "timer"
            breakdown = None
            if timer is not None:
                from .timer.w4a8.breakdown import compact_events, rank_breakdown

                timer_dir.mkdir(parents=True, exist_ok=True)
                raw_timer = timer.cpu().numpy().astype("<i8", copy=False).reshape(-1)
                raw_timer.tofile(timer_dir / f"rank_{rank}_npu_time.bin")
                breakdown = rank_breakdown(compact_events(raw_timer, rank), rank)
                del raw_timer
                print(f"[TIMER] rank={rank} BS={bs} raw saved; offline parse required", flush=True)
            records = group.all_gather(breakdown, f"timer breakdown BS={bs}")
            if rank == 0:
                from .timer.w4a8.breakdown import write_breakdown

                timer_dir.mkdir(parents=True, exist_ok=True)
                write_breakdown([r for r in records if r is not None], timer_dir, f"BS={bs}")
            del timer
        del prefix
        group.barrier(f"case complete BS={bs}")
    group.barrier("before SHMEM teardown")
    owner.destroy()
    if hccl:
        torch.distributed.destroy_process_group()
    group.close()


if __name__ == "__main__":
    main()
