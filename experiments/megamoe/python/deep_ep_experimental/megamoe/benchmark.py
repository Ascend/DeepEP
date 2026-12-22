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


NUMERICS = ("legacy", "deepgemm-a4w4")
# Initial rank and token thresholds, pending full EP64 NPU calibration.
DEEPGEMM_RELATIVE_RMSE_LIMIT = 0.02
# Reuse the absolute floor in golden.compare for near-zero token rows.
DEEPGEMM_TOKEN_RMSE_ATOL = 2.0**-14


def numerical_settings(config):
    """Resolve a single preset for the CPU oracle, kernel arguments and reports."""
    preset = config.get("numerics", "legacy")
    if preset not in NUMERICS:
        raise ValueError(f"Unknown MegaMoE numerics: {preset}")
    pre = preset != "legacy"
    if pre and config["model"]["num_shared_experts"] and config.get("shared_weight_bits", 8) != 8:
        raise ValueError("DeepGEMM requires A8W8 shared experts")
    return dict(
        numerical_contract=(preset.replace("-", "_") + "_pre_quant_v1" if pre else "ascend_post_gmm2_route_weight_v1"),
        routed_mode="a4w4" if preset == "deepgemm-a4w4" else "a8w4",
        route_weight_before_quant=pre,
        activation_clamp=10.0 if pre else None,
    )


def resolve_input(config, requested):
    if config.get("numerics") == "deepgemm-a4w4":
        if requested not in (None, "fp8"):
            raise ValueError("A4W4 requires --input fp8 (prequantized FP4 routed and FP8 shared inputs)")
        return "fp8"
    return requested or "bf16"


def load_config(name, bs_values=None, *, numerics=None):
    path = Path(name)
    if not path.is_file():
        path = files(__package__).joinpath("configs", name + ".json")
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "model", "bs_values", "warmup", "iters", "seed"}
    supported = required | {"alignment", "shared_weight_bits", "numerics", "verify_flash"}
    if not required <= set(config) <= supported or config["schema_version"] != 1:
        raise ValueError("Invalid config schema; see the packaged smoke.json")
    config.setdefault("shared_weight_bits", 8)
    if type(config["shared_weight_bits"]) is not int or config["shared_weight_bits"] not in (4, 8):
        raise ValueError("shared_weight_bits must be 4 or 8")
    if set(config["model"]) != {"hidden", "intermediate_hidden", "num_experts", "num_topk", "num_shared_experts"}:
        raise ValueError("Model must specify H, intermediate width, global experts, top-k and shared experts")
    if numerics is not None:
        config["numerics"] = numerics
    numerical_settings(config)
    if type(config.get("verify_flash", False)) is not bool:
        raise ValueError("verify_flash must be bool")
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


def _worst_token_error(actual, expected, selected):
    """Return the worst checked token using its original index within the rank."""
    import numpy as np

    def rms(rows):
        return np.sqrt(np.einsum("ij,ij->i", rows, rows, dtype=np.float64) / rows.shape[1])

    # A token fails only when its RMSE exceeds both the absolute floor and
    # the relative tolerance times its reference RMS. Keep the rank test intact.
    floor = DEEPGEMM_TOKEN_RMSE_ATOL / DEEPGEMM_RELATIVE_RMSE_LIMIT
    errors = rms(np.subtract(actual, expected, dtype=np.float64)) / np.maximum(rms(expected), floor)
    worst = int(np.argmax(errors))
    return int(selected[worst]), float(errors[worst])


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
    execution=None,
):
    import numpy as np
    from .golden import cache_path, compare, contract, load
    from .reference import error_metrics

    spec = contract(config, world, bs, input_kind, routing, check_tokens)
    expected, expected_local, selected = load(golden_dir, spec, rank)
    actual = output.float().cpu().numpy()[selected]
    report = compare(actual, expected)
    report.update(error_metrics(actual, expected))
    # Shared-only rows can pass the mixed check with correct receive counts.
    # A single missing routed row can also be diluted by the rest of the rank.
    if spec["route_weight_before_quant"]:
        if report["finite"]:
            token, token_error = _worst_token_error(actual, expected, selected)
        else:
            token, token_error = (
                int(selected[np.argmax(~np.isfinite(actual).all(axis=1) | ~np.isfinite(expected).all(axis=1))]),
                None,
            )
        report.update(
            relative_rmse_limit=DEEPGEMM_RELATIVE_RMSE_LIMIT,
            token_relative_rmse_limit=DEEPGEMM_RELATIVE_RMSE_LIMIT,
            token_rmse_atol=DEEPGEMM_TOKEN_RMSE_ATOL,
            max_token_relative_rmse=token_error,
            worst_token_index=token,
        )
        if report["finite"] and report["relative_rmse"] > DEEPGEMM_RELATIVE_RMSE_LIMIT:
            report.update(
                passed=False,
                reason=(
                    f"relative RMSE {report['relative_rmse']:.4%} exceeds initial "
                    f"DeepGEMM threshold {DEEPGEMM_RELATIVE_RMSE_LIMIT:.2%}"
                ),
            )
        elif token_error is not None and token_error > DEEPGEMM_RELATIVE_RMSE_LIMIT:
            report.update(
                passed=False,
                reason=(
                    f"token {token} relative RMSE {token_error:.4%} exceeds initial "
                    f"DeepGEMM threshold {DEEPGEMM_RELATIVE_RMSE_LIMIT:.2%}"
                ),
            )
    report.update(
        rank=rank,
        checked_token_count=len(selected),
        total_tokens=bs,
        check_tokens=check_tokens,
        numerical_contract=spec["numerical_contract"],
        golden_path=str(cache_path(golden_dir, spec, rank)),
        counts_equal=bool(np.array_equal(counts.cpu().numpy(), expected_local)),
        policy="cpu_mixed_error",
        reference="cached_numpy_quantization_aware_not_bitwise",
    )
    if execution is not None:
        report.update(execution)
    report["passed"] &= report["counts_equal"]
    if cumulative_stats is not None:
        report["cumulative_counts_equal"] = bool(np.array_equal(cumulative_stats.cpu().numpy(), 7 + 2 * expected_local))
        report["passed"] &= report["cumulative_counts_equal"]
    # 仅交换小报告，不把 [BS,H] 矩阵或全量 token 索引放进 Store。
    return group.all_gather(report, f"accuracy reports BS={bs}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="smoke", help="Packaged name or JSON path")
    parser.add_argument("--bs-values", help="Only model config override, e.g. 96,4096")
    parser.add_argument("--mode", choices=("accuracy", "perf"), default="accuracy")
    parser.add_argument("--input", choices=("bf16", "fp8"), help="A4W4 uses prequantized FP4 and FP8 views")
    parser.add_argument("--numerics", choices=NUMERICS)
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
    args = parser.parse_args()
    config = load_config(args.config, args.bs_values, numerics=args.numerics)
    args.input = resolve_input(config, args.input)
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


def check_execution(buffer, routed_mode, verify_flash, samples=None, *, bs=None):
    """Check what was launched, including the actual device names in a profiled run."""
    backend = buffer.last_launched_backend
    a4 = routed_mode == "a4w4"
    if verify_flash or a4:
        required = "ll_a4w4" if a4 else "mte_optimized"
        if backend != required or (not a4 and not getattr(buffer._plan, "flash_ep64", False)):
            raise RuntimeError(f"Flash {routed_mode} expected {required} with EP64 scheduling, got {backend!r}")
        if samples is not None:
            kernel = "megamoella4kernel" if a4 else "megamoeoptimizedkernel"
            if not samples or any(kernel not in row["name"].replace("_", "").lower() for row in samples):
                raise RuntimeError(
                    f"Expected {routed_mode} kernel {kernel}, got {sorted({s['name'] for s in samples})}"
                )
    return dict(
        backend=backend,
        routed_mode=routed_mode,
        flash_verified=verify_flash or a4,
        bs=bs if bs is not None else buffer._plan_bs,
        num_experts=buffer.num_experts,
    )


def run(args, config, group):
    import torch
    from .api import SymmBuffer, fp4_fp4_mega_moe, fp8_fp4_mega_moe, transform_weights_for_mega_moe
    from .reference import make_weights, quantize_deepgemm, quantize_input
    from .validation import collective_check

    rank, world = group.rank(), group.size()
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
            args.relative_rmse,
        ),
    )
    numerical = numerical_settings(config)
    routed_mode = numerical["routed_mode"]
    a4 = routed_mode == "a4w4"
    verify_flash = config.get("verify_flash", False)
    if a4 and args.timer:
        raise ValueError("Native A4W4 requires the standard timer-off benchmark")
    if (a4 or verify_flash) and (world != 64 or int(os.environ["LOCAL_WORLD_SIZE"]) != 8):
        raise ValueError("Flash EP64 requires eight hosts with eight contiguous ranks each")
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
        device_communication="hccl_ctp" if a4 else "shmem",
        api="fp4_fp4_mega_moe" if a4 else "fp8_fp4_mega_moe",
        **numerical,
        measurement="full_moe",
        weight_storage=dict(routed="FP4_E2M1", shared="FP8_E4M3" if config["shared_weight_bits"] == 8 else "FP4_E2M1"),
        created_utc=datetime.now(timezone.utc).isoformat(),
        build=json.loads(files("deep_ep").joinpath("_build_info.json").read_text()),
    )
    (rank_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    model = config["model"]
    if a4:
        torch.distributed.init_process_group("hccl")
    layout = "a4w4_nd" if a4 else "auto"
    buffer = SymmBuffer(
        group,
        mma_type="fp4xfp4" if a4 else "fp8xfp4",
        route_weight_before_quant=numerical["route_weight_before_quant"],
        num_max_tokens_per_rank=max(config["bs_values"]),
        ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
        **model,
    )

    def device_pair(pair, *, fp8=False):
        data, scale = pair
        weight = torch.from_numpy(data).npu()
        if fp8:
            weight = weight.view(torch.float8_e4m3fn)
        return weight, torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu)

    if args.timer and not buffer.timer_enabled:
        raise RuntimeError("Timer requires a W4A8 wheel built with DEEPEP_MEGAMOE_TIMER=ON")
    raw = make_weights(
        model["num_experts"] // world, model["hidden"], model["intermediate_hidden"], config["seed"] + rank
    )
    prepared = transform_weights_for_mega_moe(*map(device_pair, raw), layout=layout)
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
            *(device_pair(pair, fp8=config["shared_weight_bits"] == 8) for pair in shared_raw),
            shared=True,
            layout=layout,
        )
        shared_kwargs = dict(shared_l1_weights=shared[0], shared_l2_weights=shared[1])
    for bs in config["bs_values"]:
        case = rank_dir / f"bs_{bs}"
        case.mkdir()
        x, ids, weights = inputs(config, rank, bs, args.routing, world=world)
        if args.input == "bf16":
            activation = torch.from_numpy(x).to(device="npu", dtype=torch.bfloat16)
        else:
            # A4W4 uses two independent quantizations of the same BF16 input.
            # Deriving one from the other changes both values and exponents.
            if a4:
                data, scale = device_pair(quantize_deepgemm(x, fp4=True))
                buffer.x_fp4[:bs].copy_(data)
                buffer.x_fp4_sf[:bs].copy_(scale)
            fp8 = quantize_deepgemm if a4 else quantize_input
            data, scale = device_pair(fp8(x), fp8=True)
            buffer.x[:bs].copy_(data)
            buffer.x_sf[:bs].copy_(scale)
            activation = None
        buffer.topk_idx[:bs].copy_(torch.from_numpy(ids))
        buffer.topk_weights[:bs].copy_(torch.from_numpy(weights))
        buffer.validate_inputs(bs, x=activation)
        buffer.prepare(bs)
        (case / "resources.json").write_text(
            json.dumps(
                dict(
                    workspace_bytes=buffer.workspace_bytes,
                    symmetric_buffer_bytes=buffer.symmetric_buffer_bytes,
                    prepared_bs=bs,
                    max_tokens=buffer.num_max_tokens_per_rank,
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        result = torch.empty((bs, model["hidden"]), device="npu", dtype=torch.bfloat16)

        def call(timer=None, stats=None):
            if a4:
                fp4_fp4_mega_moe(
                    result,
                    *prepared,
                    buffer,
                    cumulative_local_expert_recv_stats=stats,
                    activation_clamp=numerical["activation_clamp"],
                    **shared_kwargs,
                )
                return
            fp8_fp4_mega_moe(
                result,
                *prepared,
                buffer,
                cumulative_local_expert_recv_stats=stats,
                x=activation,
                timer=timer,
                **shared_kwargs,
            )

        prefix = None
        if args.mode == "perf" or args.timer:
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
        for _ in range(config["warmup"]):
            call()
        torch.npu.synchronize()
        group.barrier(f"warmup BS={bs}")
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
                execution=check_execution(buffer, routed_mode, verify_flash, bs=bs),
            )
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
            samples = collect_profile(call, group, torch, config, prefix, case / "profiler", bs)
            (case / "kernel_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
            execution = check_execution(buffer, routed_mode, verify_flash, samples, bs=bs)
            if execution["flash_verified"]:
                collective_check(group, f"Flash execution BS={bs}", None, execution)
            timings = [sample["duration_us"] for sample in samples]
            per_rank = group.all_gather(timings, f"profiling BS={bs}")
            report = summarize_rounds(per_rank, int(os.environ["LOCAL_WORLD_SIZE"]))
            report["alignment"] = config["alignment"]
            report["measurement"] = "full_moe"
            report.update(execution)
            report["numerical_contract"] = numerical["numerical_contract"]
            report["kernel_names"] = sorted({sample["name"] for sample in samples})
            (case / "profiling.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if rank == 0:
                print(
                    f"[PERF] BS={bs} backend={buffer.last_launched_backend} MegaMoe E2E={report['mean_us']:.3f}us "
                    f"all-round rank-max P50/P95/P99={report['rank_max_p50_us']:.3f}/"
                    f"{report['rank_max_p95_us']:.3f}/{report['rank_max_p99_us']:.3f}us "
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
            enqueue_batch(call, torch, prefix, config["alignment"], config["iters"], timer)
            torch.npu.synchronize()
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
    group.barrier("before transport teardown")
    buffer.destroy()
    if a4:
        torch.distributed.destroy_process_group()
    group.close()


if __name__ == "__main__":
    main()
