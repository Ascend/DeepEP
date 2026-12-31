"""Whole-network MegaMoE W4A8/W4A4 benchmark entrypoint.

Launch with torchrun on Ascend 950.
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from config import BUILTIN_OPS, require, validate_and_expand
from ops import IdleOp, load_operator
from ops.megamoe import check_paths, prepare_megamoe
from schedule import Schedule, gather, parse_kernel_details, summarize_megamoe_rounds


def _gather_megamoe_durations(ctx, local_durations):
    """Chunked all_gather of MegaMoE kernel durations across sampled ranks."""
    is_sampled = local_durations is not None
    counts = gather(ctx, len(local_durations) if is_sampled else -1, "megamoe_dur_counts")
    sampled_ranks = [r for r, c in enumerate(counts) if c >= 0]
    if not sampled_ranks:
        return [], []
    if len({counts[r] for r in sampled_ranks}) != 1:
        return sampled_ranks, None
    total = counts[sampled_ranks[0]]
    buffers = {r: [] for r in sampled_ranks}
    chunk = 1024
    for offset in range(0, total, chunk):
        pkt = local_durations[offset : offset + chunk] if is_sampled else []
        peers = gather(ctx, pkt, f"megamoe_dur_{offset}")
        for r in sampled_ranks:
            buffers[r].extend(peers[r])
    return sampled_ranks, [buffers[r] for r in sampled_ranks]


def _build_operators(ctx, plan, builtins):
    op_map = {}
    custom_ops = []
    for sid, step in plan["unique_steps"].items():
        op_spec = step["op"]
        if op_spec in BUILTIN_OPS:
            op_map[sid] = builtins[op_spec]
        elif op_spec == "idle":
            op_map[sid] = IdleOp()
        else:
            ctx.step = step["name"]
            ctx.step_id = sid
            ctx.block = step["block"]
            op = load_operator(op_spec, ctx, step.get("params", {}))
            op_map[sid] = op
            custom_ops.append((sid, step, op))
    return op_map, custom_ops


def _teardown_all(ctx, custom_ops, builtins):
    ctx.phase = "teardown"
    for sid, step, op in reversed(custom_ops):
        ctx.step = step["name"]
        ctx.step_id = sid
        ctx.block = step["block"]
        try:
            op.teardown(ctx)
        except Exception as exc:
            print(f"[WARN] teardown failed for {sid} on rank {ctx.rank}: {exc}", flush=True)
    ctx.step = ""
    ctx.step_id = ""
    ctx.block = ""
    for op in builtins.values():
        try:
            op.teardown(ctx)
        except Exception as exc:
            print(f"[WARN] builtin teardown failed on rank {ctx.rank}: {exc}", flush=True)
    if ctx.owner is not None:
        ctx.owner.destroy()
        ctx.owner = None


def run(cfg, out_dir, torch, group):
    rank, world = group.rank(), group.size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    plan = validate_and_expand(cfg, world)

    ctx = SimpleNamespace(
        torch=torch,
        group=group,
        hccl_group=None,
        rank=rank,
        world=world,
        local_rank=local_rank,
        local_world=local_world,
        model=cfg["model"],
        seed=cfg.get("seed", 1234),
        batches=plan["batches"],
        bs=plan["batches"][rank],
        num_layers=plan["num_layers"],
        views={},
        outputs={},
        owner=None,
        x=None,
        last=None,
        state={},
        phase="setup",
        round=0,
        layer=0,
        block="",
        step="",
        step_id="",
        mode_ordinal=0,
        call=0,
    )

    hccl = cfg.get("hccl", world > local_world or plan["needs_hccl_barrier"])
    signature = [cfg, local_world, hccl, os.getenv("DEEPEP_MEGAMOE_BACKEND")]
    require(all(x == signature for x in gather(ctx, signature, "config_sig")), "Ranks disagree on config")
    if hccl:
        torch.distributed.init_process_group("hccl")
        torch.distributed.barrier()
        ctx.hccl_group = torch.distributed.group.WORLD

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"rank_{rank}.started").touch(exist_ok=False)

    torch.manual_seed(ctx.seed + rank)
    builtins = prepare_megamoe(ctx, cfg, plan)
    op_map, custom_ops = _build_operators(ctx, plan, builtins)

    schedule = Schedule(ctx, cfg, plan, op_map)
    schedule.warmup()

    paths = check_paths(ctx)
    ctx.phase = "verify"
    verify_results = {}
    for sid, step, op in custom_ops:
        ctx.step = step["name"]
        ctx.step_id = sid
        ctx.block = step["block"]
        res = op.verify(ctx)
        if res is not None:
            verify_results[sid] = res

    elapsed_us, prof_dir = schedule.measure(out_dir)
    all_elapsed = gather(ctx, elapsed_us, "measure_elapsed")

    local_parsed = parse_kernel_details(prof_dir) if prof_dir is not None else None
    local_meta = None
    if local_parsed is not None:
        local_meta = {
            "rank": rank,
            "total_kernels": local_parsed["total_kernels"],
            "kernel_counts": local_parsed["kernel_counts"],
            "kernel_stats": local_parsed["kernel_stats"],
            "megamoe_names": local_parsed["megamoe_names"],
            "megamoe_count": len(local_parsed["megamoe_durations"]),
        }
    all_meta = gather(ctx, local_meta, "profiler_meta")
    sampled_ranks, per_rank_megamoe = _gather_megamoe_durations(
        ctx,
        local_parsed["megamoe_durations"] if local_parsed is not None else None,
    )

    _teardown_all(ctx, custom_ops, builtins)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
        ctx.hccl_group = None

    if rank == 0:
        per_rank_summary = {m["rank"]: m for m in all_meta if m is not None}
        megamoe_summary = None
        if per_rank_megamoe is not None:
            megamoe_summary = summarize_megamoe_rounds(
                per_rank_megamoe,
                cfg["rounds"],
                plan["megamoe_per_round"],
            )
        summary = {
            "world": world,
            "batches": plan["batches"],
            "num_layers": plan["num_layers"],
            "rounds": cfg["rounds"],
            "warmup": cfg.get("warmup", 3),
            "weight_sets_by_mode": plan["weight_sets_by_mode"],
            "routing_sets_by_mode": plan["routing_sets_by_mode"],
            "megamoe_per_round": plan["megamoe_per_round"],
            "paths": paths,
            "verify": verify_results,
            "measure_wall_us": {
                "max_rank": round(max(all_elapsed), 3),
                "min_rank": round(min(all_elapsed), 3),
                "per_rank": [round(x, 3) for x in all_elapsed],
            },
            "sampled_ranks": sampled_ranks,
            "profiler_per_rank": per_rank_summary,
            "megamoe_summary": megamoe_summary,
            "torch_version": str(torch.__version__),
            "device": torch.npu.get_device_name(torch.npu.current_device()),
            "config": cfg,
        }
        summary_path = out_dir / "summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        msg = (
            f"[npu] {summary_path}  "
            f"layers={plan['num_layers']} rounds={cfg['rounds']} "
            f"wall_max={summary['measure_wall_us']['max_rank'] / 1000:.2f} ms"
        )
        if megamoe_summary and "drift" in megamoe_summary:
            d = megamoe_summary["drift"]
            msg += (
                f"  megamoe_mean={megamoe_summary['max_rank_all']['mean']:.2f} us"
                f"  early={d['early_mean_us']:.2f} us -> late={d['late_mean_us']:.2f} us"
                f" ({d['mean_drift_pct']:+.2f}%)"
            )
        print(msg, flush=True)


def _parse_int_or_list(text):
    parts = [p.strip() for p in text.split(",") if p.strip()]
    require(parts, f"Expected integer or comma-separated integers, got {text!r}")
    values = [int(p) for p in parts]
    return values[0] if len(values) == 1 else values


def _parse_budget(text):
    parts = [p.strip() for p in text.split(",") if p.strip()]
    require(parts, f"Expected number or comma-separated numbers, got {text!r}")
    values = [int(p) if p.isdigit() else float(p) for p in parts]
    return values[0] if len(values) == 1 else values


def _parse_sets(text):
    return text if text == "per_layer" else int(text)


def apply_cli_overrides(cfg, args):
    """Apply optional CLI overrides on top of the loaded JSON config."""
    if args.profile_ranks is not None:
        prof = dict(cfg.get("profile") or {})
        prof["ranks"] = (
            "all" if args.profile_ranks == "all" else [int(x) for x in args.profile_ranks.split(",") if x.strip()]
        )
        cfg["profile"] = prof

    if args.bs is not None:
        cfg["bs"] = _parse_int_or_list(args.bs)

    model = dict(cfg.get("model") or {})
    for cli_name, cfg_key in (
        ("hidden", "hidden"),
        ("intermediate_hidden", "intermediate_hidden"),
        ("num_experts", "num_experts"),
        ("num_topk", "num_topk"),
        ("num_shared_experts", "num_shared_experts"),
    ):
        val = getattr(args, cli_name)
        if val is not None:
            model[cfg_key] = val
    cfg["model"] = model

    for cli_name, cfg_key in (
        ("rounds", "rounds"),
        ("warmup", "warmup"),
        ("routing", "routing"),
        ("activation_clamp", "activation_clamp"),
        ("route_weight_before_quant", "route_weight_before_quant"),
    ):
        val = getattr(args, cli_name)
        if val is not None:
            cfg[cfg_key] = val

    if args.weight_sets is not None:
        cfg["weight_sets"] = _parse_sets(args.weight_sets)
    if args.routing_sets is not None:
        cfg["routing_sets"] = _parse_sets(args.routing_sets)
    if args.round_idle_us is not None:
        cfg["round_idle_us"] = _parse_budget(args.round_idle_us)

    if args.layers is not None:
        require(
            "steps" in cfg and "blocks" not in cfg and "network" not in cfg,
            "--layers only applies to homogeneous configs using 'steps'",
        )
        cfg["layers"] = args.layers

    if args.op is not None:
        if "steps" in cfg:
            cfg["steps"] = [dict(s, op=args.op) if s.get("op") in BUILTIN_OPS else dict(s) for s in cfg["steps"]]
        elif "blocks" in cfg:
            cfg["blocks"] = {
                bname: [dict(s, op=args.op) if s.get("op") in BUILTIN_OPS else dict(s) for s in bsteps]
                for bname, bsteps in cfg["blocks"].items()
            }

    if args.idle_us is not None:
        gap = _parse_budget(args.idle_us)
        if "steps" in cfg:
            cfg["steps"] = [dict(s, idle_us=gap) if s.get("op") in BUILTIN_OPS else dict(s) for s in cfg["steps"]]
        elif "blocks" in cfg:
            cfg["blocks"] = {
                bname: [dict(s, idle_us=gap) if s.get("op") in BUILTIN_OPS else dict(s) for s in bsteps]
                for bname, bsteps in cfg["blocks"].items()
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory per run")
    parser.add_argument(
        "--profile-ranks",
        type=str,
        default=None,
        help="Override profile.ranks: 'all' or comma-separated rank list, e.g. '0,7'",
    )
    parser.add_argument("--bs", type=str, default=None, help="Override token count per rank (int or comma list)")
    parser.add_argument("--hidden", type=int, default=None, help="Override model.hidden")
    parser.add_argument("--intermediate-hidden", type=int, default=None, help="Override model.intermediate_hidden")
    parser.add_argument("--num-experts", type=int, default=None, help="Override model.num_experts")
    parser.add_argument("--num-topk", type=int, default=None, help="Override model.num_topk")
    parser.add_argument("--num-shared-experts", type=int, default=None, help="Override model.num_shared_experts")
    parser.add_argument("--op", choices=BUILTIN_OPS, default=None, help="Override built-in MegaMoE op (w4a8/w4a4)")
    parser.add_argument("--layers", type=int, default=None, help="Override layers (homogeneous 'steps' configs)")
    parser.add_argument("--rounds", type=int, default=None, help="Override measurement rounds")
    parser.add_argument("--warmup", type=int, default=None, help="Override warmup rounds")
    parser.add_argument("--routing", choices=("balanced", "random", "skewed"), default=None, help="Override routing")
    parser.add_argument("--weight-sets", type=str, default=None, help="Override weight_sets (int or 'per_layer')")
    parser.add_argument("--routing-sets", type=str, default=None, help="Override routing_sets (int or 'per_layer')")
    parser.add_argument("--activation-clamp", type=float, default=None, help="Override activation_clamp")
    parser.add_argument(
        "--route-weight-before-quant",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override route_weight_before_quant",
    )
    parser.add_argument("--idle-us", type=str, default=None, help="Override step idle_us on built-in MegaMoE ops")
    parser.add_argument("--round-idle-us", type=str, default=None, help="Override round_idle_us (number or list)")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    apply_cli_overrides(cfg, args)

    if "LOCAL_RANK" not in os.environ:
        parser.error("Launch with torchrun")

    import torch
    import torch_npu  # noqa: F401
    from deep_ep_experimental.megamoe import StoreGroup

    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env(timeout=600)
    try:
        with torch.no_grad():
            run(cfg, args.out, torch, group)
        group.close()
    except BaseException as exc:
        group.abort(f"megamoe_network {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
