"""Configuration schema validation and whole-network layer expansion."""

from math import isfinite

BUILTIN_OPS = ("w4a8", "w4a4")
SPECIAL_OPS = (*BUILTIN_OPS, "idle")
VALID_ROUTINGS = ("balanced", "random", "skewed")
VALID_SYNCS = ("none", "hccl_barrier", "store_barrier")
VALID_IDLE_MODES = ("host",)
VALID_AIC_METRICS = (
    "PipeUtilization",
    "ArithmeticUtilization",
    "Memory",
    "MemoryL0",
    "ResourceConflictRatio",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _is_int(x, low=1, high=2**31 - 1):
    return type(x) is int and low <= x <= high


def _is_budget(value):
    values = value if isinstance(value, list) else [value]
    return bool(values) and all(type(t) in (float, int) and isfinite(t) and t >= 0 for t in values)


def _has_positive(value):
    values = value if isinstance(value, list) else [value]
    return any(t > 0 for t in values)


def _check_fields(obj, required, optional, ctx_name="object"):
    require(isinstance(obj, dict), f"{ctx_name}: expected a JSON object")
    missing = required - obj.keys()
    unknown = obj.keys() - required - optional
    require(not missing and not unknown, f"{ctx_name}: missing={sorted(missing)}, unknown={sorted(unknown)}")


def _validate_step(step, block_name, seen_names):
    _check_fields(
        step,
        {"name", "op"},
        {"params", "repeat", "idle_us", "idle_sync"},
        f"block '{block_name}' step",
    )
    name, op = step["name"], step["op"]
    require(
        isinstance(name, str) and name.isidentifier() and name not in seen_names,
        f"block '{block_name}': invalid or duplicate step name {name!r}",
    )
    seen_names.add(name)
    require(isinstance(op, str) and op, f"step '{name}': op must be a nonempty string")

    idle_sync = step.get("idle_sync", "none")
    require(idle_sync in VALID_SYNCS, f"step '{name}': invalid idle_sync {idle_sync!r}")
    idle_us = step.get("idle_us", 0)
    require(_is_budget(idle_us), f"step '{name}': invalid idle_us {idle_us!r}")

    if op == "idle":
        require("params" not in step, f"step '{name}': op='idle' does not accept params")
        require("repeat" not in step, f"step '{name}': op='idle' does not accept repeat")
        require(_has_positive(idle_us), f"step '{name}': op='idle' requires positive idle_us")
    elif op in BUILTIN_OPS:
        require("params" not in step, f"step '{name}': built-in op '{op}' does not accept params")
    else:
        parts = op.split(":")
        require(
            len(parts) == 2 and all(parts) and parts[1].isidentifier(),
            f"step '{name}': custom op {op!r} must use 'module:symbol' format",
        )
        require(isinstance(step.get("params", {}), dict), f"step '{name}': params must be an object")

    require(_is_int(step.get("repeat", 1)), f"step '{name}': repeat must be a positive integer")


def _validate_sets(value, field_name):
    if value == "per_layer":
        return value
    require(_is_int(value, 1), f"{field_name} must be a positive integer or 'per_layer'")
    return value


def _validate_profile(profile, world=None):
    if profile is None:
        return {"ranks": "all", "aic_metrics": "PipeUtilization"}
    _check_fields(profile, set(), {"ranks", "aic_metrics"}, "profile")
    ranks = profile.get("ranks", "all")
    if ranks != "all":
        require(
            isinstance(ranks, list) and len(ranks) > 0 and all(_is_int(r, 0) for r in ranks),
            "profile.ranks must be 'all' or a nonempty list of non-negative integers",
        )
        require(len(set(ranks)) == len(ranks), "profile.ranks contains duplicates")
        if world is not None:
            require(all(0 <= r < world for r in ranks), f"profile.ranks out of range for world={world}")
    aic_metrics = profile.get("aic_metrics", "PipeUtilization")
    require(aic_metrics in VALID_AIC_METRICS, f"profile.aic_metrics must be one of {VALID_AIC_METRICS}")
    return {"ranks": ranks, "aic_metrics": aic_metrics}


def _validate_model(model, keys, world):
    require(isinstance(model, dict), "model must be a JSON object")
    if not keys:
        return
    _check_fields(
        model,
        {"hidden", "intermediate_hidden", "num_experts", "num_topk", "num_shared_experts"},
        set(),
        "model",
    )
    h = model["hidden"]
    inner = model["intermediate_hidden"]
    experts = model["num_experts"]
    topk = model["num_topk"]
    shared = model["num_shared_experts"]

    if "w4a4" in keys:
        require(_is_int(h, 1024, 8192) and h % 256 == 0, "w4a4 requires H=1024..8192 aligned to 256")
        require(_is_int(inner, 256, 4096) and inner % 128 == 0, "w4a4 requires I=256..4096 aligned to 128")
        require(_is_int(shared, 0, 1), "w4a4 requires num_shared_experts in 0..1")
    else:
        require(_is_int(h, 1024, 8192) and h % 64 == 0, "w4a8 requires H=1024..8192 aligned to 64")
        require(_is_int(inner, 256, 4096) and inner % 128 == 0, "w4a8 requires I=256..4096 aligned to 128")
        require(_is_int(shared, 0, 8), "w4a8 requires num_shared_experts in 0..8")

    require(_is_int(experts), "num_experts must be a positive integer")
    require(_is_int(topk, 1, min(32, experts)), "num_topk must be in 1..min(32, num_experts)")
    if world is not None:
        require(
            2 <= world <= 128 and experts % world == 0 and 1 <= experts // world <= 128,
            f"Need EP2..128 and 1..128 experts per rank (got EP={world}, E={experts})",
        )


def validate_and_expand(cfg, world=None):
    """Validate cfg and expand either homogeneous or heterogeneous layout into layer_plan."""
    _check_fields(
        cfg,
        {"model", "bs", "rounds"},
        {
            "steps",
            "layers",
            "blocks",
            "network",
            "warmup",
            "seed",
            "routing",
            "weight_sets",
            "routing_sets",
            "activation_clamp",
            "route_weight_before_quant",
            "hccl",
            "idle_mode",
            "round_idle_us",
            "round_sync",
            "profile",
        },
        "config",
    )

    has_simple = "steps" in cfg or "layers" in cfg
    has_hetero = "blocks" in cfg or "network" in cfg
    require(has_simple != has_hetero, "Specify either (steps[, layers]) or (blocks + network), not both")

    for field in ("warmup", "rounds"):
        default = 3 if field == "warmup" else None
        val = cfg.get(field, default)
        require(_is_int(val), f"{field} must be a positive integer")
    require(_is_int(cfg.get("seed", 1234), 0), "seed must be a non-negative integer")
    routing = cfg.get("routing", "balanced")
    require(routing in VALID_ROUTINGS, f"routing must be one of {VALID_ROUTINGS}")
    require(cfg.get("idle_mode", "host") in VALID_IDLE_MODES, f"idle_mode must be one of {VALID_IDLE_MODES}")
    require(_is_budget(cfg.get("round_idle_us", 0)), "round_idle_us must be non-negative number or list")
    round_sync = cfg.get("round_sync", "none")
    require(round_sync in VALID_SYNCS, f"round_sync must be one of {VALID_SYNCS}")
    for key in ("hccl", "route_weight_before_quant"):
        if key in cfg:
            require(type(cfg[key]) is bool, f"{key} must be bool")
    clamp = cfg.get("activation_clamp", 10.0)
    require(type(clamp) in (int, float) and isfinite(clamp) and clamp > 0, "activation_clamp must be positive finite")

    weight_sets_spec = _validate_sets(cfg.get("weight_sets", 1), "weight_sets")
    routing_sets_spec = _validate_sets(cfg.get("routing_sets", 1), "routing_sets")
    profile = _validate_profile(cfg.get("profile"), world)

    bs = cfg["bs"]
    batches = list(bs) if isinstance(bs, list) else [bs] * (world if world is not None else 1)
    require(batches and all(_is_int(b, 1, 65536) for b in batches), "bs must be 1..65536 (int or list)")
    if world is not None:
        require(len(batches) == world, f"bs list length {len(batches)} must equal WORLD_SIZE={world}")

    normalized_blocks = {}
    network_seq = []
    if has_simple:
        require("steps" in cfg and isinstance(cfg["steps"], list) and cfg["steps"], "steps must be a nonempty array")
        layers = cfg.get("layers", 1)
        require(_is_int(layers), "layers must be a positive integer")
        seen = set()
        block_steps = []
        for raw_step in cfg["steps"]:
            _validate_step(raw_step, "default", seen)
            step = dict(raw_step)
            step["step_id"] = step["name"]
            step["block"] = "default"
            block_steps.append(step)
        normalized_blocks["default"] = block_steps
        network_seq.append(("default", layers))
    else:
        require("blocks" in cfg and "network" in cfg, "Heterogeneous mode requires both blocks and network")
        blocks = cfg["blocks"]
        network = cfg["network"]
        require(isinstance(blocks, dict) and blocks, "blocks must be a nonempty object")
        require(isinstance(network, list) and network, "network must be a nonempty array")
        for bname, bsteps in blocks.items():
            require(isinstance(bname, str) and bname.isidentifier(), f"Invalid block name {bname!r}")
            require(isinstance(bsteps, list) and bsteps, f"block '{bname}' must be a nonempty array")
            seen = set()
            norm_steps = []
            for raw_step in bsteps:
                _validate_step(raw_step, bname, seen)
                step = dict(raw_step)
                step["step_id"] = f"{bname}.{step['name']}"
                step["block"] = bname
                norm_steps.append(step)
            normalized_blocks[bname] = norm_steps
        for entry in network:
            _check_fields(entry, {"block", "repeat"}, set(), "network entry")
            bname, rep = entry["block"], entry["repeat"]
            require(bname in normalized_blocks, f"network references unknown block {bname!r}")
            require(_is_int(rep), f"network block '{bname}' repeat must be a positive integer")
            network_seq.append((bname, rep))

    # Expand into flat layer_plan and count per-mode occurrences for set rotation.
    layer_plan = []
    keys = []
    mode_counts = {}
    unique_steps = {}
    needs_hccl_barrier = round_sync == "hccl_barrier"

    for bname, rep in network_seq:
        bsteps = normalized_blocks[bname]
        for _ in range(rep):
            layer_idx = len(layer_plan)
            step_ordinals = []
            for step in bsteps:
                op = step["op"]
                if op in BUILTIN_OPS:
                    if op not in keys:
                        keys.append(op)
                    step_ordinals.append(mode_counts.get(op, 0))
                    mode_counts[op] = mode_counts.get(op, 0) + step.get("repeat", 1)
                else:
                    step_ordinals.append(None)
                if step.get("idle_sync", "none") == "hccl_barrier":
                    needs_hccl_barrier = True
                unique_steps.setdefault(step["step_id"], step)
            layer_plan.append(
                {
                    "layer": layer_idx,
                    "block": bname,
                    "steps": bsteps,
                    "step_ordinals": step_ordinals,
                }
            )

    if needs_hccl_barrier and cfg.get("hccl") is False:
        raise ValueError("hccl_barrier requires hccl=true (or omit hccl on multi-node)")

    _validate_model(cfg["model"], keys, world)

    weight_sets_by_mode = {k: (mode_counts[k] if weight_sets_spec == "per_layer" else weight_sets_spec) for k in keys}
    if routing != "random":
        routing_sets_by_mode = {k: 1 for k in keys}
    else:
        routing_sets_by_mode = {
            k: (mode_counts[k] if routing_sets_spec == "per_layer" else routing_sets_spec) for k in keys
        }

    megamoe_per_round = sum(mode_counts.values())

    return {
        "batches": batches,
        "layer_plan": layer_plan,
        "num_layers": len(layer_plan),
        "keys": keys,
        "mode_counts": mode_counts,
        "unique_steps": unique_steps,
        "weight_sets_by_mode": weight_sets_by_mode,
        "routing_sets_by_mode": routing_sets_by_mode,
        "megamoe_per_round": megamoe_per_round,
        "profile": profile,
        "needs_hccl_barrier": needs_hccl_barrier,
    }
