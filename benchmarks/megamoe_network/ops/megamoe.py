"""MegaMoE W4A8 / W4A4 / MixedLL operator setup with multi-set weight & routing rotation.

Imports MegaMoE strictly from deep_ep_experimental.megamoe so the benchmark works
across namespace layouts (deep_ep vs ascend_deepep).
"""

from .base import Operator

MODES = {"w4a8": "a8w4", "w4a4": "a4w4"}
MMA = {"w4a8": "fp8xfp4", "w4a4": "fp4xfp4"}


def _make_routing(model, rank, world, batches, routing, seed):
    from deep_ep_experimental.megamoe.benchmark import inputs

    bs = batches[rank]
    x, ids, probs = inputs(dict(model=model, seed=seed), rank, bs, routing, world=world)
    if routing == "balanced" and len(set(batches)) > 1:
        import numpy as np

        k = model["num_topk"]
        local = model["num_experts"] // world
        start = sum(batches[:rank]) * k
        routes = np.arange(start, start + bs * k)
        ids = ((routes % world) * local + (routes // world) % local).reshape(bs, k).astype(np.int32)
    if routing == "random":
        probs = abs(probs)
    return x, ids, probs


def _prepare_weight_set(ctx, key, set_idx):
    from deep_ep_experimental.megamoe import transform_weights_for_mega_moe
    from deep_ep_experimental.megamoe.reference import make_weights

    torch, m = ctx.torch, ctx.model
    layout = "a4w4_nd" if key == "w4a4" else "auto"

    def build(count, seed, shared):
        raw = make_weights(count, m["hidden"], m["intermediate_hidden"], seed, weight_bits=8 if shared else 4)

        def upload(pair):
            w, sf = (torch.from_numpy(t).npu() for t in pair)
            return (w.view(torch.float8_e4m3fn) if shared else w), sf.view(torch.float8_e8m0fnu)

        return transform_weights_for_mega_moe(
            *(upload(p) for p in raw),
            shared=shared,
            layout=layout,
            keep_planar=shared or not ctx.views[key].uses_ll,
        )

    routed_seed = ctx.seed + ctx.rank + set_idx * 1009
    weights = build(m["num_experts"] // ctx.world, routed_seed, False)
    kwargs = {}
    if m["num_shared_experts"]:
        shared_seed = ctx.seed + 100000 + set_idx * 1009
        l1, l2 = build(m["num_shared_experts"], shared_seed, True)
        kwargs.update(shared_l1_weights=l1, shared_l2_weights=l2)
    return weights, kwargs


class MegaMoEOp(Operator):
    """Built-in MegaMoE W4A8 / W4A4 operator supporting weight & routing set rotation."""

    def __init__(self, key, forward_fn, view, output, weight_pool, routing_pool, bs, extra_kwargs):
        self.key = key
        self.forward_fn = forward_fn
        self.view = view
        self.output = output
        self.weight_pool = weight_pool
        self.routing_pool = routing_pool
        self.bs = bs
        self.extra_kwargs = extra_kwargs

    def run(self, ctx):
        ordinal = getattr(ctx, "mode_ordinal", 0)
        if len(self.routing_pool) > 1:
            ids, probs = self.routing_pool[ordinal % len(self.routing_pool)]
            self.view.topk_idx[: self.bs].copy_(ids)
            self.view.topk_weights[: self.bs].copy_(probs)
        weights, w_kwargs = self.weight_pool[ordinal % len(self.weight_pool)]
        call_kwargs = {**w_kwargs, **self.extra_kwargs} if self.extra_kwargs else w_kwargs
        self.forward_fn(self.output, *weights, self.view, **call_kwargs)
        ctx.last = self.output

    def teardown(self, ctx):
        self.weight_pool.clear()
        self.routing_pool.clear()


def prepare_megamoe(ctx, cfg, plan):
    """Allocate SymmBuffer/MixedLL, prefill inputs, prepare weight & routing pools."""
    keys = plan["keys"]
    if not keys:
        return {}

    from deep_ep_experimental.megamoe import SymmBuffer, fp4_fp4_mega_moe, fp8_fp4_mega_moe
    from deep_ep_experimental.megamoe.reference import quantize_deepgemm

    torch, bs, model = ctx.torch, ctx.bs, ctx.model
    capacity = max(ctx.batches)
    routing = cfg.get("routing", "balanced")
    options = dict(
        **model,
        num_max_tokens_per_rank=capacity,
        ranks_per_node=ctx.local_world,
        route_weight_before_quant=cfg.get("route_weight_before_quant", capacity <= 1024),
        variable_token_counts=True,
    )
    if len(keys) == 1:
        key = keys[0]
        ctx.owner = SymmBuffer(ctx.group, mma_type=MMA[key], **options)
        ctx.views[key] = ctx.owner
    else:
        ctx.owner = SymmBuffer.mixed_ll(ctx.group, modes=tuple(MODES[k] for k in keys), **options)
        ctx.views.update({k: getattr(ctx.owner, MODES[k]) for k in keys})

    x, ids0, probs0 = _make_routing(model, ctx.rank, ctx.world, ctx.batches, routing, ctx.seed)
    ctx.x = torch.from_numpy(x).to(device="npu", dtype=torch.bfloat16)
    data, scales = quantize_deepgemm(x)
    data4, scales4 = quantize_deepgemm(x, fp4=True) if "w4a4" in keys else (None, None)

    def upload(dst, src):
        dst[:bs].view(torch.uint8).copy_(torch.from_numpy(src).view(torch.uint8))

    ops = {}
    for key in keys:
        view = ctx.views[key]
        upload(view.x, data)
        upload(view.x_sf, scales)
        if key == "w4a4":
            upload(view.x_fp4, data4)
            upload(view.x_fp4_sf, scales4)

        num_rsets = plan["routing_sets_by_mode"][key]
        routing_pool = []
        for r_idx in range(num_rsets):
            if r_idx == 0:
                r_ids, r_probs = ids0, probs0
            else:
                _, r_ids, r_probs = _make_routing(
                    model, ctx.rank, ctx.world, ctx.batches, routing, ctx.seed + r_idx * 7919
                )
            t_ids = torch.from_numpy(r_ids).to(device="npu", dtype=view.topk_idx.dtype)
            t_probs = torch.from_numpy(r_probs).to(device="npu", dtype=view.topk_weights.dtype)
            view.topk_idx[:bs].copy_(t_ids)
            view.topk_weights[:bs].copy_(t_probs)
            view.validate_inputs(bs)
            routing_pool.append((t_ids, t_probs))
        if num_rsets > 1:
            view.topk_idx[:bs].copy_(routing_pool[0][0])
            view.topk_weights[:bs].copy_(routing_pool[0][1])

        ctx.outputs[key] = torch.full_like(ctx.x, float("nan"))
        num_wsets = plan["weight_sets_by_mode"][key]
        weight_pool = [_prepare_weight_set(ctx, key, s_idx) for s_idx in range(num_wsets)]
        extra_kwargs = {"activation_clamp": cfg.get("activation_clamp", 10.0)}
        forward_fn = fp4_fp4_mega_moe if key == "w4a4" else fp8_fp4_mega_moe
        ops[key] = MegaMoEOp(key, forward_fn, view, ctx.outputs[key], weight_pool, routing_pool, bs, extra_kwargs)

    ctx.owner.prepare(bs)
    return ops


def check_paths(ctx):
    """Verify finite outputs and identical backend/LL selection across all ranks."""
    paths = {}
    for key, view in ctx.views.items():
        if not ctx.torch.isfinite(ctx.outputs[key].cpu()).all().item():
            raise RuntimeError(f"{key} produced non-finite output on rank {ctx.rank}")
        paths[key] = dict(backend=view.last_launched_backend, ll=bool(view.last_launched_ll))
    if any(p != paths for p in ctx.group.all_gather(paths, "execution paths")):
        raise RuntimeError("MegaMoE backend or LL selection differs across ranks")
    return paths
