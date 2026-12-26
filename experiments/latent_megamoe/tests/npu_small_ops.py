"""Independent EP small-op reference for the fixed-route LatentMegaMoE inference tests.

Only route metadata and fixture generation run on the host. Values and scales
cross ranks in packed form. No MegaMoE kernels or device-derived tables.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist


@dataclass
class RoutePlan:
    send: list
    receive: list
    source_order: np.ndarray
    expert_order: np.ndarray
    counts: np.ndarray


def plan_routes(ids, counts_by_source, rank):
    """Stable source -> expert -> source permutation, including empty experts."""
    world, experts = counts_by_source.shape
    if experts % world or not 0 <= rank < world or np.any(ids < 0) or np.any(ids >= experts):
        raise ValueError("Expected unmasked routes and equal expert shards")
    local = experts // world
    if not np.array_equal(np.bincount(ids.ravel(), minlength=experts), counts_by_source[rank]):
        raise ValueError("Local routes disagree with gathered counts")
    splits = counts_by_source.reshape(world, world, local).sum(axis=2)
    received = counts_by_source[:, rank * local : (rank + 1) * local]
    labels = np.repeat(np.tile(np.arange(local), world), received.ravel())
    return RoutePlan(
        splits[rank].tolist(),
        splits[:, rank].tolist(),
        np.argsort(ids.ravel(), kind="stable"),
        np.argsort(labels, kind="stable"),
        received.sum(axis=0),
    )


def quantize(x, a4=False):
    import torch_npu

    dtype = torch_npu.float4_e2m1fn_x2 if a4 else torch.float8_e4m3fn
    q, sf = torch_npu.npu_dynamic_mx_quant(x, dst_type=dtype, block_size=32)
    return q, sf.view(torch.uint8).reshape(len(x), x.shape[1] // 64, 2)


def dense(qs, weight):
    import torch_npu

    q, sf = qs
    w, ws = weight
    return torch_npu.npu_quant_matmul(
        q,
        w.t(),
        ws.transpose(0, 1),
        pertoken_scale=sf,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
    )


def routed_pair(pairs):
    w, s = map(np.stack, zip(*pairs))
    packed = torch.from_numpy(w).npu()
    return packed, torch.from_numpy(s).npu().transpose(1, 2)


def grouped(qs, weight, counts, a4):
    import torch_npu

    q, sf = qs
    w, s = weight
    if not a4:
        w = torch_npu.npu_format_cast(
            w,
            29,
            customize_dtype=torch.float8_e4m3fn,
            input_dtype=torch_npu.float4_e2m1fn_x2,
        )
    w = w.transpose(1, 2)
    if a4:
        opts = dict(scale=[s], scale_dtype=torch_npu.float8_e8m0fnu)
    else:
        opts = dict(antiquant_scale=[s.view(torch.float8_e8m0fnu)])
    return torch_npu.npu_grouped_matmul(
        [q],
        [w],
        group_list=counts,
        group_list_type=1,
        group_type=0,
        split_item=2,
        per_token_scale=[sf],
        per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        weight_dtype=torch_npu.float4_e2m1fn_x2,
        x_dtype=torch_npu.float4_e2m1fn_x2 if a4 else torch.float8_e4m3fn,
        **opts,
    )[0]


def swiglu(gate_up):
    gate, up = gate_up.float().chunk(2, dim=-1)
    return (gate / (1.0 + torch.exp(-gate)) * up).bfloat16()


def _exchange(x, send, receive):
    result = x.new_empty((sum(receive), x.shape[1]))
    dist.all_to_all_single(result, x.contiguous(), receive, send)
    return result


def _take(x, ids):
    return x.index_select(0, torch.from_numpy(ids.astype(np.int64, copy=False)).to(x.device))


def dispatch(qs, plan, topk):
    q, sf = qs
    raw = q.view(torch.uint8)
    width = raw.shape[1]
    payload = torch.cat((raw, sf.flatten(1)), dim=1)
    incoming = _exchange(_take(payload, plan.source_order // topk), plan.send, plan.receive)
    expert_rows = _take(incoming, plan.expert_order)
    return (
        expert_rows[:, :width].contiguous().view(q.dtype),
        expert_rows[:, width:].contiguous().reshape(len(incoming), -1, 2),
    )


def combine(values, plan, prob):
    """Return BF16 GMM2 outputs before weighting, then add slots in FP32 order."""
    returned = _exchange(_take(values, np.argsort(plan.expert_order)), plan.receive, plan.send)
    slots = _take(returned, np.argsort(plan.source_order)).reshape(*prob.shape, values.shape[-1])
    acc = torch.zeros_like(slots[:, 0], dtype=torch.float32)
    for i in range(prob.shape[1]):
        acc.add_(slots[:, i].float() * prob[:, i, None])
    return acc.bfloat16()


def _product_error(a, b, rounded):
    """Recover the low part of a finite FP32 product with Dekker splitting."""

    def split(x):
        scaled = x * 4097.0
        hi = scaled - (scaled - x)
        return hi, x - hi

    ah, al = split(a)
    bh, bl = split(b)
    return (((ah * bh - rounded) + ah * bl) + al * bh) + al * bl


def _refined_rsqrt(v):
    """One compensated Newton step, using ordinary FP32 NPU ops only."""
    r = torch.rsqrt(v)
    p = v * r
    q = p * r
    residual = ((1.0 - q) - _product_error(p, r, q)) - _product_error(v, r, p) * r
    return r + (0.5 * r) * residual


def dense_pair(pair):
    w, s = pair
    return torch.from_numpy(w).npu().view(torch.float8_e4m3fn), torch.from_numpy(s).npu()


def normalized(x, gamma, method="native"):
    import torch_npu

    if method == "native":
        return torch_npu.npu_rms_norm(x, gamma, epsilon=1e-5)[0]
    # Match the 64-lane sequential sum and pairwise lane reduction in the CPU model.
    squares = x.float().square().reshape(len(x), -1, 64)
    acc = squares[:, 0].clone()
    for i in range(1, squares.shape[1]):
        acc.add_(squares[:, i])
    while acc.shape[1] > 1:
        acc = acc[:, ::2] + acc[:, 1::2]
    v = acc * (1.0 / x.shape[1]) + 1e-5
    inv = _refined_rsqrt(v) if method == "refined" else torch.rsqrt(v)
    return (x.float() * inv * gamma.float()).bfloat16()


def forward(case, ids, prob, weights, a4):
    """Run the fixed TopK test with a real EP process group and A8W8 shared experts."""
    import torch_npu

    local = weights[0][0].shape[0]
    counts = np.bincount(ids.ravel(), minlength=dist.get_world_size() * local)
    device_counts = torch.from_numpy(counts).npu()
    count_table = [torch.empty_like(device_counts) for _ in range(dist.get_world_size())]
    dist.all_gather(count_table, device_counts)
    plan = plan_routes(ids, torch.stack(count_table).cpu().numpy(), dist.get_rank())
    group_list = torch.from_numpy(plan.counts).npu()
    x = torch.from_numpy(case["x"]).bfloat16().npu()
    gamma = torch.from_numpy(case["routed_expert_norm"]).bfloat16().npu()
    p = torch.from_numpy(prob).npu()
    down = dense_pair(case["routed_expert_down_proj"])
    up = dense_pair(case["routed_expert_up_proj"])
    xq = quantize(x)
    z = dense(xq, down)
    received = dispatch(quantize(z, a4), plan, ids.shape[1])
    first = grouped(received, weights[0], group_list, a4)
    shared_weights = [
        (dense_pair((w1, s1)), dense_pair((w2, s2)))
        for (w1, s1), (w2, s2) in zip(zip(*case["shared_l1_weights"]), zip(*case["shared_l2_weights"]))
    ]
    shared_hidden = [(dense(xq, w1), w2) for w1, w2 in shared_weights]
    outputs = {}
    for name, activation in (("explicit", swiglu), ("native", torch_npu.npu_swiglu)):
        second = grouped(quantize(activation(first), a4), weights[1], group_list, a4)
        summed = combine(second, plan, p)
        shared = torch.zeros_like(x, dtype=torch.float32)
        for h, w in shared_hidden:
            shared.add_(dense(quantize(activation(h)), w).float())
        shared = shared.bfloat16()
        for method in ("native", "ordered", "refined"):
            route = dense(quantize(normalized(summed, gamma, method)), up)
            outputs[name + ("" if method == "native" else "_" + method)] = route + shared
    return outputs, plan.counts
