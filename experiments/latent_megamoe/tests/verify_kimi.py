"""Compare DeepEP MTE against Kimi K3.2's own quantized FP32 reference on two A5 devices.

Add the pinned Kimi moe/ directory to PYTHONPATH. Each rank builds a complete
reference for its own input. Only the DeepEP operator partitions the experts.
"""

import json
import os
import socket

import numpy as np
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

import bench_unified_1op_moe as ref
from deep_ep_experimental import latent_megamoe as lm
from deep_ep_experimental.latent_megamoe import api, reference as mx


def compare(group):
    rank = group.rank()
    assert group.size() == 2
    b, e, k = 17, 20, ref.KIMI_TOPK
    h, d, i, j = ref.KIMI_H, ref.KIMI_D_LAT, ref.KIMI_I_ROUTED, ref.KIMI_I_SHARED
    gen = torch.Generator().manual_seed(3201)

    def dense(*shape):
        return (torch.randn(*shape, generator=gen) / shape[-1] ** 0.5).bfloat16().npu()

    x = torch.randn(b, h, generator=torch.Generator().manual_seed(33 + rank)).bfloat16().npu()
    raw = dict(gate_w=dense(e, h), e_bias=dense(e).float(), norm_w=torch.linspace(0.25, 1.5, d).bfloat16().npu())
    for name, n, width in (("down", d, h), ("up", h, d), ("sh_gu", 2 * j, h), ("sh_dn", h, j)):
        q, sf, _ = ref.quantize_mxfp8_npu(dense(n, width))
        raw[name + "_q"], raw[name + "_sf_u8"] = q, sf
    for name, n, width in (("w13", 2 * i, d), ("w2", d, i)):
        pairs = [ref.quantize_mxfp4_npu(dense(n, width)) for _ in range(e)]
        raw[name + "_i8"], raw[name + "_sf_i16"] = map(torch.stack, zip(*pairs))

    total, shared, routed, counts = ref.exact_fp32_global_reference(
        x, raw, num_experts=e, ep_size=1, rank=0, ep_group=None, enable_force_eplb=False, use_quant_act_sim=True
    )

    def pair(name):
        return raw[name + "_q"], raw[name + "_sf_u8"].view(torch.float8_e8m0fnu)

    def q8(value):
        return ref.dequantize_mxfp8_ref(*ref.quantize_mxfp8_npu(value)[:2])

    def q4(value):
        return ref.dequantize_mxfp4_ref(*ref.quantize_mxfp4_npu(value))

    report = dict(rank=rank)

    def measure(key, actual, expected):
        diff = actual.float() - expected.float()
        report[key] = (diff.norm() / expected.float().norm().clamp_min(1e-20)).item()

    def check_codes(name, tensor, bits):
        cpu = tensor.float().cpu().numpy()
        q, sf = ref.quantize_mxfp8_npu(tensor)[:2] if bits == 8 else ref.quantize_mxfp4_npu(tensor)
        a, s = mx.quantize_input(cpu) if bits == 8 else mx.quantize_input_fp4(cpu)
        for field, v, gold in (("codes", q, a), ("scales", sf, s)):
            report[name + "_" + field + "_diff"] = int(
                np.count_nonzero(v.view(torch.uint8).cpu().numpy().reshape(gold.shape) != gold)
            )

    scores = torch.sigmoid(x.float() @ raw["gate_w"].float().t())
    ids = torch.topk(scores + raw["e_bias"], k, sorted=True).indices
    prob = scores.gather(1, ids)
    prob = prob / prob.sum(1, keepdim=True).clamp_min(1e-20) * ref.KIMI_ROUTING_SCALE
    down = (q8(x) @ raw["_w_down_f32"].t()).bfloat16()
    check_codes("input", x, 8)
    check_codes("latent", down, 4)
    measure("down", api._mx_linear(x, pair("down")), down)
    latent = q4(down)
    pre = torch.zeros(b, d, dtype=torch.float32, device=x.device)
    post = torch.zeros_like(pre)
    for expert in range(e):
        rows, slots = (ids == expert).nonzero(as_tuple=True)
        if not len(rows):
            continue
        w = prob[rows, slots, None]
        gate, u = (latent[rows] @ raw["_w13_f32"][expert].t()).bfloat16().float().chunk(2, -1)
        act = F.silu(gate) * u
        w2 = raw["_w2_f32"][expert].t()
        pre.index_add_(0, rows, (q4((act * w).bfloat16()) @ w2).bfloat16().float())
        post.index_add_(0, rows, (q4(act.bfloat16()) @ w2).bfloat16().float() * w)

    def norm(z):
        z = z.bfloat16().float()
        return (
            z * torch.rsqrt(z.square().mean(-1, keepdim=True) + ref.KIMI_RMS_EPS) * raw["norm_w"].float()
        ).bfloat16()

    check_codes("norm", norm(pre), 8)
    measure("pre_vs_reference", (q8(norm(pre)) @ raw["_w_up_f32"].t()).bfloat16(), routed)
    measure("up", api._mx_linear(norm(pre), pair("up")), routed)
    measure("combine_post_vs_pre", post.bfloat16(), pre.bfloat16())
    post_routed = (q8(norm(post)) @ raw["_w_up_f32"].t()).bfloat16()
    post_total = (post_routed.float() + shared.float()).bfloat16()
    measure("post_vs_reference", post_total, total)

    n = e // 2
    local = slice(rank * n, (rank + 1) * n)

    def packed(name):
        q = raw[name + "_i8"][local].view(torch.uint8)
        sf = raw[name + "_sf_i16"][local].view(torch.uint8).reshape(n, q.shape[1], -1, 2)
        return q, sf.view(torch.float8_e8m0fnu)

    weights = lm.transform_weights_for_latent_mega_moe(packed("w13"), packed("w2"), layout="mxfp4")
    sh1, sh2 = lm.transform_weights_for_latent_mega_moe(
        *(tuple(t.unsqueeze(0) for t in pair(name)) for name in ("sh_gu", "sh_dn")), shared=True
    )
    shared_args, owner, table = api._engine._resolve_shared_weights(sh1, sh2, 1, h)
    if table is not None:
        owner.record_shared_stream()
    actual_shared = api._extension().shared_mx(x, *shared_args, 1, table, None)[0]
    measure("shared", actual_shared, shared)
    projected = torch.empty_like(x)
    api._project(projected, pre.bfloat16(), raw["norm_w"], ref.KIMI_RMS_EPS, pair("up"), actual_shared)
    measure("norm_up_add_same_combine", projected, total)
    expected = np.sum(group.all_gather(counts.cpu().tolist(), "reference counts"), axis=0)[local]
    buf = lm.LatentSymmBuffer(
        group,
        e,
        b,
        k,
        latent_hidden=d,
        intermediate_hidden=i,
        num_shared_experts=1,
        mma_type="fp4xfp4",
        ranks_per_node=2,
    )
    try:
        buf.topk_idx[:b].copy_(ids)
        buf.topk_weights[:b].copy_(prob)
        buf.validate_inputs(b, x=x)
        buf.prepare(b)
        y = torch.empty_like(x)
        stats = torch.zeros(n, dtype=torch.int32, device=x.device)
        lm.fp8_fp4_latent_mega_moe(
            y,
            *weights,
            buf,
            sh1,
            sh2,
            x=x,
            routed_expert_down_proj=pair("down"),
            routed_expert_up_proj=pair("up"),
            routed_expert_norm=raw["norm_w"],
            cumulative_local_expert_recv_stats=stats,
        )
        report["kimi_metrics"] = ref.check_accuracy(y, total)
        measure("kernel_vs_reference", y, total)
        measure("kernel_vs_post", y, post_total)
        report["counts_equal"] = bool(np.array_equal(stats.cpu().numpy(), expected))
        report["fused"] = buf.last_projection_fused
        print(json.dumps(report, allow_nan=False), flush=True)
        assert report["counts_equal"] and report["fused"]
        assert not any(value for key, value in report.items() if key.endswith("_diff"))
        checks = ("down", "up", "shared", "pre_vs_reference", "norm_up_add_same_combine", "kernel_vs_post")
        assert all(report[key] < 0.005 for key in checks)
    finally:
        buf.destroy()


if __name__ == "__main__":
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = lm.StoreGroup.from_env(bf16=False)
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        os.environ.setdefault("DEEPEP_SHMEM_ENDPOINT", f"tcp://127.0.0.1:{group.all_gather(port, 'port')[0]}")
        compare(group)
    finally:
        group.close()
