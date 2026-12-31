# Copyright (c) 2026, Lu Lu
# Modified by SimpleBrightMan 2026

"""EP4 & EP8 NPU stress tests for URMA per-rank variable BS and topk_idx == -1 masking."""

import os
import sys
import time
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deep_ep_experimental.megamoe import SymmBuffer, mega_moe
from deep_ep_experimental.megamoe.validation import check_int4_batch, check_int4_config, check_routing
from deep_ep_experimental.megamoe.reference import (
    dequantize_input,
    error_metrics,
    expert_forward,
    fp4_to_fp8,
    local_reference,
    make_weights,
    quantize_input,
    unpack_weight,
)


def _np_bf16(arr: np.ndarray) -> torch.Tensor:
    u32 = arr.astype(np.float32).view(np.uint32)
    return torch.from_numpy(((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)).view(torch.bfloat16)


def _shared_bf16_reference(x_bf16_f32: np.ndarray, sw1: np.ndarray, sw2: np.ndarray) -> np.ndarray:
    """Reference for A16W16 BF16 shared expert (no MXFP8 intermediate quantization)."""
    first = x_bf16_f32 @ sw1.T
    gate, up = np.split(first, 2, axis=-1)
    act = gate / (1.0 + np.exp(np.clip(-gate, -80, 80))) * up
    return act @ sw2.T


def _cpu_golden_rank(
    x_fp32,
    topk_idx,
    topk_w,
    all_raw_routed,
    shared_raw=None,
    shared_bf16=None,
    activation_clamp=None,
):
    """Compute exact CPU reference for one rank, naturally skipping topk_idx == -1."""
    out = np.zeros_like(x_fp32, dtype=np.float32)
    local_e = all_raw_routed[0][0][0].shape[0]
    for r, raw in enumerate(all_raw_routed):
        l1 = unpack_weight(raw[0])
        l2 = unpack_weight(raw[1])
        out += local_reference(x_fp32, topk_idx, topk_w, l1, l2, r * local_e, activation_clamp)
    if shared_raw is not None:
        sl1 = unpack_weight(shared_raw[0])[0]
        sl2 = unpack_weight(shared_raw[1])[0]
        out += expert_forward(x_fp32, sl1, sl2, activation_clamp)
    elif shared_bf16 is not None:
        x_sh, sw1, sw2 = shared_bf16
        out += _shared_bf16_reference(x_sh, sw1, sw2)
    return out


def _make_masked_routes(bs: int, topk: int, num_experts: int, seed: int, mode: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.empty((bs, topk), dtype=np.int64)
    for t in range(bs):
        idx[t] = rng.choice(num_experts, size=topk, replace=False)
    if mode == "none":
        return idx
    if mode == "all_masked":
        idx.fill(-1)
        return idx
    if mode == "mixed":
        mask = rng.random((bs, topk)) < 0.35
        idx[mask] = -1
        if bs >= 8:
            idx[0, :] = -1
            idx[1, 0] = -1
            if topk >= 2:
                idx[1, 1:] = rng.choice(num_experts, size=topk - 1, replace=False)
                idx[2, :-1] = rng.choice(num_experts, size=topk - 1, replace=False)
                idx[2, -1] = -1
            idx[3, :] = -1
            idx[4, :] = rng.choice(num_experts, size=topk, replace=False)
            idx[5, ::2] = -1
        return idx
    raise ValueError(f"Unknown route mask mode: {mode}")


def _worker(rank: int, world: int, shmem_port: int, gloo_port: int, iters: int):
    import torch_npu
    from deep_ep_experimental.megamoe import SymmBuffer, fp8_fp4_mega_moe, transform_weights_for_mega_moe

    torch_npu.npu.set_device(rank)
    os.environ["DEEPEP_MEGAMOE_BACKEND"] = "urma"
    os.environ["DEEPEP_SHMEM_ENDPOINT"] = f"tcp://127.0.0.1:{shmem_port}"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(gloo_port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    group = dist.group.WORLD
    device = f"npu:{rank}"

    BS, H, I, E, K = 256, 1024, 256, 4 * world, 4
    local_e = E // world
    seed = 20261202

    all_raw = [make_weights(local_e, H, I, seed + r) for r in range(world)]
    raw = all_raw[rank]

    def to_dev_pair(pair, fp8=False):
        data, scale = pair
        if fp8:
            data = torch.from_numpy(fp4_to_fp8(data)).to(device).view(torch.float8_e4m3fn)
        else:
            data = torch.from_numpy(data).to(device)
        return (data, torch.from_numpy(scale).to(device).view(torch.float8_e8m0fnu))

    l1, l2 = transform_weights_for_mega_moe(*tuple(to_dev_pair(p, False) for p in raw))

    def run_scenario(name, *, shared_mode: str, id_dtype: torch.dtype, rank_modes: list[str], prime_unmasked: bool):
        num_shared = 0 if shared_mode == "none" else 1
        buf = SymmBuffer(
            group,
            num_experts=E,
            num_max_tokens_per_rank=BS,
            num_topk=K,
            hidden=H,
            intermediate_hidden=I,
            num_shared_experts=num_shared,
        )
        shared_raw = None
        shared_bf16_np = None
        shared_kwargs = {}
        x_bf16_arg = None

        rng_x = np.random.default_rng(seed + 500 + rank)
        x_np = rng_x.standard_normal((BS, H)).astype(np.float32) * 0.25
        xq, xs = quantize_input(x_np)
        x_deq = dequantize_input(xq, xs)

        if shared_mode == "fp8":
            shared_raw = make_weights(1, H, I, seed + 100000)
            sp = tuple((w[0], sf[0]) for w, sf in tuple(to_dev_pair(p, True) for p in shared_raw))
            sl1, sl2 = transform_weights_for_mega_moe(*sp)
            shared_kwargs = dict(shared_l1_weights=sl1, shared_l2_weights=sl2)
            buf.x[:BS].copy_(torch.from_numpy(xq).view(torch.float8_e4m3fn))
            buf.x_sf[:BS].copy_(torch.from_numpy(xs.view(np.int16)))
        elif shared_mode == "bf16":
            rng_s = np.random.default_rng(seed + 200000)
            sw1_f = rng_s.standard_normal((2 * I, H)).astype(np.float32) * (1.0 / np.sqrt(H))
            sw2_f = rng_s.standard_normal((H, I)).astype(np.float32) * (1.0 / np.sqrt(I))
            sw1_t = _np_bf16(sw1_f).to(device).contiguous()
            sw2_t = _np_bf16(sw2_f).to(device).contiguous()
            shared_bf16_np = (sw1_t.float().cpu().numpy(), sw2_t.float().cpu().numpy())
            sl1, sl2 = transform_weights_for_mega_moe(sw1_t, sw2_t)
            shared_kwargs = dict(shared_l1_weights=sl1, shared_l2_weights=sl2)
            x_bf16_arg = _np_bf16(x_np).to(device).contiguous()
            xq_b, xs_b = quantize_input(x_bf16_arg.float().cpu().numpy())
            x_deq = dequantize_input(xq_b, xs_b)
        else:
            buf.x[:BS].copy_(torch.from_numpy(xq).view(torch.float8_e4m3fn))
            buf.x_sf[:BS].copy_(torch.from_numpy(xs.view(np.int16)))

        rng_w = np.random.default_rng(seed + 900 + rank)
        wts = rng_w.uniform(0.1, 1.0, size=(BS, K)).astype(np.float32)
        wts /= wts.sum(axis=-1, keepdims=True)
        buf.topk_weights[:BS].copy_(torch.from_numpy(wts))
        y = torch.empty((BS, H), dtype=torch.bfloat16, device=device)

        if prime_unmasked:
            unmasked = _make_masked_routes(BS, K, E, seed + 10 + rank, "none")
            buf.topk_idx = torch.from_numpy(unmasked).to(device=device, dtype=id_dtype)
            fp8_fp4_mega_moe(y, l1, l2, buf, x=x_bf16_arg, **shared_kwargs)
            torch_npu.npu.synchronize()

        routes = _make_masked_routes(BS, K, E, seed + 100 + rank, rank_modes[rank])
        buf.topk_idx = torch.from_numpy(routes).to(device=device, dtype=id_dtype)

        t0 = time.time()
        bs_table = [1, 7, 17, 31, 33, 63, 64, 95, 127, 128, 129, 191, 200, 255, BS, 13]
        stats = torch.zeros((local_e,), dtype=torch.int32, device=device)
        last_bs = BS
        for step in range(iters):
            cur_bs = bs_table[(step * 3 + rank * 5) % len(bs_table)]
            xv = x_bf16_arg[:cur_bs] if x_bf16_arg is not None else None
            if step == iters - 1:
                stats.zero_()
                fp8_fp4_mega_moe(
                    y[:cur_bs], l1, l2, buf, x=xv, cumulative_local_expert_recv_stats=stats, **shared_kwargs
                )
                last_bs = cur_bs
            else:
                fp8_fp4_mega_moe(y[:cur_bs], l1, l2, buf, x=xv, **shared_kwargs)
        torch_npu.npu.synchronize()

        got = y[:last_bs].float().cpu().numpy()
        routes_last = routes[:last_bs]
        x_deq_last = x_deq[:last_bs]
        wts_last = wts[:last_bs]
        x_bf16_last = x_bf16_arg[:last_bs] if x_bf16_arg is not None else None
        assert np.isfinite(got).all(), f"[{name}] rank {rank}: non-finite output!"

        all_masked_rows = np.where((routes_last == -1).all(axis=-1))[0]
        if shared_mode == "none" and all_masked_rows.size > 0:
            max_zero_err = float(np.abs(got[all_masked_rows]).max())
            assert max_zero_err == 0.0, f"[{name}] rank {rank}: all-masked S=0 row not zero ({max_zero_err})!"

        shared_bf16_input = (
            (x_bf16_last.float().cpu().numpy(), shared_bf16_np[0], shared_bf16_np[1])
            if shared_mode == "bf16"
            else None
        )
        ref = _cpu_golden_rank(
            x_deq_last, routes_last, wts_last, all_raw, shared_raw=shared_raw, shared_bf16=shared_bf16_input
        )

        metrics = error_metrics(got, ref)
        if float(np.abs(ref).max()) == 0.0:
            assert metrics["max_abs"] == 0.0, f"[{name}] rank {rank}: expected exact 0, got max_abs={metrics['max_abs']}"
            rel_rmse = 0.0
        else:
            rel_rmse = metrics["relative_rmse"]
            assert rel_rmse < 0.02, f"[{name}] rank {rank}: rel_rmse={rel_rmse:.6f} >= 0.02!"

        all_routes = [None] * world
        dist.all_gather_object(all_routes, routes_last)
        expected_counts = np.zeros((local_e,), dtype=np.int32)
        for r_idx in all_routes:
            for le in range(local_e):
                expected_counts[le] += int(np.sum(r_idx == (rank * local_e + le)))
        got_counts = stats.cpu().numpy()
        assert np.array_equal(got_counts, expected_counts), (
            f"[{name}] rank {rank}: expert_tokens mismatch got={got_counts} expected={expected_counts}"
        )

        all_rmse = [None] * world
        dist.all_gather_object(all_rmse, rel_rmse)
        if rank == 0:
            print(
                f"[URMA_VAR_BS EP{world} {name:30s}] iters={iters} | r0_bs={last_bs} | counts=OK | "
                f"{time.time() - t0:.1f}s | max_rel_rmse={max(all_rmse):.6f} | PASS",
                flush=True,
            )

        buf.destroy()

    run_scenario("S0_fp8_int32_mixed_stale", shared_mode="none", id_dtype=torch.int32,
                 rank_modes=["mixed"] * world, prime_unmasked=True)
    run_scenario("S1_fp8_int64_mixed_stale", shared_mode="fp8", id_dtype=torch.int64,
                 rank_modes=["mixed"] * world, prime_unmasked=True)
    run_scenario("S1_bf16_int32_mixed_stale", shared_mode="bf16", id_dtype=torch.int32,
                 rank_modes=["mixed"] * world, prime_unmasked=True)
    run_scenario("S0_rank0_all_masked", shared_mode="none", id_dtype=torch.int32,
                 rank_modes=["all_masked"] + ["mixed"] * (world - 1), prime_unmasked=True)
    run_scenario("S1_rank0_all_masked", shared_mode="fp8", id_dtype=torch.int64,
                 rank_modes=["all_masked"] + ["mixed"] * (world - 1), prime_unmasked=True)
    run_scenario("S0_global_all_masked", shared_mode="none", id_dtype=torch.int32,
                 rank_modes=["all_masked"] * world, prime_unmasked=True)
    run_scenario("S1_global_all_masked", shared_mode="fp8", id_dtype=torch.int32,
                 rank_modes=["all_masked"] * world, prime_unmasked=True)

    dist.destroy_process_group()


def test_urma_variable_bs_stress_ep4():
    if os.environ.get("DEEPEP_RUN_NPU_MASK_TEST") != "1":
        pytest.skip("Set DEEPEP_RUN_NPU_MASK_TEST=1 with >=4 NPUs to run live EP4 URMA variable-BS stress test")
    mp.spawn(_worker, args=(4, 29831, 29832, 200), nprocs=4, join=True)


def test_urma_variable_bs_stress_ep8():
    if os.environ.get("DEEPEP_RUN_NPU_MASK_TEST") != "1":
        pytest.skip("Set DEEPEP_RUN_NPU_MASK_TEST=1 with >=8 NPUs to run live EP8 URMA variable-BS stress test")
    import torch_npu
    if torch_npu.npu.device_count() < 8:
        pytest.skip("Requires 8 NPUs for EP8 URMA variable-BS stress test")
    mp.spawn(_worker, args=(8, 29841, 29842, 200), nprocs=8, join=True)


if __name__ == "__main__":
    ep = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    mp.spawn(_worker, args=(ep, 29851, 29852, iters), nprocs=ep, join=True)


def test_batch_ranges_and_capacity():
    """静态计划覆盖所有批量，且不能超过创建时的容量。"""
    for bs in range(1, 513):
        check_int4_batch(bs, bs)
        with pytest.raises(ValueError, match="capacity"):
            check_int4_batch(bs, bs - 1)
    for invalid in (None, True, 1.0, 0, 513):
        with pytest.raises(ValueError, match="BS"):
            check_int4_batch(invalid, 512)


def test_int4_weight_config(monkeypatch):
    """在分配设备资源前检查整数路径的专家布局。"""
    dist = torch.distributed
    group = Mock(spec=dist.ProcessGroup)
    group.size.return_value = 16
    monkeypatch.setattr(dist, "get_backend", lambda group: "hccl")
    check_int4_config(group, 384, 512, 8, 3840, 1280)
    with pytest.raises(ValueError, match="case3 or case4"):
        check_int4_config(group, 384, 512, 8, 4096, 1280)


def test_integer_buffer_and_mask_contract():
    """整数前向要求屏蔽路由的权重为零，浮点路径仍允许丢弃对应权重。"""
    ids = [[0, -1, -1]]
    check_routing(ids, [[1.0, 0.0, 0.0]], 384, 3, allow_mask=True, zero_mask=True)
    with pytest.raises(ValueError, match="zero weight"):
        check_routing(ids, [[1.0, 0.5, 0.0]], 384, 3, allow_mask=True, zero_mask=True)
    check_routing(ids, [[1.0, 0.5, 0.0]], 384, 3, allow_mask=True)


@pytest.mark.parametrize("validate", [False, True])
def test_int4_single_launch_and_capacity(monkeypatch, validate):
    """同一缓冲区反复跨越分组 GET 边界，预热多个 BS 后按任意顺序捕获。"""
    from contextlib import nullcontext
    from deep_ep_experimental.megamoe import api, backend

    monkeypatch.setenv("DEEPEP_MEGAMOE_VALIDATE_INPUTS", str(int(validate)))
    monkeypatch.delenv("DEEPEP_MEGAMOE_RESOURCE_MODE", raising=False)
    monkeypatch.delenv("DEEPEP_MEGAMOE_URMA_CLOS", raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", Mock())
    group = Mock(spec=dist.ProcessGroup)
    group.size.return_value = 16
    group.rank.return_value = 0
    monkeypatch.setattr(dist, "get_backend", lambda group: "hccl")
    monkeypatch.setattr(dist, "get_world_size", lambda group: 16)
    monkeypatch.setattr(backend, "select_backend", Mock(return_value="urma"))
    monkeypatch.setattr(api, "collective_check", Mock())
    monkeypatch.setattr(api, "check_int4_forward", lambda buf, data, *args: data.size(0))
    monkeypatch.setattr(api, "require_native", Mock())
    monkeypatch.setattr(api, "_MegaRuntime", Mock())
    monkeypatch.setattr(torch, "device", Mock(return_value=torch.device("cpu")))
    npu = Mock()
    npu.stream.side_effect = lambda stream: nullcontext()
    npu.is_current_stream_capturing.return_value = False
    monkeypatch.setattr(api, "npu_api", lambda: npu)
    ext = Mock()
    ext.buffer_size.return_value = 34 << 20
    monkeypatch.setattr(api, "_extension", lambda: ext)
    buf = SymmBuffer(group, 384, 64, 8, 3840, 1280, mma_type="int8xint4")
    try:
        assert buf.x.dtype == torch.int8 and buf.x_sf.shape == (64,)
        assert buf.topk_idx.dtype == torch.int32 and buf.x_sf.dtype == torch.float32
        api.collective_check.reset_mock()
        ext.buffer_size.assert_called_once_with(16, 24, 64, 8, 3840, backend="urma_int4", topk_weights_type=0)
        assert api._MegaRuntime.call_args.args[1] == ext.buffer_size.return_value
        launch = ext.Plan.return_value.forward
        caller = npu.current_stream.return_value
        stream = buf._runtime.stream
        w1, w2 = Mock(), Mock()
        for count, bs in enumerate((1, 59, 60, 64, 8), 1):
            out = torch.empty((bs, 3840), dtype=torch.bfloat16)
            mega_moe((buf.x[:bs], buf.x_sf[:bs]), buf.topk_idx[:bs], buf.topk_weights[:bs], w1, w2, buf, out=out)
            assert launch.call_count == count
            assert launch.call_args.args[0].size(0) == bs
            assert launch.call_args.args[13] is out
            assert launch.call_args.kwargs["int4_weights"][0][0] is w1.params
            assert launch.call_args.kwargs["int4_weights"][0][2] is (w1.fixpipe_scales if bs >= 60 else None)
            assert ext.Plan.call_count == 1
            stream.wait_stream.assert_called_with(caller)
            caller.wait_stream.assert_called_with(stream)
        assert api.collective_check.call_count == (5 if validate else 0)
        npu.is_current_stream_capturing.return_value = True
        stats = torch.zeros(24, dtype=torch.int32)
        for bs in (60, 8):
            output, counters = mega_moe((buf.x[:bs], buf.x_sf[:bs]), buf.topk_idx[:bs], buf.topk_weights[:bs],
                                        w1, w2, buf, cumulative_local_expert_recv_stats=stats)
            assert output.shape == (bs, 3840) and counters is stats
        assert api.collective_check.call_count == (5 if validate else 0)
        with pytest.raises(RuntimeError, match="Warm up"):
            mega_moe((buf.x[:3], buf.x_sf[:3]), buf.topk_idx[:3], buf.topk_weights[:3], w1, w2, buf)
        npu.stream.assert_called_with(caller)
        assert stream.wait_stream.call_count == 5
        assert id(w1) in buf._captured
        npu.is_current_stream_capturing.return_value = False
        launch.side_effect = RuntimeError("launch failed")
        with pytest.raises(RuntimeError, match="launch failed"):
            mega_moe((buf.x, buf.x_sf), buf.topk_idx.long(), buf.topk_weights, w1, w2, buf)
        with pytest.raises(RuntimeError, match="restart"):
            mega_moe((buf.x, buf.x_sf), buf.topk_idx, buf.topk_weights, w1, w2, buf)
    finally:
        buf.destroy()
    assert not buf._captured


def _int4_boundary_worker(rank, port, shmem_port):
    """同一组输入逐步增大 BS，跨越短包、融合分发和三缓冲边界。"""
    import torch_npu
    from dataclasses import replace
    from deep_ep_experimental.megamoe import transform_weights_for_mega_moe
    from deep_ep_experimental.megamoe.validation import INT4_SHAPES

    torch.set_num_threads(1)
    torch_npu.npu.set_device(rank)
    os.environ["DEEPEP_MEGAMOE_BACKEND"] = "urma"
    os.environ["DEEPEP_SHMEM_ENDPOINT"] = f"tcp://127.0.0.1:{shmem_port}"
    dist.init_process_group("hccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=16)
    h, i, local = INT4_SHAPES["case3"]
    capacity = 512

    def projection(n, k, scales):
        # 所有编码为 1，步长为 1，偏移为 128。这样可直接按行求和，独立计算两层的参考值。
        return (
            torch.full((local, n, k // 2), 0x11, dtype=torch.uint8),
            scales[:, None].expand(local, n).contiguous(),
            torch.ones((local, n, k // 64), dtype=torch.uint8),
            torch.full((local, n, k // 64), 128, dtype=torch.uint8),
        )

    def upload(layer):
        return replace(layer, tiles=layer.tiles.npu(), scales=layer.scales.npu(),
                       params=layer.params.npu(), smooth=layer.smooth.npu())

    # 每个专家的第二层系数由全局编号决定，让不同来源和专家得到可区分的参考结果。
    channel = (1 + torch.arange(local * 16) % 13).float() / 2048
    raw1 = projection(2 * i, h, torch.full((local,), 1 / 4096))
    raw2 = projection(h, i, channel.view(16, local)[rank])
    w1, w2 = map(upload, transform_weights_for_mega_moe(raw1, raw2))
    del raw1, raw2
    buf = SymmBuffer(dist.group.WORLD, 384, capacity, 8, h, i, mma_type="int8xint4")
    try:
        row = torch.arange(capacity)
        x = 0.5 + (row % 8).float() / 8
        ids = (row[:, None] * 7 + rank * local + torch.arange(8) * 25) % (16 * local)
        probs = torch.full((capacity, 8), 1 / 8)
        gate = (x * (h / 4096)).bfloat16().float()
        activation = (torch.nn.functional.silu(gate) * gate).bfloat16().float()
        expected = (activation[:, None] * i * channel[ids]).bfloat16().float().mean(1).bfloat16()
        bf16 = x[:, None].expand(capacity, h).contiguous().bfloat16().npu()
        buf.x.fill_(127)
        buf.x_sf.copy_(x / 127)
        buf.topk_idx.copy_(ids)
        buf.topk_weights.copy_(probs)
        stats = torch.zeros(local, dtype=torch.int32, device=buf.x.device)
        batches = (1, 2, 6, 7, 8, 9, 10, 11, 15, 16, 17, 23, 24, 25, 55, 56, 57, 59, 60, 61,
                   79, 80, 81, 223, 224, 225, 255, 256, 257, 383, 384, 385, 447, 448, 449, 512)
        for bs in batches:
            if rank == 0:
                print(f"Checking case3 INT8 and BF16 at BS={bs}", flush=True)
            # BF16 走独立路由，覆盖 INT8 融合分发绕开的扫描分档。
            for x_in in ((buf.x[:bs], buf.x_sf[:bs]), bf16[:bs]):
                stats.zero_()
                output, counts = mega_moe(x_in, buf.topk_idx[:bs], buf.topk_weights[:bs], w1, w2, buf,
                                          cumulative_local_expert_recv_stats=stats)
                ref = expected[:bs, None].expand(bs, h).float()
                actual = output.cpu().float()
                cosine = torch.nn.functional.cosine_similarity(actual.flatten(), ref.flatten(), dim=0)
                snr = 20 * torch.log10(ref.norm() / (actual - ref).norm().clamp_min(1e-12))
                # 各来源的专家编号只相差整卡偏移，汇总后的本卡行数等于单卡按局部编号计数。
                wanted = torch.bincount(ids[:bs].flatten() % local, minlength=local)
                assert torch.equal(counts.cpu(), wanted), (rank, bs, counts, wanted)
                assert cosine > 0.999 and snr > 35, (rank, bs, cosine, snr)
    finally:
        buf.destroy()
        dist.destroy_process_group()


def test_int4_ep16_batch_boundaries():
    if os.environ.get("DEEPEP_RUN_NPU_INT4_TEST") != "1":
        pytest.skip("Set DEEPEP_RUN_NPU_INT4_TEST=1 for the live EP16 INT8/BF16 boundary tests")
    import socket
    import torch_npu

    if torch_npu.npu.device_count() < 16:
        pytest.skip("Requires 16 NPUs")

    with socket.socket() as master, socket.socket() as shmem:
        master.bind(("127.0.0.1", 0))
        shmem.bind(("127.0.0.1", 0))
        ports = master.getsockname()[1], shmem.getsockname()[1]
    mp.spawn(_int4_boundary_worker, args=ports, nprocs=16, join=True)
