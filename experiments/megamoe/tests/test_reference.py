# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

import pickle
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from deep_ep_experimental.megamoe import transform_weights_for_mega_moe
from deep_ep_experimental.megamoe.reference import (
    int4_forward,
    liquid_quantize,
    restore,
    FP4,
    FP8_POSITIVE,
    bf16,
    dequantize_input,
    error_metrics,
    expert_forward,
    fp8_decode,
    fp8_encode,
    local_reference,
    quantize,
    quantize_input,
    unpack_weight,
)


try:
    import torch
except ImportError:
    torch = None

requires_torch = pytest.mark.skipif(torch is None, reason="INT4 reference tests require torch")


def test_all_fp8_finite_codes_roundtrip():
    codes = np.concatenate((np.arange(127), np.arange(128, 255))).astype(np.uint8)
    np.testing.assert_array_equal(fp8_encode(fp8_decode(codes)), codes)


def test_fp8_nearest_even_and_saturation():
    mid = (FP8_POSITIVE[:-1] + FP8_POSITIVE[1:]) / 2
    expected = np.arange(126)
    expected += expected % 2
    np.testing.assert_array_equal(fp8_encode(mid), expected)
    np.testing.assert_array_equal(fp8_encode([1000, -1000]), [126, 254])
    with pytest.raises(ValueError):
        fp8_decode(np.array([127], np.uint8))


def test_quant_block_scale_and_zero():
    x = np.full((2, 64), 0.5, dtype=np.float32)
    x[:, 32:] = 4.0
    codes, scale = quantize_input(x)
    np.testing.assert_array_equal(scale, [[118, 121], [118, 121]])
    np.testing.assert_array_equal(dequantize_input(codes, scale), x)
    codes, scale = quantize_input(np.zeros((1, 32), np.float32))
    assert not codes.any()
    assert not scale.any()


def test_fp4_nibble_and_scale_order():
    packed = np.tile(np.arange(16, dtype=np.uint8) | (np.arange(16, dtype=np.uint8)[::-1] << 4), 2).reshape(1, 1, 32)
    scales = np.array([[[[127, 128]]]], dtype=np.uint8)
    result = unpack_weight((packed, scales))[0, 0]
    np.testing.assert_array_equal(result[:32:2], FP4)
    np.testing.assert_array_equal(result[1:32:2], FP4[::-1])
    np.testing.assert_array_equal(result[32:], result[:32] * 2)


def test_local_moe_decomposition_and_empty_expert():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(3, 32)).astype(np.float32) * 0.1
    w1 = rng.normal(size=(4, 64, 32)).astype(np.float32) * 0.1
    w2 = rng.normal(size=(4, 32, 32)).astype(np.float32) * 0.1
    ids = np.array([[0, 2], [2, 0], [0, 0]])
    weights = np.array([[0.2, 0.8], [0.7, 0.3], [0.5, 0.5]], np.float32)
    full = local_reference(x, ids, weights, w1, w2, 0)
    split = local_reference(x, ids, weights, w1[:2], w2[:2], 0)
    split += local_reference(x, ids, weights, w1[2:], w2[2:], 2)
    np.testing.assert_allclose(full, split, atol=1e-8)
    expected = expert_forward(x[2:3], w1[0], w2[0])
    np.testing.assert_allclose(full[2:3], expected)
    assert error_metrics(full, full)["relative_rmse"] == 0
    assert error_metrics(np.full_like(full, np.nan), full)["finite"] is False


def test_bf16_ties_to_even():
    values = np.array([0x3F808000, 0x3F818000], np.uint32).view(np.float32)
    np.testing.assert_array_equal(bf16(values).view(np.uint32), [0x3F800000, 0x3F820000])


def test_route_weight_does_not_commute_with_fp8_quantization():
    # 隔离量化与乘权重的顺序；不是对 NVIDIA kernel 的逐位模拟。
    rng = np.random.default_rng(31)
    activated = rng.normal(size=(8, 64)).astype(np.float32)
    w2 = rng.normal(size=(32, 64)).astype(np.float32)
    weight = np.array([0.1, -0.37, 0.8, 0.003, 0.19, 0, 0.47, 1], np.float32)[:, None]
    current = bf16(dequantize_input(*quantize_input(activated)) @ w2.T) * weight
    before_quant = bf16(dequantize_input(*quantize_input(activated * weight)) @ w2.T)
    assert error_metrics(current, before_quant)["relative_rmse"] > 1e-3
    np.testing.assert_array_equal(current[5], 0)


@pytest.mark.parametrize("routing", ["balanced", "random", "skewed"])
def test_benchmark_routing_stress_patterns(routing):
    from deep_ep_experimental.megamoe.benchmark import inputs, load_config
    from deep_ep_experimental.megamoe.validation import check_routing

    config = load_config("smoke")
    first = inputs(config, 0, 96, routing, world=2)
    repeat = inputs(config, 0, 96, routing, world=2)
    for a, b in zip(first, repeat):
        np.testing.assert_array_equal(a, b)
    _, indices, weights = first
    check_routing(indices.tolist(), weights.tolist(), 8, 2)
    if routing == "skewed":
        assert set(indices.ravel()) == {0, 1}
    if routing == "random":
        assert (weights < 0).any()


@pytest.mark.parametrize("world", [1, 8, 32, 64, 128])
@pytest.mark.parametrize("bs", [1, 17, 96, 4096])
def test_balanced_routes_match_legacy_rank_first_order(world, bs):
    from deep_ep_experimental.megamoe.benchmark import inputs

    # Small H keeps this a routing test; EP/E/top-k/BS match the real experiment.
    experts, topk = 384, 6
    local = experts // world
    config = dict(seed=13, model=dict(hidden=32, num_experts=experts, num_topk=topk))
    all_ids = []
    for rank in range(world):
        _, ids, _ = inputs(config, rank, bs, world=world)
        assert ids.dtype == np.int32 and ids.shape == (bs, topk)
        assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
        # Every source spreads routes evenly across destination ranks.
        peer_counts = np.bincount((ids // local).ravel(), minlength=world)
        assert peer_counts.max() - peer_counts.min() <= 1
        if world == 64 and bs == 96:
            np.testing.assert_array_equal(peer_counts, np.full(world, 9))
            # Expert 0 has work from every source: AIV0/AIV1 pairs get 2/1 rows.
            assert np.count_nonzero(ids == 0) == (2 if rank % 2 == 0 else 1)
        all_ids.append(ids)
    actual = np.concatenate(all_ids)
    # Enumerate the old global route stream, then split it into per-source tokens.
    # This also detects accidentally restarting the local-expert cursor at each source.
    cycle = [rank * local + expert for expert in range(local) for rank in range(world)]
    expected = np.resize(np.array(cycle, dtype=np.int32), actual.size).reshape(actual.shape)
    np.testing.assert_array_equal(actual, expected)
    counts = np.bincount(actual.ravel(), minlength=experts)
    assert counts.max() - counts.min() <= 1
    if actual.size % experts == 0:
        np.testing.assert_array_equal(counts, np.full(experts, actual.size // experts))
    if world == 64 and bs in (96, 4096):
        np.testing.assert_array_equal(counts, np.full(experts, bs))


@pytest.mark.parametrize("routing", ["balanced", "random", "skewed"])
def test_routing_update_preserves_input_and_route_weight_rng(routing):
    from deep_ep_experimental.megamoe.benchmark import inputs

    rank, bs, topk, experts = 3, 17, 6, 384
    config = dict(seed=13, model=dict(hidden=32, num_experts=experts, num_topk=topk))
    rng = np.random.default_rng(config["seed"] + rank * 1009 + bs)
    expected_x = bf16(rng.normal(0, 0.2, (bs, 32)).astype(np.float32))
    if routing == "random":
        expected_ids = np.array([rng.choice(experts, topk, replace=False) for _ in range(bs)])
    elif routing == "skewed":
        expected_ids = np.tile(np.arange(topk), (bs, 1))
    weights = rng.random((bs, topk), dtype=np.float32)
    if routing == "random":
        weights = 2 * weights - 1
    weights /= np.abs(weights).sum(axis=1, keepdims=True)
    x, ids, actual_weights = inputs(config, rank, bs, routing, world=64)
    np.testing.assert_array_equal(x, expected_x)
    np.testing.assert_array_equal(actual_weights, weights)
    if routing != "balanced":
        np.testing.assert_array_equal(ids, expected_ids)


@pytest.mark.parametrize("world,rank", [(0, 0), (7, 0), (64, -1), (64, 64)])
def test_balanced_routes_require_valid_ep_and_rank(world, rank):
    from deep_ep_experimental.megamoe.benchmark import inputs

    config = dict(seed=13, model=dict(hidden=32, num_experts=384, num_topk=6))
    with pytest.raises(ValueError):
        inputs(config, rank, 96, world=world)


def test_early_weight_clamp_order_and_zero_negative_routes():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(4, 64)).astype(np.float32)
    w1 = rng.normal(size=(128, 64)).astype(np.float32)
    w2 = rng.normal(size=(64, 64)).astype(np.float32)
    weights = np.array([0, -0.37, 0.21, 1], np.float32)
    gate, up = np.split(bf16(x @ w1.T), 2, axis=-1)
    gate, up = np.minimum(gate, 0.25), np.clip(up, -0.25, 0.25)
    activated = bf16((gate / (1 + np.exp(np.clip(-gate, -80, 80))) * up) * weights[:, None])
    expected = bf16(dequantize_input(*quantize_input(activated)) @ w2.T)
    early = expert_forward(x, w1, w2, 0.25, weights)
    np.testing.assert_array_equal(early, expected)
    np.testing.assert_array_equal(early[0], 0)
    late = expert_forward(x, w1, w2, 0.25) * weights[:, None]
    assert error_metrics(early, late)["relative_rmse"] > 1e-3


@requires_torch
def test_fixpipe_scales_rebuilt_after_loading(monkeypatch):
    """同一层反复调用只转换一次，重新加载后根据当前列比例重新转换。"""
    from deep_ep_experimental.megamoe.weights import Int4Projection

    convert = Mock(side_effect=lambda scales: scales.to(torch.int64))
    monkeypatch.setitem(sys.modules, "torch_npu", Mock(npu_trans_quant_param=convert))
    scales = torch.arange(256, dtype=torch.float32).reshape(1, 1, 256)
    layer = Int4Projection(torch.empty(0), scales, False, torch.empty(0), torch.ones(256), "test")
    packed = layer.fixpipe_scales
    assert torch.equal(packed, scales.flatten().long())
    assert layer.fixpipe_scales is packed
    assert convert.call_count == 1
    restored = pickle.loads(pickle.dumps(layer))
    assert torch.equal(restored.fixpipe_scales, layer.fixpipe_scales)
    assert convert.call_count == 2


def _quantize_rows(values):
    codes, scales = quantize(values.float())
    return codes.to(torch.int8), scales.squeeze(-1)


def _decode_groups(weight, expert):
    """Expand one expert from its physical tiles to [groups,N,256]."""
    tiles = weight.tiles[expert]
    nb, groups = tiles.shape[:2]
    pairs = tiles.permute(1, 0, 3, 2, 4)
    codes = torch.cat((pairs & 15, pairs >> 4), dim=-1).reshape(groups, nb * 256, 4, 64)
    params = weight.params[expert].reshape(nb, groups, 4, 256, 2)
    params = params.permute(1, 0, 3, 2, 4).reshape(groups, nb * 256, 4, 1, 2)
    step, offset = params.unbind(-1)
    return ((codes * step + offset) ^ 128).view(torch.int8).flatten(2)


def _project(q, scales, weight, expert):
    """直接读取打包后的物理排列，检查矩阵乘前后的通道顺序。"""
    codes = _decode_groups(weight, expert)
    groups, columns, _ = codes.shape
    matrix = codes.transpose(0, 1).reshape(columns, groups * 256)
    dot = q.int() @ matrix.int().T
    result = (dot.float() * scales[:, None] * weight.scales[expert].flatten()).bfloat16()
    if weight.gate_up:
        return result.reshape(len(q), -1, 2, 128).transpose(1, 2).reshape(len(q), columns)
    return result


@requires_torch
def test_liquid_forward():
    """从公开转换入口读取 G64 设备布局，和独立 CPU 参考前向对照。"""
    generator = torch.Generator().manual_seed(195)
    x = torch.randn(5, 512, generator=generator).bfloat16()
    x[0].zero_()
    m1 = torch.linspace(0.25, 1.5, 512)
    m2 = torch.linspace(1.25, 0.25, 256)
    w1 = liquid_quantize(torch.randn(2, 512, 512, generator=generator) / 32)
    w2 = liquid_quantize(torch.randn(2, 512, 256, generator=generator) / 32)
    first, second = transform_weights_for_mega_moe(w1, w2, smooth1=m1, smooth2=m2)
    for raw, layer in ((w1, first), (w2, second)):
        for logical, inverse in zip(raw, layer.unpack(), strict=True):
            assert torch.equal(logical, inverse)
    ids = torch.tensor([[0, 1], [1, -1], [-1, -1], [1, 0], [0, 1]])
    probs = torch.randn(5, 2, generator=generator).masked_fill(ids < 0, 0.0)
    expected = int4_forward(x, ids, probs, w1, w2, m1, m2)
    q, sx = _quantize_rows(x.float() * first.smooth)
    assert sx[0] == torch.tensor(1e-12) / 127
    slots = torch.zeros(5, 2, 512, dtype=torch.int8)
    scales = torch.zeros(5, 2)
    for e in (0, 1):
        rows, cols = torch.where(ids == e)
        gate, up = _project(q[rows], sx[rows], first, e).float().chunk(2, -1)
        activation = (gate * torch.sigmoid(gate) * up).bfloat16()
        qa, sa = _quantize_rows(activation.float() * second.smooth)
        slots[rows, cols], scales[rows, cols] = _quantize_rows(_project(qa, sa, second, e))
    restored = (slots.float() * scales[..., None]).bfloat16()
    actual = (restored.float() * probs[..., None]).sum(dim=1).bfloat16()
    assert torch.equal(actual, expected)
    assert not actual[:1].any() and not actual[2].any() and actual[3:].any()


@requires_torch
def test_liquid64_paired_planes_and_saved_projection():
    """核对 G64 高低半字节的物理布局及权重序列化往返。"""
    raw = liquid_quantize(torch.zeros(1, 512, 256))
    down = liquid_quantize(torch.zeros(1, 256, 256))
    down[0][0, 17, :32] = torch.tensor([0x21] * 16 + [0x43] * 16)
    down[2].fill_(1)
    down[3].fill_(128)
    _, second = transform_weights_for_mega_moe(raw, down)
    assert second.tiles.shape == (1, 1, 1, 4, 256, 32)
    assert second.tiles[0, 0, 0, 0, 17].tolist() == [0x31, 0x42] * 16
    restored = pickle.loads(pickle.dumps(second))
    assert torch.equal(restored.tiles, second.tiles)
    assert torch.equal(restored.unpack()[0], down[0])


@requires_torch
def test_liquid64_subgroups_and_carry():
    """用不同的分组参数检查每 64 列的解码边界和进位。"""
    raw = liquid_quantize(torch.zeros(1, 512, 256))
    down = liquid_quantize(torch.zeros(1, 256, 256))
    cfg = dict(smooth1=torch.ones(256), smooth2=torch.ones(256))
    raw[0].fill_(0xF1)
    raw[2][0, 0] = torch.tensor([1, 2, 3, 4])
    raw[3][0, 0] = torch.tensor([125, 120, 110, 100])
    first, _ = transform_weights_for_mega_moe(raw, down, **cfg)
    decoded = _decode_groups(first, 0)[0, 0]
    assert torch.equal(decoded, restore(raw, 0)[0])
    assert decoded.view(4, 64)[:, :2].tolist() == [[-2, 12], [-6, 22], [-15, 27], [-24, 32]]
    raw[3][0, 0, 3] = 196
    with pytest.raises(ValueError, match="overflow"):
        transform_weights_for_mega_moe(raw, down, **cfg)


@requires_torch
def test_liquid_carry_and_smooth_checks():
    """校验解码溢出及非法平滑系数的处理。"""
    raw = liquid_quantize(torch.zeros(1, 512, 256))
    down = liquid_quantize(torch.zeros(1, 256, 256))
    cfg = dict(smooth1=torch.ones(256), smooth2=torch.ones(256))
    raw[0][0, 0, 0] = 0xEF
    raw[2][0, 0, 0] = 15
    raw[3][0, 0, 0] = 24
    first, _ = transform_weights_for_mega_moe(raw, down, **cfg)
    assert restore(raw, 0)[0, :2].tolist() == [121, 106]
    assert _decode_groups(first, 0)[0, 0, :2].tolist() == [121, 106]
    raw[3][0, 0, 0] = 31
    with pytest.raises(ValueError, match="overflow"):
        transform_weights_for_mega_moe(raw, down, **cfg)
    raw[3][0, 0, 0] = 24
    for bad in (torch.ones(1, 256), torch.zeros(256), torch.full((256,), float("nan"))):
        with pytest.raises(ValueError, match="Smooth"):
            transform_weights_for_mega_moe(raw, down, **{**cfg, "smooth2": bad})


@requires_torch
def test_g64_golden_layout():
    """Golden 的组内交错数据直接分块，避免将已配对的半字节再交换一次。"""
    import deep_ep_experimental.megamoe as api

    assert not hasattr(api, "IntWeightSpec")
    generator = torch.Generator().manual_seed(79)

    def layer(n, k):
        values = torch.randint(16, (2, n, k), generator=generator, dtype=torch.uint8)
        packed = values[..., ::2] | (values[..., 1::2] << 4)
        planes = values.reshape(2, n, k // 64, 64).transpose(1, 2)
        fused = (planes[..., :32] | (planes[..., 32:] << 4)).contiguous().view(torch.int8)
        step = torch.randint(1, 5, (2, n, k // 64), generator=generator, dtype=torch.uint8)
        offset = 128 - 8 * step
        scales = torch.rand(2, n, generator=generator) + 1
        golden = SimpleNamespace(
            fused_weight=fused.reshape(2, n, k // 2), channel_scale=scales,
            group_scale=step.transpose(1, 2).contiguous(), group_bias=offset.transpose(1, 2).contiguous(),
            input_smooth_scale=None,
        )
        return (packed, scales, step, offset), golden

    raw1, pack1 = layer(1024, 768)
    raw2, pack2 = layer(768, 512)
    layers = transform_weights_for_mega_moe(pack1, pack2)
    for raw, layer in zip((raw1, raw2), layers, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(raw, layer.unpack(), strict=True))
        assert torch.all(layer.smooth == 1)


@requires_torch
def test_g64_rejects_other_groups_and_mixed_formats():
    raw = liquid_quantize(torch.zeros(1, 512, 256))
    down = liquid_quantize(torch.zeros(1, 256, 256))
    with pytest.raises(ValueError, match="G64"):
        transform_weights_for_mega_moe(
            raw, (down[0], down[1], down[2][..., :1].contiguous(), down[3][..., :1].contiguous())
        )
    with pytest.raises(ValueError, match="G64"):
        transform_weights_for_mega_moe(raw, down[:2])


@requires_torch
def test_int4_metadata_and_eager_preflight():
    from deep_ep_experimental.megamoe.validation import check_int4_forward

    buf = SimpleNamespace(_device=torch.device("cpu"), num_max_tokens_per_rank=1, num_experts=16,
                          hidden=256, intermediate_hidden=256)
    w1, w2 = transform_weights_for_mega_moe(
        liquid_quantize(torch.zeros(1, 512, 256)), liquid_quantize(torch.zeros(1, 256, 256))
    )
    x = torch.zeros((1, 256), dtype=torch.int8)
    probs = torch.ones((1, 8))
    ids = torch.arange(8).reshape(1, 8)
    out = torch.empty_like(x, dtype=torch.bfloat16)
    args = (buf, x, torch.ones(1), ids, probs, w1, w2, out, None, None)
    assert check_int4_forward(*args, preflight=True) == 1
    x[0, 0] = -128
    with pytest.raises(ValueError, match="INT8"):
        check_int4_forward(*args, preflight=True)
    x.zero_()
    ids[0, 0] = -1
    with pytest.raises(ValueError, match="zero weight"):
        check_int4_forward(*args, preflight=True)
    probs[0, 0] = 0
    probs.requires_grad_()
    with pytest.raises(ValueError, match="inference-only"):
        check_int4_forward(*args, preflight=False)
