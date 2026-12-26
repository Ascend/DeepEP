"""Cross-check logical CPU weights against the physical tiles and routing contract."""

from dataclasses import replace
import pickle

import pytest

from deep_ep_experimental.megamoe.int4 import IntWeightSpec, prepare_int8_int4_weights
from deep_ep_experimental.megamoe.int4_compute import _decode_groups, expert_forward, quantize_rows, reduce_slots
from deep_ep_experimental.megamoe.int4_reference import forward, liquid_quantize, restore
from deep_ep_experimental.megamoe.int4_runtime import Routes, check_batch


torch = pytest.importorskip("torch")


def test_batch_ranges_and_capacity():
    """核对静态和即时执行模式的批量范围及容量限制。"""
    for bs in range(1, 513):
        check_batch(bs, bs, schedule="static")
        with pytest.raises(ValueError, match="capacity"):
            check_batch(bs, bs - 1, schedule="static")
    for bs in (*range(1, 11), *range(448, 513)):
        check_batch(bs, bs)
        check_batch(bs, 512)
        with pytest.raises(ValueError, match="capacity"):
            check_batch(bs, bs - 1)
    for invalid in (None, True, 1.0, 0, 11, 447, 513):
        with pytest.raises(ValueError, match="BS"):
            check_batch(invalid, 512)


@pytest.mark.parametrize("group_k", [64, 256])
@pytest.mark.parametrize("high_first", [False, True])
def test_liquid_forward(high_first, group_k):
    """比较两种半字节顺序和分组大小下的前向结果与独立参考。"""
    generator = torch.Generator().manual_seed(195)
    x = torch.randn(5, 512, generator=generator).bfloat16()
    x[0].zero_()
    m1 = torch.linspace(0.25, 1.5, 512)
    m2 = torch.linspace(1.25, 0.25, 256)
    w1 = liquid_quantize(torch.randn(2, 512, 512, generator=generator) / 32, group_k=group_k, high_first=high_first)
    w2 = liquid_quantize(torch.randn(2, 512, 256, generator=generator) / 32, group_k=group_k)
    spec = IntWeightSpec.liquid64 if group_k == 64 else IntWeightSpec.liquid256
    order = "high_first" if high_first else "low_first"
    weights = prepare_int8_int4_weights(
        w1,
        w2,
        spec1=spec(2, "in", nibble_order=order),
        spec2=spec(2, "down"),
        smooth1=m1,
        smooth2=m2,
    )
    for raw, layer in ((w1, weights.w1), (w2, weights.w2)):
        for logical, inverse in zip(raw, layer.unpack(), strict=True):
            assert torch.equal(logical, inverse)
    ids = torch.tensor([[0, 1], [1, -1], [-1, -1], [1, 0], [0, 1]])
    probs = torch.randn(5, 2, generator=generator).masked_fill(ids < 0, 0.0)
    expected = forward(x, ids, probs, w1, w2, m1, m2, high_first=(high_first, False))
    q, sx = quantize_rows(x, weights.w1.smooth)
    assert sx[0] == torch.tensor(1e-12) / 127
    slots = torch.zeros(5, 2, 512, dtype=torch.int8)
    scales = torch.zeros(5, 2)
    for e in (0, 1):
        rows, cols = torch.where(ids == e)
        slots[rows, cols], scales[rows, cols] = expert_forward(q[rows], sx[rows], weights, e)
    actual = reduce_slots(slots, scales, probs, round_bf16=True)
    assert torch.equal(actual, expected)
    assert not actual[:1].any() and not actual[2].any() and actual[3:].any()
    routes = Routes.build(ids, 1, 2)
    assert routes.slots.tolist() == [0, 7, 8, 1, 2, 6, 9]
    assert routes.counts.tolist() == [[3, 4]]


def test_liquid64_paired_planes_and_saved_projection():
    """核对 G64 高低半字节的物理布局及权重序列化往返。"""
    raw = liquid_quantize(torch.zeros(1, 512, 256), group_k=64)
    down = liquid_quantize(torch.zeros(1, 256, 256), group_k=64)
    down[0][0, 17, :32] = torch.tensor([0x21] * 16 + [0x43] * 16)
    down[2].fill_(1)
    down[3].fill_(128)
    weights = prepare_int8_int4_weights(
        raw,
        down,
        spec1=IntWeightSpec.liquid64(0, "in"),
        spec2=IntWeightSpec.liquid64(0, "out"),
        smooth1=torch.ones(256),
        smooth2=torch.ones(256),
    )
    assert weights.w2.tiles.shape == (1, 1, 1, 4, 256, 32)
    assert weights.w2.tiles[0, 0, 0, 0, 17].tolist() == [0x31, 0x42] * 16
    legacy = down[0].view(1, 1, 16, 16, 1, 8, 16).permute(0, 1, 4, 5, 2, 3, 6).contiguous()
    saved = pickle.dumps(replace(weights.w2, tiles=legacy))
    restored = pickle.loads(saved)
    assert torch.equal(restored.tiles, weights.w2.tiles)
    assert torch.equal(restored.unpack()[0], down[0])


def test_liquid64_subgroups_and_carry():
    """用不同的分组参数检查每 64 列的解码边界和进位。"""
    raw = liquid_quantize(torch.zeros(1, 512, 256), group_k=64)
    down = liquid_quantize(torch.zeros(1, 256, 256), group_k=64)
    cfg = dict(
        spec1=IntWeightSpec.liquid64(0, "in"),
        spec2=IntWeightSpec.liquid64(0, "out"),
        smooth1=torch.ones(256),
        smooth2=torch.ones(256),
    )
    raw[0].fill_(0xF1)
    raw[2][0, 0] = torch.tensor([1, 2, 3, 4])
    raw[3][0, 0] = torch.tensor([125, 120, 110, 100])
    weights = prepare_int8_int4_weights(raw, down, **cfg)
    decoded = _decode_groups(weights.w1, 0)[0, 0]
    assert torch.equal(decoded, restore(raw, 0)[0])
    assert decoded.view(4, 64)[:, :2].tolist() == [[-2, 12], [-6, 22], [-15, 27], [-24, 32]]
    raw[3][0, 0, 3] = 196
    with pytest.raises(ValueError, match="overflow"):
        prepare_int8_int4_weights(raw, down, **cfg)
    with pytest.raises(ValueError, match="same layer"):
        prepare_int8_int4_weights(raw, down, **{**cfg, "spec2": IntWeightSpec.liquid256(0, "out")})


def test_liquid_carry_and_smooth_checks():
    """校验解码溢出及非法平滑系数的处理。"""
    raw = liquid_quantize(torch.zeros(1, 512, 256))
    down = liquid_quantize(torch.zeros(1, 256, 256))
    cfg = dict(
        spec1=IntWeightSpec.liquid256(0, "in"),
        spec2=IntWeightSpec.liquid256(0, "out"),
        smooth1=torch.ones(256),
        smooth2=torch.ones(256),
    )
    raw[0][0, 0, 0] = 0xEF
    raw[2][0, 0, 0] = 15
    raw[3][0, 0, 0] = 24
    weights = prepare_int8_int4_weights(raw, down, **cfg)
    assert restore(raw, 0)[0, :2].tolist() == [121, 106]
    assert _decode_groups(weights.w1, 0)[0, 0, :2].tolist() == [121, 106]
    raw[3][0, 0, 0] = 31
    with pytest.raises(ValueError, match="overflow"):
        prepare_int8_int4_weights(raw, down, **cfg)
    raw[3][0, 0, 0] = 24
    for bad in (torch.ones(1, 256), torch.zeros(256), torch.full((256,), float("nan"))):
        with pytest.raises(ValueError, match="Smooth"):
            prepare_int8_int4_weights(raw, down, **{**cfg, "smooth2": bad})
    with pytest.raises(ValueError, match="same layer"):
        prepare_int8_int4_weights(raw, down, **{**cfg, "spec2": IntWeightSpec.liquid256(1, "out")})


def test_integer_group_compatibility():
    """检查通用整数组量化权重的解包和最小负数。"""
    packed = torch.full((1, 512, 128), 0x78, dtype=torch.uint8)
    scales = torch.ones(1, 512, 1)
    weights = prepare_int8_int4_weights(
        (packed, scales), (packed[:, :256], scales[:, :256]), spec1=IntWeightSpec(), spec2=IntWeightSpec()
    )
    assert _decode_groups(weights.w1, 0)[0, 0, :2].tolist() == [-8, 7]
    assert torch.equal(weights.w1.unpack()[0], packed)


def test_integer_buffer_and_mask_contract():
    """确认整数模式单独导入，并避免改变原 FP8 路由对屏蔽槽位的处理。"""
    from deep_ep_experimental import megamoe
    from deep_ep_experimental.megamoe import int4
    from deep_ep_experimental.megamoe.int4_reference import check_integer_routing
    from deep_ep_experimental.megamoe.validation import check_routing

    assert megamoe.SymmBuffer is not int4.SymmBuffer
    assert not hasattr(megamoe.SymmBuffer, "prepare")
    ids = [[0, -1, -1]]
    check_integer_routing(ids, [[1.0, 0.0, 0.0]], 384, 3)
    with pytest.raises(ValueError, match="zero weight"):
        check_integer_routing(ids, [[1.0, 0.5, 0.0]], 384, 3)
    check_routing(ids, [[1.0, 0.5, 0.0]], 384, 3, allow_mask=True)
