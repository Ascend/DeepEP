"""Cross-check logical CPU weights against the physical tiles and routing contract."""

from dataclasses import replace
import pickle
import sys
from unittest.mock import Mock

import pytest

from deep_ep_experimental.megamoe.int4 import IntWeightSpec, prepare_int8_int4_weights
from deep_ep_experimental.megamoe.int4_reference import forward, liquid_quantize, restore
from deep_ep_experimental.megamoe.int4_runtime import check_batch, check_config


torch = pytest.importorskip("torch")


def test_batch_ranges_and_capacity():
    """静态计划覆盖所有批量，且不能超过创建时的容量。"""
    for bs in range(1, 513):
        check_batch(bs, bs)
        with pytest.raises(ValueError, match="capacity"):
            check_batch(bs, bs - 1)
    for invalid in (None, True, 1.0, 0, 513):
        with pytest.raises(ValueError, match="BS"):
            check_batch(invalid, 512)


def test_static_schedule(monkeypatch):
    """在分配设备资源前检查调度类型和两层分组大小。"""
    dist = torch.distributed
    group = Mock(spec=dist.ProcessGroup)
    group.size.return_value = 16
    monkeypatch.setattr(dist, "get_backend", lambda group: "hccl")
    spec = (IntWeightSpec.liquid64(0, "in"), IntWeightSpec.liquid64(0, "out"))
    args = (group, 384, 512, 8, 3840, 1280)
    check_config(*args, spec, "static")
    for schedule in ("eager", "grouped", "urma"):
        with pytest.raises(ValueError, match="static"):
            check_config(*args, spec, schedule)
    with pytest.raises(ValueError, match="LiquidQuant"):
        check_config(*args, (IntWeightSpec(), IntWeightSpec()), "static")


def test_fixpipe_plan_and_window(monkeypatch):
    """跨过分组 GET 门槛时才切换报文，按最大容量给每条路由多留一个 FP32 权重。"""
    from deep_ep import _native
    from deep_ep_experimental.megamoe.int4_urma import UrmaPlan, symmetric_bytes

    monkeypatch.delenv("DEEPEP_MEGAMOE_RESOURCE_MODE", raising=False)
    monkeypatch.setattr(_native, "require_native", Mock(return_value=Mock()))
    buf = Mock(num_experts=384, hidden=3840, num_max_tokens_per_rank=512, ep16_fixpipe="joint")
    buf._runtime.kernels.lib.liquid_standalone_slots.return_value = 128
    buf.quant_spec = (IntWeightSpec.liquid64(0, "in"), IntWeightSpec.liquid64(0, "out"))
    assert UrmaPlan(buf, 59).fixpipe == "0"
    assert UrmaPlan(buf, 60).fixpipe == "joint"
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "elastic")
    assert UrmaPlan(buf, 60).fixpipe == "0"

    for capacity in range(60, 513):
        slots = capacity * 8
        dispatch = 16 * slots * (3840 + 8)
        returns = slots * (3840 + 4)
        assert symmetric_bytes(capacity, 3840, 384, route_weights=True) >= 4096 + 16 * 384 * 4 + dispatch + returns


def test_fixpipe_scales_rebuilt_after_loading(monkeypatch):
    """同一层反复调用只转换一次，重新加载后根据当前列比例重新转换。"""
    from deep_ep_experimental.megamoe.int4_weights import Int4Projection

    convert = Mock(side_effect=lambda scales: scales.to(torch.int64))
    monkeypatch.setitem(sys.modules, "torch_npu", Mock(npu_trans_quant_param=convert))
    scales = torch.arange(256, dtype=torch.float32).reshape(1, 1, 256)
    layer = Int4Projection(torch.empty(0), scales, None, IntWeightSpec.liquid64(0, "out"), False)
    packed = layer.fixpipe_scales
    assert torch.equal(packed, scales.flatten().long())
    assert layer.fixpipe_scales is packed
    assert convert.call_count == 1
    restored = pickle.loads(pickle.dumps(layer))
    assert torch.equal(restored.fixpipe_scales, layer.fixpipe_scales)
    assert convert.call_count == 2


def _quantize_rows(values):
    """用 CPU 独立计算每行的整数编码和比例。"""
    scales = values.float().abs().amax(dim=-1).clamp_min(1e-12) / 127
    return torch.round(values.float() / scales[:, None]).clamp(-127, 127).to(torch.int8), scales


def _decode_groups(weight, expert):
    """Expand one expert from its physical tiles to [groups,N,256]."""
    tiles = weight.tiles[expert]
    nb, groups = tiles.shape[:2]
    if weight.tiles.ndim == 6:
        pairs = tiles.permute(1, 0, 3, 2, 4)
        codes = torch.cat((pairs & 15, pairs >> 4), dim=-1).reshape(groups, nb * 256, 256)
    else:
        pairs = tiles.permute(1, 0, 3, 4, 2, 5).reshape(groups, nb * 256, 128)
        codes = torch.stack((pairs & 15, pairs >> 4), dim=-1).reshape(groups, nb * 256, 256)
    if weight.params is not None:
        # K256 tiles contain four consecutive K64 parameter rows per output channel.
        group_k = weight.spec.group_k
        codes = codes.view(groups, nb * 256, 256 // group_k, group_k)
        params = weight.params[expert].reshape(nb, groups, 256 // group_k, 256, 2)
        params = params.permute(1, 0, 3, 2, 4).reshape(groups, nb * 256, 256 // group_k, 1, 2)
        step, offset = params.unbind(-1)
        # Preparation checked every code against the byte carry bound.
        return ((codes * step + offset) ^ 128).view(torch.int8).flatten(2)
    if weight.spec.encoding == "signed_group":
        codes = (codes ^ 8).to(torch.int8) - 8
    else:
        codes = codes.to(torch.int8)
    if weight.zeros is not None:
        zeros = weight.zeros[expert].transpose(0, 1).reshape(groups, nb * 256, 1)
        codes = codes - zeros.to(torch.int8)
    return codes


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
    q, sx = _quantize_rows(x.float() * weights.w1.smooth)
    assert sx[0] == torch.tensor(1e-12) / 127
    slots = torch.zeros(5, 2, 512, dtype=torch.int8)
    scales = torch.zeros(5, 2)
    for e in (0, 1):
        rows, cols = torch.where(ids == e)
        gate, up = _project(q[rows], sx[rows], weights.w1, e).float().chunk(2, -1)
        activation = (gate * torch.sigmoid(gate) * up).bfloat16()
        qa, sa = _quantize_rows(activation.float() * weights.w2.smooth)
        slots[rows, cols], scales[rows, cols] = _quantize_rows(_project(qa, sa, weights.w2, e))
    restored = (slots.float() * scales[..., None]).bfloat16()
    actual = (restored.float() * probs[..., None]).sum(dim=1).bfloat16()
    assert torch.equal(actual, expected)
    assert not actual[:1].any() and not actual[2].any() and actual[3:].any()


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


@pytest.mark.parametrize("setting, expected", [(None, "joint"), ("0", "0"), ("1", "1"), ("joint", "joint")])
def test_fixpipe_buffer_default_and_overrides(monkeypatch, setting, expected):
    """用实际缓冲区入口验证默认联合模式和显式回退，设备分配在 CPU 上模拟。"""
    from deep_ep_experimental.megamoe import int4

    if setting is None:
        monkeypatch.delenv("DEEPEP_EP16_FIXPIPE", raising=False)
    else:
        monkeypatch.setenv("DEEPEP_EP16_FIXPIPE", setting)
    group = Mock(spec=torch.distributed.ProcessGroup)
    group.size.return_value = 16
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "hccl")
    monkeypatch.setattr(int4, "collective_check", Mock())
    monkeypatch.setattr(int4, "npu_api", Mock())
    monkeypatch.setattr(int4, "_MegaRuntime", Mock())
    monkeypatch.setattr(int4, "UrmaKernels", Mock())
    monkeypatch.setattr(torch, "device", Mock(return_value=torch.device("cpu")))
    spec = (IntWeightSpec.liquid64(0, "in"), IntWeightSpec.liquid64(0, "out"))
    buf = int4.SymmBuffer(group, 384, 512, 8, 3840, 1280, quant_spec=spec)
    assert buf.ep16_fixpipe == expected
    assert expected in int4.collective_check.call_args_list[0].args[3]
    assert int4._MegaRuntime.call_args.args[1] == int4.symmetric_bytes(512, 3840, 384, expected == "joint")
