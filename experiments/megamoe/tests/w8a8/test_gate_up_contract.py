# Copyright (c) 2026, Lu Lu

"""Public training clamp and framework/native shared saved-state interchange."""

import pytest

torch = pytest.importorskip("torch")
from deep_ep_experimental.megamoe import _gate_up as unified_state, _w8a8_autograd as unified_w8a8  # noqa: E402
from deep_ep_experimental.megamoe.validation import training_clamp  # noqa: E402


@pytest.fixture
def state():
    return unified_state


@pytest.mark.parametrize("value", [True, False, "10", -1, float("inf"), float("nan"), 1e-60, 1e40])
def test_invalid_clamp(value):
    with pytest.raises(ValueError, match="activation_clamp"):
        training_clamp(value)


def test_callback_receives_same_limit_and_is_not_retried(state):
    assert training_clamp(None) == training_clamp(0) == 0
    limit = training_clamp(10.1)
    assert limit == torch.tensor(10.1, dtype=torch.float32).item()
    calls = []

    def provider(x, w1, w2, save, bound):
        calls.append((save, bound))
        raise TypeError("body failed")

    with pytest.raises(TypeError, match="body failed"):
        state.call_shared_forward(provider, None, None, None, True, limit)
    assert calls == [(True, limit)]

    def legacy(x, w1, w2, save):
        return save

    assert state.call_shared_forward(legacy, None, None, None, True, 0.0)
    with pytest.raises(TypeError):
        state.call_shared_forward(legacy, None, None, None, True, limit)


def test_legacy_callback_preserves_module_and_closure_signatures(state):
    stream = object()

    class Provider(torch.nn.Module):
        def forward(self, x, w1, w2, save):
            return save

    def closure(x, w1, w2, save, captured=stream):
        return captured

    def clipped(x, w1, w2, save, limit=4.0):
        return limit

    args = (None, None, None, True)
    assert state.call_shared_forward(Provider(), *args, 0.0) is True
    assert state.call_shared_forward(closure, *args, 0.0) is stream
    with pytest.raises(TypeError, match="clamp limit"):
        state.call_shared_forward(closure, *args, 1.5)
    assert state.call_shared_forward(clipped, *args, 0.0) == 0.0
    assert state.call_shared_forward(clipped, *args, 1.5) == 1.5

    closure.__signature__ = object()  # Uninspectable provider.
    assert state.call_shared_forward(closure, *args, 0.0) is stream


@pytest.mark.parametrize("limit", [0.0, 1.5])
def test_keyword_only_shared_clamp(state, limit):
    stream = object()
    args = (None, None, None, True)

    def optional(x, w1, w2, save, *, limit=10.0):
        return limit

    class Provider(torch.nn.Module):
        def forward(self, x, w1, w2, save, captured=stream, *, activation_clamp):
            return captured, activation_clamp

    assert state.call_shared_forward(optional, *args, limit) == limit
    assert state.call_shared_forward(Provider(), *args, limit) == (stream, limit)


@pytest.mark.parametrize("limit", [0.0, 1.09375, 1.09])
@pytest.mark.parametrize("width", [64, 192, 1792])
def test_shared_packed_layout_and_gradient_mask(state, monkeypatch, limit, width):
    # Fixed scale isolates plane and mask order from NPU exponent selection.
    def quantize(raw):
        return raw.to(torch.float8_e4m3fn), torch.full((2, 3, width // 32), 127, dtype=torch.uint8)

    monkeypatch.setattr(unified_w8a8, "_quantize", quantize)
    x = torch.zeros(3, 256, dtype=torch.bfloat16)
    raw = state.shared_buffer(x, width, "bf16", limit)
    raw.fill_(0.5)
    raw[0, 0, 0:5] = torch.tensor([1.0859375, 1.09375, 1.1015625, -4, 3])
    raw[1, 0, 0:5] = torch.tensor([-1.0859375, -1.09375, -1.1015625, -4, 3])
    raw[1, -1, -1] = 4
    packed = state.pack_external(raw, limit)
    assert packed.shape == state.shared_buffer(x, width, "mxfp8", limit).shape
    assert packed.dtype == torch.uint8
    restored = state.callback_gate_up(packed, 3, limit)
    value = raw.to(torch.float8_e4m3fn).bfloat16()
    if not limit:
        assert torch.equal(restored, value)
        return
    size = width * 3
    masks = packed[2 * size + size // 16 :].reshape(3, -1)
    assert masks[2, -1].item() == 128
    assert masks[2, 0].item() == 16
    assert masks[0, 0].item() == (20 if limit == 1.09375 else 22)
    assert torch.equal(torch.isposinf(restored[0]), raw[0].float() > limit)
    assert torch.equal(torch.isneginf(restored[1]), raw[1].float() < -limit)
    assert torch.equal(torch.isposinf(restored[1]), raw[1].float() > limit)
    # Both sides of the cutoff round to the same E4M3 value. Only original
    # overflows may suppress the derivative; the exact boundary stays active.
    g, u = restored.requires_grad_().unbind()
    # Specify the callback's inclusive derivative explicitly. Some torch builds
    # give clamp zero gradient at equality, even when the value is in range.
    gate = torch.where(g > limit, limit, g)
    up = torch.where(u > limit, limit, torch.where(u < -limit, -limit, u))
    clipped = torch.stack((gate, up))
    assert torch.equal(clipped, torch.stack((g.clamp_max(limit), u.clamp(-limit, limit))))
    clipped.sum().backward()
    assert torch.equal(restored.grad[0].bool(), raw[0].float() <= limit)
    assert torch.equal(restored.grad[1].bool(), raw[1].float().abs() <= limit)
    assert clipped[0, 0, 3] == -4
    assert clipped[0, 0, 0] == clipped[0, 0, 2] == limit
    assert clipped[1, 0, 0] == clipped[1, 0, 2] == -limit


@pytest.mark.parametrize("device", ["cpu", pytest.param("npu", marks=pytest.mark.device)])
def test_shared_callback_unpacks_each_bit_without_shifting_a_single_column(state, device):
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Ascend NPU is required")
    # One 256-column token, 32 bytes per mask plane. A single high bit
    # walks over every possible position. Up low and high never overlap.
    high = torch.tensor([1 << bit for bit in range(8)] * 4, dtype=torch.uint8)
    low, upper = high.roll(1), high.roll(2)
    saved = torch.cat(
        (torch.zeros(512, dtype=torch.uint8), torch.full((16,), 127, dtype=torch.uint8), high, low, upper)
    )
    gate, up = state.callback_gate_up(saved.to(device), 1, 1.0).cpu().view(2, 32, 8)
    expected = torch.eye(8, dtype=torch.bool).repeat(4, 1)
    assert torch.equal(torch.isposinf(gate), expected)
    assert torch.equal(torch.isneginf(up), expected.roll(1, 0))
    assert torch.equal(torch.isposinf(up), expected.roll(2, 0))


@pytest.mark.parametrize("device", ["cpu", pytest.param("npu", marks=pytest.mark.device)])
def test_external_decode_first_normal_scale(state, device):
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Ascend NPU is required")
    data = torch.full((128,), 256.0).to(torch.float8_e4m3fn).view(torch.uint8)
    payload = torch.cat((data, torch.tensor([1, 2, 127, 255], dtype=torch.uint8)))
    result = state.callback_gate_up(payload.to(device), 1, 0.0).cpu().view(4, 32)
    expected = torch.tensor([2.0**-118, 2.0**-117, 256.0]).bfloat16()
    assert torch.equal(result[:3], expected[:, None].expand(3, 32))
    assert torch.isnan(result[3]).all()
