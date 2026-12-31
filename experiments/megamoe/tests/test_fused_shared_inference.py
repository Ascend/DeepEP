# Copyright (c) 2026, Lu Lu

"""Full-wheel W8A8 inference, with CPU tensors and a stand-in for the device launch."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
from deep_ep_experimental import megamoe  # noqa: E402
from deep_ep_experimental.megamoe import api, _w8a8_autograd as _w8a8, _w8a8 as w8a8_api  # noqa: E402


def _pair(s, n, k):
    return (torch.empty(s, n, k, dtype=torch.float8_e4m3fn), torch.empty(s, n, k // 64, 2, dtype=torch.float8_e8m0fnu))


def _shared(s, h, f, legacy=False):
    # Give each expert and each Gate/Up half a distinct tag.
    gate_up = torch.arange(2 * s, dtype=torch.bfloat16).reshape(s, 2, 1, 1).expand(-1, -1, f, h)
    down = torch.arange(s, dtype=torch.bfloat16).reshape(s, 1, 1).expand(-1, h, f)
    return tuple((w.mT if legacy else w).contiguous() for w in (gate_up.flatten(1, 2), down))


@pytest.fixture
def inference(monkeypatch):
    if not hasattr(torch, "float8_e8m0fnu"):
        monkeypatch.setattr(torch, "float8_e8m0fnu", torch.uint8, raising=False)
    cpu = torch.device("cpu")
    stream = SimpleNamespace(wait_stream=lambda other: None)
    npu = SimpleNamespace(
        current_device=lambda: 0, current_stream=lambda device: stream, stream=lambda s: nullcontext()
    )
    runtime = SimpleNamespace(
        device=0,
        stream=stream,
        native=SimpleNamespace(capacity=2 << 20),
        ensure_alive=lambda: None,
        closed=False,
        close=lambda: setattr(runtime, "closed", True),
    )
    counts = torch.tensor([2, 4], dtype=torch.int32)

    def launch(*args, **kwargs):
        out = args[13] if args[13] is not None else torch.empty_like(x)
        out.fill_(3)
        if kwargs.get("shared_out") is not None:
            kwargs["shared_out"].fill_(7)
        return out, counts

    def quantize(matrix):
        # Preserve the tags as bytes to verify the exact layout reaching the native ABI.
        return matrix.to(torch.uint8).view(torch.float8_e4m3fn), torch.full(
            (matrix.shape[0], matrix.shape[1] // 64, 2), 127, dtype=torch.uint8
        ).view(torch.float8_e8m0fnu)

    plan = SimpleNamespace(forward=Mock(side_effect=launch))
    ext = SimpleNamespace(
        build_mode="full",
        buffer_size=lambda *args: runtime.native.capacity,
        training_udma_qps=lambda: 32,
        ffts_config=lambda: 123,
        Plan=Mock(return_value=plan),
    )
    monkeypatch.setattr(api, "build_mode", lambda: "full")
    monkeypatch.setattr(api, "_extension", lambda: ext)
    monkeypatch.setattr(api, "_MegaRuntime", lambda *a, **kw: runtime)
    monkeypatch.setattr(api, "require_native", lambda _: SimpleNamespace(megamoe_workspace_address=lambda _: 4096))
    monkeypatch.setattr(api, "npu_api", lambda: npu)
    monkeypatch.setattr(w8a8_api, "_extension", lambda: ext)
    monkeypatch.setattr(w8a8_api, "npu_api", lambda: npu)
    recorded = []
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: recorded.append((t, s)))
    monkeypatch.setattr(_w8a8, "_quantize", Mock(side_effect=quantize))
    group = megamoe.StoreGroup(None, 0, 2, prefix="shared-inference")
    group.all_gather = lambda value, stage: [value, value]
    buffers = []

    def create(s, precision="bf16"):
        with monkeypatch.context() as patch:
            patch.setattr(torch, "device", lambda name: cpu)
            b = megamoe.SymmBuffer(
                group,
                4,
                3,
                2,
                1024,
                256,
                num_shared_experts=s,
                mma_type="fp8xfp8",
                shared_precision=precision,
                forward_dispatch="udma",
                forward_combine="udma",
            )
        buffers.append(b)
        assert type(b) is w8a8_api.W8A8Buffer and b._training_api is None
        return b

    x = torch.ones(3, 1024, dtype=torch.bfloat16)
    yield SimpleNamespace(
        create=create,
        x=x,
        y=torch.empty_like(x),
        weights=(_pair(2, 512, 1024), _pair(2, 1024, 256)),
        forward=plan.forward,
        ctor=ext.Plan,
        counts=counts,
        quantize=_w8a8._quantize,
        recorded=recorded,
        caller=stream,
    )
    for b in buffers:
        b.destroy()


@pytest.mark.parametrize("s,precision", [(0, "bf16"), (1, "bf16"), (1, "mxfp8"), (2, "bf16"), (2, "mxfp8")])
def test_merged_inference_preserves_forward_abi(inference, s, precision):
    t = inference
    b = t.create(s, precision)
    sw1, sw2 = _shared(s, 1024, 256 if s == 1 else 64) if s else (None, None)
    y, counts = megamoe.mega_moe(
        t.x,
        b.topk_idx,
        b.topk_weights,
        *t.weights,
        b,
        out=t.y,
        shared_l1_weights=sw1,
        shared_l2_weights=sw2,
        activation_clamp=10,
    )
    assert y is t.y and counts is t.counts
    assert t.ctor.call_args.args[7] == int(bool(s)) and b.num_shared_experts == s
    args = t.forward.call_args.args
    kwargs = t.forward.call_args.kwargs
    assert len(args) == 16 and args[11:13] == (None, None)
    assert args[13] is y and args[14:16] == (False, 10.0) and kwargs["udma_stages"] == 3
    assert len(kwargs["shared_mx"]) == (4 if precision == "mxfp8" else 0)
    assert "shared_x" not in kwargs and "shared_out" not in kwargs
    if s <= 1:
        assert args[9] is sw1 and args[10] is sw2
    else:
        assert args[9].shape == (1, 256, 1024) and args[10].shape == (1, 1024, 128)
    stats = torch.ones_like(counts)
    assert megamoe.fp8_fp4_mega_moe(y, *t.weights, b, sw1, sw2, stats, x=t.x) is None
    assert torch.equal(stats, counts + 1)
    if s:
        with pytest.raises(ValueError, match="original BF16"):
            megamoe.fp8_fp4_mega_moe(y, *t.weights, b, sw1, sw2)


@pytest.mark.parametrize("s", range(1, 9))
@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
def test_separate_inference_folds_gate_and_up_before_quantization(inference, s, precision):
    t = inference
    b = t.create(s, precision)
    h, f = 192, 64
    legacy = s % 2 == 0
    sw1, sw2 = _shared(s, h, f, legacy)
    sx = torch.full((3, h), 9, dtype=t.x.dtype)
    sy = torch.empty_like(sx) if legacy else None
    if legacy:
        y, shared = megamoe.fp8_fp4_mega_moe(t.y, *t.weights, b, sw1, sw2, shared_x=sx, shared_out=sy)
        assert shared is sy
    else:
        y, shared = megamoe.mega_moe(
            t.x,
            b.topk_idx,
            b.topk_weights,
            *t.weights,
            b,
            out=t.y,
            shared_l1_weights=sw1,
            shared_l2_weights=sw2,
            shared_x=sx,
        )
    args = t.forward.call_args.args
    kwargs = t.forward.call_args.kwargs
    assert t.ctor.call_args.args[7] == 1 and len(args) == 16
    assert kwargs["shared_x"] is sx and kwargs["shared_out"] is shared and y is t.y
    assert any(dst is shared and stream is t.caller for dst, stream in t.recorded)
    assert shared.shape == sx.shape and shared.dtype == sx.dtype and torch.all(shared == 7)
    assert torch.all(y == 3) and torch.all(sx == 9)
    up, down = (sw1.mT, sw2.mT) if legacy else (sw1, sw2)
    expected = (torch.cat([w for part in up.chunk(2, dim=1) for w in part]), torch.cat(list(down), dim=1))
    for actual, reference in zip(args[9:11], expected):
        assert actual.is_contiguous() and torch.equal(actual, reference.unsqueeze(0))
    mx = kwargs["shared_mx"]
    if precision == "mxfp8":
        assert len(mx) == 6 and t.quantize.call_count == 3
        for q, scale, source in zip(mx[::2], mx[1::2], (sx, *expected)):
            assert torch.equal(q.view(torch.uint8), source.to(torch.uint8))
            assert scale.shape == (source.shape[0], source.shape[1] // 32)
    else:
        assert not mx
        t.quantize.assert_not_called()


def test_shared_out_only_uses_routed_input(inference):
    t = inference
    b = t.create(2)
    sy = torch.empty_like(t.y)
    stats = torch.zeros_like(t.counts)
    y, shared = megamoe.fp8_fp4_mega_moe(t.y, *t.weights, b, *_shared(2, 1024, 64), stats, x=t.x, shared_out=sy)
    assert y is t.y and shared is sy
    assert t.forward.call_args.kwargs["shared_x"] is t.x and torch.equal(stats, t.counts)


def test_explicit_mx_routed_input_is_reused_for_merged_shared_inference(inference):
    t = inference
    b = t.create(2, "mxfp8")
    x = (b.x.clone(), b.x_sf.clone())
    assert megamoe.fp8_fp4_mega_moe(t.y, *t.weights, b, *_shared(2, 1024, 64), x=x) is None
    args = t.forward.call_args.args
    kwargs = t.forward.call_args.kwargs
    assert len(args) == 16 and args[0] is x[0] and args[1] is x[1]
    mx = kwargs["shared_mx"]
    assert len(mx) == 6 and mx[0] is x[0] and mx[1].data_ptr() == x[1].data_ptr()
    assert t.quantize.call_count == 2


@pytest.mark.parametrize("paired", [False, True])
def test_prequantized_shared_mx_preserves_weight_and_scale_bytes(inference, paired):
    t = inference
    b = t.create(2, "mxfp8")
    sx = tuple(v.squeeze(0) for v in _pair(1, 3, 192))
    if not paired:
        sx = sx[0], sx[1].flatten(1)
    sw1, sw2 = _pair(2, 128, 192), _pair(2, 192, 64)
    for i, plane in enumerate((*sx, *sw1, *sw2)):
        plane.view(torch.uint8).random_(1, 120, generator=torch.Generator().manual_seed(i))
    y, shared = megamoe.fp8_fp4_mega_moe(t.y, *t.weights, b, sw1, sw2, x=t.x, shared_x=sx)
    assert y is t.y and shared.shape == (3, 192) and shared.dtype == torch.bfloat16
    t.quantize.assert_not_called()
    assert t.forward.call_args.kwargs["shared_x"] is sx[0]
    mx = t.forward.call_args.kwargs["shared_mx"]
    assert len(mx) == 6
    for i in range(2):
        a, d = (p[i].view(torch.uint8).flatten(2) for p in (sw1, sw2))
        gate, up = a.chunk(2, dim=1)
        assert torch.equal(mx[i].view(torch.uint8), sx[i].view(torch.uint8).flatten(1))
        assert torch.equal(mx[i + 2].view(torch.uint8), torch.cat((*gate, *up)))
        assert torch.equal(mx[i + 4].view(torch.uint8), torch.cat(list(d), dim=1))


def test_invalid_inference_requests_do_not_launch(inference):
    t = inference
    with pytest.raises(ValueError, match="num_shared_experts"):
        t.create(9)
    with pytest.raises(ValueError, match="shared_precision"):
        t.create(1, "unknown")
    b = t.create(2)
    sx = torch.ones(3, 192, dtype=t.x.dtype)
    sw = _shared(2, 192, 64)

    def reject(*weights, **kwargs):
        with pytest.raises(ValueError):
            megamoe.fp8_fp4_mega_moe(t.y, *t.weights, b, *weights, x=t.x, **kwargs)

    reject(*sw)  # H differs without an independent input.
    reject(None, None, shared_x=sx)
    reject(sw[0], None, shared_x=sx)
    reject(*_shared(1, 192, 64), shared_x=sx)
    reject(*_shared(2, 192, 96), shared_x=sx)
    reject(*_shared(2, 191, 64), shared_x=sx[:, :-1].contiguous())
    reject(*sw, shared_x=sx[:2])
    reject(*sw, shared_x=sx.float())
    reject(*sw, shared_x=sx, shared_out=sx)
    reject(*sw, shared_x=sx, shared_out=sx.float())
    reject(*sw, shared_x=sx, shared_out=torch.empty_like(sx, requires_grad=True))
    reject(*_shared(2, 1024, 64), shared_out=t.y)
    reject(_pair(2, 128, 192), _pair(2, 192, 64), shared_x=sx)
    t.forward.assert_not_called()


def test_shared_width_overflow_fails_before_weight_packing(inference):
    t = inference
    b = t.create(8)
    h, f = 65536, 4096
    w = torch.empty(1, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="32-bit"):
        megamoe.mega_moe(
            t.x,
            b.topk_idx,
            b.topk_weights,
            *t.weights,
            b,
            shared_l1_weights=w.expand(8, 2 * f, h),
            shared_l2_weights=w.expand(8, h, f),
            shared_x=w.expand(3, h),
        )
    t.forward.assert_not_called()
    t.quantize.assert_not_called()
