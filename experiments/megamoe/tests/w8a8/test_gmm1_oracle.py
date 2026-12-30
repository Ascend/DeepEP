"""CPU checks for the saved projection boundary, independent of NPU quantized GEMMs."""

import pytest

torch = pytest.importorskip("torch")

from experiments.megamoe.tests.bf16 import npu_baseline as bf  # noqa: E402
from experiments.megamoe.tests.w8a8 import training_reference as mx  # noqa: E402
from experiments.megamoe.tests.w8a8.run_training import clip_shared_inputs  # noqa: E402


def test_w8a8_saved_state_ceil_does_not_change_bf16_reference():
    value = torch.full((1, 32), 480.0, dtype=torch.bfloat16)
    assert (bf._mxfp8_saved_roundtrip(value) == 448).all()
    assert torch.equal(bf._w8a8_saved_roundtrip(value), value)


def test_unclipped_bf16_shared_gradient_order():
    # BF16 inputs near the SiLU stationary point expose different FP32
    # evaluation orders after the final projection-gradient cast.
    gen = torch.Generator().manual_seed(113)
    gate, up, dh = torch.randn((3, 16384), generator=gen).bfloat16().float()
    gate.requires_grad_()
    up.requires_grad_()
    hp = bf.shared_bf16_activation(gate, up, 0.0).bfloat16()
    dg, du = torch.autograd.grad(hp, (gate, up), dh.bfloat16())
    denom = 1.0 + torch.exp(-gate.detach())
    sig = 1.0 / denom
    expected_g = ((dh * up.detach()) * sig) * (1.0 + (1.0 - sig) * gate.detach())
    expected_u = dh * (gate.detach() / denom)
    assert torch.equal(hp, (gate.detach() / denom * up.detach()).bfloat16())
    assert torch.equal(dg, expected_g.bfloat16().float())
    assert torch.equal(du, expected_u.bfloat16().float())


def test_w8a8_unclipped_shared_bf16_silu(monkeypatch):
    # Make the division choice observable without emulating CANN rounding on CPU.
    gate = torch.tensor([[1.0, -2.0]], requires_grad=True)
    up = torch.tensor([[3.0, 4.0]], requires_grad=True)
    dh = torch.tensor([[0.25, 0.5]])
    silu = torch.tensor([[0.75, -0.25]])

    def cann_swiglu(pair, limit):
        g, u = pair.chunk(2, dim=-1)
        assert limit == 0.0 and torch.equal(g, gate)
        return silu * u

    monkeypatch.setattr(bf, "_clipped_swiglu_npu", cann_swiglu)
    native = bf.shared_bf16_activation(gate, up, 0.0)
    w8 = bf.shared_bf16_activation(gate, up, 0.0, w8a8=True)
    native_dg, native_du = torch.autograd.grad(native, (gate, up), dh)
    dg, du = torch.autograd.grad(w8, (gate, up), dh)
    assert torch.equal(w8, silu * up) and not torch.equal(native, w8)
    assert torch.equal(du, dh * silu) and not torch.equal(du, native_du)
    assert torch.equal(dg, native_dg)


@pytest.fixture
def operands(monkeypatch):
    # Isolate Gate/Up storage. Keep GEMM outputs BF16 and replace only the NPU primitives.
    def quant(value):
        assert value.dtype in (torch.bfloat16, torch.float32)
        return value, None

    def matmul(left, right, *, output_dtype=torch.bfloat16):
        return (left[0].float() @ right[0].float().T).to(output_dtype)

    monkeypatch.setattr(mx, "feature_quant", quant)
    monkeypatch.setattr(mx, "block_weight_quant", quant)
    monkeypatch.setattr(mx, "mx_matmul", matmul)
    monkeypatch.setattr(bf, "_grouped_matmul", lambda x, w, counts: x @ w[0])
    monkeypatch.setattr(bf, "_grouped_wgrad", lambda lhs, rhs, counts: (lhs.T @ rhs).unsqueeze(0))
    x = torch.eye(32, dtype=torch.bfloat16)[:1]
    w1 = torch.zeros((1, 64, 32), dtype=x.dtype)
    w2 = torch.eye(32, dtype=x.dtype).unsqueeze(0)
    return x, w1, w2, torch.ones_like(x)


def test_unclipped_shared_mx_gradient_rounding(operands, monkeypatch):
    import runpy
    from pathlib import Path

    # A one-hot X isolates each gradient in dW1. Extra W1 columns copy
    # those same dGate/dUp elements into distinct dX coordinates.
    x, w1, w2, dy = operands
    gate, up = w1[0, :, 0].chunk(2)
    gate[:4] = torch.tensor([4.09375, -0.09912109375, -0.7578125, 0.0341796875])
    up[:4] = torch.tensor([-0.734375, 0.46484375, 1.0, 0.3125])
    dy[0, :4] = torch.tensor([-2.4375, -2.09375, 0.77734375, -0.408203125])
    w1[0, :4, 1:5] = w1[0, 32:36, 5:9] = torch.eye(4, dtype=x.dtype)
    options = dict(weight_grad_dtype=torch.bfloat16, dx_mode="merged", save_mode="bf16")
    oracle = mx.run_shared_mx_reference(x, w1, w2, dy, 0, **options)
    _, dx, dw1, _ = oracle
    g, u, dh = gate.float(), up.float(), dy[0].float()
    sig = torch.sigmoid(g)
    silu = g * sig
    dg = ((dh * u) * sig) * (1.0 + g * (1.0 - sig))
    du = dh * silu
    expected = torch.cat((dg[:2], du[2:4])).bfloat16()
    assert torch.equal(dx[0, [1, 2, 7, 8]], expected)
    assert torch.equal(dw1[0, [0, 1, 34, 35], 0], expected)

    # The benchmark loads its own adapter against frozen source releases.
    bench = Path(__file__).resolve().parents[2] / "scripts" / "p50"
    monkeypatch.syspath_prepend(str(bench))
    adapter = runpy.run_path(str(bench / "worker.py"))["shared_mx_activation"]
    calls = []

    def swiglu_grad(dh, z, dim):
        assert dh.is_contiguous() and z.is_contiguous() and dim == -1
        assert dh.dtype == z.dtype == torch.float32
        assert torch.equal(dh, dy.float()) and torch.equal(z, w1[0, :, 0][None].float())
        calls.append(dim)
        g, u = z.chunk(2, dim=-1)
        sig = torch.ones_like(g) / (1.0 + torch.exp(-g))
        return torch.cat(((1.0 + (1.0 - sig) * g) * (sig * dh) * u, (sig * dh) * g), dim=-1)

    monkeypatch.setattr(torch.ops.npu, "npu_swiglu_backward", swiglu_grad, raising=False)
    frozen = mx.run_shared_mx_reference(x, w1, w2, dy, 0, backward_activation=adapter, **options)
    assert calls == [-1]
    legacy = torch.tensor([1.8828125, -0.439453125, -0.1884765625, -0.007080078125], dtype=x.dtype)
    assert torch.equal(frozen[1][0, [1, 2, 7, 8]], legacy)
    assert torch.equal(frozen[2][0, [0, 1, 34, 35], 0], legacy)
    assert not torch.equal(legacy, expected)
    assert torch.equal(oracle[0], frozen[0])


@pytest.mark.parametrize("precision", ["bf16", "mxfp8"])
@pytest.mark.parametrize("limit,decoded", [(1.03125, 1.0), (1.0859375, 1.125)])
def test_shared_clipping_uses_raw_decisions_and_decoded_hp(operands, precision, limit, decoded):
    x, w1, w2, dy = operands
    gate, up = w1[0, :, 0].chunk(2)
    gate.fill_(1.0)
    up.fill_(1.0)
    # Three BF16 neighbours decode to one E4M3 value, below or above the bound.
    around = torch.tensor([limit - 1 / 128, limit, limit + 1 / 128], dtype=x.dtype)
    gate[:3] = around
    up[3:6] = around
    up[6:9] = -around
    gate[9] = 0.859375  # Decodes to 0.875, producing an observable dW2 change.

    def activate(g, u):
        g = g.clamp_max(limit)
        return g / (1.0 + torch.exp(-g)) * u.clamp(-limit, limit)

    def run(mode):
        if precision == "bf16":
            return bf.run_shared_bf16_reference(*operands, activate, save_mode=mode, limit=limit)
        return mx.run_shared_mx_reference(*operands, limit, save_mode=mode)

    saved = run("bf16")
    recomputed = run("none")
    assert all(torch.equal(a, b) for a, b in zip(saved, recomputed))
    y, dx, dw1, dw2 = run("mxfp8")
    assert torch.equal(y, saved[0])
    assert not torch.equal(dw2, saved[3])

    g, u = gate.float(), up.float()
    g[:3] = min(decoded, limit)
    g[2] = limit
    g[9] = 0.875
    u[3:6] = min(decoded, limit)
    u[6:9] = -min(decoded, limit)
    u[5], u[8] = limit, -limit
    sig = torch.sigmoid(g) if precision == "mxfp8" else 1.0 / (1.0 + torch.exp(-g))
    if precision == "mxfp8":
        dg = (u * sig) * (1.0 + g * (1.0 - sig))
        du = g * sig
    else:
        dg = (u * sig) * (1.0 + (1.0 - sig) * g)
        du = g / (1.0 + torch.exp(-g))
    dg[2], du[5], du[8] = 0.0, 0.0, 0.0
    dg, du = dg.bfloat16(), du.bfloat16()
    assert torch.equal(dw1[0, :, 0], torch.cat((dg, du)).to(dw1.dtype))
    expected_dx = (dg[None] @ w1[0, :32]).float() + (du[None] @ w1[0, 32:]).float()
    assert torch.equal(dx, expected_dx.bfloat16())
    expected_hp = (g * sig * u) if precision == "mxfp8" else activate(g, u).bfloat16()
    assert torch.equal(dw2[0], expected_hp.expand(32, -1).to(dw2.dtype))


@pytest.mark.parametrize("limit", [0.0, 10.0, 3.0625])
@pytest.mark.parametrize(
    "p_dtype,weight,expected_hp",
    [
        (torch.float32, 0.26171875, 1.8203125),
        (torch.bfloat16, 0.26171875, 1.8203125),
        (torch.float32, 0.26123046875, 1.8125),  # Narrowing p to BF16 would yield 1.8203125.
    ],
)
@pytest.mark.parametrize("save_mode", ["bf16", "none"])
def test_routed_rounds_only_weighted_hp(operands, limit, p_dtype, weight, expected_hp, save_mode):
    x, w1, w2, dy = operands
    gate, up = w1[0, :, 0].chunk(2)
    gate.fill_(4.0 if limit == 3.0625 else 3.0625)
    up.fill_(2.375)
    # Identity W2 exposes Hp in Y and makes dHp equal to dY. Rounding H
    # first gives Hp=1.8125 for p=0.26171875 and dP=58.1015625 (58 in BF16).
    dy.fill_(0.26171875)
    p = torch.full((1, 1), weight, dtype=p_dtype)
    inputs = dict(x=x, w1=w1, w2=w2, dy=dy, ids=torch.zeros(1, 1, dtype=torch.int32), p=p)
    result = mx.run_reference(inputs, "cpu", 0, save_mode, swiglu_limit=limit)
    route = result["routes"][0]
    g = torch.tensor(3.0625)
    h = (g * torch.sigmoid(g)) * 2.375
    expected_fp32_hp = h * torch.tensor(weight, dtype=p_dtype).float()
    assert (route["y"] == expected_hp).all()
    assert torch.equal(result["dw2"], torch.full_like(result["dw2"], 0.26171875 * expected_fp32_hp.item()))
    assert route["dp"].dtype == p_dtype
    assert route["dp"].item() == (32 * (h * 0.26171875)).to(p_dtype).item()
    if limit == 3.0625:
        assert not result["dw1"][0, :32].count_nonzero()


def test_shared_keeps_fp32_activation_without_route_weight(operands):
    x, w1, w2, dy = operands
    gate, up = w1[0, :, 0].chunk(2)
    gate.fill_(3.0625)
    up.fill_(2.375)
    y, _, _, dw2 = mx.run_shared_mx_reference(x, w1, w2, dy, 10.0)
    g = torch.tensor(3.0625)
    h = (g * torch.sigmoid(g)) * 2.375
    assert (y == 6.9375).all()
    assert torch.equal(dw2, torch.full_like(dw2, h.item()))


def test_routed_bf16_matches_recompute_without_mxfp8_roundtrip(operands):
    x, w1, w2, dy = operands
    w1[0, :, 0] = 0.859375
    inputs = dict(x=x, w1=w1, w2=w2, dy=dy, ids=torch.zeros(1, 1, dtype=torch.int32), p=torch.ones(1, 1))
    raw, replay, packed = (mx.run_reference(inputs, "cpu", 0, mode) for mode in ("bf16", "none", "mxfp8"))
    for key in ("y", "dx", "dp"):
        assert torch.equal(raw["routes"][0][key], replay["routes"][0][key])
    for key in ("dw1", "dw2"):
        assert torch.equal(raw[key], replay[key])
        assert not torch.equal(raw[key], packed[key])
    assert torch.equal(raw["routes"][0]["y"], packed["routes"][0]["y"])
    assert not torch.equal(raw["routes"][0]["dp"], packed["routes"][0]["dp"])


@pytest.mark.parametrize("limit", [0.0, 1.03125, 1.0859375])
def test_framework_backward_uses_callback_and_raw_masks(operands, limit):
    x, w1, w2, dy = operands
    gate, up = w1[0, :, 0].chunk(2)
    gate.fill_(0.859375)
    up.fill_(1.0)
    if limit:
        gate[:2] = torch.tensor([limit, limit + 1 / 128])
        up[2:4] = -gate[:2]

    def callback(g, u):
        # A distinguishable adjoint catches accidental use of the native derivative.
        g, u = clip_shared_inputs(g, u, limit)
        return 2 * g + 3 * u

    y, dx, dw1, dw2 = mx.run_shared_mx_reference(
        *operands, limit, save_mode="mxfp8", backward_activation=callback, weight_grad_dtype=torch.bfloat16
    )
    assert dw1.dtype == dw2.dtype == torch.bfloat16
    assert torch.equal(y, mx.run_shared_mx_reference(*operands, limit)[0])
    g, u = torch.full((32,), 0.875), torch.ones(32)
    dg, du = torch.full_like(gate, 2), torch.full_like(up, 3)
    if limit:
        g[0] = 1.0 if limit < 1.0625 else limit
        g[1] = limit
        u[2:4] = -g[:2]
        dg[1], du[3] = 0, 0
    assert torch.equal(dw1[0, :, 0], torch.cat((dg, du)))
    assert torch.equal(dw2[0], callback(g, u).bfloat16().expand(32, -1))
    expected_dx = (dg[None] @ w1[0, :32]).float() + (du[None] @ w1[0, 32:]).float()
    assert torch.equal(dx, expected_dx.bfloat16())


def test_e4m3_saved_scale_floor():
    # The rule is group-wide. In the third group the same -119 value survives.
    z = torch.tensor([1.0, -1.0, 1.75, -1.75] * 8)
    mixed = z * 2.0**-119
    mixed[0] = 2.0**-118
    groups = torch.stack([z * 2.0**-126, z * 2.0**-119, mixed, z * 2.0**-118]).bfloat16()
    decoded = bf._w8a8_saved_roundtrip(groups)
    expected = groups.clone()
    expected[:2] *= 0
    assert torch.equal(decoded.view(torch.int16), expected.view(torch.int16))


def test_independent_e8m0_codes():
    codes = torch.arange(256, dtype=torch.int32)
    scale = bf._decode_e8m0(codes)
    assert scale[0] == 2.0**-127
    assert torch.equal(scale[1:-1].view(torch.int32), codes[1:-1] << 23)
    assert torch.isnan(scale[-1])
    data = torch.full((1, 64), 256.0).to(torch.float8_e4m3fn)
    value = mx.decode_feature((data, torch.tensor([[1, 2]], dtype=torch.uint8)))
    assert torch.all(value[0, :32] == 2.0**-118) and torch.all(value[0, 32:] == 2.0**-117)


def test_joint_shared_dx_uses_one_rounding(monkeypatch):
    # A zero routed residual exposes the shared dX before any final addition.
    def quant(value):
        return value, None

    def mm(left, right, *, output_dtype=torch.bfloat16):
        return (left[0].float() @ right[0].float().T).to(output_dtype)

    monkeypatch.setattr(mx, "feature_quant", quant)
    monkeypatch.setattr(mx, "block_weight_quant", quant)
    monkeypatch.setattr(mx, "mx_matmul", mm)
    rng = torch.Generator().manual_seed(177)
    x, w1, w2, dy = [
        (torch.randn(shape, generator=rng) / 8).bfloat16() for shape in ((13, 64), (1, 128, 64), (1, 64, 64), (13, 64))
    ]
    operands = x, w1, w2, dy, 0.05
    y, both, dw1, dw2 = mx.run_shared_mx_reference(*operands, dx_mode="both")
    assert not torch.equal(both["split"], both["merged"])
    for mode in ("merged", "split"):
        other_y, dx, other_dw1, other_dw2 = mx.run_shared_mx_reference(*operands, dx_mode=mode)
        assert torch.equal(dx, both[mode])
        assert torch.equal(other_y, y)
        assert torch.equal(other_dw1, dw1)
        assert torch.equal(other_dw2, dw2)
