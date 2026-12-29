"""CPU regression tests for the boundary between the two native libraries."""

from contextlib import nullcontext
from threading import RLock
from types import SimpleNamespace
import sys

import pytest
import torch
from projection_utils import unit_scale

from deep_ep_experimental import latent_megamoe as lm
from deep_ep_experimental import megamoe as mm


@pytest.fixture
def mte(monkeypatch):
    """Exercise both public APIs and the real layout and fallback logic, replacing only device operations."""
    stream = SimpleNamespace(wait_stream=lambda _: None)
    npu = SimpleNamespace(current_stream=lambda _: stream, stream=lambda _: nullcontext())
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(get_npu_format=lambda t: 2 if t.dtype == torch.bfloat16 else 50)
    )
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    launches = []

    def forward(*args):
        launches.append(args)
        return args[13].zero_(), torch.zeros(2, dtype=torch.int32)

    def create(module, bs, shared=0):
        engine = module._engine
        monkeypatch.setattr(engine, "npu_api", lambda: npu)
        monkeypatch.setattr(engine, "_extension", lambda: SimpleNamespace(small_batch_max_tokens=256))
        cls = lm.LatentSymmBuffer if module is lm else mm.SymmBuffer
        b = cls.__new__(cls)
        b.__dict__.update(
            group=SimpleNamespace(size=lambda: 2),
            num_experts=4,
            num_max_tokens_per_rank=bs,
            num_topk=2,
            hidden=1024,
            intermediate_hidden=256,
            num_shared_experts=shared,
            mma_type="fp8xfp4",
            _use_ll=False,
            _prepared_protocol=None,
            _device=torch.device("cpu"),
            _lock=RLock(),
            _runtime=SimpleNamespace(device=0, stream=stream, ensure_alive=lambda: None, closed=True),
            _plan=SimpleNamespace(forward=forward, optimized_available=True),
            _prepare=lambda *args, **kwargs: None,
            topk_idx=torch.tensor([[0, 1]], dtype=torch.int32).repeat(bs, 1),
            topk_weights=torch.full((bs, 2), 0.5),
            need_grad=False,
        )
        if module is lm:
            b.__dict__.update(
                latent_hidden=1024,
                model_num_shared_experts=0,
                activation="swiglu",
            )
        return b

    return create, launches


def weights(module):
    def pair(n, k):
        return module._engine._RoutedWeightPair(
            (torch.zeros(2, n, k // 2, dtype=torch.uint8), torch.empty(2, n, k // 64, 2, dtype=torch.uint8)),
            tiled=True,
        )

    return pair(512, 1024), pair(1024, 256)


@pytest.mark.parametrize("source,target", [(mm, lm), (lm, mm)])
@pytest.mark.parametrize("bs", [17, 256, 257])
def test_cross_package_tiled_weights(mte, source, target, bs):
    create, launches = mte
    assert source.weights.WeightHandle is target.weights.WeightHandle
    assert source._engine._extension is not target._engine._extension
    w1, w2 = weights(source)
    b = create(target, bs)
    h = 1088 if target is lm else 1024
    x = torch.ones(bs, h, dtype=torch.bfloat16)
    y = torch.empty_like(x)
    opts = {}
    if target is lm:
        opts.update(
            activation_clamp=3.0,
            routed_expert_down_proj=unit_scale(torch.eye(1024, h, dtype=x.dtype)),
            routed_expert_up_proj=unit_scale(torch.eye(h, 1024, dtype=x.dtype)),
        )
        call = lm.fp8_fp4_latent_mega_moe
    else:
        call = mm.fp8_fp4_mega_moe
    call(y, w1, w2, b, x=x, **opts)
    args = launches[-1]
    assert args[4] is w1[0] and args[5] is w2[0] and args[14] is True
    assert args[15] == (3.0 if target is lm else None)
    w1[0].add_(1)
    with pytest.raises(ValueError, match="modified in-place"):
        call(y, w1, w2, b, x=x, **opts)
    assert len(launches) == 1


@pytest.mark.parametrize("active", [(0,), (1,), (0, 1)])
def test_mte_sums_every_bf16_shared_expert(mte, active):
    create, launches = mte
    b = create(mm, 3, shared=2)
    x = torch.ones(3, 1024, dtype=torch.bfloat16)
    y = torch.empty_like(x)
    first = torch.zeros(2, 512, 1024, dtype=x.dtype)
    second = torch.zeros(2, 1024, 256, dtype=x.dtype)
    for expert in active:
        first[expert, 0, 0] = first[expert, 256, 0] = second[expert, 0, 0] = 1
    mm.fp8_fp4_mega_moe(y, *weights(mm), b, x=x, shared_l1_weights=first, shared_l2_weights=second)
    assert all(w is None for w in launches[-1][9:13])
    expected = torch.zeros_like(x)
    expected[:, 0] = torch.sigmoid(torch.tensor(1.0)).bfloat16() * len(active)
    torch.testing.assert_close(y, expected, atol=0, rtol=0)
    with pytest.raises(ValueError, match="expert count"):
        mm.fp8_fp4_mega_moe(y, *weights(mm), b, x=x, shared_l1_weights=first, shared_l2_weights=second[:1])


def test_reject_bf16_shared(mte):
    create, launches = mte
    b = create(lm, 3)
    b.model_num_shared_experts = 1
    x = torch.ones(3, 1088, dtype=torch.bfloat16)
    down = torch.eye(b.hidden, x.shape[1], dtype=x.dtype)
    with pytest.raises(ValueError, match="shared experts"):
        lm.fp8_fp4_latent_mega_moe(
            torch.empty_like(x),
            *weights(mm),
            b,
            torch.zeros(1, 512, 1088, dtype=x.dtype),
            torch.zeros(1, 1088, 256, dtype=x.dtype),
            x=x,
            routed_expert_down_proj=unit_scale(down),
            routed_expert_up_proj=unit_scale(down.T.contiguous()),
        )
    assert not launches


@pytest.mark.parametrize("kind", ["fp4xfp4", "fp8xfp4"])
def test_projection_policy(mte, monkeypatch, kind):
    from deep_ep_experimental.latent_megamoe import api, backend

    create, _ = mte
    b = create(lm, 3)
    b.mma_type = kind
    x = SimpleNamespace(shape=(3, 1088), device=SimpleNamespace(type="npu"))
    assert api._can_fuse(b, x, None)
    b.need_grad = True
    assert not api._can_fuse(b, x, None)
    b.need_grad = False
    x.shape = (3, 1089)
    assert not api._can_fuse(b, x, None)
    x.shape = (3, 32768)
    b.latent_hidden = 24576
    assert not api._can_fuse(b, x, object())
    assert not api._can_fuse(b, x, None)
    x.shape = (3, 8192)
    b.latent_hidden = 2048
    assert api._can_fuse(b, x, None)
    b._plan.compute_replay_enabled = True
    assert not api._can_fuse(b, x, None)
    b._plan.compute_replay_enabled = False
    monkeypatch.setattr(backend, "select_call_backend", lambda *args: "urma")
    assert not api._can_fuse(b, x, None)


def test_projected_mte_forwards_original_width_and_scratch(mte, monkeypatch):
    from deep_ep_experimental.latent_megamoe import api

    create, launches = mte
    b = create(lm, 3)
    x = torch.ones(3, 1088, dtype=torch.bfloat16)
    y = torch.empty_like(x)
    down = torch.zeros(1024, 1088, dtype=x.dtype)
    up = torch.zeros(1088, 1024, dtype=x.dtype)
    norm = torch.ones(1024, dtype=x.dtype)
    monkeypatch.setattr(api, "_can_fuse", lambda *_: True)
    monkeypatch.setattr(api, "_extension", lambda: SimpleNamespace(_Projection=lambda *args: args))
    monkeypatch.setattr(torch.nn.functional, "linear", lambda *_: pytest.fail("extra linear launch"))
    lm.fp8_fp4_latent_mega_moe(
        y,
        *weights(lm),
        b,
        x=x,
        activation_clamp=3.0,
        routed_expert_down_proj=unit_scale(down),
        routed_expert_up_proj=unit_scale(up),
        routed_expert_norm=norm,
    )
    assert len(launches) == 1 and b.last_projection_fused
    args = launches[0]
    assert args[0].shape == args[13].shape == (3, 1024)
    assert args[14:19] == (True, 3.0, None, None, False)
    original, p_down, p_up, target, gamma, shared, eps = args[19]
    assert (original, target, gamma, shared, eps) == (x, y, norm, None, 1e-5)
    for pair, w in ((p_down, down), (p_up, up)):
        assert all(torch.equal(v.view(torch.uint8), u.view(torch.uint8)) for v, u in zip(pair, unit_scale(w)))


@pytest.mark.parametrize("bs", [1, 257])
def test_native_mxfp4_uses_two_nd_pairs(mte, monkeypatch, bs):
    from deep_ep_experimental.latent_megamoe import api

    create, launches = mte
    b = create(lm, bs)
    b.mma_type = "fp4xfp4"
    b._plan.optimized_available = False
    x = torch.ones(bs, 1088, dtype=torch.bfloat16)
    y = torch.empty_like(x)
    down = torch.eye(1024, 1088, dtype=x.dtype)
    up = down.T.contiguous()
    monkeypatch.setattr(sys.modules["torch_npu"], "get_npu_format", lambda _: 2)
    monkeypatch.setattr(api, "_can_fuse", lambda *_: True)
    monkeypatch.setattr(api, "_extension", lambda: SimpleNamespace(_Projection=lambda *args: args))

    def pair(n, k):
        return (
            torch.zeros(2, n, k // 2, dtype=torch.uint8),
            torch.empty(2, n, k // 64, 2, dtype=torch.float8_e8m0fnu),
        )

    def run(w1, w2, **kw):
        return lm.fp8_fp4_latent_mega_moe(
            y=y,
            x=x,
            l1_weights=w1,
            l2_weights=w2,
            routed_expert_down_proj=unit_scale(down),
            routed_expert_up_proj=unit_scale(up),
            sym_buffer=b,
            **kw,
        )

    first, second = pair(512, 1024), pair(1024, 256)
    assert run(first, second, activation_clamp=0.5) is None
    (args,) = launches
    assert args[4] is first[0] and args[5] is second[0]
    assert args[6] is first[1] and args[7] is second[1]
    assert args[14] is False and args[15] == 0.5 and b.last_projection_fused
    with pytest.raises(ValueError, match="packed ND"):
        run(*weights(lm))
    with pytest.raises(ValueError, match="E8M0"):
        run(first, (second[0], second[1].view(torch.uint8)))
    with pytest.raises(ValueError, match="W4A8"):
        run(first, second, timer=torch.empty(1))
    assert len(launches) == 1


def test_mxfp4_e2m1_quantization():
    import numpy as np
    from deep_ep_experimental.latent_megamoe import reference as mx

    x = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0] * 4, dtype=np.float32)
    codes, scales = mx.quantize_input_fp4(np.concatenate([x, -2 * x]))
    np.testing.assert_array_equal(scales, [127, 128])
    np.testing.assert_array_equal(codes, [0x20, 0x42, 0x64, 0x76] * 4 + [0xA8, 0xCA, 0xEC, 0xFE] * 4)
    np.testing.assert_array_equal(mx.unpack_weight((codes, scales))[:8], [0, 1, 1, 2, 2, 4, 4, 6])
    with pytest.raises(ValueError, match="divisible"):
        mx.quantize_input_fp4(x[:-1])


@pytest.mark.parametrize(("bits", "experts"), [(4, 1), (8, 2)])
def test_mx_shared_uses_full_width_with_original_layout(mte, monkeypatch, bits, experts):
    from deep_ep_experimental.latent_megamoe import api

    create, launches = mte
    b = create(lm, 3)
    b.model_num_shared_experts = experts
    h, j = 1088, 384
    x = torch.ones(3, h, dtype=torch.bfloat16)
    down = torch.eye(b.hidden, h, dtype=x.dtype)
    y = torch.empty_like(x)
    pack = 2 if bits == 4 else 1
    typ = torch.uint8 if bits == 4 else torch.float8_e4m3fn
    monkeypatch.setattr(
        sys.modules["torch_npu"], "get_npu_format", lambda t: 51 if t.dtype == torch.float8_e4m3fn else 50
    )

    def pair(n, width):
        prefix = () if experts == 1 else (experts,)
        return torch.empty((*prefix, n, width // pack), dtype=typ), torch.empty(
            (*prefix, n, width // 64, 2), dtype=torch.float8_e8m0fnu
        )

    w1, w2 = pair(2 * j, h), pair(h, j)
    observed = []

    def mx_call(original, first, second, sf1, sf2, count, table, clamp):
        assert original is x and count == experts and table is None and clamp == 0.5
        assert first.shape == (experts, 2 * j, h // pack) and second.shape == (experts, h, j // pack)
        assert sf1.shape == (experts, 2 * j, h // 64, 2) and sf2.shape == (experts, h, j // 64, 2)
        observed.append(first.dtype)
        return torch.stack([x * (idx + 1) for idx in range(count)])

    monkeypatch.setattr(api, "_extension", lambda: SimpleNamespace(shared_mx=mx_call))

    def call(a, b2):
        lm.fp8_fp4_latent_mega_moe(
            y,
            *weights(lm),
            b,
            a,
            b2,
            x=x,
            routed_expert_down_proj=unit_scale(down),
            routed_expert_up_proj=unit_scale(down.t().contiguous()),
            activation_clamp=0.5,
        )

    call(w1, w2)
    assert observed == [typ]
    assert len(launches) == 1 and launches[0][0].shape[1] == b.hidden
    assert all(item is None for item in launches[0][9:13])
    torch.testing.assert_close(y, x * (experts * (experts + 1) // 2), rtol=0, atol=0)
    with pytest.raises(ValueError, match="both shared"):
        call(w1, None)
    with pytest.raises(ValueError, match="E8M0"):
        call((w1[0], None), w2)
    with pytest.raises(TypeError, match="same dtype"):
        call(w1, (w2[0].bfloat16(), None))
    with pytest.raises(ValueError, match="alias"):
        call((w1[0], y), w2)
    assert len(launches) == 1


@pytest.mark.parametrize("mismatch", ["dtype", "scale", "width", "device"])
def test_shared_pointer_table_rejects_mismatched_experts(mismatch):
    owner = mm.weights.PreparedWeights.__new__(mm.weights.PreparedWeights)
    owner._device = torch.device("cpu")
    w1 = torch.empty(1, 512, 1024, dtype=torch.float8_e4m3fn)
    s1 = torch.empty(1, 512, 16, 2, dtype=torch.float8_e8m0fnu)
    w2 = torch.empty(1, 1024, 256, dtype=w1.dtype)
    s2 = torch.empty(1, 1024, 4, 2, dtype=s1.dtype)
    owner._records = [{"tiled": ((w1, s1), (w2, s2))}]
    owner._check_shared_records(owner._records)
    if mismatch == "dtype":
        w1 = w1.view(torch.uint8)
    elif mismatch == "scale":
        s2 = None
    elif mismatch == "width":
        w2 = w2[:, :512]
    else:
        w2 = w2.to("meta")
    updated = {"tiled": ((w1, s1), (w2, s2))}
    with pytest.raises(ValueError, match="device, dtype and shape"):
        owner._check_shared_records([*owner._records, updated])


@pytest.mark.parametrize(
    "bs,experts,optimized,preweight,a4",
    [
        (160, 2, True, False, True),
        (400, 1, True, False, True),
        (700, 2, True, False, False),
        (8192, 2, True, False, False),
        (257, 1, True, False, False),
        (160, 2, True, False, False),
        (256, 2, True, False, False),
        (700, 2, False, True, False),
    ],
)
def test_latent_shared_prefill_plan(mte, monkeypatch, bs, experts, optimized, preweight, a4):
    from deep_ep_experimental.latent_megamoe import api

    create, launches = mte
    b = create(lm, bs)
    if a4:
        b.mma_type = "fp4xfp4"
        b._plan.optimized_available = False
    b.model_num_shared_experts = experts
    b.variable_token_counts = False
    b.route_weight_before_quant = preweight
    h, j = 1088, 512  # Shared J is independent of routed I=256.
    x = torch.ones(bs, h, dtype=torch.bfloat16)
    y = torch.empty_like(x)
    down = torch.zeros(b.hidden, h, dtype=x.dtype)
    monkeypatch.setattr(api, "_can_fuse", lambda *_: True)
    monkeypatch.setattr(
        sys.modules["torch_npu"],
        "get_npu_format",
        lambda t: 51 if t.dtype == torch.float8_e4m3fn else (2 if a4 else 50),
    )

    def pair(n, width):
        return torch.empty((experts, n, width), dtype=torch.float8_e4m3fn), torch.empty(
            (experts, n, width // 64, 2), dtype=torch.float8_e8m0fnu
        )

    def nd(n, width):
        return (
            torch.zeros(2, n, width // 2, dtype=torch.uint8),
            torch.empty(2, n, width // 64, 2, dtype=torch.float8_e8m0fnu),
        )

    routed = (nd(512, 1024), nd(1024, 256)) if a4 else weights(lm)
    bindings = []

    def prepare(original, first, second, sf1, sf2, count, table, clamp, projection=None):
        assert original is x and first.shape == (experts, 2 * j, h) and second.shape == (experts, h, j)
        assert count == experts and table is None
        bindings.append(projection)
        if projection is not None:
            assert projection[0] is x and projection[5] is None
            return None  # No host-side sum or external shared result on the fused path.
        return torch.ones(experts, bs, h, dtype=x.dtype)

    def bind(projection, *args):
        prepare(projection[0], *args, None, projection)

    extension = SimpleNamespace(_Projection=lambda *a: a, shared_mx=prepare, bind_shared_mx=bind)
    monkeypatch.setattr(api, "_extension", lambda: extension)
    lm.fp8_fp4_latent_mega_moe(
        y,
        *routed,
        b,
        pair(2 * j, h),
        pair(h, j),
        x=x,
        routed_expert_down_proj=unit_scale(down),
        routed_expert_up_proj=unit_scale(down.t().contiguous()),
    )
    assert len(launches) == 1 and len(bindings) == 1 and b.last_shared_fused == optimized
    assert launches[0][0].shape == (bs, b.hidden)
    assert all(item is None for item in launches[0][9:13])
    projection = launches[0][-1]
    if optimized:
        assert bindings[0] is projection
    else:
        assert bindings == [None] and torch.all(projection[5] == experts)
