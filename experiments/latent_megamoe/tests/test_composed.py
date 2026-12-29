"""Exercise the real public path on CPU with just the native EP boundary replaced."""

from types import SimpleNamespace

import numpy as np
import pytest

import torch
from projection_utils import cpu_input, unit_scale
from deep_ep_experimental import latent_megamoe as lm
from deep_ep_experimental.latent_megamoe import api, buffer
from latent_golden import make_case, mx, oracle, routed_weights, routes


@pytest.fixture
def cpu(monkeypatch):
    def owner(self, group, e, capacity, k, d, i, **kw):
        assert kw["num_shared_experts"] == 0 and d == 64
        self.__dict__.update(
            group=group,
            num_experts=e,
            num_topk=k,
            num_max_tokens_per_rank=capacity,
            hidden=d,
            intermediate_hidden=i,
            need_grad=kw["need_grad"],
            variable_token_counts=kw["variable_token_counts"],
            _runtime=SimpleNamespace(ensure_alive=lambda: None, closed=True),
            mma_type=kw["mma_type"],
            x=torch.empty((capacity, d), dtype=torch.bfloat16),
            topk_idx=torch.empty((capacity, k), dtype=torch.int32),
            topk_weights=torch.empty((capacity, k)),
            _device=torch.device("cpu"),
            destroy=lambda: None,
        )

    def route(y, a, b, r, *, cumulative_local_expert_recv_stats, activation, activation_clamp, x=None, timer=None):
        assert activation == "swiglu" and activation_clamp is None
        assert x.shape == (len(y), 64)

        def rounded(t):
            kind = "fp4" if r.mma_type == "fp4xfp4" else "fp8"
            return torch.from_numpy(mx.round_activation(t.float().numpy(), kind))

        a, b = (torch.from_numpy(mx.unpack_weight(w)) for w in (a, b))
        idx = r.topk_idx[: len(y)].long()
        p = r.topk_weights[: len(y)]
        x = rounded(x)
        first = torch.einsum("bd,bkfd->bkf", x, a[idx].float()).bfloat16().float()
        g, u = first.chunk(2, dim=-1)
        act = torch.nn.functional.silu(g) * u
        second = torch.einsum("bki,bkdi->bkd", rounded(act.bfloat16()), b[idx].float()).bfloat16()
        y.copy_((second.float() * p.unsqueeze(-1)).sum(dim=1))
        if cumulative_local_expert_recv_stats is not None:
            cumulative_local_expert_recv_stats.add_(idx.flatten().bincount(minlength=len(a)).int())

    monkeypatch.setattr(buffer.SymmBuffer, "__init__", owner)
    monkeypatch.setattr(buffer.SymmBuffer, "prepare", lambda self, *a, **k: self)
    monkeypatch.setattr(buffer, "collective_check", lambda g, s, e, sig: pytest.fail(e) if e else None)
    monkeypatch.setattr(api._engine, "fp8_fp4_mega_moe", route)
    return SimpleNamespace(size=lambda: 1)


@pytest.mark.parametrize("mma_type", ["fp4xfp4", "fp8xfp4"])
@pytest.mark.parametrize("norm", [False, True])
def test_composed(cpu, mma_type, norm):
    s, bits = 0, 4
    h, d, i, k, e, batch = 128, 64, 64, 16, 18, 7
    b = lm.LatentSymmBuffer(
        cpu,
        e,
        batch + 2,
        k,
        latent_hidden=d,
        intermediate_hidden=i,
        num_shared_experts=s,
        mma_type=mma_type,
    )
    case = make_case(0, batch, h, d)
    if not norm:
        case["routed_expert_norm"] = None
    args = {key: cpu_input(t) for key, t in case.items()}
    raw = [routed_weights(n, d, i, bits) for n in range(e)]
    w = [tuple(map(np.stack, zip(*pairs))) for pairs in zip(*raw)]
    ids, prob = routes(0, batch, e, k)
    b.topk_idx[:batch].copy_(torch.from_numpy(ids))
    b.topk_weights[:batch].copy_(torch.from_numpy(prob))
    b.validate_inputs(batch, x=args["x"])
    b.prepare(batch)
    expected = oracle(
        {key: mx.bf16(t) if isinstance(t, np.ndarray) else t for key, t in case.items()},
        ids,
        prob,
        i,
        bits,
        a4w4=mma_type == "fp4xfp4",
    )
    original = b.x
    op = lm.fp8_fp4_latent_mega_moe
    out = torch.full_like(args["x"], torch.nan)
    stats = torch.ones(e, dtype=torch.int32)
    assert op(out, *w, b, cumulative_local_expert_recv_stats=stats, **args) is None
    err = mx.error_metrics(out.float().numpy(), expected[-1])
    assert err["finite"] and err["relative_rmse"] < 0.01, err
    saved = b.topk_idx
    y, counts = lm.latent_mega_moe(args.pop("x"), torch.from_numpy(ids), torch.from_numpy(prob), *w, b, **args)
    assert torch.equal(y, out) and b.topk_idx is saved and b.x is original
    np.testing.assert_array_equal(counts.numpy(), np.bincount(ids.flatten(), minlength=e))
    assert torch.equal(stats, counts + 1)
    b.destroy()


@pytest.mark.parametrize("h", [32, 64, 131073])
def test_model_width_checked_at_preflight_and_forward(cpu, h):
    b = lm.LatentSymmBuffer(cpu, 2, 3, 2, latent_hidden=64, intermediate_hidden=64)
    x = torch.empty(1, h, dtype=torch.bfloat16)
    with pytest.raises(pytest.fail.Exception, match="latent_hidden"):
        b.validate_inputs(1, x=x)
    with pytest.raises(ValueError, match="latent_hidden"):
        lm.fp8_fp4_latent_mega_moe(
            torch.empty_like(x), None, None, b, x=x, routed_expert_down_proj=None, routed_expert_up_proj=None
        )


def test_model_width_inferred_per_call(cpu, monkeypatch):
    b = lm.LatentSymmBuffer(cpu, 2, 3, 2, 64, 64)
    assert b.latent_hidden == b.hidden == 64
    b.topk_idx.copy_(torch.tensor([[0, 1]] * 3))
    b.topk_weights.fill_(0.5)
    b.validate_inputs(3)
    monkeypatch.setattr(api._engine, "fp8_fp4_mega_moe", lambda y, *args, **kw: y.zero_())
    for h in (128, 192):
        x = torch.ones(3, h, dtype=torch.bfloat16)
        b.validate_inputs(3, x=x)
        y = torch.empty_like(x)
        opts = dict(
            x=x,
            routed_expert_down_proj=unit_scale(torch.eye(64, h, dtype=x.dtype)),
            routed_expert_up_proj=unit_scale(torch.eye(h, 64, dtype=x.dtype)),
            routed_expert_norm=torch.ones(64, dtype=x.dtype),
        )
        lm.fp8_fp4_latent_mega_moe(y, None, None, b, **opts)
        assert y.shape == (3, h) and not y.count_nonzero()
        for name, shape in (("routed_expert_down_proj", (64, h + 1)), ("routed_expert_up_proj", (h, 65))):
            with pytest.raises(ValueError, match=name):
                lm.fp8_fp4_latent_mega_moe(y, None, None, b, **{**opts, name: torch.empty(shape, dtype=x.dtype)})


def test_reject_invalid_layout_and_alias(cpu):
    b = lm.LatentSymmBuffer(cpu, 2, 3, 2, 64, 64)
    assert b.mma_type == "fp8xfp4" and b.activation == "swiglu"
    case = make_case(0, 3, 128, 64)
    args = {k: cpu_input(v) for k, v in case.items()}
    with pytest.raises(ValueError, match="alias"):
        lm.fp8_fp4_latent_mega_moe(args["x"], None, None, b, **args)
    for name in ("routed_expert_down_proj", "routed_expert_up_proj"):
        q, sf = args[name]
        for invalid in (
            q.bfloat16(),
            (q.bfloat16(), sf),
            (q, sf.view(torch.uint8)),
            (q, sf.flatten(1)),
            (q.t().contiguous().t(), sf),
            (q.clone().requires_grad_(), sf),
        ):
            with pytest.raises(ValueError, match=name):
                lm.fp8_fp4_latent_mega_moe(torch.empty_like(args["x"]), None, None, b, **{**args, name: invalid})
    args["routed_expert_norm"] = torch.ones(128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="routed_expert_norm"):
        lm.fp8_fp4_latent_mega_moe(torch.empty_like(args["x"]), None, None, b, **args)
    b.destroy()


@pytest.mark.parametrize("mma_type", ["fp4xfp4", "fp8xfp4"])
def test_quantized_requires_swiglu(cpu, mma_type):
    with pytest.raises(pytest.fail.Exception, match="requires swiglu"):
        lm.LatentSymmBuffer(cpu, 2, 3, 2, 64, 64, mma_type=mma_type, activation="situglu")


@pytest.mark.parametrize("clamp", [True, 0, -1, float("nan")])
def test_projected_quantized_clamp_rejected(cpu, clamp):
    b = lm.LatentSymmBuffer(cpu, 2, 3, 2, 64, 64)
    inputs = {k: cpu_input(t) for k, t in make_case(0, 3, 128, 64).items()}
    with pytest.raises(ValueError, match="finite positive"):
        lm.fp8_fp4_latent_mega_moe(torch.empty_like(inputs["x"]), None, None, b, activation_clamp=clamp, **inputs)


def test_projection_protects_routed_weights_and_counts(cpu):
    b = lm.LatentSymmBuffer(cpu, 2, 3, 2, 64, 64, mma_type="fp8xfp4")
    case = make_case(0, 3, 128, 64)
    inputs = {k: cpu_input(t) for k, t in case.items()}
    w1 = torch.zeros(2, 128, 64, dtype=torch.bfloat16)
    w2 = torch.zeros(2, 64, 64, dtype=torch.bfloat16)
    out = w1.view(-1)[:384].view(3, 128)
    with pytest.raises(ValueError, match="must not alias"):
        lm.fp8_fp4_latent_mega_moe(out, w1, w2, b, **inputs)
    out = torch.empty_like(out)
    with pytest.raises(ValueError, match="stats must not alias"):
        lm.fp8_fp4_latent_mega_moe(
            out, w1, w2, b, cumulative_local_expert_recv_stats=out.view(torch.int32).flatten()[:2], **inputs
        )


@pytest.mark.parametrize("kind", ["fp8xfp8", "bf16xbf16"])
def test_unsupported_routed_precision(cpu, kind):
    with pytest.raises(pytest.fail.Exception, match="only A4W4"):
        lm.LatentSymmBuffer(cpu, 2, 3, 2, 64, 64, mma_type=kind)
    assert not hasattr(lm, "bf16_latent_mega_moe")
    with pytest.raises(pytest.fail.Exception, match="only supports inference"):
        lm.LatentSymmBuffer(cpu, 2, 3, 2, 64, 64, need_grad=True)


def test_latent_requires_projections(cpu):
    with pytest.raises(TypeError, match="latent_hidden"):
        lm.LatentSymmBuffer(cpu, 2, 3, 2, intermediate_hidden=64)
    with pytest.raises(TypeError, match="unexpected keyword argument 'hidden'"):
        lm.LatentSymmBuffer(cpu, 2, 3, 2, latent_hidden=64, intermediate_hidden=64, hidden=128)
    for width in (None, 0, 131072):
        with pytest.raises(pytest.fail.Exception, match="latent_hidden"):
            lm.LatentSymmBuffer(cpu, 2, 3, 2, latent_hidden=width, intermediate_hidden=64)
    b = lm.LatentSymmBuffer(cpu, 2, 3, 2, 64, 64)
    op = lm.fp8_fp4_latent_mega_moe
    with pytest.raises(TypeError, match="routed_expert_down_proj"):
        op(None, None, None, b, x=None)
    with pytest.raises(TypeError, match="routed_expert_up_proj"):
        op(None, None, None, b, x=None, routed_expert_down_proj=None)
    assert not hasattr(lm, "mega_moe") and not hasattr(lm, "SymmBuffer")


@pytest.mark.parametrize("explicit,expected", [(None, None), (2.0, 2.0)])
def test_quantized_clamp_default_and_override(cpu, monkeypatch, explicit, expected):
    b = lm.LatentSymmBuffer(cpu, 2, 3, 2, 64, 64)
    inputs = {k: cpu_input(t) for k, t in make_case(0, 3, 128, 64).items()}

    def route(y, *args, **kw):
        assert kw["activation_clamp"] == expected
        y.zero_()

    monkeypatch.setattr(api._engine, "fp8_fp4_mega_moe", route)
    lm.fp8_fp4_latent_mega_moe(torch.empty_like(inputs["x"]), None, None, b, activation_clamp=explicit, **inputs)


def test_buffer_signature_matches_megamoe():
    from inspect import signature

    original = signature(buffer.SymmBuffer).parameters
    latent = signature(lm.LatentSymmBuffer).parameters
    assert list(latent) == ["latent_hidden" if name == "hidden" else name for name in original]
    for old, new in zip(original.values(), latent.values()):
        assert old.kind == new.kind
        if old.name != "activation":
            assert old.default == new.default


def test_norm_and_eps_selected_per_forward(cpu, monkeypatch):
    b = lm.LatentSymmBuffer(cpu, 2, 3, 2, 64, 64)
    x = torch.ones(3, 128, dtype=torch.bfloat16)
    down = torch.eye(64, 128, dtype=x.dtype)
    up = down.t().contiguous()
    out = torch.empty_like(x)
    monkeypatch.setattr(api._engine, "fp8_fp4_mega_moe", lambda y, *args, **kw: y.fill_(2))
    opts = dict(x=x, routed_expert_down_proj=unit_scale(down), routed_expert_up_proj=unit_scale(up))
    for kwargs, expected in [
        ({}, 2.0),
        (dict(routed_expert_norm=torch.ones(64, dtype=x.dtype)), 1.0),
        (dict(routed_expert_norm=torch.ones(64, dtype=x.dtype), rms_norm_eps=12.0), 0.5),
        ({}, 2.0),
    ]:
        lm.fp8_fp4_latent_mega_moe(out, None, None, b, **opts, **kwargs)
        assert torch.all(out[:, :64] == expected)
    with pytest.raises(ValueError, match="rms_norm_eps"):
        lm.fp8_fp4_latent_mega_moe(out, None, None, b, rms_norm_eps=0, **opts)
