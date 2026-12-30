"""Host-only framework compatibility checks for the unified W8A8/BF16 API."""

from inspect import signature
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deep_ep_experimental import megamoe
from deep_ep_experimental.megamoe import api, _w8a8_api as w8a8_api


torch = pytest.importorskip("torch")


def test_framework_import_paths():
    from deep_ep_experimental.megamoe import _w8a8, _w8a8_flexbal
    from deep_ep_experimental.megamoe.flexbal import FlexBalTrain

    assert FlexBalTrain is megamoe.FlexBalTrain
    assert hasattr(_w8a8, "PreparedW8A8Weight")
    assert hasattr(_w8a8, "_quantize")
    assert hasattr(_w8a8, "enqueue_shared_forward")
    assert hasattr(_w8a8, "enqueue_shared_backward")
    assert hasattr(_w8a8_flexbal, "_PreparedWeightsWithShared")


def test_framework_signature_detection():
    options = signature(megamoe.SymmBuffer).parameters
    initializer = signature(megamoe.SymmBuffer.__init__).parameters
    assert list(initializer.values()) == [initializer["self"], *options.values()]
    for name, value in signature(w8a8_api.W8A8Buffer.__init__).parameters.items():
        if name != "self":
            assert options[name] == value
    assert "redispatch_x" in options
    assert "route_weight_before_gmm2" in options
    for op in (
        megamoe.prepare_w8a8_weights,
        megamoe.prepare_shared_w8a8_weights,
        megamoe.prepare_quantized_w8a8_weights,
        megamoe.register_w8a8_weights,
    ):
        assert signature(op) == signature(getattr(w8a8_api, op.__name__))


def test_prepare_explicit_none(monkeypatch):
    prepare = Mock()
    monkeypatch.setattr(w8a8_api, "prepare_w8a8_weights", prepare)
    w1, w2 = object(), object()
    assert megamoe.prepare_w8a8_weights(w1, w2, sym_buffer=None) is prepare.return_value
    prepare.assert_called_once_with(w1, w2, sym_buffer=None)


@pytest.mark.parametrize("mode", ["w8a8_train", "full"])
def test_unbalanced_buffer_accepts_framework_config(monkeypatch, mode):
    """Stop at the configuration collective before acquiring a device."""
    group = object.__new__(megamoe.StoreGroup)
    group._size = 32
    ext = SimpleNamespace(build_mode=mode, training_udma_qps=lambda: 32, w8a8_default_udma_stages=31)
    monkeypatch.setattr(api, "build_mode", lambda: mode)
    monkeypatch.setattr(api, "_extension", lambda: ext)
    monkeypatch.setattr(w8a8_api, "_extension", lambda: ext)
    monkeypatch.setattr(w8a8_api.W8A8Buffer, "__del__", lambda self: None)

    class Checked(Exception):
        pass

    def check(group, stage, error, config):
        assert stage == "configuration"
        if error:
            raise ValueError(error)
        raise Checked

    monkeypatch.setattr(api, "collective_check", check)
    monkeypatch.setattr(w8a8_api, "collective_check", check)
    args = (group, 256, 4096, 8, 3584, 1792, 1, "fp8xfp8")
    options = dict(
        need_grad=True,
        flexbal=False,
        shared_weight_quant="1d",
        flexbal_proportional=False,
        flexbal_fixed_owner=False,
        flexbal_cost_ns=None,
        flexbal_owner_push=False,
        flexbal_planner="device",
        flexbal_locality_quota=False,
        symmetric_weight_layers=0,
        fuse_shared_and_redispatch=False,
    )
    with pytest.raises(Checked):
        api.SymmBuffer(*args, **options)
    options["flexbal_proportional"] = True
    with pytest.raises(ValueError, match="[Ff]lex[Bb]al"):
        api.SymmBuffer(*args, **options)


@pytest.mark.parametrize("bs,override", [(4, False), (2, False), (2, True)])
def test_ordinary_training_views(monkeypatch, bs, override):
    """Full-batch autograd must receive the leaves; short batches still scatter gradients."""
    from deep_ep_experimental.megamoe import _w8a8 as fast

    monkeypatch.setattr(w8a8_api.W8A8Buffer, "__del__", lambda self: None)
    b = object.__new__(w8a8_api.W8A8Buffer)
    b.flexbal, b._w8a8_training, b.hidden = False, True, 128
    b._training_api = w8a8_api._calls
    b._runtime = SimpleNamespace(ensure_alive=lambda: None, closed=True)
    b.x = torch.ones(4, b.hidden, dtype=torch.bfloat16, requires_grad=True)
    b.topk_idx = torch.arange(8, dtype=torch.int32).reshape(4, 2)
    b.topk_weights = torch.ones(4, 2, requires_grad=True)
    x = torch.zeros(bs, b.hidden, dtype=torch.bfloat16, requires_grad=True) if override else None
    y = torch.empty(bs, b.hidden, dtype=torch.bfloat16)
    run = Mock()
    monkeypatch.setattr(fast, "run", run)
    megamoe.fp8_fp4_mega_moe(y, object(), object(), b, x=x)
    inp, ids, prob = run.call_args.args[1:4]
    if bs == 4:
        assert inp is b.x and ids is b.topk_idx and prob is b.topk_weights
    if override:
        assert inp is x
    assert torch.equal(ids, b.topk_idx[:bs])
    source = x if override else b.x
    dx, dp = torch.autograd.grad(inp.sum() + prob.sum(), (source, b.topk_weights))
    for grad in (dx, dp):
        assert grad[:bs].eq(1).all() and grad[bs:].eq(0).all()


@pytest.mark.parametrize("balanced", [False, True])
def test_fast_wheel_dispatches_both_training_calls(monkeypatch, balanced):
    from deep_ep_experimental.megamoe import _w8a8, _w8a8_flexbal

    monkeypatch.setattr(api, "build_mode", lambda: "w8a8_train")
    monkeypatch.setattr(w8a8_api.W8A8Buffer, "__init__", lambda *args, **kwargs: None)
    monkeypatch.setattr(w8a8_api.W8A8Buffer, "__del__", lambda self: None)
    b = api.SymmBuffer(mma_type="fp8xfp8", need_grad=True, flexbal=balanced)
    assert type(b) is w8a8_api.W8A8Buffer
    b.flexbal, b._w8a8_training, b.hidden = balanced, True, 128
    b._training_api = w8a8_api._calls
    b._runtime = SimpleNamespace(ensure_alive=lambda: None, closed=True)
    b.x = torch.empty(4, b.hidden, dtype=torch.bfloat16)
    b.topk_weights = b.topk_idx = torch.empty(4, 2)
    y, w1, w2, provider = torch.empty_like(b.x), object(), object(), Mock()
    run = Mock(return_value=(y, object()))
    monkeypatch.setattr(_w8a8_flexbal if balanced else _w8a8, "run", run)
    assert api.mega_moe(b.x, b.topk_idx, b.topk_weights, w1, w2, b) is run.return_value
    assert api.fp8_fp4_mega_moe(y, w1, w2, b, backward_weights_provider=provider) is None
    assert run.call_count == 2
    assert run.call_args.kwargs["backward_weights_provider"] is provider
    if balanced:
        assert run.call_args.kwargs["return_counts"] is False
        separate = torch.empty_like(y)
        assert api.fp8_fp4_mega_moe(y, w1, w2, b, shared_out=separate) is run.return_value
        assert run.call_args.kwargs["shared_out"] is separate
    else:
        for call in run.call_args_list:
            assert "return_counts" not in call.kwargs
            assert call.kwargs.get("shared_x") is None and call.kwargs.get("shared_out") is None


@pytest.mark.parametrize("h,f", [(192, 64), (128, 64)])
@pytest.mark.parametrize("row_major", [False, True])
@pytest.mark.parametrize("phase", ["both", "backward_recompute"])
def test_shared_quantized_weight_views(monkeypatch, h, f, row_major, phase):
    from deep_ep_experimental.megamoe import _w8a8 as impl
    from deep_ep_experimental.megamoe._w8a8 import PreparedW8A8Weight

    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("MX scale dtype unavailable")
    stream = SimpleNamespace(record_event=object)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: stream), raising=False)

    def pair(n, k, raw=False):
        q = torch.empty((1, k, n) if raw else (1, n, k), dtype=torch.float8_e4m3fn)
        scale = torch.empty((1, k // 64, n, 2) if raw else (1, n, k // 64, 2), dtype=torch.float8_e8m0fnu)
        return q, scale

    a = PreparedW8A8Weight(pair(2 * f, h, row_major), pair(h, 2 * f), stream, object(), row_major)
    b = PreparedW8A8Weight(
        pair(h, f, row_major) if phase == "both" else None, pair(f, h), stream, object(), row_major and phase == "both"
    )
    planes = megamoe.prepare_shared_w8a8_weights(a, b)
    original = a.forward_pair + (b.forward_pair or ()) + a.dgrad_pair + b.dgrad_pair
    assert [t.data_ptr() for t in planes.forward + planes.dgrad] == [t.data_ptr() for t in original]
    assert planes.dgrad[0].shape == (h, 2 * f)
    assert planes.dgrad[1].shape == (h, 2 * f // 32)
    assert planes.forward[1].ndim == (3 if row_major else 2)
    buffer = SimpleNamespace(
        num_shared_experts=1,
        shared_precision="mxfp8",
        shared_forward=None,
        shared_backward=None,
        hidden=h,
        _device=planes.forward[0].device,
    )
    if phase == "both":
        impl.validate_shared(buffer, torch.empty(1, 2 * f, h), torch.empty(1, h, f), Mock(), planes)
    actual = impl._shared_backward_pairs(planes, True)
    assert [t.data_ptr() for t in actual] == [t.data_ptr() for t in a.forward_pair + a.dgrad_pair + b.dgrad_pair]
