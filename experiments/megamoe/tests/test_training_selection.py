# Copyright (c) 2026, Lu Lu

"""Host-only checks for unified single-_C W8A8/BF16 selection and route_weight_before_gmm2."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deep_ep_experimental.megamoe import api, balancing, _w8a8 as w8a8_api


@pytest.mark.parametrize("positional", [True, False])
@pytest.mark.parametrize("flexbal", [False, True])
def test_w8a8_training_uses_unified_w8a8_buffer(monkeypatch, positional, flexbal):
    monkeypatch.setattr(w8a8_api.W8A8Buffer, "__init__", lambda *a, **kw: None)
    monkeypatch.setattr(w8a8_api.W8A8Buffer, "__del__", lambda _: None)
    args = (object(), 64, 512, 6, 4096, 2048)
    options = {"need_grad": True, "flexbal": flexbal}
    if positional:
        args += (0, "fp8xfp8")
    else:
        options["mma_type"] = "fp8xfp8"
    buf = api.SymmBuffer(*args, **options)
    assert isinstance(buf, api.SymmBuffer)
    assert type(buf) is w8a8_api.W8A8Buffer
    assert inspect.signature(api.SymmBuffer).parameters["flexbal"].default is False
    assert inspect.signature(api.SymmBuffer).parameters["route_weight_before_gmm2"].default is None


def test_bf16_flexbal_routes_to_balanced_bf16_buffer(monkeypatch):
    monkeypatch.setattr(balancing.BalancedBF16Buffer, "__init__", lambda *a, **kw: None)
    monkeypatch.setattr(balancing.BalancedBF16Buffer, "__del__", lambda _: None)
    buf = api.SymmBuffer(object(), 64, 512, 6, 4096, 2048, mma_type="bf16xbf16", need_grad=True, flexbal=True)
    assert isinstance(buf, api.SymmBuffer)
    assert type(buf) is balancing.BalancedBF16Buffer


@pytest.mark.parametrize("mma,training", [("bf16xbf16", True), ("bf16xbf16", False), ("fp8xfp4", False)])
def test_native_bf16_and_w4a8_keep_symm_buffer(monkeypatch, mma, training):
    monkeypatch.setattr(api.SymmBuffer, "__init__", lambda *a, **kw: None)
    monkeypatch.setattr(api.SymmBuffer, "__del__", lambda _: None)
    buf = api.SymmBuffer(mma_type=mma, need_grad=training)
    assert type(buf) is api.SymmBuffer
    assert buf._training_api is None


@pytest.mark.parametrize("mode", ["w8a8_train", "bf16_train"])
def test_w8a8_inference_requires_full_wheel(monkeypatch, mode):
    monkeypatch.setattr(api, "build_mode", lambda: mode)
    with pytest.raises(RuntimeError, match="inference"):
        api.SymmBuffer(mma_type="fp8xfp8", need_grad=False)


def test_reject_non_boolean_selection():
    with pytest.raises(TypeError, match="flexbal"):
        api.SymmBuffer(mma_type="fp8xfp8", need_grad=True, flexbal=1)


def test_route_weight_before_gmm2_validation(monkeypatch):
    group = SimpleNamespace(size=lambda: 8)
    ext = SimpleNamespace(
        build_mode="full",
        training_udma_qps=lambda: 32,
        w8a8_default_udma_stages=31,
        _inference_max_recv_tokens=lambda *a: 2048,
    )
    monkeypatch.setattr(api, "StoreGroup", SimpleNamespace)
    monkeypatch.setattr(api, "build_mode", lambda: "full")
    monkeypatch.setattr(api, "_extension", lambda: ext)
    monkeypatch.setattr(w8a8_api, "_extension", lambda: ext)

    class Checked(Exception):
        pass

    def check(g, stage, error, config=None):
        if error:
            raise ValueError(error)
        raise Checked(config)

    monkeypatch.setattr(api, "collective_check", check)
    monkeypatch.setattr(w8a8_api, "collective_check", check)

    # Training rejects route_weight_before_gmm2=False
    with pytest.raises(ValueError, match="route_weight_before_gmm2"):
        api.SymmBuffer(
            group,
            16,
            128,
            2,
            1024,
            256,
            mma_type="bf16xbf16",
            need_grad=True,
            max_recv_tokens=256,
            route_weight_before_gmm2=False,
        )
    with pytest.raises(ValueError, match="route_weight_before_gmm2"):
        api.SymmBuffer(group, 16, 128, 2, 1024, 256, mma_type="fp8xfp8", need_grad=True, route_weight_before_gmm2=False)
    # W4A8 rejects route_weight_before_gmm2=True
    with pytest.raises(ValueError, match="route_weight_before_gmm2|W4A8"):
        api.SymmBuffer(group, 16, 128, 2, 1024, 256, mma_type="fp8xfp4", need_grad=False, route_weight_before_gmm2=True)
    # BF16 and W8A8 inference accept both False (default) and True (train-infer unity)
    for mma in ("bf16xbf16", "fp8xfp8"):
        for pre in (False, True):
            with pytest.raises(Checked):
                api.SymmBuffer(
                    group, 16, 128, 2, 1024, 256, mma_type=mma, need_grad=False, route_weight_before_gmm2=pre
                )


@pytest.mark.parametrize("phase", ["both", "forward", "backward", "backward_recompute"])
def test_offline_shared_phase_reaches_both_quantizers(monkeypatch, phase):
    pytest.importorskip("torch")
    from deep_ep_experimental.megamoe import _w8a8_autograd

    routed, shared = Mock(), Mock()
    monkeypatch.setattr(_w8a8_autograd, "prepare_weights", routed)
    monkeypatch.setattr(_w8a8_autograd, "prepare_bundled_shared_weights", shared)
    w1, w2 = SimpleNamespace(device="cpu"), object()
    pair = (object(), object())
    assert api.prepare_w8a8_weights(w1, w2, phase=phase, shared_weights=pair) is shared.return_value
    routed.assert_called_once_with(w1, w2, "2d", phase=phase)
    shared.assert_called_once_with(routed.return_value, pair, "cpu", phase=phase)
