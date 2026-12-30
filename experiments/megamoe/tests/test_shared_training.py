# Copyright (c) 2026, DeepEP contributors
"""Shared FFN folding, master views and inverse destination layouts."""

import pytest
import torch

from deep_ep_experimental.megamoe._shared_training import fold, geometry, prepare, restore_grads, unfold


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("s,f", [(1, 64), (2, 32), (2, 96), (8, 64)])
def test_shared_planes(s, f, legacy):
    h = 128
    w1 = torch.arange(s * 2 * f * h).reshape(s, 2 * f, h)
    w2 = torch.arange(s * f * h).reshape(s, h, f)
    masters = tuple(w.mT.contiguous() if legacy else w for w in (w1, w2))
    a, b = fold(*masters)
    assert torch.equal(a[0], torch.cat([v for part in range(2) for v in w1.chunk(2, 1)[part]]))
    assert torch.equal(b[0], torch.cat(list(w2), 1))
    if s == 1 and not legacy:
        assert a is w1 and b is w2
    for original, grad in zip(masters, unfold(a, b, geometry(*masters))):
        assert torch.equal(original, grad)


@pytest.mark.parametrize("legacy", [False, True])
def test_decoupled_master_and_gradients(legacy):
    x = torch.empty(3, 64, dtype=torch.bfloat16)
    sx = torch.empty(3, 128, dtype=x.dtype, requires_grad=True)
    weights = (torch.randn(2, 192, 128), torch.randn(2, 128, 96))
    a, b = tuple((w.mT.contiguous() if legacy else w).requires_grad_() for w in weights)
    targets = [torch.empty(1), torch.empty(1), torch.empty_like(a), torch.empty_like(b)]
    u, v, dest, extra = prepare(2, x, torch.empty_like(x), a, b, sx, None, targets, prepared=True)
    assert u.data_ptr() == a.data_ptr() and v.data_ptr() == b.data_ptr()
    assert extra[0] is sx and extra[1].shape == sx.shape
    du, dv = fold(a.detach(), b.detach())
    torch.autograd.backward((u, v), (du, dv))
    restore_grads(extra[2], (du, dv))
    assert torch.equal(a.grad, a) and torch.equal(b.grad, b)
    assert torch.equal(targets[2], a) and torch.equal(targets[3], b)
    with pytest.raises(ValueError, match="shared_x"):
        prepare(2, x, torch.empty_like(x), a, b, None, None, None)
    with pytest.raises(ValueError, match="overlap"):
        prepare(2, x, torch.empty_like(x), a, b, sx, sx.detach(), None)


def test_prepared_shared_mx_planes(monkeypatch):
    from types import SimpleNamespace
    from deep_ep_experimental.megamoe import prepare_shared_w8a8_weights
    from deep_ep_experimental.megamoe._prepared_w8a8 import PreparedW8A8Weight

    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("MX scale dtype unavailable")
    stream = SimpleNamespace(record_event=lambda: None)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)

    def matrix(n, k):
        values = torch.arange(2 * n * k).reshape(2, n, k).to(torch.uint8).view(torch.float8_e4m3fn)
        scale = torch.ones(2, n, k // 64, 2, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        return PreparedW8A8Weight((values, scale), None, stream, None)

    w1, w2 = matrix(128, 192), matrix(192, 64)
    packed = prepare_shared_w8a8_weights(w1, w2)
    expected = fold(w1.forward_pair[0].view(torch.uint8), w2.forward_pair[0].view(torch.uint8))
    assert torch.equal(packed.forward[0].view(torch.uint8), expected[0][0])
    assert torch.equal(packed.forward[2].view(torch.uint8), expected[1][0])
