# Copyright (c) 2026, Lu Lu

"""Byte-level contract for prequantized inputs. No device or quantizer required."""

from types import SimpleNamespace

import pytest
import torch

from deep_ep_experimental.megamoe import prepare_quantized_w8a8_weights as prepare


@pytest.fixture(autouse=True)
def producer(monkeypatch):
    stream = SimpleNamespace(record_event=object)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: stream), raising=False)
    return stream


def pair(e, r, c, column):
    shape = (e, r // 64, c, 2) if column else (e, r, c // 64, 2)
    return (
        torch.randint(256, (e, r, c), dtype=torch.uint8).view(torch.float8_e4m3fn),
        torch.randint(256, shape, dtype=torch.uint8).view(torch.float8_e8m0fnu),
    )


def alias(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert a.data_ptr() == b.data_ptr()
        assert torch.equal(a.view(torch.uint8).flatten(), b.view(torch.uint8).flatten())


@pytest.mark.parametrize("h,f", [(3584, 1792), (256, 192), (192, 64)])
@pytest.mark.parametrize("phase", ["backward", "backward_recompute"])
def test_shared_from_column(h, f, phase, producer):
    w1, w2 = pair(1, 2 * f, h, True), pair(1, h, f, True)
    first = pair(1, 2 * f, h, False) if phase == "backward_recompute" else None
    out = prepare(w1, w2, expert_kind="shared", phase=phase, forward_w1=first)
    assert out.stream is producer and out.ready is not None
    alias(out.forward, first or ())
    w1q, w1s, w2q, w2s = [x.view(torch.uint8) for x in out.dgrad]
    # Independent reference: transpose the entire matrix, then split the columns.
    for result, src in zip((w1q, w1s), w1):
        before = src[0].view(torch.uint8).transpose(0, 1).contiguous().flatten(1)
        assert result.is_contiguous()
        for half, expected in enumerate(before.chunk(2, 1)):
            assert torch.equal(result[half * h : (half + 1) * h], expected)
    assert torch.equal(w2q, w2[0][0].view(torch.uint8).T)
    assert torch.equal(w2s, w2[1][0].view(torch.uint8).transpose(0, 1).flatten(1))


def test_shared_forward_aliases():
    a, b = pair(1, 384, 256, False), pair(1, 256, 192, False)
    result = prepare(a, b, expert_kind="shared", phase="forward")
    alias(result.forward, (*a, *b))
    assert not result.dgrad


@pytest.mark.parametrize("phase", ["forward", "backward", "backward_recompute"])
def test_routed_aliases(phase, producer):
    fwd = phase == "forward"
    a, b = pair(3, 256, 384, fwd), pair(3, 192, 256, fwd)
    extra = pair(3, 256, 384, True) if phase == "backward_recompute" else None
    first, second = prepare(a, b, expert_kind="routed", phase=phase, forward_w1=extra)
    assert first.stream is second.stream is producer
    assert first.ready is second.ready
    for out, raw, forward in ((first, a, a if fwd else extra), (second, b, b if fwd else None)):
        assert out.forward_row_major == (forward is not None)
        if forward is None:
            assert out.forward_pair is None
        else:
            alias(out.forward_pair, forward)
        if fwd:
            assert out.dgrad_pair is None
        else:
            alias(out.dgrad_pair, raw)


def test_bad_inputs():
    a, b = pair(1, 256, 256, True), pair(1, 256, 128, True)

    def check(**kwargs):
        prepare(**dict(dict(w1=a, w2=b, expert_kind="shared", phase="backward"), **kwargs))

    for bad in (
        dict(phase="unknown"),
        dict(expert_kind="both"),
        dict(forward_w1=a),
        dict(phase="backward_recompute"),
        dict(phase="backward_recompute", forward_w1=a),
        dict(w1=pair(1, 256, 256, False)),
        dict(w1=(a[0].transpose(1, 2), a[1])),
        dict(w1=(a[0], a[1].to("meta"))),
        dict(w2=pair(2, 256, 128, True)),
    ):
        with pytest.raises(ValueError):
            check(**bad)
    for bad in (None, (a[0],), (a[0], a[1].view(torch.uint8)), (a[0].float(), a[1])):
        with pytest.raises(TypeError):
            check(w1=bad)
