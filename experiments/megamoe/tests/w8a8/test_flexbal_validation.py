# Copyright (c) 2026, Lu Lu

"""CPU checks for FlexBal storage aliasing and per-call registered addresses."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def test_flexbal_storage_spans():
    from deep_ep_experimental.megamoe.validation import validate_flexbal_outputs, validate_weight_grad_out

    x, y, stats, plane, slab = [torch.empty(32) for _ in range(5)]
    # Disjoint views of an input allocation still share storage with that input.
    with pytest.raises(ValueError, match="separate storage"):
        validate_flexbal_outputs((x[:8],), x[8:], None, collect_ranges=True)
    for bad in (x[16:], y[16:]):
        with pytest.raises(ValueError, match="Cumulative stats"):
            validate_flexbal_outputs((x[:8],), y[:8], bad, collect_ranges=False)
    assert not validate_flexbal_outputs((x,), y, None, collect_ranges=False)
    spans = validate_flexbal_outputs((x[:8],), y[:8], stats[:8], collect_ranges=True)
    weights = tuple(torch.empty(8) for _ in range(4))

    def validate(*dests):
        return validate_weight_grad_out(dests, slab.dtype, weights, (plane[:8],), True, input_ranges=spans)

    a, b, c, d = slab.split(8)
    assert validate(a, b) == (a, b)
    assert validate(a, b, c, d) == (a, b, c, d)
    for bad in (x[8:16], y[8:16], stats[8:16], plane[8:16], slab[4:12]):
        with pytest.raises(ValueError, match="overlap"):
            validate(a, b, c, bad)


def test_flexbal_forward_addresses_are_invocation_local(monkeypatch):
    from deep_ep_experimental.megamoe import _w8a8_api as w8a8_api, _w8a8_flexbal as op

    slab = torch.empty(512, dtype=torch.uint8)
    owner = w8a8_api.W8A8Buffer.__new__(w8a8_api.W8A8Buffer)
    owner._symmetric_weight_range = (slab.data_ptr(), 0x400000, slab.nbytes)
    owner._symmetric_weight_layer_bytes = 256
    calls = []
    lookup = owner._symmetric_weight_addresses

    def observe(planes):
        calls.append(len(planes))
        return lookup(planes)

    owner._symmetric_weight_addresses = observe
    addresses = []

    def descriptor(owner, mapping, q1, q2, **options):
        addresses.append(options["symmetric_weights"])
        return q1, q2, (object(), object())

    monkeypatch.setattr(op, "_physical_weight_planes", descriptor)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=object), raising=False)
    allocations = SimpleNamespace(remember=lambda _: None)

    def snapshot(layer):
        planes = layer.split(32)
        weights = tuple(
            SimpleNamespace(forward_pair=planes[i : i + 2], dgrad_pair=planes[i + 2 : i + 4]) for i in (0, 4)
        )
        return weights

    first, second = map(snapshot, slab.split(256))
    with pytest.raises(ValueError, match="one layer"):
        op._require_symmetric_weights(owner, (first[0], second[1]))
    calls.clear()
    launches = []
    for pair in (first, second):
        placement = SimpleNamespace(uses_physical=True, mapping=object())
        _, placement._forward_addresses = op._require_symmetric_weights(owner, pair)
        launches.append((pair, placement))
    for pair, placement in reversed(launches):
        op._execution_weights(
            owner, pair[0].forward_pair, pair[1].forward_pair, placement, allocations, direct_home=True
        )
        assert not hasattr(placement, "_forward_addresses")
    assert calls == [8, 8]
    assert addresses == [tuple(0x400000 + base + offset for offset in (0, 32, 128, 160)) for base in (256, 0)]

    # Even a placement with stale forward data must recheck the unpacked dgrad tensors.
    placement._forward_addresses = addresses[-1]
    op._execution_weights(owner, first[0].dgrad_pair, first[1].dgrad_pair, placement, allocations, backward=True)
    assert addresses[-1] == tuple(0x400000 + offset for offset in (64, 96, 192, 224))
    with pytest.raises(ValueError, match="registered"):
        op._execution_weights(
            owner,
            tuple(t.clone() for t in first[0].dgrad_pair),
            tuple(t.clone() for t in first[1].dgrad_pair),
            placement,
            allocations,
            backward=True,
        )
    assert calls == [8, 8, 4, 4]
