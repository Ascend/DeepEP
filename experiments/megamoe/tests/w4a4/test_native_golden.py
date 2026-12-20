"""CPU checks. Keep all ranks and routes, reduce H/I only for the dense matmuls."""

from types import SimpleNamespace

import numpy as np
import pytest

from deep_ep_experimental.megamoe import benchmark, golden, reference
from deep_ep_experimental.megamoe.benchmark import inputs, load_config

EP = 64
BATCHES = (32, 64, 128, 256, 512, 1024)


def round_mx(x, *, fp4):
    """Independent arithmetic oracle using the spacing in each exponent interval."""
    blocks = x.reshape(-1, 32)
    peak = np.abs(blocks).max(axis=1, keepdims=True)
    ratio = peak * np.float32(1 / 7.25) if fp4 else np.maximum(peak, 1e-4) / 448
    fraction, exponent = np.frexp(ratio)
    scale = np.ldexp(np.ones_like(peak), exponent - (fraction == 0.5))
    scaled = blocks / scale
    _, power = np.frexp(scaled)
    step = np.ldexp(np.ones_like(peak), np.maximum(power - 2, -1) if fp4 else np.maximum(power - 4, -9))
    limit = 6 if fp4 else 448
    return (np.clip(np.rint(scaled / step) * step, -limit, limit) * scale).reshape(x.shape)


def projection(x, w1, w2, weight=None, *, fp4=False):
    first = reference.bf16(round_mx(x, fp4=fp4) @ w1.T)
    gate, up = np.split(first, 2, axis=1)
    gate = np.minimum(gate, 10)
    # Bound only the exponential to avoid overflow on large negative gate values.
    activated = gate / (1 + np.exp(np.minimum(-gate, 80))) * np.clip(up, -10, 10)
    if weight is not None:
        activated *= weight[:, None]
    return reference.bf16(round_mx(activated, fp4=fp4) @ w2.T)


def expected_output(cfg, rank, bs, routing, selected):
    model, seed = cfg["model"], cfg["seed"]
    local = model["num_experts"] // EP
    x, ids, weights = inputs(cfg, rank, bs, routing, world=EP)
    x, ids, weights = x[selected], ids[selected], weights[selected]
    result = np.zeros_like(x)
    for owner in np.unique(ids // local):
        raw = reference.make_weights(local, 64, 64, seed + int(owner))
        for expert in range(local):
            tok, slot = np.where(ids == owner * local + expert)
            if tok.size:
                w1, w2 = (reference.unpack_weight((w[expert], sf[expert])) for w, sf in raw)
                result[tok] += projection(x[tok], w1, w2, weights[tok, slot], fp4=True)
    raw = reference.make_weights(1, 64, 64, seed + 100000, weight_bits=8)
    w1, w2 = (reference.unpack_weight(pair, weight_bits=8)[0] for pair in raw)
    result += projection(x, w1, w2)
    return reference.bf16(result)


@pytest.mark.parametrize("local", [6, 7])
@pytest.mark.parametrize("bs", BATCHES)
def test_flash_ep64_golden(local, bs):
    cfg = load_config(f"deepseek_v4_1_flash_ep64_e{local}", numerics="deepgemm-a4w4")
    assert cfg["model"] == dict(
        hidden=5120, intermediate_hidden=2304, num_experts=EP * local, num_topk=6, num_shared_experts=1
    )
    assert tuple(cfg["bs_values"]) == BATCHES
    assert cfg["shared_weight_bits"] == 8
    # Exercise the full EP64 routing pattern, reducing only the cost of CPU matrix products.
    cfg["model"].update(hidden=64, intermediate_hidden=64)
    spec = golden.contract(cfg, EP, bs, "fp8", "balanced", 3)
    assert spec["routed_mode"] == "a4w4" and spec["route_weight_before_quant"]
    assert spec["activation_clamp"] == 10
    ranks = [EP - 1, 0]
    generated = golden.generate(cfg, spec, ranks, workers=1, chunk_tokens=2)
    base, extra = divmod(bs * 6, local)
    for rank in ranks:
        output, counts, selected = generated[rank]
        np.testing.assert_array_equal(selected, [0, (bs - 1) // 2, bs - 1])
        # All sources contribute to counts, even when only three outputs are sampled.
        np.testing.assert_array_equal(counts, base + (np.arange(local) < extra))
        np.testing.assert_array_equal(output, expected_output(cfg, rank, bs, "balanced", selected))


@pytest.mark.parametrize("routing", ["random", "skewed"])
def test_full_tokens_with_hot_or_empty_experts(routing):
    cfg = load_config("deepseek_v4_1_flash_ep64_e7", "8", numerics="deepgemm-a4w4")
    cfg["model"].update(hidden=64, intermediate_hidden=64)
    spec = golden.contract(cfg, EP, 8, "fp8", routing, 0)
    results = golden.generate(cfg, spec, [0, EP - 1], workers=2, chunk_tokens=3)
    for rank in (0, EP - 1):
        output, counts, selected = results[rank]
        np.testing.assert_array_equal(selected, np.arange(8))
        np.testing.assert_array_equal(output, expected_output(cfg, rank, 8, routing, selected))
        if routing == "skewed":
            expert_ids = rank * len(counts) + np.arange(len(counts))
            np.testing.assert_array_equal(counts, (expert_ids < 6) * EP * 8)


def test_native_and_legacy_golden_cache_are_disjoint(tmp_path):
    cfg = load_config("deepseek_v4_1_flash_ep64_e6", numerics="deepgemm-a4w4")
    cfg["model"].update(hidden=64, intermediate_hidden=64)
    a4 = golden.prepare(cfg, EP, 32, [0], tmp_path, workers=1, check_tokens=2)
    assert a4["input"] == "fp8"
    legacy = golden.contract(dict(cfg, numerics="legacy"), EP, 32, "fp8", "balanced", 2)
    assert golden.cache_path(tmp_path, a4, 0) != golden.cache_path(tmp_path, legacy, 0)
    with pytest.raises(FileNotFoundError, match="Golden missing"):
        golden.load(tmp_path, legacy, 0)
    with pytest.raises(ValueError, match="A4W4"):
        golden.contract(cfg, EP, 32, "bf16", "balanced", 2)
    output, counts, selected = golden.load(tmp_path, a4, 0)
    np.testing.assert_array_equal(selected, [0, 31])
    assert np.isfinite(output).all() and counts.sum() == 32 * 6


@pytest.mark.parametrize("width", [5120, 2304])
def test_flash_mxfp4_packing_and_shared_scales(width):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, width)).astype(np.float32)
    x *= np.repeat(np.exp2(np.arange(width // 32) % 16 - 8), 32)
    x[0] = 0
    x[1, :32] = np.resize([0.25, -0.75, 1.25, 1.75, 2.5, 3.5, 5, 7.25], 32)
    packed, scales = reference.quantize_deepgemm(x, fp4=True)
    assert packed.dtype == scales.dtype == np.uint8
    assert packed.shape == (4, width // 2) and scales.shape == (4, width // 32)
    assert not scales[0].any() and not packed[0].any()
    np.testing.assert_array_equal(packed[1, :4], [0xA0, 0x42, 0x64, 0x76])
    np.testing.assert_array_equal(reference.unpack_weight((packed, scales)), round_mx(x, fp4=True))
    fp8, shared_scales = reference.quantize_deepgemm(x)
    assert not np.array_equal(shared_scales, scales)
    np.testing.assert_array_equal(reference.dequantize_input(fp8, shared_scales), round_mx(x, fp4=False))


@pytest.mark.parametrize("rows", [1, 2, 8, 16, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025])
def test_routed_projection_boundaries(rows):
    rng = np.random.default_rng(rows)
    x = reference.bf16(rng.normal(size=(rows, 64)))
    raw = reference.make_weights(1, 64, 64, 91)
    w1, w2 = (reference.unpack_weight(w)[0] for w in raw)
    w1 *= 32  # Exercise the upper gate clamp and both up bounds.
    weights = np.resize(np.array([0.0, -0.37, 1.0, 0.15], np.float32), rows)
    actual = reference.expert_forward(
        reference.unpack_weight(reference.quantize_deepgemm(x, fp4=True)),
        w1,
        w2,
        route_weight=weights,
        route_weight_before_quant=True,
        routed_mode="a4w4",
        activation_clamp=10.0,
    )
    np.testing.assert_array_equal(actual, projection(x, w1, w2, weights, fp4=True))
    assert not actual[::4].any()


def test_activation_scale_boundaries_and_invalid_inputs():
    x = np.zeros((1, 96), np.float32)
    x[0, 0] = 7.25
    x[0, 32] = np.nextafter(np.float32(7.25), np.float32(8))
    _, fp4_sf = reference.quantize_deepgemm(x, fp4=True)
    np.testing.assert_array_equal(fp4_sf, [[127, 128, 0]])

    x[0, 0] = 448
    x[0, 32] = np.nextafter(np.float32(448), np.float32(449))
    _, fp8_sf = reference.quantize_deepgemm(x)
    np.testing.assert_array_equal(fp8_sf, [[127, 128, 105]])
    for invalid in (np.full((1, 32), np.inf), np.zeros((1, 31)), np.zeros((1, 0))):
        with pytest.raises(ValueError, match="Finite"):
            reference.quantize_deepgemm(invalid, fp4=True)


def test_missing_routed_row_fails_even_with_correct_counts(tmp_path, monkeypatch):
    # A single missing route can be hidden by a small batch-wide error.
    config = load_config("deepseek_v4_1_flash_ep64_e6", numerics="deepgemm-a4w4")
    config["model"].update(hidden=320, intermediate_hidden=320)
    bs = 512
    spec = golden.prepare(config, EP, bs, [0], tmp_path, routing="skewed", workers=1)
    expected, counts, _ = golden.load(tmp_path, spec, 0)
    forward = reference.expert_forward

    def shared_only(x, w1, w2, **kwargs):
        if kwargs["route_weight"] is not None:
            return np.zeros_like(x)
        return forward(x, w1, w2, **kwargs)

    monkeypatch.setattr(reference, "expert_forward", shared_only)
    wrong, received, _ = golden.generate(config, spec, [0], workers=1)[0]
    np.testing.assert_array_equal(received, counts)

    def tensor(values):
        t = SimpleNamespace(numpy=lambda: values)
        t.float = t.cpu = lambda: t
        return t

    def check(output):
        return benchmark.accuracy(
            config,
            0,
            EP,
            bs,
            tensor(output),
            tensor(received),
            0,
            "skewed",
            tensor(7 + 2 * received),
            group=SimpleNamespace(all_gather=lambda report, stage: [report]),
            golden_dir=tmp_path,
            input_kind="fp8",
        )[0]

    assert check(expected)["passed"]
    single = expected.copy()
    single[0] = wrong[0]
    assert golden.compare(single, expected)["passed"]
    report = check(single)
    assert report["counts_equal"] and report["cumulative_counts_equal"]
    assert report["relative_rmse"] < report["relative_rmse_limit"]
    assert report["max_token_relative_rmse"] > report["token_relative_rmse_limit"]
    assert report["worst_token_index"] == 0 and not report["passed"]
    report = check(wrong)
    assert report["relative_rmse"] > report["relative_rmse_limit"] and not report["passed"]
    single[0, 0] = np.nan
    assert not check(single)["passed"]
