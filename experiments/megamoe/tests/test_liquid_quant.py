"""Independent arithmetic checks for the LiquidQuant packed representation."""

import numpy as np
import pytest

from deep_ep_experimental.megamoe.liquid_quant import (
    LiquidQuantWeights,
    matmul_reference,
    quantize_activations,
    quantize_weights,
)


def test_paper_wraparound_example():
    # Section 4: code=15, step=15, min=-104 -> 121, without byte carry.
    weights = LiquidQuantWeights(
        np.array([[0x0F]], np.uint8),
        np.array([[[15, 24]]], np.uint8),
        np.ones(1, np.float32),
        2,
    )
    np.testing.assert_array_equal(weights.int8(), [[121, -104]])


def test_protective_range_all_minimum_maximum_pairs():
    minimum, maximum = np.triu_indices(239)
    values = np.stack((minimum - 119, maximum - 119), axis=-1).astype(np.int16)
    step = np.maximum(1, np.rint((values[:, 1] - values[:, 0]) / 15)).astype(np.uint8)
    codes = np.clip(np.rint((values - values[:, :1]) / step[:, None]), 0, 15).astype(np.uint8)
    packed = (codes[:, 0] | (codes[:, 1] << 4))[:, None]
    params = np.stack((step, (128 + values[:, 0]).astype(np.uint8)), axis=-1)[:, None, :]
    weights = LiquidQuantWeights(packed, params, np.ones(len(values), np.float32), 2)
    expected = codes.astype(np.int16) * step[:, None] + values[:, :1]
    np.testing.assert_array_equal(weights.int8().astype(np.int16), expected)
    assert np.max(step) == 16
    assert expected.min() >= -128 and expected.max() <= 127


def test_zero_constant_and_random_channels():
    rng = np.random.default_rng(42)
    source = rng.normal(size=(2, 7, 128)).astype(np.float32)
    source[0, 0] = 0
    source[0, 1] = 3
    source[1, 1] = -3
    weights = quantize_weights(source)
    assert weights.packed.shape == (2, 7, 64)
    assert weights.group_params.shape == (2, 7, 2, 2)
    assert weights.channel_scale.shape == (2, 7)
    np.testing.assert_array_equal(weights.dequantize()[0, 0], source[0, 0])
    np.testing.assert_allclose(weights.dequantize()[0, 1], source[0, 1], rtol=1e-7)
    np.testing.assert_allclose(weights.dequantize()[1, 1], source[1, 1], rtol=1e-7)
    # Check against arithmetic subtraction, independent of the XOR decoder.
    low = (weights.packed & 15).astype(np.int16)
    high = (weights.packed >> 4).astype(np.int16)
    codes = np.stack((low, high), axis=-1).reshape(source.shape)
    step = np.repeat(weights.group_params[..., 0], 64, axis=-1).astype(np.int16)
    minimum = np.repeat(weights.group_params[..., 1], 64, axis=-1).astype(np.int16) - 128
    np.testing.assert_array_equal(weights.int8(), codes * step + minimum)


def test_integer_gmm_epilogue():
    rng = np.random.default_rng(3)
    weights = quantize_weights(rng.normal(size=(19, 128)).astype(np.float32))
    x = rng.normal(size=(5, 128)).astype(np.float32)
    x[0] = 0
    qx, scale = quantize_activations(x)
    actual = matmul_reference(qx, scale, weights)
    expected = (qx.astype(np.float64) * scale[:, None]) @ weights.dequantize().astype(np.float64).T
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=3e-6)
    np.testing.assert_array_equal(actual[0], 0)


@pytest.mark.parametrize("shape,group_size", [((2, 63), 64), ((2, 64), 3), ((0, 64), 64)])
def test_invalid_weight_shapes(shape, group_size):
    with pytest.raises(ValueError):
        quantize_weights(np.zeros(shape, np.float32), group_size)


def test_reject_nonfinite():
    with pytest.raises(ValueError):
        quantize_weights(np.full((2, 64), np.inf, np.float32))
    with pytest.raises(ValueError):
        quantize_activations(np.full((2, 64), np.nan, np.float32))


@pytest.mark.parametrize("k", [1024, 1536, 4096])
def test_ep32_pair_layout_and_channel_multiplier(k):
    from deep_ep_experimental.megamoe.liquid_quant import ep32_metadata, decode_ep32_pairs
    x = np.random.default_rng(k).normal(size=(2, 96, k)).astype(np.float32)
    x[0, 0] = 0
    x[1, :, ::2] = -3.0
    x[1, :, 1::2] = 3.0
    w = quantize_weights(x)
    meta = ep32_metadata(w, 1 / 128)
    assert meta.nbytes == np.prod(x.shape) // 32
    np.testing.assert_array_equal(decode_ep32_pairs(w.packed, meta), w.int8())
    words = meta.reshape(2, -1)[:, -8 * 96:].view('<u8')
    np.testing.assert_array_equal(words >> 32, 0)
    np.testing.assert_array_equal(words.astype('<u4').view('<f4'), w.channel_scale / 128)


def test_calibrated_two_projections_with_partial_saturation():
    from deep_ep_experimental.megamoe.liquid_quant import calibrated_forward
    from deep_ep_experimental.megamoe.reference import bf16

    rng = np.random.default_rng(128)
    x = rng.normal(0, 0.6, size=(9, 1024)).astype(np.float32)
    w1 = quantize_weights(rng.normal(0, 0.02, (384, 1024)))
    w2 = quantize_weights(rng.normal(0, 0.02, (64, 192)))

    def mm(x, w, factor):
        q = np.clip(np.rint(bf16(x) * factor), -128, 127).astype(np.int64)
        dot = q @ w.int8().astype(np.int64).T
        # Independent oracle for FIX's ten explicit mantissa bits.
        mantissa, exponent = np.frexp(w.channel_scale / factor)
        scale = np.ldexp(np.floor(mantissa * 2048) / 2048, exponent)
        return bf16(dot.astype(np.float32) * scale)

    gate, up = np.split(mm(x, w1, 128), 2, axis=-1)
    ref = mm(gate / (1 + np.exp(-gate)) * up, w2, 256)
    np.testing.assert_array_equal(calibrated_forward(x, w1, w2), ref)


def test_liquid_golden_cache_is_disjoint():
    from deep_ep_experimental.megamoe.benchmark import load_config
    from deep_ep_experimental.megamoe.golden import contract

    cfg = load_config("model_1", "448")
    base = contract(cfg, 32, 448, "bf16", "balanced", 4)
    cfg["liquid"] = True
    liquid = contract(cfg, 32, 448, "bf16", "balanced", 4)
    assert base["reference_sha256"] != liquid["reference_sha256"]
    assert base["numerical_contract"] != liquid["numerical_contract"]
    with pytest.raises(ValueError):
        contract(cfg, 32, 256, "bf16", "balanced", 4)


@pytest.mark.parametrize("bs,min_rows,max_rows", [(448, 179, 180), (512, 204, 205)])
def test_e640_balanced_geometry(bs, min_rows, max_rows):
    from deep_ep_experimental.megamoe.benchmark import inputs, load_config

    cfg = load_config("e640")
    assert cfg["bs_values"] == [448, 512]
    assert cfg["model"] == dict(hidden=4096, intermediate_hidden=1536, num_experts=640, num_topk=8,
                                num_shared_experts=0)
    cfg["model"]["hidden"] = 64  # Routing does not depend on the activation values.
    counts = np.zeros(640, dtype=np.int64)
    for rank in range(32):
        _, ids, _ = inputs(cfg, rank, bs, "balanced", world=32)
        counts += np.bincount(ids.ravel(), minlength=640)
    assert (counts.min(), counts.max()) == (min_rows, max_rows)
    np.testing.assert_array_equal(counts.reshape(32, 20).sum(axis=1), np.full(32, bs * 8))


@pytest.mark.parametrize("shape", [(512, 768), (2, 512, 2048), (3, 1024, 768)])
def test_liquid_column_panels_match_k64_codes(shape):
    from deep_ep_experimental.megamoe.liquid_quant import pair_k32_planes

    *batch, n, half_k = shape
    packed = np.random.default_rng(32).integers(0, 256, shape, np.uint8)
    prepared = pair_k32_planes(packed)
    # Apply the NPU NZ permutation and read one 256-channel by K64 panel.
    nz = prepared.reshape(*batch, n, half_k // 16, 16).swapaxes(-2, -3).copy()
    panels = nz.reshape(*batch, n // 256, half_k // 32, 256, 32)
    channels = panels.swapaxes(-2, -3).reshape(*batch, n, half_k // 32, 32)
    codes = np.stack((channels & 15, channels >> 4), axis=-2).reshape(*batch, n, half_k * 2)
    np.testing.assert_array_equal(codes[..., 0::2], packed & 15)
    np.testing.assert_array_equal(codes[..., 1::2], packed >> 4)


@pytest.mark.parametrize("bs,digest", [
    (448, "9729734a7fa3f3f43b63975cd337be84b80d06bb89039cdbe7ed03f48b7ca5c9"),
    (512, "d789b1d8cec5a4ab2de51b36122d757bda6dcd48badd2918a7496fa5a616e09e"),
])
def test_ep32_ref_balanced(bs, digest):
    # moe-comm-bench f5e22919, ref-balanced, seed=0, hot_multiplier_x2=2.
    import hashlib
    from deep_ep_experimental.megamoe.benchmark import inputs, load_config
    cfg = load_config("e640")
    cfg["model"]["hidden"] = 64
    ids = np.stack([inputs(cfg, rank, bs, "ref-balanced", world=32)[1] for rank in range(32)])
    assert hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest() == digest


@pytest.mark.parametrize("up,n,k", [(True, 3072, 4096), (False, 4096, 1536)])
def test_packtail_record(up, n, k):
    from deep_ep_experimental.megamoe.packtail import bundle
    from deep_ep_experimental.megamoe.liquid_quant import decode_ep32_pairs
    rng = np.random.default_rng(42)
    w = rng.integers(0, 256, (1,n,k//2), dtype=np.uint8)
    meta = rng.integers(0, 256, (1,n,k//64,2), dtype=np.uint8)
    # Limit step to 1..8 and minimum to 0..127 so packed products cannot carry across bytes.
    groups = meta.reshape(-1)[:k//256*6*n].reshape(k//256,3,n,2)
    groups[:,0] &= 0x77
    groups[:,1:] &= 0x7f
    records, fix = bundle(w, meta, up)
    rec = records.reshape(n//256,k//128,17408)
    planes = rec[...,:16384].reshape(n//256,k//128,2,256,32).transpose(0,3,1,2,4)
    codes = np.stack((planes & 15, planes >> 4), axis=-2).reshape(n,k//64,64)
    params = rec[...,16384:].reshape(n//256,k//128,2,256,2).transpose(2,0,3,1,4).reshape(2,n,k//64,1)
    out = ((codes * params[0] + params[1]) ^ 128).view(np.int8).reshape(n,k)
    idx = np.arange(n)
    if up:
        idx = idx.reshape(2,-1,128).transpose(1,0,2).ravel()
    np.testing.assert_array_equal(out, decode_ep32_pairs(w,meta)[0,idx])
    np.testing.assert_array_equal(fix.ravel()[-8*n:].reshape(n,8), meta.ravel()[-8*n:].reshape(n,8)[idx])


def test_buffered_token_scales_are_applied_before_swiglu():
    from deep_ep_experimental.megamoe.liquid_quant import calibrated_forward
    rng = np.random.default_rng(60)
    w1 = quantize_weights(rng.normal(0, 0.08, (128, 64)))
    w2 = quantize_weights(rng.normal(0, 0.08, (64, 64)))
    q = np.repeat(rng.integers(-127, 128, (1, 64), dtype=np.int8), 4, axis=0)
    s = np.array([1/128, 1/512, 1/1024, 1/64], np.float32)
    token = calibrated_forward(q, w1, w2, token_scale=s)
    expected = calibrated_forward(q.astype(np.float32) / 128, w1, w2)
    np.testing.assert_array_equal(token[0], expected[0])
    np.testing.assert_array_equal(token[::-1], calibrated_forward(q, w1, w2, token_scale=s[::-1]))
    assert len(np.unique(token, axis=0)) == 4
    for invalid in (s[:2], s * 0, -s, s + np.inf):
        with pytest.raises(ValueError):
            calibrated_forward(q, w1, w2, token_scale=invalid)


def test_token_golden_contract():
    from deep_ep_experimental.megamoe.benchmark import load_config
    from deep_ep_experimental.megamoe.golden import contract
    cfg = dict(load_config("e640"), liquid=True)
    for bs in (1, 256, 448, 512):
        spec = contract(cfg, 32, bs, "int8", "ref-balanced", 0)
        assert spec["numerical_contract"] == "liquid_k64_token_int8_v1"
        if bs > 256:
            assert spec != contract(cfg, 32, bs, "bf16", "ref-balanced", 0)
        for routing in ("balanced", "random", "skewed", "random-balanced"):
            other = contract(cfg, 32, bs, "int8", routing, 0)
            assert other["numerical_contract"] == spec["numerical_contract"]
            assert other != spec
