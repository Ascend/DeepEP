"""Regression checks for the Latent CPU Golden and the original MegaMoE acceptance criteria."""

import argparse

import numpy as np
import pytest

import latent_golden as lg
from deep_ep_experimental.latent_megamoe import golden, reference as mx


def options(tmp_path, mode, *extra):
    parser = argparse.ArgumentParser()
    lg.add_arguments(parser)
    return parser.parse_args(
        [
            "--mode",
            mode,
            "--widths",
            "128",
            "64",
            "--batch",
            "5",
            "--local-experts",
            "2",
            "--topk",
            "2",
            "--golden-dir",
            str(tmp_path),
            *extra,
        ]
    )


def blocked_projection(x, weight):
    # Use PyTorch's E4M3 decoder and explicit group scales, independently of unpack_weight.
    import torch

    def decode(q, sf):
        v = torch.from_numpy(q).view(torch.float8_e4m3fn).float().numpy()
        scales = np.exp2(sf.reshape(len(q), -1).astype(np.float32) - 127)
        return v * scales.repeat(32, axis=1)

    a, b = decode(*mx.quantize_input(x)), decode(*weight)
    acc = np.zeros((len(a), len(b)), dtype=np.float32)
    for k in range(0, a.shape[1], 32):
        pair = np.zeros_like(acc)
        for start in (k, k + 16):
            products = a[:, None, start : start + 16] * b[None, :, start : start + 16]
            exp = np.frexp(np.abs(products).max(axis=2))[1] - 19
            integers = np.ldexp(products, -exp[..., None]).astype(np.int32)
            pair += np.ldexp(integers.sum(axis=2).astype(np.float32), exp)
        exp = np.frexp(np.maximum(abs(acc), abs(pair)))[1] - 24
        total = np.ldexp(acc, -exp).astype(np.int32) + np.ldexp(pair, -exp).astype(np.int32)
        acc = np.ldexp(total.astype(np.float32), exp)
    return mx.bf16(acc)


def test_projection_rounding_and_tail():
    x = lg.dense((257, 192), 100)
    w = lg.projection_weight(64, 192, 101)
    x[:, :32] *= 32
    x[0] = 0
    np.testing.assert_array_equal(lg.project(x, w), blocked_projection(x, w))


def test_mx_accumulator_truncates_signed_products_and_aligns_blocks():
    # Each term is an exact FP32 product. BLAS would retain the low terms.
    x = np.ones((1, 64), dtype=np.float32)
    w = np.zeros((64, 64), dtype=np.float32)
    w[:, :3] = [1, -(2.0**-19), -1]
    w[:, 16] = 1
    w[:, 32] = -(2.0**-24)
    np.testing.assert_array_equal(lg.mx_dot.matmul(x, w), np.ones((1, 64), dtype=np.float32))


def test_rms_uses_vector_reduction_and_one_reciprocal():
    x = mx.bf16(lg.dense((64, 2048), 42))
    norm = mx.bf16(np.linspace(0.25, 1.5, 2048, dtype=np.float32))
    lanes = np.zeros((len(x), 64), dtype=np.float32)
    for block in np.split(x, 32, axis=1):
        lanes += block * block
    for _ in range(6):
        lanes = lanes.reshape(len(x), -1, 2).sum(-1)
    var = lanes / np.float32(2048) + np.float32(1e-5)
    inv = (1 / np.sqrt(var.astype(np.float64))).astype(np.float32)
    np.testing.assert_array_equal(lg.normalize(x, norm), mx.bf16(x * inv * norm))


def test_combine_uses_slot_order_even_when_expert_ids_are_unsorted(monkeypatch):
    case = lg.make_case(0, 1, 128, 64)
    case["x"] = mx.bf16(case["x"])
    monkeypatch.setattr(mx, "expert_forward", lambda x, *args, **kwargs: np.ones_like(x))
    ids = np.array([[0, 2, 1]], dtype=np.int32)
    weights = np.array([[1.0, -1.0, 2.0**-25]], dtype=np.float32)
    combined, _, _ = lg.oracle(case, ids, weights, 256, 4, a4w4=True)
    np.testing.assert_array_equal(combined, np.full((1, 64), 2.0**-25, dtype=np.float32))


def test_token_diagnostic_preserves_mixed_error_policy():
    from verify_ep import outlier_report

    expected = np.zeros((3, 64), dtype=np.float32)
    actual = np.zeros((5, 64), dtype=np.float32)
    actual[0, 1] = 0.009
    actual[2, 2] = 0.02
    actual[4, 3] = np.nan
    selected = np.array([0, 2, 4])
    report = golden.compare(actual[selected], expected)
    assert not report["passed"]
    assert outlier_report(actual, (expected, None, selected), report) == [2, 4]


def test_ep8_missing_reports_cannot_pass(tmp_path):
    from summarize_ep8 import summarize

    assert not summarize(tmp_path)
    assert len((tmp_path / "summary.csv").read_text().splitlines()) == 5


def test_ep8_nonfinite_rank_cannot_be_hidden_by_finite_maxima(tmp_path):
    import csv
    import json
    from summarize_ep8 import summarize

    case = tmp_path / "w4a4_8192"
    case.mkdir()
    reports = [
        dict(
            rank=r,
            mode="w4a4",
            total_tokens=8192,
            checked_token_count=8192,
            passed=True,
            finite=True,
            counts_equal=True,
            cumulative_counts_equal=True,
            shared_fused=True,
            parity=dict(finite=True, passed=True, relative_rmse=0),
            max_mixed_error=0,
            relative_rmse=0,
            outlier_tokens=[],
        )
        for r in range(8)
    ]
    reports[2].update(
        passed=False, finite=False, outlier_tokens=list(range(768)), max_mixed_error=None, relative_rmse=None
    )
    (case / "accuracy.json").write_text(json.dumps(reports))
    assert not summarize(tmp_path)
    with (tmp_path / "summary.csv").open(newline="") as stream:
        row = list(csv.DictReader(stream))[1]
    assert row["passed"] == "False" and row["nonfinite_ranks"] == "1"
    assert row["outlier_tokens"] == "768" and row["max_mixed"] == row["max_rmse"] == ""


@pytest.mark.parametrize("mode", ["w4a4", "w4a8"])
@pytest.mark.parametrize("batch", [700, 8192])
def test_kimi_ep8_contract(mode, batch):
    parser = argparse.ArgumentParser()
    lg.add_arguments(parser)
    args = parser.parse_args(["--mode", mode, "--kimi-widths", "--batch", str(batch), "--local-experts", "72"])
    spec = lg.contract(args, 8, 7)
    assert spec["bs"] == batch and spec["norm"] and spec["check_tokens"] == 0
    assert spec["model"] == dict(
        hidden=4352,
        latent_hidden=2048,
        intermediate_hidden=2048,
        num_experts=576,
        num_topk=16,
        num_shared_experts=2,
        shared_weight_bits=8,
        shared_intermediate=2048,
    )


@pytest.mark.parametrize("mode", ["w4a4", "w4a8"])
def test_routed_two_rounding_points(tmp_path, mode):
    """Expand each stage without calling the shared FFN or the composed device implementation."""
    args = options(tmp_path, mode, "--no-shared", "--no-norm")
    spec = lg.prepare(args, 2, 0)
    actual, counts, selected = golden.load(tmp_path, spec, 0)
    np.testing.assert_array_equal(selected, np.arange(5))
    case, ids, prob = lg.inputs(spec, 0)

    def rounded(x):
        if mode == "w4a4":
            return mx.unpack_weight(mx.quantize_input_fp4(x))
        return mx.dequantize_input(*mx.quantize_input(x))

    x = rounded(blocked_projection(mx.bf16(case["x"]), case["routed_expert_down_proj"]))
    result = np.zeros_like(x)
    bits = lg.BITS[mode]
    for expert in range(4):
        rows, slots = np.where(ids == expert)
        if not len(rows):
            continue
        raw = lg.routed_weights(expert, 64, 256, bits)
        l1, l2 = (mx.unpack_weight(w, weight_bits=bits) for w in raw)
        gate, up = np.split(mx.bf16(x[rows] @ l1.T), 2, axis=1)
        act = rounded(mx.bf16(gate / (1 + np.exp(-gate)) * up))
        result[rows] += mx.bf16(act @ l2.T) * prob[rows, slots, None]
    np.testing.assert_array_equal(actual, blocked_projection(mx.bf16(result), case["routed_expert_up_proj"]))
    all_ids = np.concatenate([lg.routes(r, 5, 4, 2)[0] for r in range(2)])
    np.testing.assert_array_equal(counts, np.bincount(all_ids.ravel(), minlength=4)[:2])


@pytest.mark.parametrize("routing", ["latent", "balanced", "random", "skewed"])
def test_masked_global_counts_and_rank_lengths(tmp_path, routing):
    args = options(tmp_path, "w4a8", "--masked", "--routing", routing, "--no-shared")
    for rank in range(2):
        spec = lg.prepare(args, 2, rank)
        y, counts, rows = golden.load(tmp_path, spec, rank)
        assert len(rows) == 5 - rank
        np.testing.assert_array_equal(y[0], 0)
        ids = np.concatenate([lg.local_routes(spec, src)[0] for src in range(2)])
        assert np.count_nonzero(ids >= 0) == 11
        expected = [np.count_nonzero(ids == ex) for ex in range(rank * 2, rank * 2 + 2)]
        np.testing.assert_array_equal(counts, expected)


def test_cache_integrity_and_isolation(tmp_path, monkeypatch):
    args = options(tmp_path, "w4a4")
    spec = lg.prepare(args, 2, 0)
    path = golden.cache_path(tmp_path, spec, 0)
    monkeypatch.setattr(lg, "generate", lambda *_: pytest.fail("must reuse existing Golden"))
    assert lg.prepare(args, 2, 0) == spec
    for args2 in [
        options(tmp_path, "w4a8"),
        options(tmp_path, "w4a4", "--no-norm"),
        options(tmp_path, "w4a4", "--no-shared"),
        options(tmp_path, "w4a4", "--routing", "random"),
        options(tmp_path, "w4a4", "--activation-clamp", "0.5"),
        options(tmp_path, "w4a4", "--widths", "192", "64"),
    ]:
        assert path != golden.cache_path(tmp_path, lg.contract(args2, 2, 0), 0)
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["output"][0, 0] += 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="Invalid Golden"):
        lg.prepare(args, 2, 0)


def test_single_outlier_and_cumulative_stats(tmp_path):
    spec = dict(bs=1, check_tokens=0)
    y = np.ones((1, 2048), dtype=np.float32)
    counts = np.array([3, 7])
    cached = y, counts, np.array([0])
    stats = 7 + 2 * counts

    def score(actual, first=counts, cumulative=stats):
        return golden.rank_report(spec, 0, tmp_path, cached, actual, first, cumulative)

    assert score(y)["passed"]
    assert not score(y, first=counts + 1)["passed"]
    assert not score(y, cumulative=stats - 7)["passed"]
    actual = y.copy()
    actual[0, 0] = 2
    report = score(actual)
    assert report["relative_rmse"] < 0.04
    assert not report["passed"] and report["bad_elements"] == 1
    assert report["max_mixed_error"] > 0.1
    actual[0, 0] = np.nan
    assert not score(actual)["passed"]


@pytest.mark.parametrize("routing", ["balanced", "random", "skewed"])
def test_real_projections_match_original_a8w4_golden(tmp_path, monkeypatch, routing):
    """Same projected input, routes and owner weights on both sides, with H != D."""
    args = options(tmp_path, "w4a8", "--routing", routing, "--no-norm", "--no-shared")
    spec = lg.contract(args, 2, 0)
    model = spec["model"]
    d = model["latent_hidden"]
    config = dict(model=dict(model, hidden=d), seed=spec["seed"])
    sources = [lg.inputs(spec, rank) for rank in range(2)]

    def projected_inputs(config, rank, bs, routing, *, world):
        case, ids, prob = sources[rank]
        return blocked_projection(mx.bf16(case["x"]), case["routed_expert_down_proj"]), ids, prob

    def owner_weights(expert, hidden, intermediate, bits):
        owner, idx = divmod(expert, 2)
        raw = mx.make_weights(2, hidden, intermediate, config["seed"] + owner, weight_bits=bits)
        return tuple((w[idx], scale[idx]) for w, scale in raw)

    with monkeypatch.context() as patch:
        patch.setattr(lg.benchmark, "inputs", projected_inputs)
        expected = golden.generate(config, dict(spec, model=config["model"]), [0, 1], workers=1)
    monkeypatch.setattr(lg, "routed_weights", owner_weights)
    for rank in range(2):
        y, counts, selected = lg.generate(spec, rank)
        combined, original_counts, original_selected = expected[rank]
        up = sources[rank][0]["routed_expert_up_proj"]
        np.testing.assert_array_equal(y, blocked_projection(combined, up))
        np.testing.assert_array_equal(counts, original_counts)
        np.testing.assert_array_equal(selected, original_selected)


@pytest.mark.parametrize("bits", [4, 8])
def test_quantized_shared_is_independent_of_routed_precision(tmp_path, bits):
    args = options(tmp_path, "w4a4", "--shared-weight-bits", str(bits), "--shared-intermediate", "128")
    spec = lg.contract(args, 2, 0)
    data, ids, prob = lg.inputs(spec, 0)
    case = {k: mx.bf16(v) if isinstance(v, np.ndarray) else v for k, v in data.items()}
    _, shared, _ = lg.oracle(case, ids, prob, 256, 4, a4w4=True, shared_bits=bits)
    x = mx.dequantize_input(*mx.quantize_input(case["x"]))
    first, second = [mx.unpack_weight(data[k], weight_bits=bits) for k in ("shared_l1_weights", "shared_l2_weights")]
    expected = np.zeros_like(x)
    for w1, w2 in zip(first, second):
        gate, up = np.split(mx.bf16(x @ w1.T), 2, axis=-1)
        act = mx.bf16(gate / (1 + np.exp(-gate)) * up)
        expected += mx.bf16(mx.dequantize_input(*mx.quantize_input(act)) @ w2.T)
    np.testing.assert_array_equal(shared, mx.bf16(expected))
    other = lg.contract(
        options(tmp_path, "w4a4", "--shared-weight-bits", "4" if bits == 8 else "8", "--shared-intermediate", "128"),
        2,
        0,
    )
    assert golden.cache_path(tmp_path, spec, 0) != golden.cache_path(tmp_path, other, 0)
