"""CPU-only checks of the numerical boundaries shared by the Wave entry points."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api, benchmark, golden, mhc, reference as ref


@pytest.mark.parametrize(
    "paths,expected",
    [
        ([[False, "mte_optimized"]], "shmem_mte"),
        ([(False, "mte_legacy"), (False, "mte_optimized")], "shmem_mte"),
        ([(True, "mte_optimized")], "ll"),
        ([(False, "urma")], "urma"),
        ([(False, "mte_optimized"), (False, "urma")], "mixed"),
        ([(True, "mte_optimized"), (False, "mte_optimized")], "mixed"),
    ],
)
def test_benchmark_device_communication(paths, expected):
    assert benchmark._device_communication(paths) == expected


@pytest.mark.parametrize("paths", [[], [(False, "")], [(True, "urma")]])
def test_benchmark_rejects_missing_or_inconsistent_paths(paths):
    with pytest.raises(ValueError, match="execution path"):
        benchmark._device_communication(paths)


def test_mx_thresholds_and_signed_ties():
    # All groups except the first are homogeneous. Moving by one FP32 ULP
    # must affect only the exponent of the corresponding group.
    x = np.zeros((1, 6, 32), np.float32)
    x[0, 0, :8] = [-0.25, 0.25, -0.75, -1.25, 1.75, 2.5, -3.5, 5]
    x[0, 0, -1] = 7.25
    x[0, 1] = np.nextafter(np.float32(7.25), np.float32(8))
    x[0, 2] = 448
    x[0, 3] = np.nextafter(np.float32(448), np.float32(449))
    x[0, 5] = 2.0**-124  # The FP4 scale ratio underflows the normal FP32 exponent range.
    data, sf = ref.quantize_deepgemm(x.reshape(1, -1), fp4=True)
    np.testing.assert_array_equal(data[0, :4], [0x08, 0xAA, 0x44, 0x6E])
    np.testing.assert_array_equal(sf, [[127, 128, 133, 133, 0, 0]])
    _, fp8_sf = ref.quantize_deepgemm(x.reshape(1, -1))
    np.testing.assert_array_equal(fp8_sf, [[122, 122, 127, 128, 105, 105]])
    with pytest.raises(ValueError):
        ref.quantize_deepgemm(x[..., :-1])


@pytest.mark.parametrize("mode,soft", [("a4w4", False), ("a8w4", False), ("a8w4", True)])
def test_route_weight_enters_swiglu_before_mx_rounding(mode, soft):
    rows = np.array([[1, -4, 7, 0.5], [-2, 3, -1, 5]], dtype=np.float32)
    x = np.tile(rows, (1, 16))
    eye = np.eye(64, dtype=np.float32)
    w = np.array([-0.31, 0.0], dtype=np.float32)
    output = ref.expert_forward(
        x,
        np.vstack([eye, -eye]),
        eye,
        route_weight=w,
        route_weight_before_quant=True,
        routed_mode=mode,
        activation_clamp=2,
        soft_clamp=soft,
    )
    gate = 2 * np.tanh(x / 2) if soft else np.minimum(x, 2)
    up = -gate if soft else np.clip(-x, -2, 2)
    values = gate * up / (1 + np.exp(-gate)) * w[:, None]
    encoded = ref.quantize_deepgemm(values, fp4=mode == "a4w4")
    expected = ref.unpack_weight(encoded, weight_bits=4 if mode == "a4w4" else 8)
    np.testing.assert_array_equal(output, expected)
    assert np.any(output[0]) and not np.any(output[1])


@pytest.mark.parametrize("mode", ["a4w4", "a8w4"])
def test_post_weighting_preserves_routed_mx_precision(mode):
    x = ref.bf16(np.linspace(-3, 3, 3 * 64).reshape(3, 64))
    eye = np.eye(64, dtype=np.float32)
    weights = np.array([0.37, -0.69, 0.0], dtype=np.float32)
    value = x / (1 + np.exp(-x)) * x
    if mode == "a4w4":
        hidden = ref.unpack_weight(ref.quantize_deepgemm(value, fp4=True))
    else:
        hidden = ref.dequantize_input(*ref.quantize_input(value))
    actual = ref.expert_forward(x, np.vstack([eye, eye]), eye, route_weight=weights, routed_mode=mode)
    np.testing.assert_array_equal(actual, hidden * weights[:, None])


@pytest.mark.parametrize("mode", ["a4w4", "a8w4"])
def test_ep64_preset_override_does_not_change_inputs(mode, tmp_path, monkeypatch):
    config = benchmark.load_config(f"ep64_ll_{mode}_e384")
    pre = golden.contract(config, 64, 32, None, "balanced", 0)
    config["route_weight_before_quant"] = False
    post = golden.contract(config, 64, 32, None, "balanced", 0)
    assert pre["route_weight_before_quant"] and not post["route_weight_before_quant"]
    assert pre["input"] == post["input"] == "fp8" and pre["deepgemm_input"] and post["deepgemm_input"]
    assert pre["activation_clamp"] == post["activation_clamp"] == 10
    assert golden.cache_path(tmp_path, pre, 0) != golden.cache_path(tmp_path, post, 0)
    from deep_ep_experimental.megamoe import backend

    monkeypatch.setattr(backend, "_ll_resources", lambda world: True)
    monkeypatch.setattr(api, "_extension", lambda: SimpleNamespace(ll_device_supported=lambda: True))
    for policy in (pre, post):
        assert benchmark._needs_hccl(policy, 64, 8, 32)
        assert not benchmark._needs_hccl(policy, 8, 8, 32)
    monkeypatch.setattr(backend, "_ll_resources", lambda world: False)
    assert not benchmark._needs_hccl(post, 64, 8, 32)


@pytest.mark.parametrize("shared", [False, True])
def test_post_a8w4_panel_has_independent_activation_scale(shared, tmp_path):
    cfg = benchmark.load_config("ep64_ll_a8w4_e384")
    cfg["route_weight_before_quant"] = False
    panel = golden.contract(cfg, 64, 32, "fp8", "balanced", 0)
    ordinary = golden.contract(cfg, 64, 32, "fp8", "balanced", 0, panel=False)
    assert panel["deepgemm_input"] == ordinary["deepgemm_input"]
    assert panel["panel_quant"] and not ordinary["panel_quant"]
    assert golden.cache_path(tmp_path, panel, 0) != golden.cache_path(tmp_path, ordinary, 0)
    # SiLU(2) * 2.125 exceeds the native MaxExp scale's finite range.
    x = np.ones((1, 64), np.float32)
    eye = np.eye(64, dtype=np.float32)
    w1 = np.vstack([2 * eye, eye + np.roll(eye, 1, axis=1) + 0.125 * np.roll(eye, 2, axis=1)])
    weight = None if shared else [0.5]
    for spec, expected in ((ordinary, 3.5), (panel, 3.75)):
        out = ref.expert_forward(x, w1, eye, shared=shared, route_weight=weight, panel=spec["panel_quant"])
        np.testing.assert_array_equal(out, expected if shared else expected / 2)


@pytest.mark.parametrize("capacity,kind", [(1126, "fp8"), (1024, "bf16")])
def test_post_golden_fallback_without_panel(capacity, kind):
    config = benchmark.load_config("ep64_ll_a8w4_e384")
    config["route_weight_before_quant"] = False
    args = (config, 64, 32, kind, "balanced", 0)
    assert golden.contract(*args, capacity=capacity) == golden.contract(*args, capacity=capacity, panel=False)


@pytest.mark.parametrize("preweight", [False, True])
def test_soft_clamp_retains_small_signals(preweight):
    # A large finite limit leaves these lanes unchanged in FP32. The
    # naive exp(2*x/L)-1 formula would round every numerator to zero.
    x = np.full((2, 64), [[1.0], [-0.125]], dtype=np.float32)
    down = np.eye(64, dtype=np.float32)
    up = np.vstack((down, down))
    params = dict(route_weight_before_quant=preweight, route_weight=np.array([0.5, -0.5], np.float32))
    expected = ref.expert_forward(x, up, down, **params)
    actual = ref.expert_forward(x, up, down, activation_clamp=2.0**30, soft_clamp=True, **params)
    assert np.all(expected != 0)
    np.testing.assert_array_equal(actual, expected)


def test_rms_rounding_and_worst_row():
    # First channel is halfway between two BF16 values. Normalizing in
    # FP32 before rounding the sum would give 0.62890625 instead of 0.625.
    x = np.array([[1.00390625, 0.249, 3.015625, 0.18]], np.float32)
    actual = ref.combine_rms_norm(x, np.ones(4), 1e-4)
    np.testing.assert_array_equal(actual, [[0.625, 0.15625, 1.890625, 0.11279296875]])
    expected = np.ones((100, 4), np.float32)
    predicted = expected.copy()
    predicted[-1] *= 1.125
    assert ref.row_relative_rmse(predicted, expected) == 0.125


@pytest.mark.parametrize("pre", [False, True])
def test_golden_uses_fp8_for_shared_with_no_local_routes(monkeypatch, pre):
    model = dict(hidden=64, intermediate_hidden=64, num_experts=2, num_topk=1, num_shared_experts=1)
    cfg = dict(model=model, seed=81, numerics="deepll-a4w4", route_weight_before_quant=pre, rms_eps=1e-5)
    x = ref.bf16(np.linspace(-1, 1, 192).reshape(3, 64))
    ids = np.zeros((3, 1), dtype=np.int32)
    monkeypatch.setattr(benchmark, "inputs", lambda *args, **kwargs: (x, ids, np.zeros_like(ids, dtype=np.float32)))
    spec = golden.contract(cfg, 2, 3, "fp8", "skewed", 0)
    actual, counts, _ = golden.generate(cfg, spec, [1], workers=1)[1]
    np.testing.assert_array_equal(counts, [0])
    shared = ref.make_weights(1, 64, 64, 100081, weight_bits=8)
    a, b = (ref.unpack_weight(pair, weight_bits=8)[0] for pair in shared)
    decoded = ref.dequantize_input(*ref.quantize_deepgemm(x))
    y = ref.expert_forward(decoded, a, b, route_weight_before_quant=True, activation_clamp=10)
    norm = np.sqrt(np.mean(y * y, axis=1, keepdims=True) + cfg["rms_eps"])
    np.testing.assert_array_equal(actual, ref.bf16(y / norm * ref.rms_weight_data(64, 81)))
    assert ref.row_relative_rmse(actual, actual) == 0
    with pytest.raises(ValueError, match="--input fp8"):
        golden.contract(cfg, 2, 3, "bf16", "skewed", 0)


def test_bf16_input_keeps_ordinary_w4_placement():
    config = benchmark.load_config("deepseek_v4_pro", "96")
    spec = golden.contract(config, 64, 96, "bf16", "balanced", 0)
    assert spec["route_weight_before_quant"] and not spec["panel_quant"] and not spec["deepgemm_input"]
    assert not golden.contract(config, 64, 96, "bf16", "balanced", 0, capacity=1025)["route_weight_before_quant"]
    assert not golden.contract(dict(config, route_weight_before_quant=False), 64, 96, "bf16", "balanced", 0)[
        "route_weight_before_quant"
    ]
    assert golden.contract(config, 64, 96, "fp8", "balanced", 0)["route_weight_before_quant"]
    for override in (dict(numerics="deepll-a8w4"), dict(routed_mode="a4w4")):
        with pytest.raises(ValueError, match="--input fp8"):
            golden.contract({**config, **override}, 64, 96, "bf16", "balanced", 0)


def test_urma_preweight_uses_native_scale_and_distinct_cache(tmp_path):
    config = benchmark.load_config("deepseek_v4_pro", "96")
    args = (config, 8, 96, "fp8", "balanced", 0)
    wave = golden.contract(*args)
    urma = golden.contract(*args, urma=True)
    assert urma["route_weight_before_quant"] and urma["deepgemm_input"]
    assert golden.cache_path(tmp_path, wave, 0) != golden.cache_path(tmp_path, urma, 0)
    x = np.ones((1, 64), np.float32)
    eye = np.eye(64, dtype=np.float32)
    w1 = np.vstack([2 * eye, 2.125 * eye])
    kwargs = dict(route_weight_before_quant=True, route_weight=[0.5])
    np.testing.assert_array_equal(ref.expert_forward(x, w1, eye, urma=True, **kwargs), 1.75)
    np.testing.assert_array_equal(ref.expert_forward(x, w1, eye, **kwargs), 1.875)


def test_typo_must_not_generate_postweighted_golden():
    model = dict(num_experts=2, num_shared_experts=0)
    with pytest.raises(ValueError, match="numerics"):
        golden.contract(dict(seed=0, model=model, numerics="deepgem-a4w4"), 2, 1, "fp8", "balanced", 0)


@pytest.fixture
def torch():
    module = pytest.importorskip("torch")
    if not hasattr(module, "float8_e8m0fnu"):
        pytest.skip("Torch lacks E8M0")
    return module


def test_gate_up_permutation_preserves_scale_bytes(torch, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(get_npu_format=lambda _: 2))
    tag = torch.arange(4, dtype=torch.uint8).repeat_interleave(128).reshape(1, 512, 1)
    pair = tag.repeat(1, 1, 32), (tag + 121).repeat(1, 1, 2).view(torch.float8_e8m0fnu)
    down = torch.zeros((1, 64, 128), dtype=torch.uint8), torch.empty((1, 64, 8), dtype=torch.float8_e8m0fnu)
    first, second = api.transform_weights_for_mega_moe(pair, down, layout="a4w4_nd")
    assert first[0][0, ::128, 0].tolist() == [0, 2, 1, 3]
    assert first[1].view(torch.uint8)[0, ::128, 0, 0].tolist() == [121, 123, 122, 124]
    again, _ = api.transform_weights_for_mega_moe(first, second, layout="a4w4_nd")
    assert again[0].data_ptr() == first[0].data_ptr() and second[0].data_ptr() == down[0].data_ptr()


def test_shifted_mix_and_both_mx_outputs(torch):
    # Every incoming stream has a unique one-hot column. A cyclic shift
    # identifies the matrix orientation without reconstructing the kernel.
    t, h = 2, 1024
    source = torch.eye(4, h).repeat(t, 1, 1).bfloat16()
    mix = torch.eye(4).roll(1, dims=1).repeat(t, 1, 1)
    use = torch.zeros(t, 4, 1)
    use[:, 1] = 1
    dst = torch.full((t, h), 53, dtype=torch.bfloat16)
    state = torch.empty_like(source)
    buf = SimpleNamespace(
        _runtime=SimpleNamespace(ensure_alive=lambda: None),
        num_max_tokens_per_rank=t + 1,
        hidden=h,
        mma_type="fp4xfp4",
    )
    for name, width, dtype in (
        ("x", h, torch.float8_e4m3fn),
        ("x_sf", h // 32, torch.float8_e8m0fnu),
        ("x_fp4", h // 2, torch.uint8),
        ("x_fp4_sf", h // 32, torch.float8_e8m0fnu),
    ):
        setattr(buf, name, torch.full((t + 1, width), 71, dtype=torch.uint8).view(dtype))
    outputs = mhc.mhc_outputs(buf, t)
    args = dict(
        x=torch.zeros_like(dst),
        residual=source,
        shifted_prev_mix=use,
        post_mix=torch.zeros_like(use),
        comb_res_mix=mix,
        fn=torch.zeros(24, 4 * h),
        mix_scales=torch.ones(3),
        mix_bases=torch.zeros(24),
        hc_mult=4,
        hc_norm_eps=1e-5,
        hc_pre_eps=0,
        hc_post_scale=1,
        sinkhorn_eps=1e-5,
        num_sinkhorn_iters=2,
        rmsnorm_weight=torch.ones(h),
        rmsnorm_eps=1 / h,
        rmsnorm_scale=1.0,
        new_residual=state,
        new_prev_mix=torch.empty_like(use),
        new_post_mix=torch.empty_like(use),
        new_comb_res_mix=torch.empty_like(mix),
        y_bf16=dst,
        **outputs,
    )
    with pytest.raises(ValueError, match="overlap"):
        mhc.mega_mhc(**dict(args, new_prev_mix=use))
    with pytest.raises(ValueError, match="matching scale"):
        mhc.mega_mhc(**dict(args, y_fp8_routed_sf=None))
    assert (dst == 53).all()
    mhc.mega_mhc(**args)
    assert torch.equal(state, source.roll(1, dims=1))
    assert torch.equal(dst, (source[:, 0].float() * np.sqrt(h / 2)).bfloat16())
    assert (args["new_prev_mix"] == 0.5).all()
    for packed, payload, scales in ((True, buf.x_fp4, buf.x_fp4_sf), (False, buf.x, buf.x_sf)):
        expected = ref.quantize_deepgemm(dst.float().numpy(), fp4=packed)
        for result, oracle in zip((payload, scales), expected):
            actual = result.view(torch.uint8).numpy()
            np.testing.assert_array_equal(actual[:t], oracle)
            assert np.all(actual[t] == 71)
    with pytest.raises(ValueError, match="y_bf16"):
        mhc.quantize_mhc_input(buf, dst.float())
    odd = torch.empty(1 + (t + 1) * h // 32, dtype=torch.uint8)[1:]
    buf.x_fp4_sf = odd.view(torch.float8_e8m0fnu).reshape(t + 1, -1)
    with pytest.raises(ValueError, match="alignment"):
        mhc.mhc_outputs(buf, t)
    # The active slices are disjoint, but writing one would corrupt the
    # other projection's last inactive row.
    storage = torch.empty((2 * t + 1, h // 32), dtype=torch.float8_e8m0fnu)
    buf.x_sf, buf.x_fp4_sf = storage[: t + 1], storage[t:]
    with pytest.raises(ValueError, match="overlap"):
        mhc.quantize_mhc_input(buf, dst)
