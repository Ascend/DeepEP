"""CPU checks for W4A4 planning, packed layouts and the Python/native boundary."""

import numpy as np
import pytest

from api_test_support import Tensor, quantized_backend as quantized_backend, weights
from deep_ep_experimental.megamoe import api, backend as policy


@pytest.mark.parametrize("ep", [2, 4, 8, 16, 24, 32, 48, 64, 96, 128])
@pytest.mark.parametrize("h,i,k,bs,local", [(1024, 256, 1, 1, 1), (1088, 384, 9, 257, 6),
                                            (5120, 2304, 6, 1024, 6), (8192, 4096, 32, 65536, 128)])
def test_shape_coverage(ep, h, i, k, bs, local):
    # Capability only. SHMEM and workspace admission are checked separately by the native plan.
    assert policy.mte_config_supported(ep, ep * local, bs, k, h, i, "fp4xfp4", 8)


@pytest.mark.parametrize("h,i,k,bs", [(1080, 256, 1, 1), (1024, 320, 1, 1), (1024, 256, 33, 1),
                                      (1024, 256, 1, 65537), (1024, 256, 1, 0)])
def test_invalid_shape(h, i, k, bs):
    assert not policy.mte_config_supported(64, 384, bs, k, h, i, "fp4xfp4", 0)


def test_topk_cannot_exceed_global_experts():
    assert not policy.mte_config_supported(2, 2, 17, 3, 1024, 256, "fp4xfp4", 0)


def test_routed_nz_and_packed_scales():
    torch = pytest.importorskip("torch")
    from deep_ep_experimental.megamoe.native_a4 import transform

    def pair(n, k):
        return (torch.randint(-128, 128, (2, n, k // 2), dtype=torch.int8),
                torch.randint(0, 32767, (2, n, k // 64), dtype=torch.int16))

    raw = pair(1024, 1024), pair(1024, 512)
    for index, ((packed, sf), (data, scale)) in enumerate(zip(transform(*raw), raw)):
        def expected(t):
            if index == 0:
                return t.reshape(2, 2, 4, 128, -1).transpose(1, 2).reshape(2, 4, 256, -1)
            return t.reshape(2, 4, 256, -1)

        restored = packed.reshape(2, 4, -1, 256, 32).transpose(-3, -2).flatten(-2)
        assert torch.equal(restored, expected(data))
        assert torch.equal(sf.transpose(-1, -2), expected(scale))


@pytest.mark.parametrize("activation,limit", [("swiglu", None), ("swiglu_oai", 7.0)])
def test_a4_launch_requires_packed_activation(activation, limit):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from deep_ep_experimental.megamoe.native_a4 import NativeBuffer

    calls = []
    buf = object.__new__(NativeBuffer)
    buf._native = SimpleNamespace(fp8_fp4_mega_moe=lambda *args: calls.append(args))
    buf.handle, buf._ptrs, buf._rank, buf._ll = object(), [], 0, False
    buf.num_experts, buf.num_topk, buf.num_shared_experts = 4, 2, 0
    buf.num_max_tokens_per_rank, buf.hidden, buf._h, buf._i = 17, 1024, 1024, 512
    buf.mma_type, buf.activation, buf._staging = "fp4xfp4", activation, []
    buf.buffer = buf.x_A4 = torch.empty((17, 512), dtype=torch.int8)
    y = torch.empty((17, 1024), dtype=torch.bfloat16)
    api.fp4_fp4_mega_moe(y, None, None, buf)
    assert calls[0][-1] is buf.x_A4
    assert calls[0][16:18] == (activation, limit)
    if activation == "swiglu_oai":
        with pytest.raises(ValueError, match="activation_clamp"):
            api.fp4_fp4_mega_moe(y, None, None, buf, activation_clamp=6.0)
        with pytest.raises(ValueError, match="matching activation"):
            api.fp8_fp4_mega_moe(y, None, None, buf, activation="swiglu", y_fp4=buf.x_A4)
    assert buf.last_launched_backend == "mte"
    with pytest.raises(TypeError, match="packed int8"):
        api.fp4_fp4_mega_moe(y, None, None, buf, x=y)
    assert len(calls) == 1
    buf.destroy()


def test_mode_isolation(backend):
    with pytest.raises(NotImplementedError, match="SwiGLU"):
        api.fp8_fp4_mega_moe(None, None, None, backend.buffer, activation="swiglu_oai")
    with pytest.raises(TypeError, match="fp4xfp4"):
        api.fp4_fp4_mega_moe(None, None, None, backend.buffer)


def fp8_weights(count):
    def projection(n, k):
        return (
            Tensor(np.zeros((count, n, k), dtype=np.uint8), "float8_e4m3fn"),
            Tensor(np.full((count, n, k // 64, 2), 127, dtype=np.uint8), "float8_e8m0fnu"),
        )

    return projection(512, 1024), projection(1024, 256)


@pytest.mark.parametrize("mma_type", ["fp8xfp4", "fp8xfp8"])
def test_a8_arguments(backend, monkeypatch, mma_type):
    launches = []

    class Plan(backend.ext.Plan):
        optimized_available = True

        def __init__(self, example, *args, **kwargs):
            assert not kwargs
            super().__init__(example, *args)

        def forward(self, *args):
            launches.append(args)
            return args[13], Tensor([1, 1], "int32")

    monkeypatch.setattr(backend.ext, "Plan", Plan)
    buf = api.SymmBuffer(
        backend.buffer.group, 4, 17, 2, 1024, 256, mma_type=mma_type
    )
    try:
        y = Tensor(np.zeros((17, 1024), dtype=np.float32), "bfloat16")
        w1, w2 = fp8_weights(2) if mma_type == "fp8xfp8" else weights()
        api.fp8_fp4_mega_moe(y, w1, w2, buf)
        (args,) = launches
        assert args[0].dtype == "float8_e4m3fn"
        assert args[1] is not None
        assert args[4].dtype == ("float8_e4m3fn" if mma_type == "fp8xfp8" else "uint8")
        assert args[9:13] == (None,) * 4
    finally:
        buf.destroy()


def test_local_peer_identification():
    assert policy.w4a4_local_mask(["a"] * 8, 3) == 1 << 3
    assert policy.w4a4_local_mask(["a", "b"] * 8, 1) == 0xAAAA
    assert policy.w4a4_local_mask(["a"] * 16, 1) == 0
    assert policy.w4a4_local_mask(["a"] * 3 + ["b"] * 5, 1) == 0
    assert policy.w4a4_local_mask(["a", None] * 4, 0) == 0


@pytest.mark.parametrize("ep", [8, 16, 32, 64])
def test_ll_capacity_and_override(backend, monkeypatch, ep):
    from types import SimpleNamespace

    group = SimpleNamespace(size=lambda: ep, rank=lambda: 0)

    def gather(output, value, **kwargs):
        output[:] = [(str(rank // 8), True) for rank in range(ep)]

    monkeypatch.setattr(backend.dist, "all_gather_object", gather)
    mask = 1 if ep == 8 else 255
    assert policy.w4a4_combine_mask(group, 4096, None, None) == mask
    assert policy.w4a4_combine_mask(group, 4097, None, None) == 0
    assert policy.w4a4_combine_mask(group, 8192, True, None) == mask
    assert policy.w4a4_combine_mask(group, 1024, False, None) == 0
    assert policy.w4a4_combine_mask(group, 1024, None, "mte") == 0
    with pytest.raises(ValueError, match="conflicts"):
        policy.w4a4_combine_mask(group, 1024, True, "mte")


def test_uniform_fallback_and_ep128(backend, monkeypatch):
    from types import SimpleNamespace

    group = SimpleNamespace(size=lambda: 128, rank=lambda: 0)
    assert policy.w4a4_combine_mask(group, 1024, None, None) == 0
    with pytest.raises(ValueError, match="EP8"):
        policy.w4a4_combine_mask(group, 1024, None, "urma")
    group = SimpleNamespace(size=lambda: 8, rank=lambda: 0)

    def gather(output, value, **kwargs):
        output[:] = [("a", True)] * 7 + [("a", False)]

    monkeypatch.setattr(backend.dist, "all_gather_object", gather)
    assert policy.w4a4_combine_mask(group, 1024, None, None) == 0
    with pytest.raises(ValueError, match="UDMA"):
        policy.w4a4_combine_mask(group, 1024, True, None)


def test_original_urma_only_shape(backend, monkeypatch):
    from types import SimpleNamespace

    group = SimpleNamespace(size=lambda: 4, rank=lambda: 0)

    def gather(output, value, **kwargs):
        output[:] = [("a", True)] * 4

    monkeypatch.setattr(backend.dist, "all_gather_object", gather)
    assert policy.w4a4_combine_mask(group, 8192, None, None, extended=True) == 1
    with pytest.raises(ValueError, match="requires URMA"):
        policy.w4a4_combine_mask(group, 8192, None, "mte", extended=True)
