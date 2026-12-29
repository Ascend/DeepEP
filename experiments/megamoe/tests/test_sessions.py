"""Host-only checks for heterogeneous MegaMoE session ownership."""

from types import SimpleNamespace

import pytest

from deep_ep_experimental.megamoe import sessions


class _Group:
    def size(self):
        return 2


class _Runtime:
    def __init__(self, group, capacity, timeout):
        self.native = SimpleNamespace(capacity=capacity)
        self.closed = False
        self.stream = SimpleNamespace(synchronize=lambda: None)

    def close(self):
        self.closed = True


class _View:
    _next = 0

    def __init__(self, group, **kwargs):
        self.group = group
        self._mte_symm_bytes = kwargs["num_max_tokens_per_rank"] * 2
        self._urma_symm_bytes = 0
        self._fallback_bytes = kwargs["num_max_tokens_per_rank"]
        self._use_ll = kwargs["num_max_tokens_per_rank"] <= 1024
        self._session_name = ""
        self._runtime = None
        self._lock = None
        self._session_owner = None
        self._ll_heap_offset = 0

    @property
    def uses_ll(self):
        return self._use_ll

    def _bind_window(self):
        self.bound_offset = self._ll_heap_offset

    def _clear_layer_resources(self):
        self.cleared = True


def test_heterogeneous_sessions_share_one_runtime(monkeypatch):
    monkeypatch.setattr(sessions, "_SessionView", _View)
    monkeypatch.setattr(sessions.api, "_MegaRuntime", _Runtime)
    monkeypatch.setattr(sessions, "collective_check", lambda *args: None)
    owner = sessions.MegaMoESessions(
        _Group(),
        [
            dict(name="main", num_experts=384, num_max_tokens_per_rank=1024, num_topk=6,
                 hidden=5120, intermediate_hidden=2304, mma_type="fp8xfp4"),
            dict(name="draft", num_experts=128, num_max_tokens_per_rank=4096, num_topk=4,
                 hidden=5120, intermediate_hidden=2304, mma_type="fp4xfp4"),
        ],
    )
    try:
        main, draft = owner["main"], owner["draft"]
        assert main._runtime is draft._runtime is owner._runtime
        assert main._session_offset == 0
        assert draft._session_offset > main._session_offset
        assert main.bound_offset == main._session_offset
        assert owner.symmetric_buffer_bytes == main._runtime.native.capacity
        assert main.uses_ll and not draft.uses_ll
    finally:
        owner.destroy()
    assert owner._runtime.closed


def test_session_names_must_be_unique(monkeypatch):
    monkeypatch.setattr(sessions, "collective_check", lambda *args: None)
    with pytest.raises(ValueError, match="unique"):
        sessions.MegaMoESessions(
            _Group(),
            [
                dict(name="same", num_experts=384, num_max_tokens_per_rank=1024, num_topk=6,
                     hidden=5120, intermediate_hidden=2304, mma_type="fp8xfp4"),
                dict(name="same", num_experts=128, num_max_tokens_per_rank=4096, num_topk=4,
                     hidden=5120, intermediate_hidden=2304, mma_type="fp4xfp4"),
            ],
        )


def test_raw_nd_weights_are_converted_once_for_ll(monkeypatch):
    import sys
    import types
    import torch

    fake_torch_npu = types.SimpleNamespace(get_npu_format=lambda tensor: 2)
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    calls = []

    def convert(l1, l2, **kwargs):
        calls.append((l1, l2, kwargs))
        return ("prepared-l1", "prepared-l2")

    monkeypatch.setattr(sessions.api, "transform_weights_for_mega_moe", convert)
    buffer = types.SimpleNamespace(_ll_nd_weight_cache={})
    weights = (
        (torch.zeros((2, 512, 32), dtype=torch.uint8), torch.zeros((2, 512, 1), dtype=torch.float32)),
        (torch.zeros((2, 256, 32), dtype=torch.uint8), torch.zeros((2, 256, 1), dtype=torch.float32)),
    )
    first = sessions.api._prepare_raw_nd_for_ll(buffer, *weights, native_a4=False)
    second = sessions.api._prepare_raw_nd_for_ll(buffer, *weights, native_a4=False)
    assert first == second == ("prepared-l1", "prepared-l2")
    assert len(calls) == 1
    assert calls[0][2]["layout"] == "tiled"


def test_tiled_transform_writes_preallocated_output(monkeypatch):
    import torch

    api = sessions.api
    monkeypatch.setattr(api, "_cast_fp4_nz", lambda value: value)
    monkeypatch.setattr(api, "_tilepack_fp4_for_nz_cast", lambda value: value)
    monkeypatch.setattr(api, "_pack_weight_scale_blocks", lambda value: value)
    monkeypatch.setattr(api, "_check_fp4_weight_format", lambda *args: None)

    def fail_cat(*args, **kwargs):
        raise AssertionError("chunked transform must not concatenate full tensors")

    monkeypatch.setattr(torch, "cat", fail_cat)
    weight = torch.zeros((16, 256, 32), dtype=torch.uint8)
    scale = torch.zeros((16, 256, 1, 2), dtype=torch.float8_e4m3fn)
    prepared = api._transform_tiled_fp4_chunks(weight, scale, is_gmm1=False, fused=True)

    assert prepared[0].shape == weight.shape
    assert prepared[1].shape == scale.shape


def test_inference_tensor_version_probe_is_safe(monkeypatch):
    class InferenceTensor:
        def is_inference(self):
            return True

        @property
        def _version(self):
            raise RuntimeError("Inference tensors do not track version counter")

    assert sessions.api._tensor_version(InferenceTensor()) is None
