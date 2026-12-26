# Copyright (c) 2026, Lu Lu

from importlib.util import find_spec

import pytest


@pytest.fixture
def native():
    pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if find_spec("deep_ep_experimental.megamoe._C") is None:
        pytest.skip("an installed MegaMoE wheel is required")
    from deep_ep_experimental.megamoe.api import _extension

    return _extension()


def test_local_plan_rejects_pre_quant_routing(native):
    import torch

    if not torch.npu.is_available():
        pytest.skip("a real Ascend device is required")
    x = torch.empty((4, 1024), dtype=torch.bfloat16, device="npu")

    with pytest.raises(RuntimeError, match="Local compute does not support pre-quant routing"):
        native.Plan(
            example=x,
            intermediate=256,
            topk=2,
            experts=4,
            world=2,
            max_tokens=4,
            is_a8w4=True,
            shared_experts=0,
            ranks_per_node=2,
            ffts=0,
            symmetric_address=0,
            symmetric_bytes=0,
            local_rank=0,
            route_weight_before_quant=True,
        )


@pytest.mark.parametrize("pre", [False, True])
def test_a4_mte_window_has_independent_batch_and_byte_limits(native, pre):
    options = dict(is_a4w4=True, route_weight_before_quant=pre)
    for capacity in (1025, 4096, 65536):
        assert 0 < native.buffer_size(2, 8, capacity, 1, 1024, True, **options) <= 1 << 30
    with pytest.raises(RuntimeError, match="LL requires"):
        native.buffer_size(2, 8, 1025, 1, 1024, True, native_ll=True, **options)
    with pytest.raises(RuntimeError, match="A4W4 MTE"):
        native.buffer_size(2, 8, 65537, 1, 1024, True, **options)
    with pytest.raises(RuntimeError, match="symmetric heap capacity"):
        native.buffer_size(8, 48, 65536, 6, 5120, True, **options)


def test_buffer_size_falls_back_to_legacy_within_capacity_limit(native):
    assert native.buffer_size(8, 48, 15716, 6, 5120) == 1 << 30
    assert native.buffer_size(8, 48, 15720, 6, 5120) == 1 << 30
    with pytest.raises(RuntimeError, match="optimized.*SHMEM"):
        native.buffer_size(8, 48, 15720, 6, 5120, True)
    with pytest.raises(RuntimeError, match="legacy.*SHMEM"):
        native.buffer_size(8, 48, 15724, 6, 5120)
