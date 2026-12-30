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


@pytest.mark.parametrize("world", [8, 16])
def test_w4_ordinary_windows_at_16k(native, world):
    for fp4 in (False, True):
        # The low-level query describes one physical window. SymmBuffer retries at half capacity.
        with pytest.raises(RuntimeError, match="symmetric heap capacity|SHMEM needs"):
            native.buffer_size(world, 384 // world, 16384, 6, 5120, True, is_a4w4=fp4)
        size = native.buffer_size(world, 384 // world, 8192, 6, 5120, True, is_a4w4=fp4)
        assert 0 < size <= 1 << 30


def test_buffer_size_falls_back_to_legacy_within_capacity_limit(native):
    assert native.buffer_size(8, 48, 15716, 6, 5120) == 1 << 30
    assert native.buffer_size(8, 48, 15720, 6, 5120) == 1 << 30
    with pytest.raises(RuntimeError, match="optimized.*SHMEM"):
        native.buffer_size(8, 48, 15720, 6, 5120, True)
    with pytest.raises(RuntimeError, match="legacy.*SHMEM"):
        native.buffer_size(8, 48, 15724, 6, 5120)


@pytest.mark.parametrize("fp4", [False, True])
def test_banked_wave_sizing(native, fp4):
    def size(rows, dual):
        return native.buffer_size(8, 48, rows, 6, 5120, True, is_a4w4=fp4, double_combine=dual)

    assert size(4096, True) - size(4096, False) == 240 << 20
    assert 0 < size(4369, True) < size(8192, True) <= 1 << 30
    # Both banks alone fit. Routes and Dispatch make this shape too large.
    with pytest.raises(RuntimeError, match="symmetric heap capacity|SHMEM needs"):
        size(8738, True)
    with pytest.raises(RuntimeError, match="banked Wave"):
        size(8739, True)
