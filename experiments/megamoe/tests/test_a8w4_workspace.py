"""Native workspace sizing tests. These query capacity without allocating a model or a SHMEM window."""

from importlib.util import find_spec

import pytest


@pytest.fixture(scope="module")
def native():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or find_spec("deep_ep_experimental.megamoe._C") is None:
        pytest.skip("Ascend NPU and a built MegaMoE extension are required")
    from deep_ep_experimental.megamoe.api import _extension

    return _extension()


def _size(native, world, *, pre=False, variable=False, shared=1, banked=False):
    return native.max_workspace_bytes(
        hidden=5120,
        intermediate=2304,
        topk=6,
        experts=384 // world,
        world=world,
        max_tokens=8192,
        is_a8w4=True,
        shared_experts=shared,
        ranks_per_node=8,
        route_weight_before_quant=pre,
        variable_token_counts=variable,
        banked=banked,
    )


@pytest.mark.parametrize("world", [8, 16, 32])
@pytest.mark.parametrize("pre,variable", [(True, False), (False, True), (True, True)])
def test_a8w4_optimized_workspace_excludes_legacy(native, world, pre, variable):
    # The two-bank Wave uses at most 32 payload slots on both profiles.
    # Ordinary 32-core MTE retains the original full-row layout.
    full_outputs = world * 8192 * 6 * (2 * 2304 + 5120) * 2
    size = _size(native, world, pre=pre, variable=variable)
    banked = _size(native, world, pre=pre, variable=variable, banked=True)
    assert 0 < banked < full_outputs
    if native._is_28_core():
        assert size == banked
    else:
        assert size >= full_outputs
    assert _size(native, world) >= max(full_outputs, size)


def test_a8w4_routed_only_preserves_replay_storage(native):
    # A BF16 shared projection can also use this routed-only native plan.
    # Its single-bank Wave keeps every dispatched row for compute replay.
    full_outputs = 8 * 8192 * 6 * (2 * 2304 + 5120) * 2
    assert _size(native, 8, variable=True, shared=0) >= full_outputs
