"""Public EP64 contracts that can be checked without starting a device runtime."""

import pytest

from deep_ep_experimental.megamoe import backend


@pytest.fixture
def peer(monkeypatch):
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: True)
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "auto")
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    return dict(
        world=64,
        ranks_per_node=8,
        experts=384,
        shared=1,
        hidden=5120,
        intermediate=2304,
        topk=6,
        capacity=1024,
        mma_type="fp8xfp4",
        preweighted=True,
        variable=False,
        need_grad=False,
    )


@pytest.mark.parametrize("experts", [384, 448])
@pytest.mark.parametrize("mma", ["fp8xfp4", "fp4xfp4"])
def test_peer_wave(peer, experts, mma):
    peer.update(experts=experts, mma_type=mma)
    backend.validate_peer_wave(**peer)
    assert backend.mte_config_supported(64, experts, 1024, 6, 5120, 2304, mma, 1)


@pytest.mark.parametrize(
    "override",
    [
        {"world": 8},
        {"world": 16},
        {"world": 32},
        {"ranks_per_node": 4},
        {"capacity": 1025},
        {"experts": 320},
        {"shared": 0},
        {"mma_type": "fp8xfp8"},
        {"preweighted": False},
        {"variable": True},
        {"need_grad": True},
    ],
)
def test_non_peer_layouts_do_not_reserve_queues(peer, override):
    with pytest.raises(ValueError, match="fixed EP64"):
        backend.validate_peer_wave(**{**peer, **override})


def test_dedicated_queue_required(peer, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "elastic")
    with pytest.raises(ValueError, match="dedicated"):
        backend.validate_peer_wave(**peer)
    monkeypatch.setenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "dedicated")
    monkeypatch.setattr(backend, "_board_supports_udma", lambda: False)
    with pytest.raises(ValueError, match="dedicated"):
        backend.validate_peer_wave(**peer)
