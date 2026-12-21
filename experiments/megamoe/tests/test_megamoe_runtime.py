# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""MegaMoE bootstrap checks with mocked native and collective backends."""

from types import SimpleNamespace

import pytest

from deep_ep import _runtime
from deep_ep._store import StoreGroup
from deep_ep_experimental.megamoe.api import _MegaRuntime


@pytest.mark.parametrize("backend", ["store", "gloo"])
@pytest.mark.parametrize(
    "case",
    [
        "same-host",
        "different-host",
        "missing-host",
        "mapping",
        "invalid-mapping",
        "device",
        "engine",
        "bf16",
        "bf16-debug-mismatch",
        "require-udma",
        "reserve-qp",
        "reserve-qp-capacity",
        "bf16-udma",
        "require-udma-mismatch",
        "reserve-qp-mismatch",
        "qp-mode-mismatch",
        "old-runtime",
    ],
)
def test_megamoe_bootstrap(monkeypatch, backend, case):
    monkeypatch.setattr(_runtime, "endpoint", lambda: "tcp://127.0.0.1:19091")
    monkeypatch.setattr(_runtime, "_OWNERS", set())
    monkeypatch.setattr(_runtime, "_host_boot_id", lambda: "test-host")
    visible_devices = {"mapping": "7", "invalid-mapping": "4,4"}.get(case, "0,1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible_devices)
    monkeypatch.delenv("DEEPEP_MEGAMOE_RESOURCE_MODE", raising=False)
    created = []
    resources = {}
    if case in ("require-udma", "bf16-udma", "require-udma-mismatch", "qp-mode-mismatch"):
        resources["require_udma"] = True
    elif case in ("reserve-qp", "reserve-qp-capacity", "reserve-qp-mismatch"):
        resources["reserve_peer_qp"] = True
    capacity = 2 << 30 if case in ("require-udma", "reserve-qp-capacity") else 2 << 20

    def create(*args, bf16=False, **kwargs):
        assert kwargs == resources
        created.append((*args, bf16))
        return SimpleNamespace(close=lambda: None)

    def core_runtime(*args):
        pytest.fail("MegaMoE must use its own native runtime factory")

    native = SimpleNamespace(
        runtime_busy=lambda: False, next_instance_id=lambda: 0, Runtime=core_runtime, create_megamoe_runtime=create
    )
    if case == "old-runtime":
        native.runtime_protocol = 1
    elif resources:
        native.runtime_protocol = 1
        native.megamoe_runtime_protocol = 2
    monkeypatch.setattr(_runtime, "require_native", lambda operation: native)
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(
        _runtime,
        "npu_api",
        lambda: SimpleNamespace(
            current_device=lambda: 0, Stream=lambda **kwargs: stream, current_stream=lambda device: stream
        ),
    )

    def exchange(local):
        peer = list(local)
        peer[6] = 1
        if case == "different-host":
            peer[4] += 1
            peer[6] = 0
        elif case == "missing-host":
            peer[4] = 0
        elif case == "mapping":
            assert local[6] == 7
            peer[5] += 1
        elif case == "device":
            peer[6] = 0
        elif case == "bf16-debug-mismatch":
            peer[-1] ^= 16  # Peer enabled debug_collectives.
        elif case == "engine":
            peer[7] = 1
        elif case == "require-udma-mismatch":
            assert local[-1] & 64
            peer[-1] ^= 64
        elif case == "reserve-qp-mismatch":
            assert local[-1] & 256
            peer[-1] ^= 256
        elif case == "qp-mode-mismatch":
            peer[-1] ^= 512
        return [local, peer]

    if backend == "store":
        group = StoreGroup(None, 0, 2, prefix="test")
        monkeypatch.setattr(group, "all_gather", lambda local, stage: exchange(local))
    else:
        torch = pytest.importorskip("torch")
        import torch.distributed as dist

        group = object()
        monkeypatch.setattr(_runtime, "rank_and_world", lambda *args: (0, 2))
        monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")

        def gather(peers, local, group):
            for peer, values in zip(peers, exchange(local.tolist())):
                peer.copy_(torch.tensor(values, dtype=local.dtype))

        monkeypatch.setattr(dist, "all_gather", gather)

    errors = {
        "missing-host": "host identity is required",
        "invalid-mapping": "Invalid visible-device mapping",
        "device": "distinct local NPU",
        "engine": "runtime engines",
        "bf16-debug-mismatch": "debug_collectives",
        "bf16-udma": "MegaMoE inference",
        "reserve-qp-capacity": "capacity",
        "require-udma-mismatch": "runtime engines",
        "reserve-qp-mismatch": "QP configuration",
        "qp-mode-mismatch": "QP configuration",
        "old-runtime": "runtime version mismatch",
    }
    bf16 = case in ("bf16", "bf16-debug-mismatch", "bf16-udma")
    if case in errors:
        with pytest.raises((ValueError, RuntimeError), match=errors[case]):
            _MegaRuntime(group, capacity, bf16=bf16, **resources)
        assert not created
    else:
        runtime = _MegaRuntime(group, capacity, bf16=bf16, **resources)
        try:
            assert len(created) == 1
            assert created[0][:3] == (0, 2, capacity)
            assert created[0][-1] is bf16
            if bf16:
                with pytest.raises(RuntimeError, match="already owns"):
                    _MegaRuntime(group, 2 << 20, bf16=True)
                assert len(created) == 1
        finally:
            runtime.close()


@pytest.mark.parametrize(
    ("logical_device", "visible_devices", "expected"),
    [(0, "", 0), (0, "7", 7), (1, "4, 2", 2), (0, "0,0", -1), (2, "4,2", -1), (0, "x", -1), (0, "-1", -1)],
)
def test_physical_device_id(logical_device, visible_devices, expected):
    assert _runtime._physical_device_id(logical_device, visible_devices) == expected
