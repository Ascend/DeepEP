# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""MegaMoE bootstrap checks with mocked native and collective backends."""

from ipaddress import IPv4Address
from types import SimpleNamespace

import pytest

from ascend_deepep import _runtime
from ascend_deepep._store import StoreGroup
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
        "urma",
        "mte-capacity",
        "w8a8-training",
        "w8a8-urma",
        "bf16-urma",
        "bf16-urma-28",
        "w8a8-urma-36",
        "urma-mismatch",
        "w8a8-dual-qp-mismatch",
    ],
)
def test_megamoe_bootstrap(monkeypatch, backend, case):
    monkeypatch.setenv("DEEPEP_SHMEM_ENDPOINT", "explicit")
    monkeypatch.setattr(_runtime, "endpoint", lambda: f"tcp://{IPv4Address(0x7F000001)}:19091")
    monkeypatch.setattr(_runtime, "_OWNERS", set())
    monkeypatch.setattr(_runtime, "_host_boot_id", lambda: "test-host")
    visible_devices = {"mapping": "7", "invalid-mapping": "4,4"}.get(case, "0,1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible_devices)
    created = []
    session_backend = "urma" if case in ("urma", "urma-mismatch") else "mte"
    capacity = 2 << 30 if case in ("urma", "mte-capacity") else 2 << 20

    def create(*args, bf16=False, backend="mte", udma_qps=0, **_kwargs):
        assert backend == session_backend
        created.append((*args, bf16, udma_qps))
        return SimpleNamespace(close=lambda: None)

    def core_runtime(*args):
        pytest.fail("MegaMoE must use its own native runtime factory")

    native = SimpleNamespace(
        runtime_busy=lambda: False, next_instance_id=lambda: 0, Runtime=core_runtime, create_megamoe_runtime=create
    )
    monkeypatch.setattr(_runtime, "require_native", lambda operation: native)
    caller = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(
        _runtime,
        "npu_api",
        lambda: SimpleNamespace(
            current_device=lambda: 0,
            current_stream=lambda device: caller,
            Stream=lambda **kwargs: SimpleNamespace(synchronize=lambda: None),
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
        elif case == "urma-mismatch":
            peer[-1] ^= 64
        elif case == "w8a8-dual-qp-mismatch":
            peer[-1] ^= 1 << 15
        elif case == "engine":
            peer[-1] = 1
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
        "urma-mismatch": "runtime engines",
        "mte-capacity": "capacity",
        "w8a8-dual-qp-mismatch": "runtime engines",
    }
    bf16 = case.startswith("bf16")
    w8a8 = case.startswith("w8a8")
    qps = {
        "bf16-urma-28": 28,
        "bf16-urma": 32,
        "w8a8-urma": 32,
        "w8a8-urma-36": 36,
        "w8a8-dual-qp-mismatch": 32,
    }.get(case, 0)
    if case in errors:
        with pytest.raises((ValueError, RuntimeError), match=errors[case]):
            _MegaRuntime(group, capacity, bf16=bf16, w8a8_training=w8a8, udma_qps=qps, backend=session_backend)
        assert not created
    else:
        run_capacity = (1 << 30) + (2 << 20) if w8a8 else capacity
        runtime = _MegaRuntime(
            group, run_capacity, bf16=bf16, w8a8_training=w8a8, udma_qps=qps, backend=session_backend
        )
        try:
            assert len(created) == 1
            assert created[0][:3] == (0, 2, run_capacity)
            assert created[0][-2:] == (bf16 or w8a8, qps)
            assert (runtime.stream is caller) == (bf16 or w8a8)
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


@pytest.mark.parametrize("backend", ["store", "gloo"])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("bootstrap", ["uid", "endpoint", "uid-error", "mismatch"])
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="w8a8-inference"),
        pytest.param({"bf16": True}, id="bf16-inference"),
        pytest.param({"bf16": True, "bf16_training": True, "udma_qps": 32}, id="bf16-train"),
        pytest.param({"w8a8_training": True, "udma_qps": 32}, id="w8a8-train"),
        pytest.param({"bf16": True, "bf16_training": True, "udma_qps": 56, "arena": True}, id="bf16-flexbal"),
        pytest.param({"w8a8_training": True, "udma_qps": 56, "arena": True}, id="w8a8-flexbal"),
    ],
)
def test_megamoe_group_bootstrap(monkeypatch, backend, rank, bootstrap, options):
    endpoint = f"tcp://{IPv4Address(0x7F000001)}:19091"
    if bootstrap == "endpoint":
        monkeypatch.setenv("DEEPEP_SHMEM_ENDPOINT", endpoint)
    else:
        monkeypatch.delenv("DEEPEP_SHMEM_ENDPOINT", raising=False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(_runtime, "_OWNERS", set())
    monkeypatch.setattr(_runtime, "_host_boot_id", lambda: "host")
    args = dict(options)
    arena = SimpleNamespace(size=2 << 20) if args.pop("arena", False) else None
    uid = [0, 1, 127, 255]
    issued, created, exchanges = [], [], []

    def issue():
        issued.append(rank)
        if bootstrap == "uid-error":
            raise RuntimeError("UID unavailable")
        return uid

    def create(*positional, **kwargs):
        created.append((positional, kwargs))
        return SimpleNamespace(close=lambda: None)

    native = SimpleNamespace(
        runtime_busy=lambda: False,
        next_instance_id=lambda: 0,
        Runtime=None,
        instance_unique_id=issue,
        create_megamoe_runtime=create,
    )
    monkeypatch.setattr(_runtime, "require_native", lambda operation: native)
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(
        _runtime,
        "npu_api",
        lambda: SimpleNamespace(
            current_device=lambda: rank, current_stream=lambda device: stream, Stream=lambda device: stream
        ),
    )

    def exchange(local, stage):
        exchanges.append(stage)
        if stage == "runtime configuration":
            values = [list(local), list(local)]
            for peer in range(2):
                values[peer][6] = peer
            if bootstrap == "mismatch":
                values[1][2] ^= 1
            return values
        assert stage == "SHMEM unique ID"
        root = (None, "UID unavailable") if bootstrap == "uid-error" else (uid, None)
        assert local == (root if rank == 0 else None)
        return [root, None]

    if backend == "store":
        group = StoreGroup(None, rank, 2, prefix="test")
        monkeypatch.setattr(group, "all_gather", exchange)
    else:
        torch = pytest.importorskip("torch")
        import torch.distributed as dist

        group = object()
        monkeypatch.setattr(_runtime, "rank_and_world", lambda *a: (rank, 2))
        monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")

        def gather(peers, local, group):
            for peer, value in zip(peers, exchange(local.tolist(), "runtime configuration")):
                peer.copy_(torch.tensor(value, dtype=local.dtype))

        def gather_object(peers, value, group):
            peers[:] = exchange(value, "SHMEM unique ID")

        monkeypatch.setattr(dist, "all_gather", gather)
        monkeypatch.setattr(dist, "all_gather_object", gather_object)

    if bootstrap in ("uid-error", "mismatch"):
        error, message = (
            (RuntimeError, "UID unavailable") if bootstrap == "uid-error" else (ValueError, "bootstrap endpoint")
        )
        with pytest.raises(error, match=message):
            _MegaRuntime(group, 2 << 20, weight_arena=arena, **args)
        assert not created
    else:
        runtime = _MegaRuntime(group, 2 << 20, weight_arena=arena, **args)
        runtime.close()
        assert len(created) == 1
        positional, kwargs = created[0]
        assert positional == (rank, 2, 2 << 20, endpoint if bootstrap == "endpoint" else "", 120)
        assert kwargs.get("uid", []) == ([] if bootstrap == "endpoint" else uid)
        assert kwargs.get("weight_arena") is arena
        assert kwargs.get("udma_qps", 0) == options.get("udma_qps", 0)
        assert kwargs.get("bf16", False) == bool(options.get("bf16") or options.get("w8a8_training"))
    use_uid = bootstrap in ("uid", "uid-error")
    assert issued == ([0] if rank == 0 and use_uid else [])
    assert exchanges == ["runtime configuration"] + (["SHMEM unique ID"] if use_uid else [])


@pytest.mark.parametrize("group", [None, StoreGroup(None, 0, 2, prefix="test")])
def test_bootstrap_rejects_missing_groupless_or_malformed_explicit_endpoint(monkeypatch, group):
    monkeypatch.setattr(_runtime, "require_native", lambda operation: SimpleNamespace())
    if group is None:
        monkeypatch.delenv("DEEPEP_SHMEM_ENDPOINT", raising=False)
    else:
        monkeypatch.setenv("DEEPEP_SHMEM_ENDPOINT", "invalid")
    with pytest.raises(ValueError, match="DEEPEP_SHMEM_ENDPOINT"):
        _MegaRuntime(group, 2 << 20, bf16=True)
