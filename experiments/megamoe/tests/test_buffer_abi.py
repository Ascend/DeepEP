# Copyright (c) 2026, Lu Lu

"""Host-only contracts for the unified W8A8 buffer and validation error priority."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from api_test_support import quantized_backend as quantized_backend
from deep_ep_experimental.megamoe import api, validation, _w8a8_api as w8a8_api


def test_plan_cache_and_captured_workspace_ownership(backend, monkeypatch):
    ext = backend.ext
    plan = Mock(
        side_effect=lambda *args, **kwargs: SimpleNamespace(
            workspace_tensor=object(), disable_compute_replay=Mock(), compute_replay_enabled=False
        )
    )
    ext.Plan = plan
    monkeypatch.setattr(api, "_extension", lambda: ext)
    monkeypatch.setattr(w8a8_api, "_extension", lambda: ext)
    monkeypatch.setattr(w8a8_api, "npu_api", api.npu_api)
    owner = w8a8_api.W8A8Buffer(backend.buffer.group, 4, 17, 2, 1024, 256, 1, "fp8xfp8")
    try:
        owner.prepare(17)
        first = owner._plan
        owner._prepare(17, capturing=True)
        assert plan.call_count == 1 and owner._graph_plans[17] is first
        owner.prepare(13)
        assert plan.call_args.args[-1] is None
        first.disable_compute_replay.assert_called_once()
        second = owner._plan
        owner.prepare(11)
        assert plan.call_args.args[-1] is second.workspace_tensor
        owner.prepare(17)
        assert plan.call_count == 3 and owner._plan is first
        first.compute_replay_enabled = True
        with pytest.raises(RuntimeError, match="graph capture"):
            owner._prepare(17, capturing=True)
    finally:
        owner.destroy()
    assert not owner._graph_plans and owner._plan is None


def test_unbalanced_configuration_collective_keeps_its_abi(backend, monkeypatch):
    class Checked(Exception):
        pass

    def check(group, stage, error, signature):
        assert stage == "configuration" and error is None
        expected = (
            4,
            17,
            2,
            1024,
            256,
            0,
            "fp8xfp8",
            "swiglu",
            2,
            120,
            True,
            True,
            "bf16",
            None,
            False,
            False,
            "bf16",
            False,
            "mxfp8",
            0,
            False,
            False,
        )
        assert signature == expected
        raise Checked()

    backend.ext.w8a8_training_buffer_size = lambda *args: 4096
    backend.ext.w8a8_backward_buffer_size = lambda *args: 4096
    monkeypatch.setattr(api, "_extension", lambda: backend.ext)
    monkeypatch.setattr(w8a8_api, "_extension", lambda: backend.ext)
    monkeypatch.setattr(w8a8_api, "collective_check", check)
    monkeypatch.setattr(api, "collective_check", check)
    with pytest.raises(Checked):
        w8a8_api.W8A8Buffer(backend.buffer.group, 4, 17, 2, 1024, 256, 0, "fp8xfp8", need_grad=True, ranks_per_node=2)


def test_storage_validation_keeps_error_priority():
    t = SimpleNamespace(requires_grad=True, untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: 32))
    with pytest.raises(ValueError, match="autograd history"):
        validation.validate_flexbal_outputs((t,), t, t, collect_ranges=False)
