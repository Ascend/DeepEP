# Copyright (c) 2026, Huawei Technologies Co., Ltd.
"""Exercise the actual runtime and buffer lifecycle without submitting device work."""

import threading

import pytest

from ascend_deepep._runtime import _OWNERS
from deep_ep_experimental.megamoe.api import _MegaRuntime
from deep_ep_experimental.megamoe._w8a8_api import W8A8Buffer as SymmBuffer


class LocalSession:
    def __init__(self):
        self.calls = 0
        self.fail = False

    def abort_local(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("incomplete teardown")

    def close(self):
        raise AssertionError("collective close used after abort")


@pytest.mark.parametrize("flexbal", [False, True])
@pytest.mark.parametrize("retry", [False, True])
def test_abort_releases_local_ownership_and_invalidates_plans(flexbal, retry):
    runtime = object.__new__(_MegaRuntime)
    runtime.native = session = LocalSession()
    runtime.stream = object()  # Does not support synchronize().
    runtime.notify_lock = threading.RLock()
    runtime.closed = False
    runtime._megamoe_train = True
    runtime._weight_arena = object()
    buffer = object.__new__(SymmBuffer)
    buffer._lock = threading.Lock()
    buffer._runtime = runtime
    buffer._plan = buffer._w8a8_backward_plan = object()
    buffer._graph_plans = {"capture": object()}
    buffer.flexbal = flexbal
    buffer._balance = None
    buffer._host_plan_cache = {"host": object()}
    buffer._mx_shared_weight_planes = {"shared": object()}
    buffer._weight_stream = object()
    buffer.dispatch_rebuilder_factory = buffer._v4_last_opts = object()
    buffer._sequence = buffer._gradient_epoch = 9
    buffer._symmetric_weight_slot_epochs = [9]
    buffer._symmetric_weight_slot_ready = [object()]
    _OWNERS.add(runtime)
    try:
        with buffer._lock:
            buffer.freeze_submissions()
            with pytest.raises(RuntimeError, match="FORCE STOP"):
                runtime.ensure_alive()
            with pytest.raises(RuntimeError, match="still in progress"):
                buffer.abort_local()
        assert not session.calls and runtime in _OWNERS
        if retry:
            session.fail = True
            with pytest.raises(RuntimeError, match="incomplete teardown"):
                buffer.abort_local()
            assert runtime in _OWNERS
            with pytest.raises(RuntimeError):
                runtime.ensure_alive()
            with pytest.raises(RuntimeError):
                buffer.destroy()
            session.fail = False
        buffer.abort_local()
        buffer.abort_local()
        buffer.destroy()
        assert session.calls == 1 + int(retry)
        assert runtime.closed and runtime not in _OWNERS
        assert runtime.stream is None
        assert buffer._plan is None
        assert buffer._w8a8_backward_plan is None and not buffer._graph_plans
        with pytest.raises(RuntimeError, match="destroyed"):
            buffer.prepare(1)
        with pytest.raises(RuntimeError, match="destroyed"):
            buffer.validate_inputs(1)
        with pytest.raises(RuntimeError):
            runtime.ensure_alive()
        if flexbal:
            assert not buffer._host_plan_cache and not buffer._symmetric_weight_slot_ready
            assert buffer._weight_stream is None and runtime._weight_arena is None
            assert buffer.dispatch_rebuilder_factory is buffer._v4_last_opts is None
            assert not buffer._symmetric_weight_slot_epochs
            assert buffer._sequence == buffer._gradient_epoch == 0
    finally:
        _OWNERS.discard(runtime)
