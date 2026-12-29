"""CPU regression tests for Global Clos recovery and safe failure handling."""

from contextlib import nullcontext
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest


def test_native_progress(tmp_path):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler required")
    binary = tmp_path / ("progress.exe" if sys.platform == "win32" else "progress")
    include = Path(__file__).resolve().parents[2] / "csrc/direct"
    source = tmp_path / "progress.cpp"
    source.write_text(r"""
#include "runtime/recovery.h"
#include "runtime/notify_host_wait.h"
#include <cassert>
#include <string>
using namespace ascend_deepep;
using namespace ascend_deepep::runtime;

template<class Fn>
void rejects(Fn fn) {
    try { fn(); assert(false); } catch (const std::runtime_error&) {}
}

int main() {
    RecoveryRecord record{};
    RecoveryProgress progress(42, &record);
    record = progress.Initial();
    auto issue = [&](RecoveryPhase phase) { return progress.Issue(phase, 8, 99); };
    auto publish = [&](RecoveryTicket ticket) {
        assert(CanPublishRecovery(ticket, record));
        record.completed = ticket.sequence;
        record.completed_check = ~ticket.sequence;
    };
    auto first = issue(RecoveryPhase::Notify);
    static_assert(sizeof(RecoveryTicket) == 24);
    auto stale = first;
    stale.generation++;
    assert(!CanPublishRecovery(stale, record));
    publish(first);
    assert(!CanPublishRecovery(first, record));
    progress.Freeze();
    int reads = 0;
    auto read = [&] { ++reads; return record; };
    auto state = progress.PrepareResume(42, read);
    assert(reads == 2 && state[0] == 42 && state[1] == 1 && state[2] == 1);
    rejects([&] { progress.PrepareResume(43, read); });
    reads = 0;
    rejects([&] { progress.PrepareResume(42, [&] { return ++reads == 1 ? record : progress.Initial(); }); });
    assert(reads == 2);
    try {
        issue(RecoveryPhase::Dispatch);
        assert(false);
    } catch (const std::runtime_error& error) {
        assert(std::string(error.what()).find("[DEEPEP_NOTIFY_WAIT_ABORTED]") != std::string::npos);
    }
    auto torn = record;
    torn.completed_check++;
    rejects([&] { progress.PrepareResume(42, [&] { return torn; }); });
    rejects([&] { progress.PrepareResume(42, [] { return RecoveryRecord{}; }); });
    progress.Open();
    publish(issue(RecoveryPhase::Notify));
    issue(RecoveryPhase::Dispatch);  // interrupted before its commit
    assert(!CanPublishRecovery(issue(RecoveryPhase::Barrier), record));
    progress.Freeze();
    reads = 0;
    state = progress.PrepareResume(42, read);
    assert(reads == 1 && state[1] == 4 && state[2] == 2);
    progress.Open();
    rejects([&] { progress.Issue(RecoveryPhase::Combine, 8, 100); });
    NotifyHostWait wait;
    uint32_t slot = 0;
    rejects([&] { wait.Wait(&slot, 1, 1, 0, 0, nullptr, [&](auto) {wait.Abort();}); });
    rejects([&] { wait.Check(); });
    wait.ResetAfterQuiescence();
    slot = 2;
    assert(wait.Wait(&slot, 1, 1, 0, 0)[0] == 1);
}
""")
    flags = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-UNDEBUG", "-I" + str(include)]
    subprocess.run([compiler, *flags, str(source), "-o", str(binary)], check=True, timeout=90)
    subprocess.run([str(binary)], check=True, timeout=10)


@pytest.fixture(params=["Buffer", "ElasticBuffer"])
def make_buffer(monkeypatch, request):
    """Use the public constructors and lifecycle with CPU stand-ins for device calls."""
    dist = pytest.importorskip("torch.distributed")
    from ascend_deepep.backends.direct import api, buffer, elastic
    from ascend_deepep.utils import kernel_trace

    def new_runtime(*args):
        runtime = Mock()
        runtime.bootstrap_uid = args[7]
        runtime.is_initialized.return_value = runtime.local_abort_started.return_value = True
        runtime.num_device_aiv.return_value = 64
        runtime._prepare_resume.side_effect = lambda generation: (generation, 3, 3, 77)
        return runtime

    factory = Mock()
    module = SimpleNamespace(
        dispatch_jit_enabled=False,
        get_shmem_bootstrap=lambda key: (0, []),
        get_shmem_unique_id=Mock(side_effect=[[1], [2]]),
    )
    stream = Mock()
    backend = buffer if request.param == "Buffer" else elastic
    monkeypatch.setattr(backend, "get_native_class", lambda _: factory)
    monkeypatch.setattr(buffer, "load_native_module", lambda: module)
    monkeypatch.setattr(backend, "load_native_module", lambda: module)
    monkeypatch.setattr(backend, "_resolve_group_or_comm", lambda group, comm: (0, 4, group))
    monkeypatch.setattr(backend, "get_global_comm_stream", lambda: stream)
    monkeypatch.setattr(buffer, "_bootstrap_all_gather", lambda *args: [args[-1]] * 4)
    monkeypatch.setattr(buffer, "_is_capturing", lambda: False)
    monkeypatch.setattr(buffer, "_use_comm_stream", lambda _: nullcontext())
    monkeypatch.setattr(elastic, "_use_comm_stream", lambda _: nullcontext())
    monkeypatch.setattr(elastic, "_validate_group_consensus", lambda *args: None)
    monkeypatch.setattr(elastic, "_current_npu_stream", object)
    monkeypatch.setattr(elastic, "_synchronize_npu_device", lambda: None)
    monkeypatch.setattr(elastic, "EventHandle", Mock())
    monkeypatch.setattr(dist, "get_backend", lambda _: "gloo")
    monkeypatch.setattr(dist, "get_world_size", lambda _: 4)

    def create(*, trace=False, native=None, **kwargs):
        factory.side_effect = new_runtime if native is None else [native]
        monkeypatch.setattr(kernel_trace, "_recorder_enabled", lambda: trace)
        monkeypatch.setattr(kernel_trace, "attach_trace_session", lambda *a, **kw: (None, object()))
        return getattr(api, request.param)(
            object(),
            num_bytes=128 << 20,
            transport="udma",
            explicitly_destroy=True,
            shmem_init_timeout_secs=123,
            **kwargs,
        )

    return create


@pytest.mark.parametrize("failures", [0, 1, 2])
def test_constructor_rollback(make_buffer, monkeypatch, failures):
    from ascend_deepep.backends.direct import buffer

    native, retained = Mock(), []
    monkeypatch.setattr(buffer, "_ORPHANED_NATIVE_RESOURCES", retained)
    errors = [None] * 4
    errors[0 if failures else 2] = "record allocation failed"

    def exchange(group, comm, size, value):
        return errors if value is None or isinstance(value, str) else [value] * size

    gather = Mock(side_effect=exchange)
    monkeypatch.setattr(buffer, "_bootstrap_all_gather", gather)
    if errors[0]:
        native._enable_fast_recovery.side_effect = RuntimeError(errors[0])
    native.abort_local.side_effect = [RuntimeError("rollback failed")] * failures + [None]
    with pytest.raises(RuntimeError, match="record allocation failed") as caught:
        make_buffer(enable_fast_recovery=True, native=native)
    assert gather.call_count == 4  # Bootstrap, UID, generation and initialization status.
    assert gather.call_args.args[-1] == errors[0]
    native.abort_initialization.assert_not_called()
    native.barrier.assert_not_called()
    assert native.abort_local.call_count == (2 if failures else 1)
    assert retained == ([(native,)] if failures == 2 else [])
    if failures == 2:
        assert "rollback failed" in str(caught.value)


@pytest.mark.parametrize("stage", ["generation", "ready", "failed", "freeze_error"])
def test_constructor_lost_exchange(make_buffer, monkeypatch, stage):
    from ascend_deepep.backends.direct import buffer

    native, retained = Mock(), []
    monkeypatch.setattr(buffer, "_ORPHANED_NATIVE_RESOURCES", retained)
    if stage == "failed":
        native._enable_fast_recovery.side_effect = RuntimeError("record allocation failed")
    if stage == "freeze_error":
        native._freeze.side_effect = RuntimeError("freeze failed")
    timeout = TimeoutError("lost initialization exchange")
    lost_call = 3 if stage == "generation" else 4  # After bootstrap and UID.

    def exchange(group, comm, size, value):
        if gather.call_count == lost_call:
            raise timeout
        return [value] * size

    gather = Mock(side_effect=exchange)
    monkeypatch.setattr(buffer, "_bootstrap_all_gather", gather)
    with pytest.raises(TimeoutError) as caught:
        make_buffer(enable_fast_recovery=True, native=native)
    assert caught.value is timeout
    assert gather.call_count == lost_call
    assert native._enable_fast_recovery.call_count == int(stage != "generation")
    native.abort_initialization.assert_not_called()
    native.barrier.assert_not_called()
    native.elastic_barrier.assert_not_called()
    native.destroy.assert_not_called()
    if stage in ("ready", "freeze_error"):
        native._freeze.assert_called_once_with()
        native.abort_local.assert_not_called()
        assert retained == [(native,)]
    else:
        native.abort_local.assert_called_once_with()
        assert not retained


def test_recovery_is_opt_in(make_buffer):
    from ascend_deepep.errors import NotifyWaitAborted

    default = make_buffer()
    assert not default.enable_fast_recovery
    default.abort_host_wait()
    default._native.abort_host_wait.assert_called_once()
    default._native._enable_fast_recovery.assert_not_called()
    with pytest.raises(RuntimeError, match="enable_fast_recovery"):
        default.resume()
    default.abort_local()

    buf = make_buffer(enable_fast_recovery=True)
    buf._native._enable_fast_recovery.assert_called_once_with(buf._recovery.generation)
    buf.abort_host_wait()
    buf.abort_host_wait()
    buf._native._freeze.assert_called_once()
    assert buf._recovery.round == 1 and buf._host_wait_aborted
    if hasattr(buf, "is_available"):
        assert not buf.is_available()
    with pytest.raises(NotifyWaitAborted):
        buf.dispatch(None)
    with pytest.raises(RuntimeError, match="frozen"):
        buf.reinitialize()
    buf.abort_local()


def test_freeze_during_submission(make_buffer, monkeypatch):
    """A freeze after Python admission must still cancel native ticket issuance."""
    from ascend_deepep.backends.direct import buffer, elastic
    from ascend_deepep.errors import NotifyWaitAborted

    def submit(*args):
        buf.abort_host_wait()
        raise RuntimeError("[DEEPEP_NOTIFY_WAIT_ABORTED] communication frozen")

    buf = make_buffer(enable_fast_recovery=True)
    v1 = isinstance(buf, buffer.Buffer)
    backend = buffer if v1 else elastic
    buf._udma_auto_policy = None
    monkeypatch.setattr(backend, "_get_allocation_stream_id", lambda _: 0)
    if v1:
        handle = buffer._V1Handle((None,) * 6, buf)
        options = dict(config=buffer.Config(num_aiv=8, udma_wqes_per_visit=32, udma_peers_per_worker=1))
        monkeypatch.setattr(buffer, "_use_comm_stream_after_dependency", lambda *a: nullcontext())
        op = buf._native.intranode_combine
    else:
        handle = object.__new__(elastic.EPHandle)
        handle._buffer_token, handle._dispatch_layout = buf._handle_token, (None,) * 6
        handle.num_sms, handle.num_max_tokens_per_rank, handle.do_expand = 8, 16, False
        options = {}
        monkeypatch.setattr(elastic, "_validate_combine_tensors", lambda *a: None)
        monkeypatch.setattr(elastic, "_try_record_event", lambda _: None)
        monkeypatch.setattr(elastic, "_use_stream_after_event", lambda *a: nullcontext())
        op = buf._native._intranode_combine_begin
    op.side_effect = submit
    with pytest.raises(NotifyWaitAborted, match="communication frozen"):
        buf.combine(None, handle, **options)
    with pytest.raises(NotifyWaitAborted, match="frozen for recovery"):
        buf.barrier()
    buf.abort_local()


@pytest.mark.parametrize(
    "change",
    [{"rank": 2}, {"size": 8}, {"generation": 8}, {"recovery_id": 2}, {"completed_seq": 4}, {"order_digest": -1}],
)
def test_unsafe_vote_overrides_a_gap(change):
    from ascend_deepep.backends.direct._recovery import _recovery_decision

    votes = [
        dict(rank=i, size=4, generation=7, recovery_id=1, submitted_seq=3, completed_seq=3, order_digest=11, capacity=0)
        for i in range(4)
    ]
    votes[0]["completed_seq"] = 2
    votes[3].update(change)
    with pytest.raises(RuntimeError, match="recovery vote"):
        _recovery_decision(votes, 4)


def test_control_group(monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    from ascend_deepep.backends.direct._recovery import _resolve_control_group

    buf = SimpleNamespace(group=object(), num_ranks=4)
    control = object()
    monkeypatch.setattr(dist, "get_backend", lambda g: "hccl" if g is buf.group else "undefined")
    monkeypatch.setattr(dist, "get_backend_config", lambda _: "cpu:gloo,npu:hccl")
    monkeypatch.setattr(dist, "get_world_size", lambda _: 4)
    with pytest.raises(ValueError, match="explicit CPU"):
        _resolve_control_group(buf, None)
    with pytest.raises(ValueError, match="CPU"):
        _resolve_control_group(buf, buf.group)
    assert _resolve_control_group(buf, control) is control
    monkeypatch.setattr(dist, "get_world_size", lambda _: 2)
    with pytest.raises(ValueError, match="size"):
        _resolve_control_group(buf, control)


@pytest.mark.parametrize("error", ["missing_stop", "freeze", "record", "async_setup", "stale", "prepare", "lost_vote"])
def test_refusal_stays_frozen(make_buffer, monkeypatch, error):
    import torch.distributed as dist

    buf = make_buffer(enable_fast_recovery=True)
    native = buf._native
    if error in ("record", "async_setup"):
        from ascend_deepep.backends.direct import buffer, elastic

        backend = buffer if isinstance(buf, buffer.Buffer) else elastic
        owner = object()
        fail = Mock(side_effect=RuntimeError("event failure"))
        monkeypatch.setattr(backend, "_try_record_event", fail if error == "record" else Mock())
        monkeypatch.setattr(backend.EventOverlap, "_from_resources", fail)
        with pytest.raises(RuntimeError, match="event failure"):
            buf._finish_comm_event(error == "async_setup", (owner,))
        assert buf._failed_event_tensors == (owner,)
        with pytest.raises(RuntimeError, match="failed completion event"):
            buf.get_comm_stream()
    if error == "freeze":
        native._freeze.side_effect = RuntimeError("freeze failed")
        with pytest.raises(RuntimeError, match="freeze failed"):
            buf.abort_host_wait()
        native.abort_host_wait.assert_called_once()
    elif error != "missing_stop":
        buf.abort_host_wait()
    if error == "stale":
        native._prepare_resume.side_effect = lambda generation: (generation + 1, 3, 3, 77)
    if error == "prepare":
        native._prepare_resume.side_effect = RuntimeError("record changed during recheck")

    def gather(out, value, group):
        if error == "lost_vote" and value[0] == 0:
            raise TimeoutError("missing vote")
        assert value.tolist() == [-1] * 8
        for part in out:
            part.copy_(value)

    monkeypatch.setattr(dist, "all_gather", gather)
    with pytest.raises((RuntimeError, TimeoutError), match="recovery vote|missing vote"):
        buf.resume()
    assert buf._recovery.frozen and buf._recovery.refused
    with pytest.raises(RuntimeError, match="unsafe recovery vote"):
        buf.resume()
    assert native._prepare_resume.call_count == int(error in ("stale", "prepare", "lost_vote"))
    native._commit_resume.assert_not_called()
    native.abort_local.assert_not_called()
    buf.abort_local()
    assert buf._failed_event_tensors is None


def _collect_votes(monkeypatch, buf, *, change=None, on_stage=None, peer_capacity=None):
    import torch
    import torch.distributed as dist

    votes = []

    def gather(out, value, group):
        assert group is buf.group and value.device.type == "cpu" and value.dtype == torch.int64
        assert buf._recovery.frozen and buf._host_wait_aborted
        for rank, part in enumerate(out):
            part.copy_(value)
            if value.numel() == 8:
                part[0] = rank
        if value.numel() == 8:
            if change:
                out[3][4:7] = torch.tensor(change)
            if peer_capacity is not None:
                out[2][7] = peer_capacity
        votes.append(value.numel())
        if value.numel() == 1 and on_stage:
            on_stage(votes.count(1) - 1, out)

    monkeypatch.setattr(dist, "all_gather", gather)
    return votes


@pytest.mark.parametrize("gap", [False, True])
@pytest.mark.parametrize("fail_cleanup", [False, True])
def test_wait_failure_uses_progress_vote(make_buffer, monkeypatch, gap, fail_cleanup):
    from ascend_deepep.backends.direct import buffer, elastic

    buf = make_buffer(enable_fast_recovery=True)
    backend = buffer if isinstance(buf, buffer.Buffer) else elastic
    old, event, owner = buf._native, Mock(), object()
    monkeypatch.setattr(backend, "_try_record_event", lambda _: event)
    event.current_stream_wait.side_effect = RuntimeError("wait failed")
    with pytest.raises(RuntimeError, match="wait failed"):
        buf._finish_comm_event(False, (owner,))
    with pytest.raises(RuntimeError, match="failed completion event"):
        buf.get_comm_stream()
    if hasattr(buf, "is_available"):
        assert not buf.is_available()

    def finish():
        assert buf._failed_event_tensors == (event, owner)
        if fail_cleanup:
            raise RuntimeError("commit failed")

    finish_old = old.abort_local if gap else old._commit_resume
    finish_old.side_effect = finish
    buf.abort_host_wait()
    votes = _collect_votes(monkeypatch, buf, change=(3, 2, 77) if gap else None)
    if fail_cleanup:
        with pytest.raises(RuntimeError, match="local release|commit failed"):
            buf.resume()
        assert buf._recovery.frozen and buf._failed_event_tensors == (event, owner)
    else:
        assert buf.resume() and (buf._native is not old) == gap
        assert buf._failed_event_tensors is None and not buf._recovery.wait_failed
        assert buf.get_comm_stream() is not None
    assert votes[0] == 8
    finish_old.assert_called_once()
    finish_old.side_effect = None
    buf.abort_local()
    assert buf._failed_event_tensors is None


@pytest.mark.parametrize("make_buffer", ["ElasticBuffer"], indirect=True)
@pytest.mark.parametrize("error", ["record", "wait"])
def test_barrier_event_failure(make_buffer, monkeypatch, error):
    from ascend_deepep.backends.direct import elastic

    buf = make_buffer(enable_fast_recovery=True)
    failed, event = RuntimeError("barrier event failed"), Mock()
    event.current_stream_wait.side_effect = failed
    monkeypatch.setattr(elastic, "EventHandle", Mock(side_effect=[Mock(), failed if error == "record" else event]))
    with pytest.raises(RuntimeError, match="barrier event failed"):
        buf.barrier()
    buf.abort_host_wait()
    votes = _collect_votes(monkeypatch, buf)
    if error == "record":
        with pytest.raises(RuntimeError, match="unsafe recovery vote"):
            buf.resume()
        buf._native._prepare_resume.assert_not_called()
    else:
        assert buf._failed_event_tensors == (event,)
        assert buf.resume() and buf._failed_event_tensors is None
        buf._native._commit_resume.assert_called_once()
    assert votes == [8]
    buf.abort_local()


@pytest.mark.parametrize("make_buffer", ["ElasticBuffer"], indirect=True)
@pytest.mark.parametrize("gap", [False, True])
@pytest.mark.parametrize("local,peer", [(0, 0), (0, 16), (16, 0), (16, 16), (16, 32), (0, -1)])
def test_first_dispatch_capacity(make_buffer, monkeypatch, gap, local, peer):
    buf = make_buffer(enable_fast_recovery=True)
    buf.num_max_tokens_per_rank = local
    old = buf._native
    votes = _collect_votes(monkeypatch, buf, change=(3, 2, 77) if gap else None, peer_capacity=peer)
    buf.abort_host_wait()
    if peer in (-1, 32):
        with pytest.raises(RuntimeError, match="capacity"):
            buf.resume()
        assert buf._recovery.frozen and votes == [8]
        old.abort_local.assert_not_called()
        old._commit_resume.assert_not_called()
    else:
        assert buf.resume() and (buf._native is not old) == gap
        assert buf.num_max_tokens_per_rank == max(local, peer)
        assert votes == [8] + [1] * (10 if gap else 0)
    buf.abort_local()


@pytest.mark.parametrize("completed, change", [(3, None), (2, None), (3, (3, 2, 77)), (3, (3, 3, 78)), (3, (4, 4, 77))])
def test_resume_in_place(make_buffer, monkeypatch, completed, change):
    """A local or peer gap, or divergent history, requires rebuilding the runtime."""
    from ascend_deepep.backends.direct import buffer, elastic

    buf = make_buffer(enable_fast_recovery=True, trace=True)
    exchanges = Mock(wraps=buffer._bootstrap_all_gather)
    monkeypatch.setattr(buffer, "_bootstrap_all_gather", exchanges)
    v1 = isinstance(buf, buffer.Buffer)
    old, token = buf._native, buf._handle_token
    generation = buf._recovery.generation
    old._prepare_resume.side_effect = lambda expected: (generation, 3, completed, 77)
    stream, trace = buf.get_comm_stream(), buf._trace_session
    if v1:
        slot, handle = buf._slot, buffer._V1Handle((), buf)
    else:
        handle = object.__new__(elastic.EPHandle)
        handle._buffer_token = token
    votes = _collect_votes(monkeypatch, buf, change=change)
    buf.abort_host_wait()
    assert buf.resume() is True
    assert buf.get_comm_stream() is stream and buf._handle_token is not token
    old.destroy.assert_not_called()
    old._prepare_resume.assert_called_once_with(generation)
    if v1:
        assert buf.is_available() and buf._slot._native_resources is buf._native
        with pytest.raises(ValueError, match="current V1 handle"):
            buffer._validate_v1_owner(buf, handle)
    else:
        assert buf.runtime is buf._native
        with pytest.raises(ValueError, match="different ElasticBuffer"):
            buf._validate_handle(handle)
    if completed == 3 and change is None:
        assert votes == [8] and buf._native is old
        exchanges.assert_not_called()
        old.abort_local.assert_not_called()
        old._commit_resume.assert_called_once()
    else:
        assert votes == [8] + [1] * (9 if v1 else 11)  # Includes trace attachment.
        assert exchanges.call_count == 3  # Generation, bootstrap agreement and UID.
        assert buf._native is not old and buf._trace_session is not trace
        assert buf._recovery.generation != old._enable_fast_recovery.call_args.args[0]
        old.abort_local.assert_called_once()
        old._commit_resume.assert_not_called()
        assert old.bootstrap_uid == [1] and buf._native.bootstrap_uid == []
        steps = ["instance_submit", "instance_wait", "metadata", "control", "workspace"]
        if v1:
            with pytest.raises(ValueError, match="different Buffer"):
                buf._validate_slot(slot)
        else:
            steps += ["stream_wait", "stream_submit", "stream_wait"]
        assert buf._native._rebuild_step.call_args_list == [
            call("prepare"),
            call("connect", [2]),
            *(call(name) for name in (*steps, "commit")),
        ]
        # A completed round on the rebuilt runtime must be reusable.
        votes = _collect_votes(monkeypatch, buf)
        buf.abort_host_wait()
        assert buf.resume() and votes == [8]
        buf._native._commit_resume.assert_called_once()
    buf.abort_local()


def test_rebuild_explicit_endpoint_skips_uid(make_buffer, monkeypatch):
    from ascend_deepep.backends.direct import buffer

    buf = make_buffer(enable_fast_recovery=True, shmem_ip_port="tcp://127.0.0.1:19091")
    _collect_votes(monkeypatch, buf, change=(3, 2, 77))
    buf.abort_host_wait()
    assert buf.resume()
    buffer.load_native_module().get_shmem_unique_id.assert_not_called()
    buf._native._rebuild_step.assert_any_call("connect")
    buf.abort_local()


_STAGES = ("release", "prepare", "connect", "instance_submit", "instance_wait", "metadata", "control", "setup")
_ROLLBACK = {"huge_pages": "prepare", "rollback": "connect", "record": "setup"}
_FAILURES = (
    *_STAGES,
    *_ROLLBACK,
    "uid",
    "lost_prepare",
    "lost_connect",
    "lost_instance_submit",
    "lost_control",
    "local_workspace",
    "trace",
)


@pytest.mark.parametrize(
    "make_buffer, failure",
    [
        (api, failure)
        for api in ("Buffer", "ElasticBuffer")
        for failure in (_FAILURES if api == "Buffer" else (*_FAILURES, "submit", "lost_submit", "wait"))
    ],
    indirect=["make_buffer"],
)
def test_failed_rebuild(make_buffer, monkeypatch, failure):
    """Do not wait on rejected submissions or free a possibly active runtime."""
    from ascend_deepep.backends.direct import buffer

    buf = make_buffer(enable_fast_recovery=True, trace=True, use_1g_huge_pages=failure == "huge_pages")
    uid = buffer.load_native_module().get_shmem_unique_id
    uid.reset_mock()
    if failure == "uid":
        uid.side_effect = RuntimeError("UID allocation failed")
    old = buf._native
    stages = _STAGES if isinstance(buf, buffer.Buffer) else (*_STAGES, "submit", "wait")
    stages = (*stages, "trace")
    failed = {**_ROLLBACK, "local_workspace": "setup", "uid": "connect"}.get(failure, failure.removeprefix("lost_"))
    created = []
    factory = buf._runtime_factory

    def fail_step(name, *args):
        if name == _ROLLBACK.get(failure, "workspace"):
            raise RuntimeError(f"{name} failed")

    def rebuild(**kwargs):
        runtime = factory(**kwargs)
        created.append(runtime)
        if failure == "record":
            runtime._enable_fast_recovery.side_effect = RuntimeError("record copy failed")
        elif failure == "local_workspace" or failure in _ROLLBACK:
            runtime._rebuild_step.side_effect = fail_step
        if failure in _ROLLBACK:
            runtime.abort_local.side_effect = [RuntimeError("rollback failed"), None]
            runtime.local_abort_started.return_value = failure == "record"
        return runtime

    def report(index, out):
        if stages[index] != failed:
            return
        if failure.startswith("lost_"):
            raise TimeoutError("lost vote")
        if failure in ("local_workspace", "uid") or failure in _ROLLBACK:
            assert out[0].item() == 0
        else:
            out[2].zero_()

    monkeypatch.setattr(buf, "_runtime_factory", rebuild)
    votes = _collect_votes(monkeypatch, buf, change=(3, 2, 77), on_stage=report)
    buf.abort_host_wait()
    with pytest.raises((RuntimeError, TimeoutError), match="Buffer rebuild failed|lost vote|rollback failed"):
        buf.resume()
    assert buf._recovery.refused and buf._host_wait_aborted
    assert uid.call_count == int(failed not in ("release", "prepare"))
    assert votes == [8] + [1] * (stages.index(failed) + 1)
    if isinstance(buf, buffer.Buffer):
        assert not buf.is_available()
    old.abort_local.assert_called_once()
    with pytest.raises(RuntimeError):
        buf.get_comm_stream()
    if failed == "release":
        assert not created
        return
    (new,) = created
    assert call("commit") not in new._rebuild_step.call_args_list
    if failed == "prepare" or failure == "uid":
        new._rebuild_step.assert_called_once_with("prepare")
    if failed == "instance_submit":
        assert call("instance_wait") not in new._rebuild_step.call_args_list
    if failed == "setup":
        assert call("stream_submit") not in new._rebuild_step.call_args_list
    if failed == "submit":
        # The pre-launch dependency was drained. Never wait on a rejected or unconfirmed launch.
        assert new._rebuild_step.call_args_list[-2:] == [call("stream_wait"), call("stream_submit")]
    if failure in _ROLLBACK:
        assert buf._native is new and buf._local_abort_incomplete()
        buf.abort_local()
        assert new.abort_local.call_count == 2
    elif failure in ("prepare", "uid", "connect", "metadata", "control", "local_workspace"):
        new.abort_local.assert_called_once()
    else:
        assert buf._native is new
        new.abort_local.assert_not_called()
        buf.abort_local()  # Explicit cleanup after external isolation.
    assert buf._native is None
