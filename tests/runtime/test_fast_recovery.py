"""CPU tests for progress tracking and the single EP recovery vote."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import inspect
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from threading import Barrier, Event, local
from types import SimpleNamespace

import pytest


def test_stop_windows_and_votes():
    root = Path(__file__).resolve().parents[2]
    script = runpy.run_path(str(root / "tests/clos/source/ep4_stop_device.py"))
    needs_rebuild = runpy.run_path(str(root / "deep_ep/backends/direct/_recovery.py"))["_needs_rebuild"]
    for phase in script["PHASES"]:
        votes = []
        for rank in range(4):
            target = script["window_for"](phase, rank, 7)
            tag, seq = target.point, target.sequence
            stamp = [tag, seq, ~tag, ~seq]
            marker = stamp + [0] * 4
            assert target.matches(marker)
            assert not target.matches(marker, drained=True)
            assert target.matches(stamp * 2, drained=True)
            assert not target.matches(stamp * 2)
            for index in range(len(marker)):
                torn = marker.copy()
                torn[index] ^= 1
                assert not target.matches(torn)
            votes.append(
                dict(
                    rank=rank,
                    size=4,
                    generation=42,
                    recovery_id=1,
                    order_digest=123,
                    submitted_seq=target.submitted,
                    completed_seq=target.completed,
                )
            )
        if phase == "dispatch_split":
            assert [s["completed_seq"] for s in votes] == [8, 9, 9, 9]
        assert needs_rebuild(votes, 4) == (phase not in script["REUSABLE"])


@pytest.mark.parametrize("failure", ["none", "self", "peer", "unknown", "restart"])
def test_stop_device_coordination(failure):
    script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "clos/source/ep4_stop_device.py"))
    events = []

    def gather(result):
        events.append("gather")
        peer_ok = failure != "peer"
        return [result] * 3 + [dict(ok=peer_ok)]

    def restart(device, *, rebuild_all_resources):
        assert device == 3 and not rebuild_all_resources
        if failure == "restart":
            raise RuntimeError("lost context")

    npu = SimpleNamespace(stop_device=lambda _: {"self": 1, "unknown": None}.get(failure, 0), restart_device=restart)
    args = npu, 3, gather, lambda stage, **details: events.append(stage)
    if failure == "none":
        script["stop_and_restart"](*args)
    else:
        with pytest.raises(RuntimeError, match="device failed"):
            script["stop_and_restart"](*args)
    expected = ["stop_device", "gather"]
    if failure in ("none", "restart"):
        expected += ["restart_device", "gather"]
    assert events == expected


@pytest.mark.parametrize(
    "fault", ["none", "no_counts", "wrong_count", "wrong_vote", "partial_golden", "stale_runtime", "launcher"]
)
def test_stop_suite_gates_on_both_idle_controls(monkeypatch, tmp_path, fault):
    script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "clos/source/ep4_stop_device.py"))
    seen = []

    def launch(command, *, check, **kwargs):
        api, phase = (command[command.index(flag) + 1] for flag in ("--api", "--phase"))
        seen.append((api, phase))
        assert check and "--experimental-resume" in command and "--exclusive-devices" in command
        assert "--confirm-fenced-and-preserved" not in command
        case = Path(command[command.index("--rank-logs") + 1])
        reuse = phase in script["REUSABLE"]
        for rank in range(4):
            target_phase = "notify_sync" if fault == "stale_runtime" else "idle"
            bad = (api, phase, rank) == ("v1", target_phase, 3)
            if bad and fault == "launcher":
                raise subprocess.CalledProcessError(1, command)
            target = script["window_for"](phase, rank, 7 if api == "v2" else 6)
            state = dict(generation=12, submitted_seq=target.submitted, completed_seq=target.completed)
            if bad and fault == "wrong_count":
                state["completed_seq"] -= 1
            records = [dict(event="stop_device", ok=True), dict(event="restart_device", ok=True)]
            if not bad or fault != "no_counts":
                records.append(dict(event="frozen", state=state))
            records.append(dict(event="resume", reused=False if bad and fault == "wrong_vote" else reuse))
            records.append(
                dict(
                    event="runtime_checked",
                    same_buffer=True,
                    old_handle_rejected=True,
                    generation=12 if reuse or (bad and fault == "stale_runtime") else 13,
                )
            )
            records.append(dict(event="golden_pass", delta=4.0))
            if not bad or fault != "partial_golden":
                records.append(dict(event="golden_pass", delta=8.0))
            verdict = "EXPERIMENTAL_PASS_REUSED" if reuse else "EXPERIMENTAL_PASS_REBUILT"
            records.append(dict(event=verdict, reused=reuse))
            with (case / f"rank-{rank}.jsonl").open("x", encoding="utf-8") as log:
                for record in records:
                    print(json.dumps(dict(api=api, phase=phase, rank=rank, mode="experimental", **record)), file=log)

    monkeypatch.setattr(subprocess, "run", launch)
    if fault == "none":
        script["run_suite"](tmp_path / "suite")
        assert len(set(seen)) == len(seen) == 23 and ("v1", "barrier") not in seen
    else:
        with pytest.raises(subprocess.CalledProcessError if fault == "launcher" else RuntimeError):
            script["run_suite"](tmp_path / "suite")
        assert len(seen) == (4 if fault == "stale_runtime" else 2)
    assert seen[:2] == [("v2", "idle"), ("v1", "idle")]


@pytest.mark.parametrize("probe", [False, True])
def test_native_progress(tmp_path, probe):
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
#ifdef DEEPEP_TEST_STOP_DEVICE
    progress.ArmStopProbe(&record, static_cast<uint64_t>(StopPoint::NotifyTail));
#endif
    auto first = issue(RecoveryPhase::Notify);
#ifdef DEEPEP_TEST_STOP_DEVICE
    assert(first.probe_address == reinterpret_cast<uint64_t>(&record) && first.stop_point == 2);
#else
    static_assert(sizeof(RecoveryTicket) == 24);
#endif
    auto stale = first;
    stale.generation++;
    assert(!CanPublishRecovery(stale, record));
    publish(first);
    assert(!CanPublishRecovery(first, record));
    progress.Freeze();
    auto state = progress.Snapshot(record);
    assert(state[0] == 42 && state[1] == 1 && state[2] == 1);
    try {
        issue(RecoveryPhase::Dispatch);
        assert(false);
    } catch (const std::runtime_error& error) {
        assert(std::string(error.what()).find("[DEEPEP_NOTIFY_WAIT_ABORTED]") != std::string::npos);
    }
    auto torn = record;
    torn.completed_check++;
    rejects([&] { progress.Snapshot(torn); });
    rejects([&] { progress.Snapshot({}); });
    progress.Open();
    auto second = issue(RecoveryPhase::Notify);
#ifdef DEEPEP_TEST_STOP_DEVICE
    assert(!second.probe_address && !second.stop_point);
#endif
    publish(second);
    issue(RecoveryPhase::Dispatch);  // interrupted before its commit
    assert(!CanPublishRecovery(issue(RecoveryPhase::Barrier), record));
    progress.Freeze();
    state = progress.Snapshot(record);
    assert(state[1] == 4 && state[2] == 2);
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
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-UNDEBUG",
            *(["-DDEEPEP_TEST_STOP_DEVICE"] if probe else []),
            "-I" + str(include),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=10)


@pytest.mark.parametrize("api", ["Buffer", "ElasticBuffer"])
def test_buffer_recovery_is_opt_in(monkeypatch, api):
    pytest.importorskip("torch")
    from deep_ep.backends.direct import api as public, buffer, elastic
    from deep_ep.errors import NotifyWaitAborted

    backend = buffer if api == "Buffer" else elastic
    ctor = getattr(public, api)
    calls = []
    waiting, cancelled = Event(), Event()
    monkeypatch.setattr(backend, "_resolve_group_or_comm", lambda group, comm: (0, 4, group))
    monkeypatch.setattr(backend, "get_global_comm_stream", lambda: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(backend, "_prepare_shmem_bootstrap", lambda *a, **kw: ([1], "group"))
    monkeypatch.setattr(buffer, "_bootstrap_all_gather", lambda *args: [args[-1]] * 4)
    monkeypatch.setattr(buffer, "_is_capturing", lambda: False)
    monkeypatch.setattr(elastic, "_validate_group_consensus", lambda *args: None)
    monkeypatch.setattr(elastic.ElasticBuffer, "barrier", lambda *args, **kwargs: None)

    def freeze_and_cancel():
        calls.append("freeze")
        cancelled.set()

    def native(*args):
        return SimpleNamespace(
            _enable_fast_recovery=lambda generation: calls.append(generation),
            is_initialized=lambda: True,
            num_device_aiv=lambda: 64,
            destroy=lambda: None,
            abort_host_wait=lambda: calls.append("cancel"),
            _freeze=freeze_and_cancel,
            abort_local=lambda: None,
        )

    monkeypatch.setattr(backend, "get_native_class", lambda name: native)
    options = dict(num_bytes=128 << 20, transport="udma", explicitly_destroy=True)
    for flags in ({}, {"enable_fast_recovery": False}):
        default = ctor(object(), **options, **flags)
        assert not default.enable_fast_recovery and not calls
        default.abort_host_wait()
        assert calls == ["cancel"] and default._host_wait_aborted
        with pytest.raises(RuntimeError, match="enable_fast_recovery"):
            default.resume(object())
        default.destroy()
        calls.clear()
    enabled = ctor(object(), **options, enable_fast_recovery=True)
    assert enabled.enable_fast_recovery and len(calls) == 1 and calls[0] > 0
    if api == "Buffer":
        assert enabled.is_available()
    assert not hasattr(enabled, "freeze")
    assert not inspect.signature(enabled.abort_host_wait).parameters
    assert list(inspect.signature(enabled.resume).parameters) == ["control_group"]
    assert inspect.signature(enabled.resume).parameters["control_group"].default is None

    def poll():
        enabled._ensure_alive()
        waiting.set()
        assert cancelled.wait(5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(poll)
        assert waiting.wait(5)
        enabled.abort_host_wait()
        waiter.result(timeout=5)
    enabled.abort_host_wait()
    assert calls[1:] == ["freeze"]
    if api == "Buffer":
        assert not enabled.is_available()
    assert enabled._recovery.round == 1 and enabled._recovery.frozen and enabled._host_wait_aborted
    with pytest.raises(NotifyWaitAborted):
        enabled.dispatch(None)
    with pytest.raises(RuntimeError, match="frozen"):
        enabled.reinitialize()
    enabled.abort_local()


@pytest.mark.parametrize("api", ["Buffer", "ElasticBuffer"])
@pytest.mark.parametrize("operation", ["combine", "barrier"])
def test_freeze_during_submission(monkeypatch, api, operation):
    """Stop after Python admission, immediately before the native ticket is issued."""
    from deep_ep.backends.direct import buffer, elastic, _recovery
    from deep_ep.errors import NotifyWaitAborted

    v1 = api == "Buffer"
    backend = buffer if v1 else elastic
    buf = object.__new__(getattr(backend, api))
    buf._destroyed = buf._host_wait_aborted = False
    buf._failed_event_tensors = buf._udma_auto_policy = None
    buf._communication_stream = object()
    buf._handle_token = object()
    buf._recovery = object.__new__(_recovery.Recovery)
    buf._recovery.round, buf._recovery.frozen = 0, False
    buf._num_max_tokens_per_rank = 16
    buf.num_device_aiv = 64
    buf.transport = "udma"
    buf._udma_schedule = "peer"
    buf._udma_dispatch_peer_order = buf._udma_combine_peer_order = "rank"
    buf._udma_config = buffer.Config(num_aiv=8, udma_wqes_per_visit=32, udma_peers_per_worker=1)

    def submit(*args):
        if cancel:
            buf.abort_host_wait()
            assert buf._recovery.frozen
            raise RuntimeError("[DEEPEP_NOTIFY_WAIT_ABORTED] communication frozen")
        raise RuntimeError("DeepEP recovery sequence exhausted")

    buf._native = SimpleNamespace(
        _freeze=lambda: None,
        barrier=submit,
        elastic_barrier=submit,
        intranode_combine=submit,
        _intranode_combine_begin=submit,
    )
    monkeypatch.setattr(backend, "_get_allocation_stream_id", lambda _: 0)
    monkeypatch.setattr(backend, "_use_comm_stream", lambda _: nullcontext())
    monkeypatch.setattr(elastic, "_current_npu_stream", lambda: object())
    monkeypatch.setattr(elastic, "EventHandle", lambda _: SimpleNamespace(current_stream_wait=lambda: None))
    if v1:
        handle = buffer._V1Handle((None,) * 6, buf)
        options = dict(config=buf._udma_config)
        monkeypatch.setattr(buffer, "_use_comm_stream_after_dependency", lambda *a: nullcontext())
    else:
        handle = object.__new__(elastic.EPHandle)
        handle._buffer_token, handle._dispatch_layout = buf._handle_token, (None,) * 6
        handle.num_sms, handle.num_max_tokens_per_rank, handle.do_expand = 8, 16, False
        options = {}
        monkeypatch.setattr(elastic, "_validate_combine_tensors", lambda *a: None)
        monkeypatch.setattr(elastic, "_try_record_event", lambda _: None)
        monkeypatch.setattr(elastic, "_use_stream_after_event", lambda *a: nullcontext())

    def call():
        return buf.barrier() if operation == "barrier" else buf.combine(None, handle, **options)

    try:
        cancel = False
        with pytest.raises(RuntimeError, match="sequence exhausted") as failure:
            call()
        assert not isinstance(failure.value, NotifyWaitAborted) and not buf._host_wait_aborted
        cancel = True
        with pytest.raises(NotifyWaitAborted, match="communication frozen"):
            call()
        with pytest.raises(NotifyWaitAborted, match="frozen for recovery"):
            call()
    finally:
        buf._destroyed = True


@pytest.mark.parametrize(
    "api,failure",
    [
        (api, failure)
        for api in ("Buffer", "ElasticBuffer")
        for failure in (
            "none",
            "release",
            "peer_release",
            "construct",
            "missing_step",
            "peer_prepare",
            "connect",
            "peer_connect",
            "lost_connect",
            "instance_submit",
            "peer_instance_submit",
            "lost_instance_submit",
            "instance_wait",
            "peer_instance_wait",
            "lost_instance_wait",
            "metadata",
            "peer_metadata",
            "lost_metadata",
            "control",
            "peer_control",
            "lost_control",
            "workspace",
            "enable",
            "peer_setup",
            "peer_ready",
            "lost_ready",
            "trace",
        )
    ]
    + [
        ("ElasticBuffer", failure)
        for failure in ("event", "pre_sync", "submit", "peer_submit", "lost_submit", "timeout")
    ],
)
def test_resume_rebuild_in_place(monkeypatch, api, failure):
    """Run the actual constructors and teardown with a simulated EP and device."""
    dist = pytest.importorskip("torch.distributed")
    from deep_ep.backends.direct import api as public, buffer, elastic
    from deep_ep.utils import kernel_trace

    v1 = api == "Buffer"
    backend = buffer if v1 else elastic
    group = object()
    stream = SimpleNamespace(synchronize=lambda: None)
    calls, releases, barriers, preparations, commits = [], [], [], [], []
    shared_steps = ["connect", "instance_submit", "instance_wait", "metadata", "control"]
    stages = ["release", "prepare", *shared_steps, "setup"]
    expected_steps = [*shared_steps, "workspace", "commit"]
    if not v1:
        stages += ["submit", "timeout"]
    ready = stages[-1]
    if failure in ("none", "trace"):
        stages.append("trace")
    votes, steps, syncs, rebuilt = [], [], [], []

    def current_stage():
        return stages[len(votes) % len(stages)]

    traces = []

    def attach(*args, **kwargs):
        if failure == "trace" and traces:
            raise RuntimeError("trace session failed")
        traces.append(object())
        return None, traces[-1]

    monkeypatch.setattr(kernel_trace, "_recorder_enabled", lambda: failure in ("none", "trace"))
    monkeypatch.setattr(kernel_trace, "attach_trace_session", attach)
    monkeypatch.setattr(backend, "load_native_module", lambda: None)
    monkeypatch.setattr(backend, "_resolve_group_or_comm", lambda group, comm: (0, 4, group))
    monkeypatch.setattr(backend, "get_global_comm_stream", lambda: stream)
    monkeypatch.setattr(backend, "_prepare_shmem_bootstrap", lambda *a, **kw: ([len(calls)], "ep"))
    monkeypatch.setattr(buffer, "_bootstrap_all_gather", lambda *args: [args[-1]] * 4)
    monkeypatch.setattr(buffer, "_is_capturing", lambda: False)
    monkeypatch.setattr(elastic, "_validate_group_consensus", lambda *args: None)
    monkeypatch.setattr(dist, "get_backend", lambda _: "gloo")
    monkeypatch.setattr(dist, "get_world_size", lambda _: 4)

    def gather(out, value, group):
        assert group is buf.group
        if value.numel() == 7:
            for rank, part in enumerate(out):
                part.copy_(value)
                part[0] = rank
                if rank == 3 and interrupt:
                    part[5] -= 1
            return
        stage = current_stage()
        votes.append(stage)
        assert buf._recovery.frozen and buf._host_wait_aborted
        if failure == "lost_" + stage or (failure == "lost_ready" and stage == ready):
            raise TimeoutError("lost vote")
        for part in out:
            part.copy_(value)
        if failure == "peer_" + stage or (failure == "peer_ready" and stage == ready):
            out[2].zero_()

    def native(*args):
        if calls and failure == "construct":
            raise RuntimeError("bootstrap failed")
        calls.append(args)

        def release():
            releases.append(instance)
            if failure == "release":
                raise RuntimeError("release failed")

        def enable(generation):
            if len(calls) > 1 and failure == "enable":
                raise RuntimeError("enable failed")
            instance.generation = generation

        def step(name):
            assert buf._destroyed and buf._recovery.frozen
            assert name == expected_steps[len(steps) % len(expected_steps)]
            steps.append(name)
            if name == "commit":
                assert votes[-1] == stages[-1] and not len(votes) % len(stages)
                rebuilt.append(instance)
                return
            assert current_stage() == ("setup" if name == "workspace" else name)
            if failure == name:
                raise RuntimeError(f"local {name} failure")

        def submit():
            assert instance is not barriers[-1] and current_stage() == "submit"
            if failure == "submit":
                raise RuntimeError("barrier launch failed")
            barriers.append(instance)

        def synchronize():
            stage = current_stage()
            assert stage in ("setup", "timeout")
            syncs.append(stage)
            if (stage == "setup" and failure == "pre_sync") or (stage == "timeout" and failure == "timeout"):
                raise TimeoutError("stream timeout")

        instance = SimpleNamespace(
            _rebuild_step=step,
            is_initialized=lambda: True,
            _enable_fast_recovery=enable,
            _submit_rebuild_barrier=submit,
            _synchronize_rebuild_stream=synchronize,
            _freeze=lambda: setattr(instance, "frozen", True),
            _recovery_state=lambda: (instance.generation, 3, 3, 77, False),
            _prepare_resume=lambda *args: preparations.append(instance),
            _commit_resume=lambda: commits.append(instance),
            num_device_aiv=lambda: 64,
            local_abort_started=lambda: True,
            abort_local=release,
            destroy=lambda: pytest.fail("collective destroy on the old runtime"),
        )
        if failure == "missing_step" and len(calls) > 1:
            del instance._rebuild_step
        return instance

    def barrier(owner, use_comm_stream, with_cpu_sync):
        # Only first construction may take the ordinary blocking path.
        assert use_comm_stream and with_cpu_sync
        assert not barriers
        barriers.append(owner._native)

    def event(stream):
        if failure == "event":
            raise RuntimeError("event creation failed")
        return SimpleNamespace(current_stream_wait=lambda: None)

    monkeypatch.setattr(dist, "all_gather", gather)
    monkeypatch.setattr(backend, "get_native_class", lambda _: native)
    monkeypatch.setattr(elastic.ElasticBuffer, "_barrier_impl", barrier)
    monkeypatch.setattr(elastic, "_current_npu_stream", lambda: object())
    monkeypatch.setattr(elastic, "EventHandle", event)
    monkeypatch.setattr(elastic, "_use_comm_stream", lambda _: nullcontext())
    monkeypatch.setattr(buffer, "_use_comm_stream", lambda _: nullcontext())
    buf = getattr(public, api)(
        group,
        num_bytes=128 << 20,
        transport="udma",
        explicitly_destroy=True,
        enable_fast_recovery=True,
        shmem_init_timeout_secs=123,
    )
    alias, lock = buf, buf._lifecycle_lock
    buf.machine_type = "global_clos"
    for attempt in (1, 2):
        old, token = buf._native, buf._handle_token
        if v1:
            old_slot = buf._slot
            old_handle = buffer._V1Handle((), buf)
        else:
            old_handle = elastic.EPHandle.__new__(elastic.EPHandle)
            old_handle._buffer_token = token
        interrupt = True
        buf.abort_host_wait()
        if v1:
            assert not buf.is_available()
        if failure != "none":
            with pytest.raises((RuntimeError, TimeoutError), match="Buffer rebuild failed|lost vote"):
                buf.resume()
            assert not commits and not rebuilt and buf._recovery.refused and buf._host_wait_aborted
            with pytest.raises(RuntimeError):
                alias.get_comm_stream()
            if v1:
                assert not alias.is_available()
            failed = failure.removeprefix("peer_").removeprefix("lost_")
            failed = {
                "construct": "prepare",
                "missing_step": "prepare",
                "enable": "setup",
                "workspace": "setup",
                "pre_sync": "setup",
                "event": "setup",
                "ready": ready,
            }.get(failed, failed)
            assert votes == stages[: stages.index(failed) + 1]
            assert steps == [name for name in shared_steps if name in votes] + (
                ["workspace"] if "setup" in votes else []
            )
            if failure in ("release", "peer_release", "construct"):
                assert len(calls) == 1 and releases == [old]
            elif failure in (
                "missing_step",
                "peer_prepare",
                "connect",
                "peer_connect",
                "metadata",
                "peer_metadata",
                "control",
                "peer_control",
                "workspace",
                "enable",
            ):
                # All ranks voted before the next launch. Local abort is safe.
                assert buf._native is None and len(releases) == 2
            else:
                # Neither a timeout nor a lost vote proves a peer's device is idle.
                assert buf._native is not None and releases == [old]
                if "setup" in votes:
                    assert buf._native.frozen
                    assert (buf._slot._native_resources if v1 else buf.runtime) is None
                buf.abort_local()  # Simulate the framework fencing the new domain.
                assert buf._native is None and len(releases) == 2
            if not v1:
                assert len(barriers) == 1 + int("submit" in votes and failure != "submit")
                assert syncs == [
                    s
                    for s in votes
                    if s == "timeout" or (s == "setup" and failure not in ("workspace", "enable", "event"))
                ]
            return

        assert alias.resume() is True
        assert buf is alias and buf._lifecycle_lock is lock and buf._native is not old
        assert buf.get_comm_stream() is stream and buf.machine_type == "global_clos"
        assert len(traces) == attempt + 1 and buf._trace_session is traces[-1]
        assert buf._recovery.generation == buf._native.generation != old.generation
        assert buf._recovery.round == 0 and not buf._locally_aborted
        assert buf._handle_token is not token and releases[-1] is old and preparations[-1] is old
        assert calls[-1][-1] is True and calls[-1][7] != calls[0][7]
        assert calls[-1][:7] + calls[-1][8:-1] == calls[0][:7] + calls[0][8:]
        assert rebuilt[-1] is buf._native and votes == stages * attempt
        if v1:
            assert buf.is_available() and buf._slot.owner is buf and buf._slot._native_resources is buf._native
            with pytest.raises(ValueError, match="different Buffer"):
                buf._validate_slot(old_slot)
            with pytest.raises(ValueError, match="current V1 handle"):
                buffer._validate_v1_owner(buf, old_handle)
        else:
            assert buf.runtime is buf._native is barriers[-1]
            assert syncs == ["setup", "timeout"] * attempt
            with pytest.raises(ValueError, match="different ElasticBuffer"):
                buf._validate_handle(old_handle)
        # The very next recovery can take the fast path on the new generation.
        interrupt = False
        buf.abort_host_wait()
        assert buf.resume() is True and commits[-1] is buf._native
        assert votes == stages * attempt and len(releases) == len(commits) == attempt
        assert steps == expected_steps * attempt
        if v1:
            assert buf.is_available()
    buf.abort_local()


@pytest.mark.parametrize(
    "backend,config,valid",
    [
        ("mpi", "cpu:mpi,cuda:mpi", True),
        ("undefined", "cpu:gloo,npu:hccl", True),
        ("hccl", "npu:hccl", False),
        ("nccl", "cuda:nccl", False),
        ("undefined", "cpu:hccl,npu:hccl", False),
    ],
)
def test_explicit_cpu_control_group(monkeypatch, backend, config, valid):
    dist = pytest.importorskip("torch.distributed")
    from deep_ep.backends.direct._recovery import _resolve_control_group

    ep, control = object(), object()
    buf = SimpleNamespace(group=ep, num_ranks=4)

    def selected_backend(group):
        assert group is control  # Do not query a potentially unavailable EP group.
        return backend

    monkeypatch.setattr(dist, "get_backend", selected_backend)
    monkeypatch.setattr(dist, "get_backend_config", lambda _: config)
    monkeypatch.setattr(dist, "get_world_size", lambda _: 4)
    if valid:
        assert _resolve_control_group(buf, control) is control
    else:
        with pytest.raises(ValueError, match="CPU"):
            _resolve_control_group(buf, control)


@pytest.mark.parametrize(
    "case",
    [
        "ready",
        "default_gloo",
        "explicit_ep",
        "hccl_ep",
        "gap",
        "all_gap",
        "invalid_completed",
        "gap_wrong_round",
        "gap_read_error",
        "order",
        "offset",
        "stale",
        "generation",
        "round",
        "oversized_round",
        "duplicate",
        "not_frozen",
        "freeze_error",
        "missed_and_freeze_error",
        "busy_slot",
        "failed_event",
        "other_process",
        "read_error",
        "prepare_error",
        "lost_vote",
    ],
)
def test_ep4_vote(monkeypatch, case):
    torch = pytest.importorskip("torch")
    dist = pytest.importorskip("torch.distributed")
    from deep_ep.backends.direct import _recovery, buffer
    from deep_ep.backends.direct._lifecycle import BufferLifecycle

    # Four independent in-process control participants. No SHMEM or HCCL calls.
    rendezvous, worker = Barrier(4, timeout=10), local()
    messages = [None] * 4
    ep, control, wrong_size = object(), object(), object()
    expected_group = ep if case in ("default_gloo", "explicit_ep") else control
    reuse = case in ("ready", "default_gloo", "explicit_ep", "hccl_ep")
    rebuild = case in ("gap", "all_gap", "order", "offset")
    success = reuse or rebuild
    rebuilt = []

    def replace_runtime(obj, group):
        assert group is expected_group and obj._recovery.frozen and obj._recovery.refused
        rebuilt.append(worker.rank)
        worker.bootstrapped = False
        obj._enable_recovery()
        obj._host_wait_aborted = False

    monkeypatch.setattr(_recovery, "_rebuild", replace_runtime)

    def gather(out, value, group):
        assert group is expected_group and len(out) == 4
        assert value.device.type == "cpu" and value.dtype == torch.int64 and value.shape == (7,)
        worker.gathers += 1
        assert worker.gathers == 1
        assert (value[0].item() >= 0 and value[4].item() == value[5].item()) == worker.prepared
        messages[worker.rank] = value
        rendezvous.wait()
        if case == "lost_vote":
            raise TimeoutError("missing recovery vote")
        for target, message in zip(out, messages):
            target.copy_(message)
        rendezvous.wait()

    monkeypatch.setattr(dist, "all_gather", gather)
    monkeypatch.setattr(dist, "all_gather_object", lambda *a, **kw: pytest.fail("unexpected object collective"))
    monkeypatch.setattr(dist, "get_backend", lambda group: "hccl" if case == "hccl_ep" and group is ep else "gloo")
    monkeypatch.setattr(dist, "get_backend_config", lambda _: "npu:hccl")
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2 if group is wrong_size else 4)
    monkeypatch.setattr(buffer, "_is_capturing", lambda: False)

    def bootstrap(*args):
        if not worker.bootstrapped:
            worker.bootstrapped = True
            return [123 + int(worker.rank in rebuilt), None, None, None]
        return [None] * 4

    monkeypatch.setattr(buffer, "_bootstrap_all_gather", bootstrap)

    def run(rank):
        worker.rank, worker.gathers, worker.bootstrapped, worker.prepared = rank, 0, False, False
        submitted = 9 if rank == 0 and case == "offset" else 8
        reads = []
        preparations = []
        cancellations = []

        def freeze():
            if rank == 0 and case in ("freeze_error", "missed_and_freeze_error"):
                raise RuntimeError("native freeze failed")

        def read():
            reads.append(rank)
            if (rank == 0 and case == "read_error") or (rank == 3 and case == "gap_read_error"):
                raise RuntimeError("lost record")
            gap = case == "all_gap" or (rank == 0 and case in ("gap", "gap_read_error", "gap_wrong_round"))
            completed = submitted - int(gap) + int(case == "invalid_completed" and rank == 1)
            digest = 9 + (1 << 60) if rank == 0 and case == "order" else 9
            generation = 124 if rank == 0 and case == "stale" else obj._recovery.generation
            return generation, submitted, completed, digest, True

        def prepare(generation, seq):
            preparations.append((generation, seq))
            if rank == 0 and case == "prepare_error":
                raise RuntimeError("lost context")
            worker.prepared = True

        obj = BufferLifecycle()
        obj._destroyed = False
        obj._host_wait_aborted = False
        obj.group, obj.num_ranks, obj.rank = ep, 4, rank
        commits = []
        obj._native = SimpleNamespace(
            _enable_fast_recovery=lambda _: None,
            _freeze=freeze,
            abort_host_wait=lambda: cancellations.append(rank),
            _recovery_state=read,
            _prepare_resume=prepare,
            _commit_resume=lambda: commits.append(rank),
        )
        assert not obj.enable_fast_recovery
        with pytest.raises(RuntimeError):
            obj._get_recovery_state()
        obj._enable_recovery()
        if rank == 0 and case == "generation":
            obj._recovery.generation += 1
        old_generation = obj._recovery.generation
        token = obj._handle_token
        if rank == 0 and case == "duplicate":
            obj.rank = 1
        if rank == 0 and case == "busy_slot":
            obj._slot = SimpleNamespace(state=SimpleNamespace(value="busy"))
        if rank == 0 and case == "failed_event":
            obj._failed_event_tensors = (object(),)
        if rank == 0 and case == "other_process":
            obj._recovery.pid += 1
        # No public round parameter. Inject a diverging history to exercise the vote.
        if rank == 3 and case == "gap_wrong_round":
            obj._recovery.round = 1
        if rank == 0 and case in ("round", "oversized_round"):
            obj._recovery.round = 1 if case == "round" else (1 << 63) - 1
        missed = rank == 0 and case in ("not_frozen", "missed_and_freeze_error")
        if rank == 0 and case == "freeze_error":
            with pytest.raises(RuntimeError, match="native freeze failed"):
                obj.abort_host_wait()
        elif not missed:
            obj.abort_host_wait()
            if rank == 0:
                obj.abort_host_wait()
        if case == "hccl_ep":
            with pytest.raises(ValueError, match="explicit CPU control_group"):
                obj.resume()
            with pytest.raises(ValueError, match="CPU"):
                obj.resume(ep)
            with pytest.raises(ValueError, match="size"):
                obj.resume(wrong_size)
            assert obj._recovery.frozen and obj._host_wait_aborted and not obj._recovery.refused
            assert not reads and not preparations and not worker.gathers
        if case == "lost_vote":
            with pytest.raises(TimeoutError):
                obj.resume(control)
            assert obj._recovery.refused
        elif not success:
            with pytest.raises(RuntimeError, match="recovery vote"):
                obj.resume(control_group=expected_group)
        elif case == "default_gloo":
            assert obj.resume()
        else:
            assert obj.resume(control_group=expected_group) is True
        assert worker.gathers == 1
        freeze_failed = rank == 0 and case in ("freeze_error", "missed_and_freeze_error")
        assert cancellations == ([rank] if freeze_failed else [])
        if missed or freeze_failed or (rank == 0 and case in ("busy_slot", "failed_event", "other_process")):
            assert not reads
        else:
            assert reads == [rank]
        no_prepare = (
            case == "all_gap"
            or (
                rank == 0
                and case in ("read_error", "stale", "gap", "gap_wrong_round", "gap_read_error", "oversized_round")
            )
            or (rank == 3 and case == "gap_read_error")
            or (rank == 1 and case == "invalid_completed")
        )
        assert preparations == ([] if not reads or no_prepare else [(old_generation, submitted)])
        assert (obj._recovery.generation != old_generation) == rebuild
        assert commits == ([rank] if reuse else [])
        assert obj._recovery.frozen == (not success)
        assert obj._host_wait_aborted == (not success)
        assert (obj._handle_token is token) == (not success)
        if success:
            assert obj._recovery.round == int(reuse)
            obj.abort_host_wait()
            obj.abort_host_wait()
            assert obj._get_recovery_state()["recovery_id"] == 1 + int(reuse)
        elif case == "prepare_error":
            # A retry on the same frozen round must not re-read device state.
            obj.abort_host_wait()
            assert obj._recovery.round == 1
            worker.gathers, worker.prepared = 0, False
            with pytest.raises(RuntimeError, match="unsafe recovery vote"):
                obj.resume(control)
            assert worker.gathers == 1 and reads == [rank] and not commits and obj._recovery.frozen

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))
    assert sorted(rebuilt) == (list(range(4)) if rebuild else [])
