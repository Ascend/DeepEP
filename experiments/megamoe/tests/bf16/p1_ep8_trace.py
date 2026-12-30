"""Link device-cycle Timer events to the same call's framework profiler."""

import argparse
from contextlib import contextmanager, ExitStack, nullcontext
import time
from unittest.mock import patch

import torch
import torch_npu.profiler as prof

from openpangu_ep8_diagnostics import timers


def capture(out, rank, buf, on, step, report):
    from deep_ep_experimental.megamoe.api import _extension
    from deep_ep_experimental.megamoe import _rank_plan

    def labelled(name, method):
        def invoke(*args, **kwargs):
            with torch.profiler.record_function("P1/" + name):
                return method(*args, **kwargs)

        return invoke

    with ExitStack() as ctx:
        if on:
            native = buf._balance

            class Measured:
                def __getattr__(self, name):
                    fn = getattr(native, name)
                    return labelled(name, fn) if name == "publish_weights" else fn

                def rank_outputs(self, ids):
                    return native.rank_outputs(ids, True)

            ctx.enter_context(patch.object(buf, "_balance", Measured()))
            ctx.enter_context(patch.object(buf, "_rank_plan", labelled("rank_plan", buf._rank_plan)))
            ctx.enter_context(
                patch.object(_rank_plan, "rank_control", labelled("rank_control", _rank_plan.rank_control))
            )
        with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU]) as trace:
            timers(argparse.Namespace(out=out), rank, buf, on, step, report)
        trace.export_chrome_trace(str(out / f"linked-{rank}.json"))
    if on:
        ext = _extension()
        marks, lanes = list(ext.rank_timer_marks), ext.rank_timer_lanes
        world = buf.last_plan.mapping.shape[0]
        stamps = (
            buf.last_plan._work[-world - 2 * lanes * len(marks) : -world].cpu().view(torch.int64).reshape(lanes, -1)
        )
        if stamps.min() <= 0 or (stamps[:, 1:] < stamps[:, :-1]).any():
            raise ValueError("invalid planner timer")
        report.update(marks=marks, linked_cycles=stamps.tolist())
    # Isolate framework stages in a separate pass, after the linked capture.
    import p1_ep8
    from openpangu_ep8 import measure_plan_frontend

    isolated = {}

    @contextmanager
    def isolated_span(name, enabled=True):
        if name.startswith("full_"):
            yield
            return
        torch.npu.synchronize()
        start = time.perf_counter_ns()
        yield
        torch.npu.synchronize()
        isolated.setdefault(name, []).append((time.perf_counter_ns() - start) / 1e6)

    def timed(name, fn):
        def wrapped(*a, **kw):
            with isolated_span(name):
                return fn(*a, **kw)

        return wrapped

    with ExitStack() as stack:
        stack.enter_context(patch.object(p1_ep8, "span", isolated_span))
        if on:
            native = buf._balance

            class MeasuredPublication:
                def __getattr__(self, name):
                    method = getattr(native, name)
                    return timed(name, method) if name == "publish_weights" else method

            stack.enter_context(patch.object(buf, "_balance", MeasuredPublication()))
        stack.enter_context(measure_plan_frontend(buf, "proportional", isolated, timed) if on else nullcontext())
        for _ in range(3):
            step()
    report["isolated_ms"] = isolated
