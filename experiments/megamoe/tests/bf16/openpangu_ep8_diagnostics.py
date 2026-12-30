"""EP8 diagnostics for the pinned OpenPangu benchmark. Each process handles one rank."""

import ast
from contextlib import contextmanager, ExitStack, nullcontext
import functools
import hashlib
import inspect
import json
import textwrap
import time
from unittest.mock import patch

import numpy as np
import torch


def write(path, data):
    path.write_text(json.dumps(data, indent=2))


class HostTimeline:
    def __init__(self):
        self.record = False
        self.events = []
        self.sample = 0
        self.origin = time.perf_counter_ns()

    @contextmanager
    def span(self, name):
        start = time.perf_counter_ns()
        try:
            with torch.profiler.record_function("MoonEP/" + name) if self.record else nullcontext():
                yield
        finally:
            end = time.perf_counter_ns()
            self.events.append(dict(name=name, sample=self.sample, start_ns=start - self.origin, dur_ns=end - start))

    def wrap(self, fn, name):
        @functools.wraps(fn)
        def measured(*args, **kwargs):
            with self.span(name):
                return fn(*args, **kwargs)

        return measured

    def statements(self, fn, names):
        # Wrap pinned source statements and retain their original async semantics.
        source, first = inspect.getsourcelines(fn)
        tree = ast.parse(textwrap.dedent("".join(source)))
        tree.body[0].decorator_list = []
        used = set()

        class Mark(ast.NodeTransformer):
            def generic_visit(visitor, node):
                node = super().generic_visit(node)
                line = first + getattr(node, "lineno", 0) - 1
                if isinstance(node, ast.stmt) and line in names:
                    used.add(line)
                    ctx = ast.Call(ast.Name("_trace_span", ast.Load()), [ast.Constant(names[line])], [])
                    return ast.copy_location(ast.With([ast.withitem(ctx)], [node]), node)
                return node

        tree = Mark().visit(tree)
        if set(names) != used:
            raise ValueError((fn.__name__, set(names) - used))
        glob = fn.__globals__
        glob["_trace_span"] = self.span
        local = {}
        exec(compile(ast.fix_missing_locations(tree), inspect.getfile(fn), "exec"), glob, local)
        return local[fn.__name__]


def host_capture(args, rank, buf, step, report):
    import deep_ep_experimental.megamoe.balancing as b
    import deep_ep_experimental.megamoe._balanced_autograd as ag

    # The statement labels below refer to this benchmarked implementation.
    source_hash = hashlib.sha256(inspect.getsource(b).encode("utf-8")).hexdigest()
    if source_hash != "3c80877e4f3fe8c70865fdeef796a6eb2cfa483ca99df5802b18a59c8f941cfd":
        raise RuntimeError("Update and verify host trace labels against the installed balancing.py")
    trace = HostTimeline()
    trace.record = args.phase == "linked"
    plan_marks = {
        227: "validate inputs",
        228: "histogram launch",
        229: "histogram to CPU",
        234: "plan route agreement",
        235: "gather source histograms",
        239: "sum source histograms",
        242: "counts to NPU",
        244: "submit AIV placement",
        245: "read placement and build plan",
        255: "revalidate plan",
        265: "plan digest agreement",
    }
    input_marks = {
        213: "range check and item",
        215: "sort each TopK",
        216: "unique check and item",
        218: "finite check and item",
    }
    map_marks = {
        55: "flatten IDs",
        56: "stable sort route IDs",
        57: "index sorted IDs",
        58: "upload source counts",
        59: "source prefix",
        60: "within-expert ordinal",
        61: "upload destination prefixes",
        66: "destination lookup",
        67: "allocate slot table",
        68: "fill CPU slot table",
        72: "upload slot table",
        73: "map physical IDs",
        75: "scatter to original order",
        76: "cast physical IDs",
    }
    with ExitStack() as st:

        def set_(obj, name, fn):
            st.enter_context(patch.object(obj, name, fn))

        set_(type(buf), "_validate_inputs", trace.statements(type(buf)._validate_inputs, input_marks))
        set_(type(buf), "_plan", trace.wrap(trace.statements(type(buf)._plan, plan_marks), "online planner"))
        set_(b, "remap_routes_device", trace.wrap(trace.statements(b.remap_routes_device, map_marks), "physical remap"))
        for name, label in (("_source_quota", "interval source quota"), ("plan_from_quota", "construct host plan")):
            set_(b, name, trace.wrap(getattr(b, name), label))
        for module in (b, ag):
            original = module.collective_check

            def collective(group, stage, *a, orig=original, **kw):
                with trace.span("agreement/" + stage):
                    return orig(group, stage, *a, **kw)

            set_(module, "collective_check", collective)
        if trace.record:
            import torch_npu.profiler as prof

            class NativeMarks:
                def __init__(self, target, names):
                    self.target, self.names = target, names

                def __getattr__(self, name):
                    value = getattr(self.target, name)
                    return trace.wrap(value, self.names[name]) if name in self.names else value

            set_(
                buf,
                "_balance",
                NativeMarks(
                    buf._balance,
                    {
                        "publish_weights": "publish home weights",
                        "reduce_gradients": "owner gradient SUM",
                        "moonep_plus": "invoke AIV placement",
                    },
                ),
            )
            set_(
                buf._buffer,
                "_plan",
                NativeMarks(
                    buf._buffer._plan, {"forward": "submit fused forward", "backward": "submit fused backward"}
                ),
            )
            set_(buf, "dispatch_rebuilder", trace.wrap(buf.dispatch_rebuilder, "framework redispatch"))
        session = (
            prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU])
            if trace.record
            else nullcontext()
        )
        with session as collector:
            for i in range(2 if trace.record else 12):
                trace.sample = i
                _, wall = step(wall=True)
                report.setdefault("wall_ms", []).append(wall)
        if trace.record:
            collector.export_chrome_trace(str(args.out / f"rank{rank}-linked.json"))
    report["events"] = trace.events
    chrome = [
        dict(
            name=e["name"],
            cat="planner/public CPU",
            ph="X",
            pid=f"rank{rank}",
            tid="caller",
            ts=e["start_ns"] / 1000,
            dur=e["dur_ns"] / 1000,
            args={"sample": e["sample"]},
        )
        for e in trace.events
    ]
    write(args.out / f"rank{rank}-host-trace.json", {"displayTimeUnit": "ns", "traceEvents": chrome})


def ablate(args, rank, buf, step, leaves, report):
    import deep_ep_experimental.megamoe.balancing as bal
    from openpangu_ep8 import error_metrics

    plan = buf.last_plan
    physical = bal.remap_routes_device(buf.topk_idx, plan, rank)
    assert np.array_equal(physical.cpu().numpy(), np.load(args.routes)["physical_ids"][rank])
    reference = None
    names = ["live", "frozen_control", "supplied_plan", "replay_plan", "replay_plan_and_ids"]

    def call(mode):
        with ExitStack() as s:
            if mode == "frozen_control":
                check = bal.collective_check

                def checked(group, stage, error, *a, **kw):
                    if stage in ("balanced routes", "balanced plan"):
                        if error:
                            raise RuntimeError(error)
                        return
                    return check(group, stage, error, *a, **kw)

                s.enter_context(patch.object(bal, "collective_check", checked))
                s.enter_context(patch.object(bal, "_gather", lambda *a: plan.source_counts))
            elif mode == "supplied_plan":
                original = buf._plan
                s.enter_context(patch.object(buf, "_plan", lambda bs, supplied=None: original(bs, plan)))
            elif mode.startswith("replay_plan"):
                s.enter_context(patch.object(buf, "_plan", lambda *a: plan))
                if mode == "replay_plan_and_ids":
                    s.enter_context(patch.object(bal, "remap_routes_device", lambda *a: physical))
            return step(wall=True)

    for mode in names:
        y, _ = call(mode)
        values = [t.detach().cpu() for t in (y, *(v.grad for v in leaves))]
        if reference is None:
            reference = values
        metrics = {}
        for name, a, b in zip(("y", "dx", "dp", "dw1", "dw2"), reference, values):
            exact = torch.equal(a, b)
            metrics[name] = {"exact": exact} if exact else error_metrics(a, b)
            if not exact and not metrics[name]["passed"]:
                raise ValueError((mode, name, metrics[name]))
        report.setdefault("correctness", {})[mode] = metrics
    for block in range(10):
        order = names[block % len(names) :] + names[: block % len(names)]
        if block >= len(names):
            order = order[::-1]
        for mode in order:
            _, wall = call(mode)
            report.setdefault("samples", []).append(dict(block=block, mode=mode, wall=wall))


def timers(args, rank, buf, on, step, report):
    from deep_ep_experimental.megamoe.timer.bf16.capture import TimerCapture
    from deep_ep_experimental.megamoe.api import _extension

    assert _extension().timer_enabled
    underlying = buf._buffer if on else buf
    capture = TimerCapture(underlying)
    # The same native BF16Plan receives weights, IDs, reduction and replica descriptor.
    # The diagnostic wrapper only enables its existing capture argument.
    if on:
        native = underlying._plan

        class Recorded:
            def forward(self, *args, **kwargs):
                assert args[9] is False
                r = native.forward(*args[:9], True, *args[10:], **kwargs)
                capture.forward = r.timer
                return r

            def backward(self, *args, **kwargs):
                assert args[10] is False
                r = native.backward(*args[:10], True, *args[11:], **kwargs)
                capture.backward = r.timer
                return r

        with patch.object(underlying, "_plan", Recorded()):
            step(profile=True)
    else:
        with capture:
            step(profile=True)
    assert capture.forward is not None and capture.backward is not None
    capture.export(args.out, parse=False)


def diagnose(args, rank, buf, on, step, leaves, report):
    step(verify=True)
    for _ in range(3):
        step()
    if args.phase in ("host", "linked"):
        host_capture(args, rank, buf, step, report)
    elif args.phase == "ablate":
        ablate(args, rank, buf, step, leaves, report)
    elif args.phase == "control":
        from openpangu_ep8_control import controls

        controls(buf, step, leaves, report)
    else:
        timers(args, rank, buf, on, step, report)
    write(args.out / f"rank{rank}-measure.json", report)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from openpangu_ep8 import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("timer", "host", "linked", "ablate", "control"))
    parser.add_argument("--arm", required=True, choices=("on", "off"))
    args = parser.parse_args()
    if args.phase != "timer" and args.arm != "on":
        parser.error("planner diagnostics require --arm on")
    run(args, diagnostic=diagnose)
