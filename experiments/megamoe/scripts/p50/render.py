"""Stream one EP32 Timer capture at a time. No torch, device or installed extension imports."""

import base64
from collections import Counter
from contextlib import ExitStack
import gzip
import heapq
import importlib.util
import json
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import types

from protocol import EP, EXPERTS, KERNELS, OUTPUTS, json_bytes, read_json, require, sha_id, sha256


HERE = Path(__file__).resolve().parent
LANES = 96
PHASES = ("forward", "backward")
FIELDS = (
    "expert_id",
    "row_start",
    "row_count",
    "wave_id",
    "peer_rank",
    "task_id",
    "task_flags",
    "n_start",
    "n_count",
    "k_count",
)


def load_module(name, path=None):
    if path is None:
        mod = types.ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod
    else:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    if "." in name:
        parent, key = name.rsplit(".", 1)
        setattr(sys.modules[parent], key, mod)
    return mod


def decoder(source):
    # Import only the CPU decoder from the same checkout as the measured wheel.
    load_module("deep_ep")
    load_module("ascend_deepep._timer", source / "ascend_deepep/_timer.py")
    timer = source / "experiments/megamoe/python/deep_ep_experimental/megamoe/timer/bf16"
    load_module("_captured")
    proto = load_module("_captured.protocol", timer / "protocol.py")
    parser = load_module("_captured.trace_parser", timer / "trace_parser.py")
    benchmark = load_module("_profile", source / "experiments/megamoe/tests/training_kernel_benchmark.py")
    require(proto.CYCLE_TO_US == 1000, "Expected device clock values in ns")
    return proto, parser, benchmark


def compact(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def check_inputs(raw, report, proto, benchmark):
    require(
        report["ep"] == EP and report["passed"] is True and len(report["ranks"]) == EP, "Not a successful EP32 report"
    )
    config = report["config"]
    require(
        config["timer"] is True
        and type(config["timer_detail"]) is bool
        and config["timer_detail"] is report["source"].get("timer_detail", True),
        "Unexpected Timer mode",
    )
    require((config["warmup"], config["loops"]) == (0, 1), "Expected a single profiled launch per phase")
    reference = None
    for rank, row in enumerate(report["ranks"]):
        require(
            row["rank"] == rank
            and row["entry_exact"] is True
            and row["timer_exact"] is True
            and set(row["timer_output_sha256"]) == set(OUTPUTS)
            and all(sha_id(v) for v in row["timer_output_sha256"].values())
            and row["timer_output_sha256"] == row["output_sha256"]
            and row["timer_output_tensor_specs"] == row["output_tensor_specs"]
            and row["timer_plan_digest"] == row["plan_digest"],
            f"Rank {rank} output or plan drift",
        )
        prefix = f"rank_{rank}_"
        manifest = read_json(raw / "timer" / (prefix + "capture.json"))
        require(
            manifest["rank"] == rank
            and manifest["world_size"] == EP
            and manifest["phases"] == list(PHASES)
            and manifest["planner_marks"] == list(proto.RANK_PLANNER_MARKS),
            f"Rank {rank} bad capture manifest",
        )
        libraries = {k: manifest["libraries"][k]["sha256"] for k in ("host", "device")}
        require(
            all(sha_id(digest) for digest in libraries.values()) and (reference is None or libraries == reference),
            f"Rank {rank} mixed native payloads",
        )
        reference = libraries
        profile = benchmark.extract_intervals(read_json(raw / (prefix + "profiler.json")), KERNELS, 0, 1, "device")
        require(
            profile == read_json(raw / (prefix + "profiler.intervals.json")), f"Rank {rank} profiler interval mismatch"
        )
        for phase in PHASES:
            duration = profile[phase][0][1]
            require(
                duration > 0 and row["kernel_ms"][phase] == [duration / 1000],
                f"Rank {rank} {phase} profiler duration mismatch",
            )
    return reference


def annotated(rows, phase):
    """Keep raw task tags and give sync calls and software issue spans distinct labels."""
    for row in rows:
        tag = row["task"].get("task_flags")
        name = row["name"]
        flag = row["task"].get("pipeline_section")
        if phase == "backward" and tag is not None and not flag:
            if 0x4270 <= tag <= 0x4274:
                name = name.removesuffix("_WAIT") + "_WAIT"
            elif tag == 0x4231:
                name = "AIV_BW_DX_QUIET_WAIT"
            elif tag == 0x4501:
                name = "AIV_BW_OWNER_POLL_WAIT"
            elif tag == 0x4401:
                name = "AIV_BW_DP_IN_DX_GAP"
        row["name"] = name
        row["task"]["observation"] = (
            "native_sync"
            if ("QUIET" in name or flag in (0x82, 0x83) or (tag in (0x4263, 0x4501, 0x4503) and not flag))
            else "scalar_scope"
            if name == "KERNEL_TIMING" or name.endswith("WAIT")
            else "issue_interval"
        )


def raw_trace(row):
    """Emit the complete, uncut capture to Perfetto, including nested work."""
    name = row["name"]
    args = dict(
        event_family=name,
        phase=row["phase"],
        rank=row["rank"],
        core_id=row["core_id"],
        task_id=row["slot"],
        start_cycle=row["start_cycle"],
        end_cycle=row["end_cycle"],
        wave_id=row.get("wave_id", -1),
        **row["task"],
    )
    return dict(name=name, cat="wait" if name.endswith("WAIT") else "stage", ph="X", pid=row["rank"], args=args)


def triggers(counts):
    # A flag enabled at launch can legitimately have zero opportunities to run.
    # Report zeros instead of inferring that a batch retired or that an assist ran.
    keys = (
        "G1_FIX_BATCH",
        "G2_FIX_BATCH",
        "SHARED_GAP",
        "EARLY_FOLD",
        "POST_FENCE_FOLD",
        "COMBINE_READY",
        "COMBINE_QUIET",
        "BORROW_DW1",
        "BORROW_DW2",
        "BORROW_DX",
        "BORROW_SHARED",
        "DW2_STRIPE",
        "DX_LOOKAHEAD",
        "DX_QUIET",
        "DP_EARLY_PAGE",
        "DP_PRODUCTS_REDUCE",
        "OWNER_EARLY",
        "OWNER_ASSIST",
        "NEXT_REPLAY_SUBMIT",
        "HP_STRIPE_READY",
        "DZ_ROW_READY",
        "DZ_TOKEN_READY",
        "W1_INTERLEAVED",
    )
    return {key: counts[key] for key in keys}


def check_final_fold(lanes, counters):
    require(
        not (counters["EARLY_FOLD"] or counters["POST_FENCE_FOLD"]), "Unexpected per-group fold in final packed mode"
    )
    for i, lane in enumerate(lanes):
        if i % 3:
            require(
                sum(e["name"] == "AIV_UNPERMUTE" for e in lane) == 1,
                f"Expected one final packed unpermute on AIV lane {i}",
            )


def count_triggers(events, counters):
    for row in events:
        task = row["task"]
        section, flag = task.get("pipeline_section"), task.get("flag_value", 0)
        if section in (0x82, 0x83) and flag > 1:
            counters["G1_FIX_BATCH" if section == 0x82 else "G2_FIX_BATCH"] += 1
        if section == 0x86 and flag == 1:
            counters["SHARED_GAP"] += 1
        if section == 0x87:
            counters["EARLY_FOLD" if flag == 1 else "POST_FENCE_FOLD"] += 1
        if row["name"] == "AIV_REPLICA_W1" and task.get("task_flags") == 0x4278:
            counters["W1_INTERLEAVED"] += 1
        for key in (
            "COMBINE_READY",
            "COMBINE_QUIET",
            "BORROW_DW1",
            "BORROW_DW2",
            "BORROW_DX",
            "BORROW_SHARED",
            "DW2_STRIPE",
            "DX_LOOKAHEAD",
            "DX_QUIET",
            "DP_EARLY_PAGE",
            "DP_PRODUCTS_REDUCE",
            "OWNER_EARLY",
            "OWNER_ASSIST",
            "NEXT_REPLAY_SUBMIT",
            "HP_STRIPE_READY",
            "DZ_ROW_READY",
            "DZ_TOKEN_READY",
        ):
            if key in row["name"]:
                counters[key] += 1


def is_wait(event):
    return event["name"].endswith("WAIT")


def perfetto_wait(event):
    # These capture families wrap synchronization even without a WAIT suffix.
    return (
        is_wait(event)
        or event["name"] in {"AIV_INPUT_CROSS_RANK_SYNC", "AIV_REPLICA_UDMA_RETIRE"}
        or (event["name"] in {"AIV_REPLICA_W1", "AIV_REPLICA_W2"} and event["task"].get("task_flags") == 0x4722)
    )


def lane_stats(rows, work=None, waits=is_wait):
    # Sweep half-open intervals. A child WAIT masks an enclosing stage, and
    # work borrowed inside a WAIT masks its parent. For partial overlaps use
    # latest start, then earliest finish, then WAIT on an exact tie.
    starts = []
    edges = set()
    (kernel,) = [(e["start_cycle"], e["end_cycle"]) for e in rows if e["name"] == "KERNEL_TIMING"]
    require(kernel[1] > kernel[0], "Empty kernel span")
    for index, e in enumerate(rows):
        a, b = e["start_cycle"], e["end_cycle"]
        if a == b or e["name"] == "KERNEL_TIMING":
            continue
        require(kernel[0] <= a < b <= kernel[1], f"Event outside kernel on core {e['core_id']}")
        starts.append((a, b, not waits(e), e["name"], index))
        edges.update((a, b))
    starts.sort()
    pending, by_stage = [], Counter()
    cursor, prev = 0, kernel[0]
    for t in sorted(edges):
        if pending:
            by_stage[(pending[0][3], pending[0][2])] += t - prev
            if work is not None and pending[0][2] and t > prev:
                index = pending[0][4]
                if work and work[-1][0] == index and work[-1][2] == prev:
                    work[-1][2] = t
                else:
                    work.append([index, prev, t])
        while cursor < len(starts) and starts[cursor][0] == t:
            a, b, live, name, index = starts[cursor]
            heapq.heappush(pending, (-a, b, live, name, index))
            cursor += 1
        while pending and pending[0][1] <= t:
            heapq.heappop(pending)
        prev = t
    span = kernel[1] - kernel[0]
    wait = sum(dt for (_, live), dt in by_stage.items() if not live)
    used = sum(by_stage.values())
    exclusive = Counter()
    for (name, _), dt in by_stage.items():
        exclusive[name] += dt
    require(0 <= wait <= used <= span, "Invalid lane accounting")
    return dict(
        start_ns=kernel[0],
        end_ns=kernel[1],
        kernel_ns=span,
        net_work_ns=used - wait,
        visible_wait_ns=wait,
        unmarked_ns=span - used,
        exclusive_stage_ns=dict(exclusive),
    )


def flat_name(name, flags):
    aliases = {
        ("AIV_BW_DISPATCH", 0x2053): "AIV_BW_X_REQUANT_FIRST_TILE",
        ("AIC_BW_DX", 0x4239): "AIC_BW_DX_COLUMN_READY",
        ("AIC_BW_DW1", 0x4250): "AIC_BW_DW1_FIRST_VISIBLE",
        ("AIC_BW_DW2", 0x4250): "AIC_BW_DW2_FIRST_VISIBLE",
    }
    if name == "AIC_SHARED_DOWN_PUBLISH":
        return "AIC_SHARED_DOWN_IN_GAP" if flags >> 16 == 1 else "AIC_SHARED_DOWN"
    if name == "AIV_EARLY_FOLD_PUBLISH" and flags >> 16 == 2:
        return "AIV_POST_FENCE_FOLD"
    return aliases.get((name, flags), name)


def flat_rank(stream, rank, origin, lanes):
    """One track per hardware core. Leave holes at original waits and preserve rank-local time."""
    if rank:
        stream.write(",")
    stream.write(compact(dict(ph="M", name="process_name", pid=rank, tid=0, args=dict(name=f"Rank {rank}"))))
    total = 0
    for core, lane in enumerate(lanes):
        label = f"group_{core // 3:02} " + ("AIC", "AIV0", "AIV1")[core % 3]
        for name, args in (("thread_name", dict(name=label)), ("thread_sort_index", dict(sort_index=core + 1))):
            stream.write("," + compact(dict(ph="M", pid=rank, tid=core + 1, name=name, args=args)))
        visible = []
        lane_stats(lane, visible, perfetto_wait)
        for index, start, stop in visible:
            record = raw_trace(lane[index])
            args = record["args"]
            family = args["event_family"]
            name = flat_name(family, args.get("task_flags") or 0)
            if (start, stop) != (args["start_cycle"], args["end_cycle"]):
                args.update(capture_start_cycle=args["start_cycle"], capture_end_cycle=args["end_cycle"])
            args.update(start_cycle=start, end_cycle=stop)
            record.update(tid=core + 1, ts=(start - origin) / 1000, dur=(stop - start) / 1000, name=name)
            stream.write("," + compact(record))
            total += 1
    return total


def trace_events(path):
    """Stream the Chrome JSON produced by this exporter, one record at a time."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as stream:
        buffer = stream.read(2**20).partition('"traceEvents":[')[2]
        decoder = json.JSONDecoder()
        while buffer:
            cursor = 0
            while cursor < len(buffer):
                if buffer[cursor] == "]":
                    return
                if buffer[cursor] == ",":
                    cursor += 1
                try:
                    record, cursor = decoder.raw_decode(buffer, cursor)
                except ValueError:
                    break
                yield record
            more = stream.read(2**20)
            require(more, f"Incomplete trace: {path}")
            buffer = buffer[cursor:] + more
    raise ValueError(f"No traceEvents in {path}")


def flatten_trace(source, output, phase):
    """Re-export archived raw/gz traces without the original binary capture."""
    require(source.resolve() != output.resolve(), "Use a separate raw capture as input")
    origins, counts = [], []
    rank = -1
    lanes = []
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=output.parent, delete=False) as staged:
        path = Path(staged.name)
        try:
            staged.write('{"displayTimeUnit":"ns","traceEvents":[')
            for row in trace_events(source):
                if row["ph"] != "X":
                    continue
                args = row["args"]
                if row["pid"] != rank:
                    if rank >= 0:
                        counts.append(flat_rank(staged, rank, origins[-1], lanes))
                    require(row["pid"] == rank + 1, "Unordered ranks in capture")
                    rank = row["pid"]
                    lanes = [[] for _ in range(LANES)]
                    origins.append(args["start_cycle"] - round(row["ts"] * 1000))
                if row["cat"] != "planner":
                    task = {
                        k: v
                        for k, v in args.items()
                        if k
                        not in {
                            "event_family",
                            "phase",
                            "rank",
                            "core_id",
                            "task_id",
                            "start_cycle",
                            "end_cycle",
                            "wave_id",
                        }
                    }
                    lanes[args["core_id"]].append(
                        dict(
                            name=args["event_family"],
                            phase=phase,
                            rank=rank,
                            core_id=args["core_id"],
                            slot=args["task_id"],
                            start_cycle=args["start_cycle"],
                            end_cycle=args["end_cycle"],
                            wave_id=args["wave_id"],
                            task=task,
                        )
                    )
            require(rank == EP - 1, "Expected full EP32 capture")
            counts.append(flat_rank(staged, rank, origins[-1], lanes))
            staged.write(
                '],"otherData":' + compact(dict(origins_ns=origins, scope="rank-local", view="work-only")) + "}"
            )
            staged.close()
            path.replace(output)
        finally:
            staged.close()
            path.unlink(missing_ok=True)
    return counts


def planner_events(path, proto, rank):
    marks = proto.RANK_PLANNER_MARKS
    lanes = list(struct.iter_unpack("<" + "Q" * len(marks), path.read_bytes()))
    require(
        len(lanes) == proto.RANK_PLANNER_LANES == 32
        and all(times[0] and times[-1] > times[0] and list(times) == sorted(times) for times in lanes),
        f"Rank {rank} invalid planner sequence",
    )
    for group, times in enumerate(lanes):
        for name, a, b in zip(marks[1:], times, times[1:]):
            if a < b:
                yield dict(
                    name=name,
                    ph="X",
                    cat="planner",
                    pid=rank,
                    tid=group * 3 + 2,
                    args=dict(
                        event_family=name,
                        core_id=group * 3 + 1,
                        logical_planner_block=group,
                        start_cycle=a,
                        end_cycle=b,
                    ),
                )


def pack(lanes, full, wait_names):
    selected = lanes if full else [[v for v in row if v[2] not in wait_names] for row in lanes]
    data = gzip.compress(compact(selected).encode(), compresslevel=3, mtime=0)
    return base64.b64encode(data).decode("ascii"), sum(map(len, selected))


def placement(reports):
    """Resolve physical slots to logical experts from the verified Timer launch."""
    home = EXPERTS // EP
    first = reports[0]
    if all("replica_copies" not in r and "physical_slot_counts" not in r for r in reports):
        return None  # Historical captures can still show explicitly labelled stages.
    copies = first.get("replica_copies")
    require(
        len(reports) == EP and isinstance(copies, list) and len(copies) == EP and sha_id(first.get("plan_digest")),
        "Missing Timer placement",
    )
    counts = []
    for rank, r in enumerate(reports):
        sizes = r.get("physical_slot_counts", [])
        require(
            r["rank"] == rank
            and r.get("replica_copies") == copies
            and r.get("plan_digest") == first["plan_digest"] == r.get("timer_plan_digest")
            and home <= len(sizes) <= home + len(copies[rank])
            and all(type(n) is int and n >= 0 for n in sizes),
            f"Inconsistent Timer placement on rank {rank}",
        )
        for expert, n in zip(copies[rank], sizes[home:]):
            require(
                type(expert) is int and (not n or (0 <= expert < EXPERTS and expert // home != rank)),
                f"Invalid active guest on rank {rank}",
            )
        counts.append(sizes)
    return dict(home=home, copies=copies, counts=counts, digest=first["plan_digest"])


def render_phase(raw, out, phase, report, proto, parser, template):
    config = report["config"]
    shape = [config[k] for k in ("seq", "hidden", "ffn", "topk")]
    names, waits, origins, audit = {}, set(), [], []
    counts = {False: 0, True: 0}
    totals = Counter()
    flat_events = 0
    prefix, suffix = template.split("__DATA__")
    with ExitStack() as stack:
        trace = stack.enter_context(gzip.open(out / (phase + "_full.json.gz"), "wt", encoding="utf8", compresslevel=2))
        flat = stack.enter_context(gzip.open(out / (phase + ".json.gz"), "wt", encoding="utf8", compresslevel=2))
        for stream in (trace, flat):
            stream.write('{"displayTimeUnit":"ns","traceEvents":[')
        html = {}
        for full, ending in ((True, "_full.html"), (False, ".html")):
            html[full] = stack.enter_context((out / (phase + ending)).open("w", encoding="utf8"))
            html[full].write(prefix + '{"blocks":[')
        for rank in range(EP):
            path = raw / "timer" / f"rank_{rank}_{phase}_time.bin"
            before = path.stat()
            rows, header = parser.decode(path, rank)
            require(
                header["phase"] == phase
                and header["lanes"] == LANES
                and header["capture_revision"] == 1
                and header["detail"] is report["config"]["timer_detail"]
                and header["bytes"] == before.st_size
                and [header[k] for k in ("M", "H", "F", "topk")] == shape,
                f"Invalid Timer header in {path}",
            )
            if not header["detail"]:
                expected = {"AIC_GMM1", "AIC_GMM2"} if phase == "forward" else {"AIC_BW_DW1", "AIC_BW_DW2", "AIC_BW_DX"}
                require(expected <= {row["name"] for row in rows}, f"Missing matrix events in {path}")
            lanes = [[] for _ in range(LANES)]
            annotated(rows, phase)
            counts_here = Counter()
            count_triggers(rows, counts_here)
            totals.update(counts_here)
            for event in rows:
                lanes[event["core_id"]].append(event)
            if phase == "forward" and report["source"].get("fwd_final_packed"):
                check_final_fold(lanes, counts_here)
            del rows
            visible = [[] for _ in lanes]
            stats = [lane_stats(lane, v) for lane, v in zip(lanes, visible)]
            start = min(item["start_ns"] for item in stats)
            stop = max(item["end_ns"] for item in stats)
            planner = []
            if phase == "forward":
                planner = list(planner_events(raw / "timer" / f"rank_{rank}_planner_time.bin", proto, rank))
                require(
                    max(e["args"]["end_cycle"] for e in planner) <= start,
                    f"Rank {rank} dependent kernel overlaps planner",
                )
            origin = min([start] + [e["args"]["start_cycle"] for e in planner])
            origins.append(origin)
            flat_events += flat_rank(flat, rank, origin, lanes)
            packed = [[] for _ in range(LANES)]
            visible_packed = [[] for _ in range(LANES)]
            if rank:
                trace.write(",")
            trace.write(compact(dict(ph="M", name="process_name", pid=rank, tid=0, args=dict(name=f"Rank {rank}"))))

            def emit(record):
                args = record["args"]
                core, family = args["core_id"], args["event_family"]
                index = names.setdefault(family, len(names))
                if record["cat"] == "wait":
                    waits.add(index)
                v = [args["start_cycle"] - origin, args["end_cycle"] - args["start_cycle"], index]
                require(v[0] >= 0 and v[1] > 0, "Invalid Chrome interval")
                record.update(tid=core + 1, ts=v[0] / 1000, dur=v[1] / 1000)
                v.extend(args.get(key) for key in FIELDS)
                while len(v) > 3 and v[-1] in (None, -1):
                    v.pop()
                packed[core].append(v)
                trace.write("," + compact(record))
                if record["cat"] == "planner" or family == "KERNEL_TIMING":
                    visible_packed[core].append(v)
                return v

            for event in planner:
                emit(event)
            for core, lane in enumerate(lanes):
                label = f"group_{core // 3:02} " + ("AIC", "AIV0", "AIV1")[core % 3]
                for name, args in (("thread_name", dict(name=label)), ("thread_sort_index", dict(sort_index=core + 1))):
                    trace.write("," + compact(dict(ph="M", pid=rank, tid=core + 1, name=name, args=args)))
                # Retain parent windows in the full view. The default view
                # and accounting share the exact same exclusive interval sweep.
                records = [emit(raw_trace(e)) if e["end_cycle"] > e["start_cycle"] else None for e in lane]
                for index, left, right in visible[core]:
                    visible_packed[core].append([left - origin, right - left, *records[index][2:]])
                packed[core].sort(key=lambda v: -v[1])
                visible_packed[core].sort(key=lambda v: -v[1])
                lane.clear()
            for full, stream in html.items():
                block, n = pack(packed if full else visible_packed, full, waits)
                counts[full] += n
                stream.write(("," if rank else "") + compact(block))
            packed = visible_packed = lanes = visible = records = None
            after = path.stat()
            require(
                (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                f"Capture changed during read: {path}",
            )
            audit.append(
                dict(
                    rank=rank,
                    triggers=triggers(counts_here),
                    header=header,
                    origin_ns=origin,
                    kernel_ns=stop - start,
                    kernel_start_ns=start - origin,
                    planner_events=len(planner),
                    profiler_us=report["ranks"][rank]["kernel_ms"][phase][0] * 1000,
                    lanes=stats,
                    **{k: sum(s[k] for s in stats) for k in ("net_work_ns", "visible_wait_ns", "unmarked_ns")},
                )
            )
            print(f"{phase} {rank + 1}/{EP} decoded", flush=True)
        trace.write('],"otherData":' + compact(dict(origins_ns=origins, scope="rank-local")) + "}")
        flat.write('],"otherData":' + compact(dict(origins_ns=origins, scope="rank-local", view="work-only")) + "}")
        for full, stream in html.items():
            metadata = dict(
                direction=phase,
                names=list(names),
                origins=origins,
                full=full,
                n=counts[full],
                placement=placement(report["ranks"]),
            )
            stream.write("]," + compact(metadata)[1:] + suffix)
    return dict(
        full_events=counts[True],
        without_wait_events=counts[False],
        perfetto_work_events=flat_events,
        triggers=triggers(totals),
        ranks=audit,
    )


def run(raw, out, source):
    proto, parser, benchmark = decoder(source)
    report = read_json(raw / "report.json")
    libraries = check_inputs(raw, report, proto, benchmark)
    template = (HERE / "viewer.tpl").read_text(encoding="utf8")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        phases = {phase: render_phase(raw, stage, phase, report, proto, parser, template) for phase in PHASES}
        activity = {k: v["triggers"] for k, v in phases.items()}
        if report["config"]["timer_detail"] and report["source"]["pipeline"] != "legacy":
            fwd, bwd = activity["forward"], activity["backward"]
            if not report["source"].get("fwd_final_packed"):
                require(
                    fwd["EARLY_FOLD"] + fwd["POST_FENCE_FOLD"] == EP * report["config"]["seq"] // 4,
                    "Missing or repeated group receipts in optimized forward",
                )
            require(
                fwd["COMBINE_QUIET"] and bwd["DX_QUIET"] and bwd["DP_PRODUCTS_REDUCE"],
                "Missing optimized communication or reduction evidence",
            )
        (stage / "activity.json").write_bytes(json_bytes(activity))
        audit = dict(
            passed=True,
            ep=EP,
            lanes=LANES,
            detail=report["config"]["timer_detail"],
            capture_revision=1,
            libraries=libraries,
            source=report["source"],
            wheel_sha256=report["wheel_sha256"],
            phases=phases,
            outputs_checked=EP * len(OUTPUTS),
            profiler_intervals_checked=EP * len(PHASES),
            clock="Rank-local ns. Profiler and TimerCapture are separate launches.",
            accounting="Exclusive lane-ns, innermost span wins. Kernel boundaries and planner excluded.",
            artifacts={p.name: sha256(p) for p in sorted(stage.iterdir())},
        )
        for p in stage.iterdir():
            p.replace(out / p.name)
        (stage / "timer_audit.json").write_bytes(json_bytes(audit))
        (stage / "timer_audit.json").replace(out / "timer_audit.json")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--flatten":
        phase = sys.argv[2]
        require(phase in PHASES, "Expected forward or backward")
        counts = flatten_trace(Path(sys.argv[3]), Path(sys.argv[4]), phase)
        print(f"{phase}: {sum(counts):,} work slices on {len(counts) * LANES} tracks")
        sys.exit(0)
    require(len(sys.argv) == 3, "usage: render.py <timer raw dir> <timer output dir>")
    source = Path("/job/source-timer")
    if not source.is_dir() and (HERE.parents[3] / "ascend_deepep/_timer.py").is_file():
        source = HERE.parents[3]
    run(Path(sys.argv[1]), Path(sys.argv[2]), source)
