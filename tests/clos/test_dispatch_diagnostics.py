"""Host checks for the extra V1/V2 calls and the report-only path."""

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks/clos"))
    import bench_v2_bandwidth

    return bench_v2_bandwidth


def fake_dist():
    return SimpleNamespace(get_world_size=lambda: 1, all_gather_object=lambda dest, data: dest.__setitem__(0, data))


def capture_rank(bench, directory, rank, *, tiled=False, aiv=2):
    torch = pytest.importorskip("torch")
    diag = bench.dispatch_diagnostics
    # Shuffle named columns and include the reserved slot from the real device output.
    fields = sorted(diag._REQUIRED, reverse=True)
    calls = []
    pending = None

    def run(op):
        nonlocal pending
        assert os.environ[diag._ENV] == "1" and pending is None
        sample = calls.count(op)
        calls.append(op)
        rows = []
        for core in range(aiv):
            point = (rank * 5 + sample) * aiv + core + 1
            values = dict(
                version=2,
                rank=rank,
                core=core,
                cached=int(op != "dispatch"),
                whole_channel=int(not tiled or op != "dispatch"),
                init_done=100,
                begin_done=100 + point * 10,
                incoming_begin=10000,
                incoming_done=10030,
                quiet_done=10070,
                sync_done=10120,
                work_done=10200,
                list_cycles=60,
                topk_cycles=70,
                wqe_build_cycles=80,
                credit_blocked_cycles=90,
                wqes=point,
            )
            rows.append([values.get(key, 0) for key in fields] + [0] * (64 - len(fields)))
        pending = torch.tensor(rows, dtype=torch.int64)

    def take():
        nonlocal pending
        calls.append("take")
        trace, pending = pending, None
        return trace

    native = SimpleNamespace(
        dispatch_device_timing_version=2,
        dispatch_device_timing_fields=fields,
        dispatch_device_timing_cycles_per_us=10,
        take_dispatch_device_timing=take,
    )
    functions = {op: lambda op=op: run(op) for op in bench.BANDWIDTH_OPERATORS}
    identity = diag.capture(
        native,
        fake_dist(),
        functions,
        lambda result: calls.append("wait"),
        lambda: calls.append("barrier"),
        lambda: calls.append("sync"),
        directory,
    )
    assert calls == [event for op in diag.OPS for _ in range(5) for event in ("barrier", op, "wait", "sync", "take")]
    return identity


@pytest.mark.parametrize("tiled", [False, True])
def test_dispatch_diagnostics(bench, tmp_path, monkeypatch, tiled):
    diag = bench.dispatch_diagnostics
    monkeypatch.delenv(diag._ENV, raising=False)
    records = []
    for rank in range(2):
        directory = tmp_path / f"rank{rank}"
        directory.mkdir()
        ref = capture_rank(bench, directory, rank, tiled=tiled)
        assert diag._ENV not in os.environ
        ops = {op: {"whole_channel": None if tiled else True} for op in diag.OPS}
        records.append(dict(rank=rank, operators=ops, dispatch_diagnostics=ref))

    def summarize():
        return diag.summarize(dict(name="bf16", aiv=2), records, lambda r: tmp_path / f"rank{r}")

    summary = summarize()
    for op in diag.OPS:
        stats = {s["metric"]: s for s in summary if s["op"] == op}
        begin = stats["begin_us"]
        assert begin["whole_channel"] is (not tiled or op != "dispatch")
        assert (begin["observations"], begin["mean"], begin["p95"], begin["max"]) == (20, 10.5, 19, 20)
        assert (begin["max_rank"], begin["max_sample"], begin["max_aiv"]) == (1, 5, 1)
        assert stats["wqes"]["mean_per_rank_sum"] == 21
        for key, us in dict(wait_incoming=3, quiet=4, sync=5, list=6, topk=7, wqe_build=8, credit_blocked=9).items():
            assert stats[key + "_us"]["mean"] == us

    raw = tmp_path / "rank1" / diag.RAW_FILE
    changed = json.loads(raw.read_text())
    changed["samples"]["dispatch"].pop()
    bench.write_json(raw, changed)
    with pytest.raises(ValueError, match="artifact changed"):
        summarize()
    records[1]["dispatch_diagnostics"]["artifact"] = bench.file_identity(raw)
    with pytest.raises(ValueError, match="expected 5"):
        summarize()


def test_diagnostic_timing_restored_on_error(bench, monkeypatch, tmp_path):
    diag = bench.dispatch_diagnostics
    monkeypatch.setenv(diag._ENV, "1")
    native = SimpleNamespace(
        dispatch_device_timing_version=2,
        dispatch_device_timing_fields=sorted(diag._REQUIRED),
        dispatch_device_timing_cycles_per_us=1000,
        take_dispatch_device_timing=lambda: None,
    )
    with diag.device_timing(False):
        with pytest.raises(RuntimeError, match="missing Dispatch device trace"):
            diag.capture(
                native,
                fake_dist(),
                dict.fromkeys(diag.OPS, lambda: None),
                lambda x: x,
                lambda: None,
                lambda: None,
                tmp_path,
            )
        assert os.environ[diag._ENV] == "0"
    assert os.environ[diag._ENV] == "1"


def test_mixed_diagnostic_support_stops_before_first_barrier(bench, tmp_path):
    dist = SimpleNamespace(get_world_size=lambda: 2, all_gather_object=lambda dest, data: dest.__setitem__(0, data))
    with pytest.raises(RuntimeError, match="inconsistent Dispatch timing support"):
        bench.dispatch_diagnostics.capture(SimpleNamespace(), dist, {}, None, None, None, tmp_path)


def test_multinode_and_legacy_reports(bench, tmp_path):
    diag = bench.dispatch_diagnostics
    case = dict(name="bf16_expand0_aiv8", dtype="bf16", aiv=8, expand=0)
    cfg = dict(
        api="v2",
        ep_size=2,
        nnodes=2,
        node_rank=0,
        run_id="test",
        first_device=0,
        num_tokens=1,
        hidden=128,
        num_topk=1,
        experts_per_rank=1,
        iterations=1,
        warmup=0,
        seed=0,
        huge_pages=False,
        notify_aiv=8,
        num_aiv=8,
        num_channels=8,
        permute_aiv=8,
        unpermute_aiv=8,
        expand=[0],
        dtype="bf16",
        profile_sample_markers=False,
        flush_l2_cache=False,
    )
    plan = dict(
        format_version=2, cases=[case], api="v2", arguments=cfg, topk_idx_bytes=8, operators=bench.BANDWIDTH_OPERATORS
    )
    routes = [[[1]], [[0]]]
    counts = bench.route_counts(routes, 1)
    identity = dict(torch="host", torch_npu="test", libraries=[], python_module=dict(size=0, sha256="test"))
    for rank in range(2):
        directory = bench.rank_directory(tmp_path / case["name"], rank, plan)
        directory.mkdir(parents=True)
        ops = {}
        for op in bench.BANDWIDTH_OPERATORS:
            root = directory / op / "profiler"
            bench.write_json(root / "trace_view.json", [])
            bench.write_json(root / "profiler_info_0.json", {})
            if op.startswith("combine"):
                kernels = [
                    "cached_notify_combine_kernel",
                    "direct_combine_udma_comm_kernel",
                    "direct_combine_udma_reduce_kernel",
                ]
            elif op == "dispatch":
                kernels = ["dispatch_layout_simt_kernel", "notify_dispatch_kernel", "direct_dispatch_udma_kernel"]
            else:
                kernels = ["cached_notify_dispatch_kernel", "direct_dispatch_udma_kernel"]
            with (root / "kernel_details.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["Name", "Start Time(us)", "Duration(us)", "Device_id", "Step Id", "Block Num"])
                for i, kernel in enumerate(kernels):
                    writer.writerow([kernel, 10 * i + 1, 3, 0, 1, 8])
            ops[op] = dict(
                profile=bench.parse_profile(root, op, False, 1, 0, 8, notify_aiv=8),
                caller_us=[1],
                bytes=bench.byte_ledger(counts, rank, tokens=1, hidden=128, topk=1, dtype="bf16", idx_bytes=8, op=op),
            )
            bench.write_json(directory / op / "measurement.json", ops[op])
        bench.write_json(directory / "input_routes.json", routes[rank])
        bench.write_json(directory / "exit.json", {"code": 0})
        bench.write_json(directory.parent / "launcher_exit.json", {"code": 0})
        result = dict(
            rank=rank,
            device=0,
            destroyed=True,
            precision_passed=True,
            operators=ops,
            identity=identity,
            route_counts=counts,
            config=dict(cfg, node_rank=rank, output=str(directory.parent)),
            input_routes=bench.file_identity(directory / "input_routes.json"),
            dispatch_diagnostics=capture_rank(bench, directory, rank, aiv=8),
        )
        bench.write_json(directory / "result.json", result)
    peer = directory.parent
    for filename in ("command.json", "resources.before.txt", "run.log", "rank1/process.json", "rank1/precision.json"):
        (peer / filename).touch()
    manifest = bench.collection_manifest(peer, [1])
    assert "rank1/dispatch_diagnostics.json" in {f["relative"] for f in manifest}
    bench.write_json(peer / "collection.json", dict(passed=True, files=manifest))
    bench.write_json(tmp_path / "peer_plan.json", dict(arguments=dict(cfg, node_rank=1)))

    # An older plan without diagnostic captures remains readable.
    bench.write_json(tmp_path / "plan.json", plan)
    bench.report(tmp_path)
    csv_path = tmp_path / "dispatch_diagnostics.csv"
    assert not csv_path.exists()
    baseline = (tmp_path / "summary.csv").read_bytes()
    bench.write_json(tmp_path / "plan.json", dict(plan, dispatch_diagnostic_samples=5))
    bench.report(tmp_path)
    assert (tmp_path / "summary.csv").read_bytes() == baseline
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["op"] for row in rows} == set(diag.OPS)
    assert all(int(row["observations"]) == 80 for row in rows)
    assert len(json.loads((tmp_path / "report.json").read_text())["dispatch_diagnostics"]) == len(rows)
