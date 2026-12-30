"""Per-AIV Dispatch diagnostics, isolated from the ordinary bandwidth measurements."""

from array import array
from collections import Counter
from contextlib import contextmanager
import json
import math
import os

from stage_metrics import file_identity


SAMPLES = 5
OPS = ("dispatch", "cached-dispatch", "cached-dispatch-weighted")
RAW_FILE = "dispatch_diagnostics.json"
_ENV = "DEEPEP_CLOS_DISPATCH_DEVICE_TIMING"
# Device marks are offsets from the same AIV's entry. Never subtract across AIVs or ranks.
_INTERVALS = {
    "begin_us": ("init_done", "begin_done"),
    "wait_incoming_us": ("incoming_begin", "incoming_done"),
    "quiet_us": ("incoming_done", "quiet_done"),
    "sync_us": ("quiet_done", "sync_done"),
}
_CYCLES = {
    "work_us": "work_done",
    "list_us": "list_cycles",
    "topk_us": "topk_cycles",
    "wqe_build_us": "wqe_build_cycles",
    "credit_blocked_us": "credit_blocked_cycles",
    "wqe_submit_us": "wqe_submit_cycles",
    "descriptor_us": "descriptor_cycles",
    "self_us": "self_cycles",
    "final_quiet_us": "final_quiet_cycles",
}
_COUNTERS = (
    "list_windows",
    "put_rows_calls",
    "wqes",
    "metadata_wqes",
    "packed_scale_wqes",
    "flushes",
    "short_flushes",
    "metadata_flushes",
    "credit_blocked",
    "final_quiet_calls",
)
# The v8 sender uses the last reserved word. Pre-v8 captures remain readable.
_REQUIRED = {
    "version",
    "rank",
    "core",
    "cached",
    "whole_channel",
    *_CYCLES.values(),
    *_COUNTERS,
    *(key for pair in _INTERVALS.values() for key in pair),
} - {"packed_scale_wqes"}


@contextmanager
def device_timing(enabled):
    previous = os.environ.get(_ENV)
    os.environ[_ENV] = "1" if enabled else "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_ENV, None)
        else:
            os.environ[_ENV] = previous


def _gather(dist, value):
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, value)
    return result


def capture(native, dist, functions, wait, before_iteration, synchronize, destination):
    """Run only after all five operators have finished profiler and caller timing."""
    version = getattr(native, "dispatch_device_timing_version", None)
    fields = list(getattr(native, "dispatch_device_timing_fields", ()))
    rate = getattr(native, "dispatch_device_timing_cycles_per_us", 0)
    take = getattr(native, "take_dispatch_device_timing", None)
    # All ranks must make the same decision before entering any extra collectives.
    capabilities = _gather(dist, (version, fields, rate, callable(take)))
    if any(peer != capabilities[0] for peer in capabilities):
        raise RuntimeError("inconsistent Dispatch timing support across ranks")
    if not callable(take) or version is None or not _REQUIRED.issubset(fields):
        return dict(status="unavailable", reason="wheel lacks Dispatch device timing fields or reader")
    if len(set(fields)) != len(fields) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("invalid Dispatch timing schema")

    # Keep only small trace tensors alive, never a full batch of Dispatch results.
    # The thread-local native slot is replaced on the next Dispatch.
    traces = {op: [] for op in OPS}
    with device_timing(True):
        for op in OPS:
            for _ in range(SAMPLES):
                before_iteration()
                result = wait(functions[op]())
                synchronize()
                traces[op].append(take())
                del result

    # Finish all launches before copying data to the host. Report missing traces and
    # disk errors collectively, so a single failed writer cannot strand peers in destroy().
    error = None
    try:
        result = _save(traces, version, fields, rate, destination)
    except Exception as exc:
        error = str(exc) or type(exc).__name__
    errors = [f"rank {i}: {e}" for i, e in enumerate(_gather(dist, error)) if e]
    if errors:
        raise RuntimeError("Dispatch diagnostics failed on " + "; ".join(errors))
    return result


def _save(traces, version, fields, rate, destination):
    data = dict(version=version, fields=fields, cycles_per_us=rate, samples={})
    for op, tensors in traces.items():
        if any(t is None for t in tensors):
            raise RuntimeError(f"missing Dispatch device trace for {op}")
        # The device stores 64 int64 slots per core, including reserved padding.
        data["samples"][op] = [t.cpu()[:, : len(fields)].tolist() for t in tensors]
    path = destination / RAW_FILE
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return dict(status="captured", artifact=file_identity(path))


def _decode(row, fields, version, rate, op, rank, core):
    if len(row) != len(fields) or any(type(v) is not int or v < 0 for v in row):
        raise ValueError("invalid Dispatch timing row")
    values = dict(zip(fields, row))
    if (values["version"], values["rank"], values["core"], values["cached"]) != (
        version,
        rank,
        core,
        int(op != "dispatch"),
    ):
        raise ValueError(f"Dispatch trace identity mismatch for {op} rank {rank} AIV {core}")
    if values["whole_channel"] not in (0, 1) or not (
        values["init_done"]
        <= values["begin_done"]
        <= values["incoming_begin"]
        <= values["incoming_done"]
        <= values["quiet_done"]
        <= values["sync_done"]
        <= values["work_done"]
        and values["work_done"] > 0
    ):
        raise ValueError(f"invalid Dispatch trace marks for {op} rank {rank} AIV {core}")
    metrics = {k: (values[end] - values[start]) / rate for k, (start, end) in _INTERVALS.items()}
    metrics.update({k: values[field] / rate for k, field in _CYCLES.items()})
    metrics.update({k: values[k] for k in _COUNTERS if k in values})
    return bool(values["whole_channel"]), metrics


def _count_peer_puts(routes, rank, per_rank, max_rows):
    rows = Counter()
    for token in routes:
        rows.update({expert // per_rank for expert in token if expert >= 0})
    rows.pop(rank, None)
    return sum((count + max_rows - 1) // max_rows for count in rows.values())


def _expected_packed_scale_wqes(routes, rank, config, operators):
    """Count unique remote token rows per peer in each worker's consecutive channels."""
    workers = {op: operators[op].get("packed_scale_workers") for op in OPS}
    if not any(n is not None for n in workers.values()):
        return {}
    channels = config["num_channels"]
    length = (len(routes) + channels - 1) // channels
    per_rank = config["experts_per_rank"]
    row_bytes = 4 * ((config["hidden"] + 127) // 128)
    max_rows = (256 << 20) // row_bytes
    counts = {0: 0}
    for n in set(workers.values()) - {None, 0}:
        if n not in (1, 2):
            raise ValueError(f"invalid packed_scale_workers={n}")
        counts[n] = 0
        for worker in range(n):
            begin = (worker * channels // n) * length
            end = ((worker + 1) * channels // n) * length
            counts[n] += _count_peer_puts(routes[begin:end], rank, per_rank, max_rows)
    return {op: counts[n] for op, n in workers.items() if n is not None}


def _expected_metadata_wqes(routes, rank, config, operators):
    """Count nonempty remote peer spans using the source routes, independently of the device trace."""
    groups = {op: operators[op].get("metadata_group_size") for op in ("dispatch", "cached-dispatch-weighted")}
    # Older FP8 traces do not split packed scales out of the metadata count.
    if not any(groups.values()):
        return {}
    channels = config["num_channels"]
    length = (len(routes) + channels - 1) // channels
    per_rank = config["experts_per_rank"]
    peers = []
    for ch in range(channels):
        rows = routes[ch * length : (ch + 1) * length]
        remote = {expert // per_rank for token in rows for expert in token if expert >= 0}
        remote.discard(rank)
        peers.append(remote)
    expected = {}
    for op, group in groups.items():
        if group is None or (config["dtype"] == "fp8" and operators[op].get("packed_scale_workers") is None):
            continue
        max_rows = operators[op].get("metadata_rows_per_put")
        if max_rows is None and length * group * config["num_topk"] * 8 >= 1 << 32:
            continue  # Legacy reports lack field widths for exceptionally large groups.
        if max_rows is not None and length * group > max_rows:
            spans = sum(
                _count_peer_puts(routes[i * length : (i + group) * length], rank, per_rank, max_rows)
                for i in range(0, channels, group)
            )
        else:
            spans = sum(len(set().union(*peers[i : i + group])) for i in range(0, channels, group))
        # Older Fresh launches and indexed routes also send one source list per nonempty channel.
        send_src = op == "dispatch" and operators[op].get("sends_src_idx", True)
        # Weighted Cached uses one field per group when the index is omitted.
        fields = 2 if op == "dispatch" or operators[op].get("sends_topk_idx", True) else 1
        expected[op] = fields * spans + (sum(map(len, peers)) if send_src else 0)
    return expected


def summarize(case, records, rank_dir, *, routes=None):
    """Pool the five samples from every rank and AIV. Only counters are additive."""
    name, aiv = case["name"], case["aiv"]
    statuses = {r["dispatch_diagnostics"]["status"] for r in records}
    if statuses == {"unavailable"}:
        reason = records[0]["dispatch_diagnostics"]["reason"]
        print(f"DISPATCH_DIAGNOSTICS_UNAVAILABLE {name} {reason}")
        return [dict(case=name, status="unavailable", reason=reason)]
    if statuses != {"captured"}:
        raise ValueError(f"{name}: incomplete Dispatch diagnostics")

    # Process one rank at a time. EP512 x 64 AIVs x 15 calls is nearly half a million rows.
    columns = {op: {k: array("d") for k in (*_INTERVALS, *_CYCLES, *_COUNTERS)} for op in OPS}
    paths = {}
    schema = None
    for rank, record in enumerate(records):
        if record["rank"] != rank:
            raise ValueError("Dispatch diagnostics require rank-ordered records")
        path = rank_dir(rank) / RAW_FILE
        expected = record["dispatch_diagnostics"]["artifact"]
        actual = file_identity(path)
        if any(actual[k] != expected[k] for k in ("size", "sha256")):
            raise ValueError(f"Dispatch diagnostic artifact changed: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        fields, rate, version = raw["fields"], raw["cycles_per_us"], raw["version"]
        if schema is None:
            schema = fields, rate, version
        if schema != (fields, rate, version) or set(raw["samples"]) != set(OPS) or not _REQUIRED.issubset(fields):
            raise ValueError(f"Dispatch diagnostic schema or operators changed: {path}")
        expected_wqes = (
            _expected_metadata_wqes(routes[rank], rank, record["config"], record["operators"])
            if routes is not None
            else {}
        )
        expected_scales = (
            _expected_packed_scale_wqes(routes[rank], rank, record["config"], record["operators"])
            if routes is not None
            else {}
        )
        if expected_scales and "packed_scale_wqes" not in fields:
            raise ValueError(f"{path}: missing packed_scale_wqes counter")
        for op, samples in raw["samples"].items():
            if len(samples) != SAMPLES or any(len(rows) != aiv for rows in samples):
                raise ValueError(f"{path}: expected {SAMPLES} {op} samples with {aiv} AIVs")
            # Pre-v5 host launch metadata reported a setting. The device recorded the actual path.
            selected = record["operators"][op].get("whole_channel")
            for sample, rows in enumerate(samples, 1):
                wqes = 0
                scale_wqes = 0
                for core, row in enumerate(rows):
                    whole, metrics = _decode(row, fields, version, rate, op, rank, core)
                    if paths.setdefault(op, whole) != whole or (selected is not None and selected != whole):
                        raise ValueError(f"{path}: inconsistent {op} whole_channel")
                    wqes += metrics["metadata_wqes"]
                    scale_wqes += metrics.get("packed_scale_wqes", 0)
                    for key, value in metrics.items():
                        columns[op][key].append(value)
                if op in expected_scales and scale_wqes != expected_scales[op]:
                    raise ValueError(
                        f"{path}: {op} sample {sample} packed_scale_wqes={scale_wqes}, expected {expected_scales[op]}"
                    )
                # The existing metadata counter includes packed scale submissions.
                if op in expected_wqes and wqes != expected_wqes[op] + scale_wqes:
                    raise ValueError(
                        f"{path}: {op} sample {sample} metadata_wqes={wqes}, expected {expected_wqes[op] + scale_wqes}"
                    )

    summary = []
    for op, metrics in columns.items():
        tiles = {record["operators"][op].get("metadata_tile_tokens") for record in records}
        tile_tokens = tiles.pop() if len(tiles) == 1 else "mixed"
        workers = {record["operators"][op].get("packed_scale_workers") for record in records}
        scale_workers = workers.pop() if len(workers) == 1 else "mixed"
        gathers = {record["operators"][op].get("scale_gather_path") for record in records}
        gather_path = gathers.pop() if len(gathers) == 1 else "mixed"
        impls = {record["operators"][op].get("scale_gather_impl") for record in records}
        gather_impl = impls.pop() if len(impls) == 1 else "mixed"
        for key, data in metrics.items():
            n = len(data)
            if not n:
                continue
            peak = max(data)
            # Insertion order is rank, sample, core. Keep the first location on ties.
            launch, core = divmod(data.index(peak), aiv)
            rank, sample = divmod(launch, SAMPLES)
            total = math.fsum(data)
            summary.append(
                dict(
                    case=name,
                    status="captured",
                    op=op,
                    whole_channel=paths[op],
                    metadata_group_size=records[0]["operators"][op].get("metadata_group_size"),
                    metadata_tile_tokens=tile_tokens,
                    packed_scale_workers=scale_workers,
                    scale_gather_path=gather_path,
                    scale_gather_impl=gather_impl,
                    sends_src_idx=records[0]["operators"][op].get("sends_src_idx", op == "dispatch"),
                    sends_topk_idx=records[0]["operators"][op].get("sends_topk_idx", op != "cached-dispatch"),
                    metric=key,
                    samples_per_rank=SAMPLES,
                    observations=n,
                    mean=total / n,
                    p95=sorted(data)[math.ceil(n * 0.95) - 1],
                    max=peak,
                    max_rank=rank,
                    max_aiv=core,
                    max_sample=sample + 1,
                    mean_per_rank_sum=total / (len(records) * SAMPLES) if key in _COUNTERS else None,
                )
            )
    return summary
