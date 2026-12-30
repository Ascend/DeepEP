"""Export independent P1 EP8 trace pairs and calculate same-clock stage coverage."""

import argparse
import json
from pathlib import Path

from deep_ep_experimental.megamoe.timer.bf16 import trace_parser as bf
from summarize_p1_ep8 import events, kernels, read


ARMS = ("B", "C", "C-fused")
STAGES = {
    "route_preparation": {"AIV_INIT_ROUTING", "AIV_GATHER_TOPK_WEIGHTS", "AIV_COUNT_EXCHANGE", "AIV_SAVE_STATE"},
    "dispatch": {"AIV_DISPATCH"},
    "shared_forward": {"AIC_SHARED_GATE_UP", "AIV_SHARED_SWIGLU", "AIC_SHARED_DOWN"},
    "shared_backward": {"AIC_BW_SHARED_INPUTS", "AIV_BW_SHARED_SWIGLU", "AIC_BW_SHARED_GRADS"},
    "shared_output_add": {"AIV_SHARED_ADD", "AIV_BW_SHARED_ADD"},
    "replica_w1_stripes": {"AIV_W1_STRIPE_READY"},
    "replica_w2_stripes": {"AIV_W2_STRIPE_READY"},
    "replica_w1_first_stripe_dma": {"AIV_W1_FIRST_STRIPE_COPY"},
    "replica_w2_first_stripe_dma": {"AIV_W2_FIRST_STRIPE_COPY"},
    "routed_gemms": {"AIC_GMM1", "AIC_GMM2", "AIC_BW_RECOMPUTE", "AIC_BW_DHP", "AIC_BW_DX", "AIC_BW_DW1", "AIC_BW_DW2"},
    "routed_swiglu": {"AIV_SWIGLU", "AIV_BW_SWIGLU_GRAD"},
    "combine_and_unpermute": {"AIV_COMBINE", "AIV_UNPERMUTE", "AIV_BW_COMBINE", "AIV_BW_UNPERMUTE"},
    "redispatch_publish": {"AIV_BW_REPLAY_PUBLISH"},
    "redispatch_fetch": {"AIV_BW_REDISPATCH_X"},
    "dy_dispatch": {"AIV_BW_GATHER", "AIV_BW_RESTORE_TABLE", "AIV_BW_DISPATCH"},
    "gradient_return": {"AIV_BW_OWNER_DW1_SUM", "AIV_BW_OWNER_DW2_SUM"},
    "dp_return": {"AIV_BW_DP_REDUCE", "AIV_BW_TOPK_UNPERMUTE"},
}


def interval(event):
    return event["start_cycle"], event["end_cycle"]


def union_cycles(events):
    return sum(b - a for a, b in bf.merge_intervals(sorted(map(interval, events))))


def overlap_cycles(left, right):
    a = bf.merge_intervals(sorted(map(interval, left)))
    b = bf.merge_intervals(sorted(map(interval, right)))
    return sum(max(0, min(y, v) - max(x, u)) for x, y in a for u, v in b)


def breakdown(raw):
    stages = {name: [e for e in raw if e["name"] in families] for name, families in STAGES.items()}
    dispatched = stages["dispatch"]
    first = min(dispatched, key=lambda e: e["start_cycle"]).get("wave_id", -1) if dispatched else None
    stages["first_wave_dispatch"] = [e for e in dispatched if e.get("wave_id", -1) == first]
    stages["wait"] = [e for e in raw if e["name"].endswith("_WAIT")]
    ms = bf.p.CYCLE_TO_US * 1000
    result = {name: union_cycles(marks) / ms for name, marks in stages.items() if marks}
    result["kernel_timer_ms"] = union_cycles([e for e in raw if e["name"] == "KERNEL_TIMING"]) / ms
    result["first_wave_id"] = first
    pairs = {
        "shared_vs_first_wave_dispatch": ("shared_forward", "first_wave_dispatch"),
        "shared_vs_replica_w1_first_stripe_dma": ("shared_forward", "replica_w1_first_stripe_dma"),
        "shared_vs_redispatch_publish": ("shared_backward", "redispatch_publish"),
        "shared_vs_redispatch_fetch": ("shared_backward", "redispatch_fetch"),
    }
    result["overlap_ms"] = {}
    for name, (left, right) in pairs.items():
        a, b = stages[left], stages[right]
        if a and b:
            overlap = overlap_cycles(a, b)
            result["overlap_ms"][name] = {
                "rank_overlap": overlap / ms,
                "uncovered_transfer": (union_cycles(b) - overlap) / ms,
                "groups": {
                    g: overlap_cycles([e for e in a if e["group_id"] == g], [e for e in b if e["group_id"] == g]) / ms
                    for g in range(32)
                },
            }
    return result


def metadata(kind, rank, tid, **args):
    return dict(ph="M", name=kind, pid=rank + 1, tid=tid, args=args)


def lane_tracks(rank):
    yield metadata("process_name", rank, 0, name=f"rank{rank}")
    yield metadata("process_sort_index", rank, 0, sort_index=rank)
    for group in range(32):
        for lane, name in enumerate(("AIC", "AIV0", "AIV1")):
            tid = 100 + group * 3 + lane
            yield metadata("thread_name", rank, tid, name=f"group_{group:02d} {name}")
            yield metadata("thread_sort_index", rank, tid, sort_index=tid)


def tile_events(raw, rank, origin):
    for e in raw:
        family = e["name"]
        if family == "KERNEL_TIMING":
            continue
        group, engine, sub = e["group_id"], e["core_type"], e["sub_id"]
        lane = 0 if engine == "AIC" else sub + 1
        assert 0 <= group < 32 and 0 <= lane < 3 and engine in ("AIC", "AIV"), e
        start, end = interval(e)
        task = e["task"]
        wave = e.get("wave_id", -1)
        if end <= start:
            continue
        label = family if wave < 0 else f"wave_{wave}_{family}"
        if task:
            label += f" e{task['expert_id']} m{task['row_start']} n{task['n_start']}"
        yield dict(
            ph="X",
            name=label,
            cat="wait" if family.endswith("_WAIT") else engine,
            pid=rank + 1,
            tid=100 + group * 3 + lane,
            ts=(start - origin) / bf.p.CYCLE_TO_US,
            dur=(end - start) / bf.p.CYCLE_TO_US,
            args=dict(
                event_family=family,
                rank=rank,
                group=group,
                lane=lane,
                phase=e["phase"],
                start_cycle=start,
                end_cycle=end,
                wave_id=wave,
                task_id=e["slot"],
                **task,
            ),
        )


def export(runs, out):
    output = {}
    for arm in ARMS:
        target = out / arm
        target.mkdir(parents=True, exist_ok=True)
        traces = {d: [] for d in ("forward", "backward")}
        capture = {d: {} for d in traces}
        output[arm] = {}
        for rank in range(8):
            root = runs / arm
            linked = events(root / f"linked-{rank}.json")
            report = read(root / f"rank{rank}.json")
            output[arm][rank] = {"isolated_ms": report.get("isolated_ms", {})}
            for direction in traces:
                side = "fwd" if direction == "forward" else "bwd"
                raw, info = bf.decode(root / f"rank_{rank}_{direction}_time.bin", rank)
                assert info["phase"] == direction and info["lanes"] == 96, info
                (native,) = kernels(linked, f"mega_moe_bf16_{direction}")
                (full,) = [e for e in linked if e.get("name") == f"P1/full_{side}" and e.get("ph") == "X"]
                origin = min(e["start_cycle"] for e in raw if e["name"] == "KERNEL_TIMING")
                capture[direction][rank] = {
                    "device_origin_cycle": origin,
                    "linked_kernel_start_us": float(native["ts"]),
                    "linked_kernel_duration_us": float(native["dur"]),
                    "linked_full_start_us": float(full["ts"]),
                    "linked_full_duration_us": float(full["dur"]),
                    "timer": info,
                }
                metrics = breakdown(raw)
                float_ms = float(full["dur"]) / 1000
                kernel_ms = float(native["dur"]) / 1000
                metrics.update(
                    profiled_call_ms=float_ms,
                    profiled_kernel_ms=kernel_ms,
                    profiled_call_outside_kernel_ms=float_ms - kernel_ms,
                )
                output[arm][rank][direction] = metrics
                events_for_rank = list(tile_events(raw, rank, origin))
                assert events_for_rank, (arm, rank, direction)
                traces[direction].extend(lane_tracks(rank))
                traces[direction].extend(events_for_rank)
        for direction, marks in traces.items():
            names = {(m["pid"], m["tid"]) for m in marks if m["name"] == "thread_name"}
            measured = {(m["pid"], m["tid"]) for m in marks if m["ph"] == "X"}
            assert len(names) == 768 and measured <= names and {pid for pid, _ in measured} == set(range(1, 9))
            path = target / f"bf16_all_ranks_{direction}_trace.json"
            data = dict(
                displayTimeUnit="us",
                traceEvents=marks,
                otherData=dict(
                    arm=arm,
                    phase=direction,
                    clock="Each rank starts at its own first native kernel Timer cycle.",
                    stage_note="Stripe envelopes include scheduling gaps; first stripe DMA records measured copies.",
                    clocks_by_rank=capture[direction],
                    link_note="Profiler timestamps are per-capture anchors; verify clock synchronization before cross-rank subtraction.",
                ),
            )
            path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    (out / "breakdown.json").write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    export(opts.capture, opts.out)
