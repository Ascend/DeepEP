"""Export a single P1 capture with the host/device handoff and exact replica stalls."""

import argparse
from decimal import Decimal
import json
from pathlib import Path

import export_p1_ep8_fused_trace as wave

GROUPS = 32
HOME = 8  # The frozen P1 EP8 case has 64 logical experts.
HANDOFF, PLANNER = 1, 2


def read(path):
    return json.loads(path.read_bytes())


def stage(rank, tid, name, begin, end, **args):
    if end < begin:
        raise ValueError(f"reversed interval {name}: {begin}..{end}")
    # Perfetto stores nanoseconds. Quantize shared endpoints before subtraction;
    # independently rounding a fractional duration can overlap adjacent slices by 1 ns.
    begin_ns, end_ns = round(begin * 1000), round(end * 1000)
    return dict(
        ph="X",
        cat="pipeline",
        name=name,
        pid=rank + 1,
        tid=tid,
        ts=begin_ns / 1000,
        dur=(end_ns - begin_ns) / 1000,
        args=args,
    )


def bounds(e, zero):
    start = float(Decimal(str(e["ts"])) - zero)
    return start, start + float(e["dur"])


def first_replica(raw, origin):
    tiles = [e for e in raw if e["name"] == "AIC_GMM1" and e["task"]["expert_id"] >= HOME]
    if not tiles:
        return None
    first = min(tiles, key=lambda e: e["start_cycle"])
    by_group = {}
    stripe_ends = {}
    for event in raw:
        if event["name"] != "AIV_W1_STRIPE_READY":
            continue
        task = event["task"]
        key = task["expert_id"], task["n_start"]
        line = stripe_ends.setdefault(key, {})
        line[event["group_id"]] = event["end_cycle"]
    waits = {
        (e["group_id"], e["name"]): e for e in raw if e["name"] in ("AIC_REPLICA_INPUT_WAIT", "AIC_REPLICA_W1_WAIT")
    }
    for g in {e["group_id"] for e in tiles}:
        tile = min((e for e in tiles if e["group_id"] == g), key=lambda e: e["start_cycle"])
        req, w = (waits[g, n] for n in ("AIC_REPLICA_INPUT_WAIT", "AIC_REPLICA_W1_WAIT"))
        assert req["end_cycle"] <= w["start_cycle"] <= w["end_cycle"] <= tile["start_cycle"]
        for e in (req, w):
            assert all(e["task"][k] == tile["task"][k] for k in ("expert_id", "row_start", "n_start"))
        ends = stripe_ends[(tile["task"]["expert_id"], tile["task"]["n_start"] // 256 * 256)]
        assert len(ends) == GROUPS
        # The completion stamp is taken after the producer's ready store. A positive
        # lead proves W1 was ready before the AIC entered its polling loop.
        ready_lead = (w["start_cycle"] - max(ends.values())) / 1000
        weight_us = (w["end_cycle"] - w["start_cycle"]) / 1000
        by_group[g] = dict(
            ready_lead_us=ready_lead,
            unready_upper_us=min(weight_us, max(0, -ready_lead)),
            wave_id=tile.get("wave_id"),
            input_us=(req["end_cycle"] - req["start_cycle"]) / 1000,
            w1_us=weight_us,
            request_to_tile_us=(tile["start_cycle"] - req["start_cycle"]) / 1000,
            tile_us=(tile["start_cycle"] - origin) / 1000,
            slot=tile["task"]["expert_id"],
            n=tile["task"]["n_start"],
        )
    return dict(
        first_group=first["group_id"],
        first=by_group[first["group_id"]],
        slowest_group_w1_us=max(item["w1_us"] for item in by_group.values()),
        groups=by_group,
    )


def projection_overlap(lanes, gates):
    """Use the same rank's free-running device counter, before profiler alignment."""

    def intervals(pairs):
        return [dict(start_cycle=a, end_cycle=b) for a, b in pairs]

    planner = intervals((lane[0], lane[-1]) for lane in lanes)
    shared = intervals(gates)
    planner_ns = wave.union_cycles(planner)
    covered_ns = wave.overlap_cycles(planner, shared)
    return dict(
        planner_us=planner_ns / 1000,
        gate_up_us=wave.union_cycles(shared) / 1000,
        overlap_us=covered_ns / 1000,
        exposed_us=(planner_ns - covered_ns) / 1000,
        coverage=covered_ns / planner_ns,
    )


def linked_intervals(linked, rank, direction):
    side = "fwd" if direction == "forward" else "bwd"
    (full,) = [e for e in linked if e.get("name") == f"P1/full_{side}" and e.get("ph") == "X"]
    (main,) = wave.kernels(linked, f"mega_moe_bf16_{direction}")
    zero = Decimal(str(full["ts"]))
    main_start, main_end = bounds(main, zero)
    phases = []

    def append(name, begin, end):
        phases.append(stage(rank, HANDOFF, name, begin, end))

    if direction == "forward":
        (pl,) = wave.kernels(linked, "mega_moe_moonep_rank")
        ps, pe = bounds(pl, zero)
        append("Forward entry to planner", 0, ps)
        append("Online planner on NPU", ps, pe)
        pub = wave.kernels(linked, "mega_moe_balance")
        append("Planner end to MegaMoE start", pe, main_start)
        if pub:
            (h,) = pub
            h0, h1 = bounds(h, zero)
            append("Planner end to Home publication", pe, h0)
            append("Home publication on NPU", h0, h1)
            append("Home publication end to MegaMoE", h1, main_start)
        control_start = ps
        handoff = main_start - pe
    else:
        (ctrl,) = wave.kernels(linked, "mega_moe_rank_control")
        cs, ce = bounds(ctrl, zero)
        append("Backward entry to order check", 0, cs)
        append("Microbatch order check on NPU", cs, ce)
        append("Order check end to MegaMoE backward", ce, main_start)
        control_start, handoff = cs, main_start - ce
    append("MegaMoE " + direction, main_start, main_end)
    append("Kernel end to return", main_end, float(full["dur"]))
    return phases, dict(
        profiler_full_start_us=str(zero),
        profiler_main_start_us=str(main["ts"]),
        main_offset_us=main_start,
        control_offset_us=control_start,
        handoff_us=handoff,
    )


def export(runs, out, metrics_only=False):
    out.mkdir(parents=True, exist_ok=True)
    summary = {p: {} for p in ("forward", "backward")}
    for direction, measurements in summary.items():
        marks = []
        clocks = {}
        for rank in range(8):
            linked = wave.events(runs / f"linked-{rank}.json")
            raw, info = wave.bf.decode(runs / f"rank_{rank}_{direction}_time.bin", rank)
            origin = min(e["start_cycle"] for e in raw if e["name"] == "KERNEL_TIMING")
            overview, clock = linked_intervals(linked, rank, direction)
            clocks[rank] = dict(**clock, raw_main_origin_cycle=origin)
            gates = []
            if direction == "forward":
                doc = read(runs / f"rank{rank}.json")
                lanes, names = doc["linked_cycles"], doc["marks"]
                early = doc.get("gate_up_cycles")
                if early:
                    if len(early) != GROUPS or any(a <= 0 or b <= a for a, b in early):
                        raise ValueError(f"invalid early shared projection on rank {rank}")
                    gates = early
                    if any(e["name"] == "AIC_SHARED_GATE_UP" for e in raw):
                        raise ValueError("shared projections executed twice")
                else:
                    gates = [wave.interval(e) for e in raw if e["name"] == "AIC_SHARED_GATE_UP"]
                if len(gates) != GROUPS:
                    raise ValueError(f"missing Gate/Up groups on rank {rank}")
            phases = wave.breakdown(raw)
            phases["handoff_us"] = clock["handoff_us"]
            if direction == "forward":
                phases["entry_to_main_us"] = clock["main_offset_us"]
                phases["planner_gate_up"] = projection_overlap(lanes, gates)
                phases["first_replica"] = first_replica(raw, origin)
                shared = [e for e in raw if e["name"] in wave.STAGES["shared_forward"]]
                dispatch = [e for e in raw if e["name"] == "AIV_DISPATCH"]
                for matrix in ("W1", "W2"):
                    push = [e for e in raw if e["name"] == "AIV_OWNER_" + matrix + "_PUSH"]
                    firstpush = [e for e in push if e["task"]["n_start"] == 0]
                    phases["push_" + matrix] = dict(
                        union_us=wave.union_cycles(push) / 1000,
                        shared_overlap_us=wave.overlap_cycles(shared, push) / 1000,
                        dispatch_overlap_us=wave.overlap_cycles(dispatch, push) / 1000,
                        first_start_us=(min(e["start_cycle"] for e in firstpush) - origin) / 1000
                        if firstpush
                        else None,
                    )
            measurements[rank] = phases
            if metrics_only:
                continue
            marks.extend(wave.lane_tracks(rank))
            marks.append(wave.metadata("thread_name", rank, HANDOFF, name="Call and kernel handoff [profiler]"))
            marks.extend(overview)
            if direction == "forward":
                slow = max(range(len(lanes)), key=lambda i: lanes[i][-1])
                # Pure-vector planner reports logical AIV indices, not MIX group identifiers.
                # Keep these separate from the main kernel's physical device lanes.
                t0 = min(v[0] for v in lanes)
                if early:
                    # Anchor the two independent kernels to the SAME device counter.
                    # A separate zero per kernel would manufacture or erase overlap.
                    for group, (a, b) in enumerate(gates):
                        start = clock["control_offset_us"] + (a - t0) / 1000
                        end = clock["control_offset_us"] + (b - t0) / 1000
                        marks.append(
                            stage(
                                rank,
                                100 + 3 * group,
                                "AIC_SHARED_GATE_UP",
                                start,
                                end,
                                logical_block=group,
                                event_family="AIC_SHARED_GATE_UP",
                            )
                        )
                    clocks[rank]["shared_gate_up_cycles_by_block"] = gates
                clocks[rank].update(
                    planner_marks=names, planner_cycles_by_logical_lane=lanes, displayed_planner_lane=slow
                )
                marks.append(wave.metadata("thread_name", rank, PLANNER, name=f"Planner phases [last AIV {slow}]"))
                for i in range(1, len(names)):
                    ts = clock["control_offset_us"] + (lanes[slow][i - 1] - t0) / 1000
                    te = clock["control_offset_us"] + (lanes[slow][i] - t0) / 1000
                    marks.append(stage(rank, PLANNER, names[i - 1] + " to " + names[i], ts, te, logical_lane=slow))
            for e in wave.tile_events(raw, rank, origin):
                e["ts"] += clock["main_offset_us"]
                marks.append(e)
        if not metrics_only:
            path = out / f"bf16_all_ranks_{direction}_trace.json"
            payload = dict(
                displayTimeUnit="us",
                traceEvents=marks,
                otherData=dict(
                    phase=direction,
                    clocks_by_rank=clocks,
                    clock="Each rank starts at its own full-call entry. Timer intervals retain their measured duration, aligned by first stamp to profiler kernel start. Compare ranks on synchronized profiler timestamps.",
                    tracks="768 physical device tracks. Separate overview tracks show profiler handoff and the latest finishing logical planner AIV. All 32 planner lanes are preserved in clocks_by_rank.",
                ),
            )
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                json.dump(payload, stream, separators=(",", ":"))
    (out / "pipeline-metrics.json").write_bytes(json.dumps(summary, indent=2).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metrics-only", action="store_true")
    args = parser.parse_args()
    export(args.capture, args.out, args.metrics_only)
