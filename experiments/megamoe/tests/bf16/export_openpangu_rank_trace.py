"""Export one trace per phase, plus a per-rank view on the same device cycle origin."""

import argparse
import json
from pathlib import Path

from deep_ep_experimental.megamoe.timer.bf16 import trace_parser as bf


def planner_events(rank, names, cycles, origin, routes, experts=48):
    events = []
    for lane, row in enumerate(cycles):
        for i, (start, end) in enumerate(zip(row, row[1:])):
            name = names[i + 1]
            wait = name.endswith(("_LOCAL", "_PEER", "_JOIN"))
            peer = -1
            if name in ("PUBLISH_SIGNAL", "PUBLISH_PEER", "GATHER_DMA", "RETIRE_SIGNAL", "RETIRE_PEER"):
                peer = lane if lane < 8 else -1
            args = dict(
                event_family="AIV_PLANNER_" + name,
                phase="planner",
                rank=rank,
                core_id=lane,
                task_id=i,
                start_cycle=start,
                end_cycle=end,
                is_wait=wait,
                peer_rank=peer,
                lane_kind="logical AIV block",
            )
            if name in ("HIST_CORE", "ROUTE_IDS"):
                width = (routes + len(cycles) - 1) // len(cycles)
                args.update(
                    coordinate_system="flattened_source_routes",
                    row_start=lane * width,
                    row_count=max(0, min(width, routes - lane * width)),
                )
            if name in (
                "PUBLISH_SIGNAL",
                "PUBLISH_PEER",
                "GATHER_DMA",
                "RETIRE_SIGNAL",
                "RETIRE_PEER",
                "OWNER_LOAD",
                "REPLICA_MAP",
                "SOURCE_QUOTA",
            ):
                args["assigned_work"] = lane < 8
            if name in ("HIST_PUBLISH", "DEST_QUOTA"):
                args["assigned_work"] = lane < (experts + 63) // 64
            if name in ("CURSOR_TOTAL", "CURSOR_PREFIX"):
                args["assigned_work"] = lane < (experts + 7) // 8
            if end < start or start < origin:
                raise ValueError((rank, lane, name, start, end))
            if end == start:
                continue
            category = "wait" if wait else "aiv_op"
            if args.get("assigned_work") is False:
                category = "unassigned"
                args["is_wait"] = False
            events.append(
                dict(
                    name="AIV_PLANNER_" + name,
                    cat=category,
                    ph="X",
                    pid=f"rank{rank}",
                    tid=f"planner_AIV_block_{lane}",
                    ts=(start - origin) / bf.p.CYCLE_TO_US,
                    dur=(end - start) / bf.p.CYCLE_TO_US,
                    args=args,
                )
            )
    return events


def export(directory, out):
    out.mkdir(parents=True, exist_ok=True)
    for rank in range(8):
        capture = json.loads((directory / f"rank{rank}.json").read_bytes())
        cycles = capture["linked_cycles"]
        origin = min(row[0] for row in cycles)
        tracks = {"planner": planner_events(rank, capture["marks"], cycles, origin, 4096 * 8)}
        for phase, select in (("forward", bf.wave_events), ("backward", bf.backward_events)):
            raw, info = bf.decode(directory / f"rank_{rank}_{phase}_time.bin", rank)
            assert info["phase"] == phase
            start = min(x["start_cycle"] for x in raw if x["name"] == "KERNEL_TIMING")
            assert start >= max(row[-1] for row in cycles)
            tracks[phase] = select(bf.chrome_events(raw, origin), include_wait=False)
        for phase, events in tracks.items():
            bf.write_trace(out / f"bf16_rank_{rank}_{phase}_trace.json", events)
        if rank == 0:
            bf.write_trace(out / "bf16_rank_0_combined_trace.json", sum(tracks.values(), []))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.directory, args.out)
