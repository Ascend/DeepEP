"""Export the eight ranks together, split by training phase, in BF16 Timer format."""

import argparse
import json
from pathlib import Path

from deep_ep_experimental.megamoe.timer.bf16 import trace_parser as bf
from export_openpangu_rank_trace import planner_events


def export(directory, out):
    out.mkdir(parents=True, exist_ok=True)
    for phase, select in (("forward", bf.wave_events), ("backward", bf.backward_events)):
        events = []
        tails = []
        for rank in range(8):
            cap = json.loads((directory / f"rank{rank}.json").read_bytes())
            raw, info = bf.decode(directory / f"rank_{rank}_{phase}_time.bin", rank)
            if info["phase"] != phase:
                raise ValueError(info)
            origin = min(e["start_cycle"] for e in raw if e["name"] == "KERNEL_TIMING")
            if phase == "forward" and "linked_cycles" in cap:
                cycles = cap["linked_cycles"]
                if origin < max(row[-1] for row in cycles):
                    raise ValueError("planner and forward timing intervals overlap")
                origin = min(row[0] for row in cycles)
                events.extend(planner_events(rank, cap["marks"], cycles, origin, 4096 * 8))
            detail = bf.chrome_events(raw, origin)
            selected = select(detail, include_wait=(phase == "backward"))
            if phase == "backward":
                selected = [
                    e
                    for e in selected
                    if not e["args"].get("is_wait") or e["args"]["event_family"].startswith("AIV_BW_OWNER_")
                ]
            if phase == "forward":

                def latest(family, waves=False):
                    return max(
                        e["ts"] + e["dur"]
                        for e in selected
                        if e["args"]["event_family"] == family and (not waves or e["args"].get("wave_id", -1) >= 0)
                    )

                tails.append(latest("AIV_COMBINE", True) - latest("AIC_GMM2"))
            events.extend(selected)
        if len({e["pid"] for e in events}) != 8:
            raise ValueError("incomplete EP8 capture")
        bf.write_trace(out / f"bf16_all_ranks_{phase}_trace.json", events)
        if tails:
            (out / "combine_send_tail_us.json").write_text(json.dumps(tails))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.directory, args.out)
