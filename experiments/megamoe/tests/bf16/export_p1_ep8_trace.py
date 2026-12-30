"""Join all arms/ranks, keeping intrakernel device cycles and framework spans distinct."""

import argparse
from pathlib import Path

from deep_ep_experimental.megamoe.timer.bf16 import trace_parser as bf
from export_openpangu_rank_trace import planner_events
from summarize_p1_ep8 import events, kernels, read


def merge(root, out):
    out.mkdir(parents=True, exist_ok=True)
    for phase, short, select in (("forward", "fwd", bf.wave_events), ("backward", "bwd", bf.backward_events)):
        merged = []
        for arm in "ABC":
            arm_events = []
            starts = []
            for rank in range(8):
                folder = root / arm
                linked = events(folder / f"linked-{rank}.json")
                (env,) = [e for e in linked if e.get("name") == "P1/full_" + short and e.get("ph") == "X"]
                start = float(env["ts"])
                starts.append(start)
                end = start + float(env["dur"])
                (device,) = kernels(linked, "mega_moe_bf16_" + phase)
                anchor = float(device["ts"])
                raw, info = bf.decode(folder / f"rank_{rank}_{phase}_time.bin", rank)
                assert info["phase"] == phase
                origin = min(e["start_cycle"] for e in raw if e["name"] == "KERNEL_TIMING")
                local = select(bf.chrome_events(raw, origin), include_wait=(phase == "backward"))
                if phase == "backward":
                    local = [
                        e
                        for e in local
                        if not e["args"].get("is_wait") or e["args"]["event_family"].startswith("AIV_BW_OWNER_")
                    ]
                for e in local:
                    e["ts"] += anchor
                if phase == "forward" and arm == "C":
                    cap = read(folder / f"rank{rank}.json")
                    cycles = cap["linked_cycles"]
                    origin_pl = min(row[0] for row in cycles)
                    (pk,) = kernels(linked, "mega_moe_moonep_rank")
                    plan = planner_events(rank, cap["marks"], cycles, origin_pl, 4096 * 8, experts=64)
                    for e in plan:
                        e["ts"] += float(pk["ts"])
                    local.extend(plan)
                for e in linked:
                    if e.get("ph") != "X" or not start <= float(e.get("ts", 0)) <= end:
                        continue
                    task = str(e.get("args", {}).get("Task Type", ""))
                    name = e.get("name", "")
                    if name.startswith("P1/") or task:
                        lane = "framework CPU" if name.startswith("P1/") else f"NPU stream {e['tid']}"
                        local.append(
                            dict(
                                name=name,
                                cat=lane,
                                ph="X",
                                ts=float(e["ts"]),
                                dur=float(e["dur"]),
                                tid=lane,
                                args={"task_type": task},
                            )
                        )
                for e in local:
                    e.update(pid=f"{arm}/rank{rank}")
                    e["args"].update(arm=arm, rank=rank)
                arm_events.extend(local)
            zero = min(starts)
            for e in arm_events:
                e["ts"] -= zero
            merged.extend(arm_events)
        assert len({e["pid"] for e in merged}) == 24
        bf.write_trace(out / f"bf16_all_ranks_{phase}_trace.json", merged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    merge(args.root, args.out)
