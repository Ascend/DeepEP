"""Audit an EP32 work-only trace and optionally its local MindStudio Insight import."""

import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3

from render import EP, LANES, compact, trace_events


def expected_tracks():
    return {
        (rank, core + 1): f"group_{core // 3:02} " + ("AIC", "AIV0", "AIV1")[core % 3]
        for rank in range(EP)
        for core in range(LANES)
    }


def read_trace(path, rank=None):
    names, ends, counts = {}, {}, Counter()
    selected = []
    for event in trace_events(path):
        key = event["pid"], event["tid"]
        if key[0] == rank:
            selected.append(event)
        if event["ph"] == "M":
            if event["name"] == "thread_name":
                if key in names:
                    raise ValueError(f"Duplicate track {key}")
                names[key] = event["args"]["name"]
            continue
        args = event["args"]
        start, duration = round(event["ts"] * 1000), round(event["dur"] * 1000)
        if (
            event["ph"] != "X"
            or event["name"] == "KERNEL_TIMING"
            or event["name"].endswith("WAIT")
            or event["cat"] in ("planner", "wait")
            or key != (args["rank"], args["core_id"] + 1)
            or duration <= 0
            or start < ends.get(key, 0)
        ):
            raise ValueError(f"Invalid work-only slice {key} at {start} ns")
        ends[key] = start + duration
        counts[key] += 1
    if names != expected_tracks() or counts.keys() != names.keys():
        raise ValueError(f"Expected {EP * LANES} named, populated tracks, got {len(names)} names, {len(counts)} active")
    return counts, selected


def check_cache(path, counts):
    names = expected_tracks()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT t.pid, t.tid, t.thread_name, count(s.id), max(s.depth)
            FROM thread t LEFT JOIN slice s ON t.track_id = s.track_id GROUP BY t.track_id
        """).fetchall()
        total = db.execute("SELECT count(*) FROM slice").fetchone()[0]
    found = {(int(pid), int(tid)): (label, n, depth) for pid, tid, label, n, depth in rows}
    bad = [key for key, label in names.items() if found.get(key) != (label, counts[key], 0)]
    if bad or len(rows) != len(names) or total != counts.total():
        raise ValueError(
            f"Incomplete or mismatched import: {len(rows)}/{len(names)} tracks, "
            f"{total}/{counts.total()} slices, {len(bad)} missing or mismatched tracks"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--db", type=Path, help="Read-only MindStudio Insight cache to compare")
    parser.add_argument("--rank", type=int, choices=range(EP), help="Write one rank next to the trace")
    args = parser.parse_args()
    counts, events = read_trace(args.trace, args.rank)
    print(f"JSON OK: {EP} ranks, {LANES // 3} groups/rank, {len(counts)} tracks, {counts.total()} slices")
    if args.rank is not None:
        name = args.trace.name.removesuffix(".gz").removesuffix(".json")
        dst = args.trace.with_name(f"{name}-R{args.rank:02}.json")
        with dst.open("x", encoding="utf8") as output:
            output.write(compact(dict(displayTimeUnit="ns", traceEvents=events)))
        print(dst)
    if args.db:
        check_cache(args.db, counts)
        print("MindStudio OK: matching names, per-track counts and depth 0")


if __name__ == "__main__":
    main()
