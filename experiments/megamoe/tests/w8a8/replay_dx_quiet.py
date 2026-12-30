"""Replay EP32 dX peer windows from a compressed per-rank Timer export.

Keep the old per-lane order of M256 groups, X requests and page boundaries.
The rotated scenario changes the X peer only (no re-timing). No latency,
bandwidth or speedup estimate is inferred from transaction counts.
"""

import argparse
from collections import Counter
from itertools import groupby
import json
import lzma
from pathlib import Path

import numpy as np


def decode(path, rank, counts):
    header, raw = lzma.decompress(path.read_bytes()).split(b"\n", 1)
    keys, n = json.loads(header)
    data = np.frombuffer(raw, dtype=np.uint8).reshape(45 * 8, n).T.copy().view("<i8")
    events = [[] for _ in range(32)]
    dest = [[None] * count for count in counts]
    observed = Counter()
    for index, (name, _, fields) in enumerate(keys):
        if not name.startswith("AIV_BW_"):
            continue
        name = name[7:]
        if not (
            name.startswith("DX_QUIET_")
            or name in ("COMBINE_PUT", "COMBINE_LOCAL", "REDISPATCH_X_SUBMIT", "REDISPATCH_X", "DP_EARLY_PAGE")
        ):
            continue
        cols = [key for key, value in fields if value is None]
        which = [
            1 + cols.index(key)
            for key in ("core_id", "start_cycle", "expert_id", "row_start", "row_count", "peer_rank")
        ]
        rows = data[(data[:, 0] == index) & (data[:, which[0]] % 3 == 2)]
        if name.startswith("DX_QUIET_"):
            observed[name.split("_")[2].lower()] += len(rows)
            # A long continuation may alternate additional untagged GETs
            # with dX inside one REDISPATCH_X scope. Keep observed conflicts.
            if name == "DX_QUIET_REPLAY_WAIT":
                for core, ts, _, _, _, peer in rows[:, which].tolist():
                    assert peer == core // 3
                    events[core // 3].append((ts, "REDISPATCH_NESTED", 0, 0))
            continue
        for core, ts, e, first, size, peer in rows[:, which].tolist():
            if name.startswith("COMBINE_"):
                assert 0 <= peer < 32 and (peer == rank) == (name == "COMBINE_LOCAL")
                assert first + size <= counts[e] and dest[e][first : first + size] == [None] * size
                dest[e][first : first + size] = [peer] * size
                if peer != rank:
                    observed["spans"] += 1
                    observed["remote"] += size
            events[core // 3].append((ts, name, e, first // 256))
    assert all(None not in peers for peers in dest)
    return [sorted(lane) for lane in events], dest, observed


def replay(rank, events, dest, width, rotate):
    stats = Counter()
    payload = []
    start = 0
    base = {}
    for e in [*range(8, 16), *range(8)]:
        base[e] = start
        start += len(dest[e]) // 256
    for w, lane in enumerate(events):
        seen = set()
        live = [None] * 4
        victim = sent = 0
        for _, name, e, tile in lane:
            if name.startswith("REDISPATCH"):
                source = w ^ (4 if rotate else 0)
                for i, entry in enumerate(live):
                    if entry and entry[0] == source:
                        stats["replay"] += 1
                        live[i] = None
                continue
            if name == "DP_EARLY_PAGE":
                stats["page"] += sum(x is not None for x in live)
                live = [None] * 4
                continue
            if (e, tile) in seen:
                continue
            seen.add((e, tile))
            first = tile * 256
            extent = min(256, len(dest[e]) - first)
            team = 256 // width if extent == 256 else 32
            if (base[e] + tile) % (32 // team) != w // team:
                continue
            i = w % team
            q, r = divmod(extent, team)
            lo = first + i * q + min(i, r)
            hi = lo + q + int(i < r)
            sent += hi - lo
            for peer, group in groupby(dest[e][lo:hi]):
                if peer == rank:
                    continue
                count = len(list(group))
                assert 0 < count <= 32
                stats["spans"] += 1
                stats["remote"] += count
                stats["submits"] += (count + 7) // 8
                slot = next((s for s, x in enumerate(live) if x and x[0] == peer), None)
                if slot is None:
                    if None in live:
                        slot = live.index(None)
                    else:
                        slot = victim
                        victim = (victim + 1) % 4
                        stats["evict"] += 1
                        live[slot] = None
                total = count + (live[slot][1] if live[slot] else 0)
                if total > 32:
                    stats["capacity"] += 1
                    total = count
                live[slot] = peer, total
                assert sum(x[1] for x in live if x) <= 128
        stats["tail"] += sum(x is not None for x in live)
        payload.append(sent)
    assert sum(payload) == sum(map(len, dest))
    return stats, max(payload) - min(payload)


def main(directory):
    meta = json.loads((directory / "placement.json").read_text())
    print(meta["digest"])
    results = {(width, rotate): Counter() for width in (8, 16, 32) for rotate in (False, True)}
    imbalance = Counter()
    for rank, counts in enumerate(meta["counts"]):
        events, dest, actual = decode(directory / f"backward{rank}.xz", rank, counts)
        for case in results:
            stats, spread = replay(rank, events, dest, *case)
            if case == (8, False):
                assert stats == actual + Counter(submits=actual["spans"]), (rank, stats, actual)
            assert stats["remote"] == actual["remote"]
            results[case] += stats
            imbalance[case] = max(imbalance[case], spread)
    for case, stats in results.items():
        quiet = sum(stats[k] for k in ("replay", "page", "capacity", "evict", "tail"))
        print(case, "quiet", quiet, "max lane row spread", imbalance[case], dict(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    main(parser.parse_args().replay)
