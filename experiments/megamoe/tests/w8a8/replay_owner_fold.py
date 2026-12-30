"""Replay an archived EP32 critical-path export without extrapolating MFU.

Hold each pair's AIV0 completion fixed. Shift only the return gate and use
the measured non-owner fold median as the first AIV1 half. This estimates
how often a busy sibling would need the fallback, not how long SUM will take
after rescheduling, or how much the gate will move.
"""

import argparse
import csv
from pathlib import Path
from statistics import median


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def replay(directory):
    ranks = read(directory / "new_rank.csv")
    lanes = read(directory / "owner_waits.csv")
    owners = {r["rank"]: r for r in ranks if r["owner"]}
    pairs = {(r["rank"], r["group"]): r for r in lanes if r["owner"]}
    assert len(ranks) == 32 and len(lanes) == 32 * 32
    assert set(pairs) == {(rank, g) for rank in owners for g in range(32)}
    half = median(r["unp"] for r in ranks if not r["owner"])
    print(f"{len(owners)} owners, {len(pairs)} pairs, first fold proxy {half:.3f} us")
    print(f"Median exposed dP on latest senders {median(r['ret_dp_visible'] for r in owners.values()):.3f} us")
    for shift in (0, 100, 200, 300, 400, 450):
        ready = delayed = 0
        busy = []
        for (rank, _), lane in pairs.items():
            lag = lane["final_arrival"] - (owners[rank]["gate"] - shift)
            if lag <= 0:
                ready += 1
            elif lag <= half:
                delayed += 1
            else:
                busy.append(int(rank))
        assert ready + delayed + len(busy) == len(pairs)
        print(
            f"gate -{shift} us, ready {ready}, late within first half {delayed}, "
            f"fallback {len(busy)}, affected ranks {sorted(set(busy))}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("critical_path", type=Path)
    replay(parser.parse_args().critical_path)
