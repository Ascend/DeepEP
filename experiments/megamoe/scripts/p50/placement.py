"""Independent EP32 MoonEP placement from logical routes, before source apportionment."""

from typing import NamedTuple

import numpy as np


class Placement(NamedTuple):
    allocation: np.ndarray  # [logical expert, destination rank]
    copies: np.ndarray  # [rank, guest slot], -1 for unused slots
    execution_counts: np.ndarray  # [rank, physical slot], home slots first
    receive_counts: np.ndarray  # [rank]


def expected_placement(routes, hidden, ffn, capacity):
    """Model the proportional device planner for the two frozen training geometries."""
    if (hidden, ffn) not in ((3584, 1792), (7168, 2560)):
        raise ValueError("Unknown EP32 model geometry")
    if (
        routes.shape != (32, 4096, 8)
        or not np.issubdtype(routes.dtype, np.integer)
        or routes.min() < 0
        or routes.max() >= 256
    ):
        raise ValueError("Invalid EP32 expert IDs")
    totals = np.bincount(routes.ravel().astype(np.int64, copy=False), minlength=256)
    rows = 4096 * 8
    if capacity < rows:
        raise ValueError("Receive capacity below mean load")
    # Mirror MegaMoeBalance::HomeRowBudget in moonep_small_replicas.hpp (world=32, home=8, avg=32768).
    budget = min(256, capacity - rows, rows // 64)
    home = np.arange(256) // 8
    allocation = np.zeros((256, 32), dtype=np.int64)
    allocation[np.arange(256), home] = totals
    loads = allocation.sum(axis=0)
    if loads.max() > capacity or loads.max() * 100 > rows * 115:
        # MoonEP fills the entire largest deficit in each step. A donor
        # can itself become the next recipient. argmax ties use the lower ID.
        balance = loads - rows
        transfers = np.zeros((32, 32), dtype=np.int64)
        while balance.max() > 0:
            owner, target = balance.argmax(), balance.argmin()
            transfers[owner, target] = -balance[target]
            balance[owner] += balance[target]
            balance[target] = 0

        for owner, quota in enumerate(transfers):
            remaining = totals[8 * owner : 8 * (owner + 1)].copy()
            left = budget
            while quota.max() > 0:
                target, local = quota.argmax(), remaining.argmax()
                take = min(quota[target], remaining[local])
                if take <= 0:
                    raise ValueError("Owner quota exceeds available rows")
                # Retained fragments still consume the original greedy quota.
                # Never donate them twice or retain part of a larger transfer.
                if target // 8 != owner // 8 and take <= left:
                    left -= take
                else:
                    expert = 8 * owner + local
                    allocation[expert, owner] -= take
                    allocation[expert, target] += take
                quota[target] -= take
                remaining[local] -= take

    received = allocation.sum(axis=0)
    if received.max() > capacity or not np.array_equal(allocation.sum(axis=1), totals):
        raise ValueError("Invalid EP32 allocation")
    copies = np.full((32, 8), -1, dtype=np.int32)
    counts = np.zeros((32, 16), dtype=np.int64)
    for rank, column in enumerate(allocation.T):
        counts[rank, :8] = column[home == rank]
        guests = np.flatnonzero((home != rank) & (column > 0))
        if guests.size > 8:
            raise ValueError("Insufficient EP32 replica slots")
        # SelectPrefetchExpertsSimt breaks equal row-count ties by higher ID.
        ordered = guests[np.lexsort((-guests, -column[guests]))]
        copies[rank, : ordered.size] = ordered
        counts[rank, 8 : 8 + ordered.size] = column[ordered]
    return Placement(allocation, copies, counts, received)
