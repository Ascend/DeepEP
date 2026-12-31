# Copyright (c) 2026, Lu Lu

"""Independent EP32 quota oracle for the bounded home-row experiment."""

import numpy as np


def allocation(counts, capacity, limit=256):
    """Return [logical expert, worker]. Rows stay on the owner after greedy splitting."""
    total = 4096 * 8
    counts = np.asarray(counts, dtype=np.int64)
    if counts.shape != (256,) or (counts < 0).any() or counts.sum() != total * 32:
        raise ValueError("Expected EP32 with 4096 tokens and eight routes per token")
    if capacity < total or not 0 <= limit <= 256:
        raise ValueError("Capacity or owner budget outside the EP32 experiment")
    rows = np.zeros((256, 32), dtype=np.int64)
    rows[np.arange(256), np.arange(256) // 8] = counts
    loads = rows.sum(0)
    if loads.max() <= capacity and loads.max() * 100 <= total * 115:
        return rows
    balance = loads - total
    moved = np.zeros((32, 32), dtype=np.int64)
    while balance.max() > 0:
        src, dst = int(balance.argmax()), int(balance.argmin())
        moved[src, dst] += -balance[dst]
        balance[src] += balance[dst]
        balance[dst] = 0
    for owner in range(32):
        pending = moved[owner]
        group = rows[owner * 8 : owner * 8 + 8]
        pieces = []
        while pending.max() > 0:
            dst = int(pending.argmax())
            expert = int(group[:, owner].argmax())
            n = int(min(pending[dst], group[expert, owner]))
            if n <= 0:
                raise ValueError("Unfilled destination quota")
            group[expert, dst] += n
            group[expert, owner] -= n
            pending[dst] -= n
            pieces.append((dst, expert, n))
        # Post-pass, deliberately independent of the device's deferred credit.
        left = min(limit, capacity - total)
        for dst, expert, n in pieces:
            if dst // 8 != owner // 8 and n <= left:
                assert group[expert, dst] == n
                group[expert, dst] = 0
                group[expert, owner] += n
                left -= n
    assert np.array_equal(rows.sum(1), counts)
    assert rows.min() >= 0 and rows.sum(0).max() <= min(capacity, total + limit)
    return rows


def check_random():
    rng = np.random.default_rng(20261212)
    for _ in range(256):
        counts = rng.multinomial(32 * 4096 * 8, rng.dirichlet(np.ones(256) * 0.8))
        base = allocation(counts, 32768)
        assert np.all(base.sum(0) == 32768)
        limit = int(rng.choice([0, 32, 256]))
        cap = int(rng.integers(32768, 34000))
        got = allocation(counts, cap, limit)
        if np.array_equal(base, got):
            continue
        owners, workers = np.nonzero(got < base)
        assert np.all(owners // 64 != workers // 8)
        assert np.all(got[owners, workers] == 0)
        assert np.all((got - base).clip(min=0).sum(0) <= min(cap - 32768, limit))


if __name__ == "__main__":
    check_random()
