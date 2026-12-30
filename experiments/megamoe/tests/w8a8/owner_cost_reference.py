"""Reference for the opt-in device owner-cost planner, in logical-expert x rank order."""

import numpy as np


def score(a):
    e, d = np.nonzero(a)
    home = e // 8
    remote = home != d
    return (
        int(np.bincount(home[remote], minlength=32).max()),
        int(np.count_nonzero(home // 8 != d // 8)),
        int(remote.sum()),
        int(((-a.astype(np.int64)) % 256).sum()),
    )


def _trial(counts, lo, hi, limit, seed):
    load = [sum(counts[i : i + 8]) - 32768 for i in range(0, 256, 8)]
    avail = counts.copy()
    dest = [0] * 256
    sent, recv = [0] * 32, [0] * 32
    moves = []
    for step in range(min(32, limit) + 1):
        if all(lo <= v <= hi for v in load):
            out = np.zeros((256, 32), dtype=np.int64)
            out[np.arange(256), np.arange(256) // 8] = avail
            for e, d, n in moves:
                out[e, d] = n
            return out
        if step >= limit or step == 32:
            break
        best = None
        for o, x in enumerate(load):
            if x <= 0 or sent[o] >= 2 + (seed >= 16):
                continue
            es = range(o * 8, o * 8 + 8)
            largest = max(avail[e] for e in es)
            for d, y in enumerate(load):
                if (x <= hi and y >= lo) or y >= 0 or recv[d] >= 8:
                    continue
                n = min(largest, x - lo, hi - y, (x - y) // 2 if 2 * lo <= x + y <= 2 * hi else min(x, -y))
                if n <= 0:
                    continue
                du, dv = x - n <= hi, y + n >= lo
                if (
                    not du
                    and sent[o] == int(seed >= 16)
                    and x - n - hi > max(hi - load[j] for j in range(32) if j != d)
                ):
                    continue
                if (not du and sent[o] + 1 >= 2 + (seed >= 16)) or (not dv and recv[d] == 7):
                    continue
                jitter = (((seed * 32 + o) * 32 + d) * 65537 + n) & 0xFFFFFFFF
                jitter = ((jitter ^ (jitter >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
                jitter = ((jitter ^ (jitter >> 15)) * 0x846CA68B) & 0xFFFFFFFF
                jitter = (jitter ^ (jitter >> 16)) & 1023
                priority = (
                    2600 * (int(du and x > hi) + int(dv and y < lo))
                    + 3600 * n // 32768
                    + (seed % 4) * 650 * (o // 8 == d // 8)
                    + (seed // 4 % 4 + 1) * min(1000, max(0, x - hi) * 1000 // 22938)
                    + (jitter if seed % 4 else 0)
                )
                if best is not None and priority <= best[0]:
                    continue
                e = min(
                    (i for i in es if avail[i] >= n and not dest[i] & (1 << d)), key=avail.__getitem__, default=None
                )
                if e is not None:
                    best = priority, e, d, n
        if best is None:
            break
        _, e, d, n = best
        o = e // 8
        load[o] -= n
        load[d] += n
        sent[o] += 1
        recv[d] += 1
        dest[e] |= 1 << d
        avail[e] -= n
        moves.append((e, d, n))


def owner_cost(allocation_cpu):
    a = np.asarray(allocation_cpu)
    if a.shape != (256, 32) or a.dtype.kind not in "iu" or np.any(a < 0):
        raise ValueError("expected a nonnegative E256 x EP32 allocation")
    totals = a.astype(np.int64).sum(axis=0)
    if totals.sum() != 32768 * 32 or totals.min() < 32512 or totals.max() > 33024:
        return a.copy()
    best, cost = a, score(a)
    if not cost[0]:
        return a.copy()
    counts = a.astype(np.int64).sum(axis=1)
    for seed in range(32):
        b = _trial(counts.tolist(), int(totals.min()) - 32768, int(totals.max()) - 32768, score(a)[2], seed)
        if b is None:
            continue
        slots = ((b > 0) & (np.arange(256)[:, None] // 8 != np.arange(32))).sum(0)
        if (
            np.any(b < 0)
            or not np.array_equal(b.sum(1), counts)
            or slots.max() > 8
            or b.sum(0).max() > totals.max()
            or b.sum(0).min() < totals.min()
        ):
            continue
        obj = score(b)
        if obj < cost:
            best, cost = b, obj
    return best.astype(a.dtype, copy=True)


def cases():
    ids = np.arange(256)
    balanced = np.zeros((256, 32), dtype=np.int64)
    balanced[ids, ids // 8] = 4096
    yield "balanced", balanced
    split = balanced.copy()
    split[0, 0] = 0
    split[1, 0] += 4096
    for d, rows in enumerate((1, 255, 257, 1023, 1537, 49), 1):
        split[1, d] += rows
        split[1, 0] -= rows
        split[d * 8, d] -= rows
        split[d * 8, 0] += rows
    yield "empty-multi-tail", split
    hot = balanced.copy()
    for rank in range(1, 17):
        n = 2396
        hot[rank * 8, rank] -= n
        hot[rank % 8, rank] += n
    yield "single-2.17x", hot
    for rng_seed in range(6):
        a = balanced.copy()
        rng = np.random.default_rng(rng_seed)
        for rank in range(16):
            target = int(rng.integers(16, 32))
            e = rank * 8 + int(rng.integers(0, 8))
            rows = int(rng.integers(128, 3850))
            a[e, rank] -= rows
            a[target * 8 + rank % 8, rank] += rows
        yield "random-" + str(rng_seed), a
