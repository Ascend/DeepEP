# Copyright (c) 2026, Lu Lu

"""Pure NumPy planning contract for fixed-owner MegaMoE load balancing.

The contract follows FlexBal's fixed-owner ``copies/quota/physical_ids``
representation. This small reference policy is not its calibrated step-time
planner: it greedily moves rows from busy owners to less busy ranks, preferring
whole compute tiles. Runtime epochs, parameters, streams and storage leases do
not belong to a plan.

``source_quota[s, e, d]`` is the number of source ``s`` routes for logical expert
``e`` assigned to destination ``d``. A physical ID is ``d * (L + S) + slot``.
Slots ``[0, L)`` always name that rank's original experts; ``[L, L + S)`` name
the experts in ``copies[d]``. Every original route is retained exactly once.
"""

from dataclasses import dataclass
import hashlib
import math
import operator

import numpy as np


_I32_MAX = np.iinfo(np.int32).max


def _integer(value, name, minimum=0, maximum=_I32_MAX):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error
    if not minimum <= result <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return result


def _array(value, name, minimum=0):
    value = np.asarray(value)
    if value.size and value.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integers")
    if value.size and (np.any(value < minimum) or np.any(value > _I32_MAX)):
        raise ValueError(f"{name} is outside the int32 range or contains negative counts")
    return np.array(value, dtype=np.int64, order="C", copy=True)


def _readonly(value):
    # Unlike merely clearing WRITEABLE, bytes-backed storage cannot be made
    # writable again. The caller cannot mutate the plan through an input alias.
    value = np.asarray(value, dtype="<i4", order="C")
    return np.frombuffer(value.tobytes(), dtype="<i4").reshape(value.shape)


def _counts(source_counts, home_experts):
    home = _integer(home_experts, "home_experts", 1)
    source = _array(source_counts, "source_counts")
    if source.ndim != 2 or source.shape[0] < 1 or source.shape[1] != source.shape[0] * home:
        raise ValueError("source_counts must have shape [EP, EP * home_experts]")
    if source.shape[1] > _I32_MAX or np.any(source.sum(axis=1) > _I32_MAX):
        raise ValueError("source route counts exceed int32 indexing")
    return source, home


@dataclass(frozen=True, eq=False)
class FixedOwnerPlan:
    """Validated, immutable execution metadata; use the factory functions.

    ``contributors[e]`` contains ``(rank, physical_slot)`` pairs with positive
    execution counts, including the owner only when it executes some routes.
    An empty owner still owns the final parameter gradient and optimizer state.
    Unused replica slots are ``-1`` and never become gradient contributors.
    """

    home_experts: int
    replica_slots: int
    max_recv_tokens: int
    source_counts: np.ndarray
    copies: np.ndarray
    source_quota: np.ndarray
    execution_counts: np.ndarray
    contributors: tuple
    digest: str

    def __post_init__(self):
        # A frozen dataclass alone does not freeze arrays supplied to its
        # constructor or dataclasses.replace(). Own immutable bytes even on
        # those paths; validate() remains responsible for semantic agreement.
        for name, minimum in (("source_counts", 0), ("copies", -1), ("source_quota", 0), ("execution_counts", 0)):
            object.__setattr__(self, name, _readonly(_array(getattr(self, name), name, minimum)))
        for name, minimum, maximum in (
            ("home_experts", 1, _I32_MAX),
            ("replica_slots", 0, _copy_limit(self.world_size, self.home_experts)),
            ("max_recv_tokens", 1, _I32_MAX),
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum, maximum))
        contributors = []
        for entries in self.contributors:
            frozen_entries = []
            for pair in entries:
                if len(pair) != 2:
                    raise ValueError("contributors must contain (rank, physical_slot) pairs")
                frozen_entries.append(tuple(_integer(value, "contributor index") for value in pair))
            contributors.append(tuple(frozen_entries))
        object.__setattr__(self, "contributors", tuple(contributors))

    @property
    def world_size(self):
        return self.source_counts.shape[0]

    @property
    def num_experts(self):
        return self.source_counts.shape[1]

    @property
    def physical_slots(self):
        return self.home_experts + self.replica_slots

    @property
    def physical_to_logical(self):
        homes = np.arange(self.num_experts, dtype=np.int32).reshape(self.world_size, self.home_experts)
        return _readonly(np.concatenate((homes, self.copies), axis=1))

    @property
    def receive_counts(self):
        return _readonly(self.execution_counts.sum(axis=1, dtype=np.int64))

    @property
    def is_identity(self):
        return not bool(np.any(self.copies >= 0))

    def validate(self):
        """Recheck imported metadata, including its digest and derived fields."""
        other = plan_from_quota(
            self.source_counts,
            self.copies,
            self.source_quota,
            home_experts=self.home_experts,
            max_recv_tokens=self.max_recv_tokens,
        )
        if (
            self.replica_slots != other.replica_slots
            or self.digest != other.digest
            or self.contributors != other.contributors
            or not np.array_equal(self.execution_counts, other.execution_counts)
        ):
            raise ValueError("plan metadata does not match its quota contract")


def _copy_limit(ep, home):
    # Device snapshots for E256 use one possible guest slot per home.
    return home if ep in (2, 4) and home * ep == 256 else 32


def plan_from_quota(source_counts, copies, source_quota, *, home_experts, max_recv_tokens):
    """Validate and freeze an explicit placement and exact source quotas.

    The supplied replica slot order is preserved for replay. A declared replica
    must execute at least one route: an empty slot must use ``-1`` instead.
    This avoids waiting for a gradient producer which will never execute.
    """
    source, home = _counts(source_counts, home_experts)
    capacity = _integer(max_recv_tokens, "max_recv_tokens", 1)
    placement = _array(copies, "copies", -1)
    quota = _array(source_quota, "source_quota")
    ep, experts = source.shape
    if placement.ndim != 2 or placement.shape[0] != ep:
        raise ValueError("copies must have shape [EP, replica_slots]")
    slots = _integer(placement.shape[1], "replica_slots", 0, _copy_limit(ep, home))
    if ep * (home + slots) > _I32_MAX:
        raise ValueError("physical expert IDs exceed int32")
    if quota.shape != (ep, experts, ep):
        raise ValueError("source_quota must have shape [EP, experts, EP]")
    if not np.array_equal(quota.sum(axis=2), source):
        raise ValueError("source quota violates route conservation")
    destination = quota.sum(axis=0)
    received = destination.sum(axis=0)
    if np.any(received > capacity):
        raise ValueError("receive capacity exceeded; routes must not be truncated")

    execution = np.zeros((ep, home + slots), dtype=np.int64)
    contributors = [[] for _ in range(experts)]
    for rank in range(ep):
        row = placement[rank]
        active = row[row >= 0]
        if np.any(active >= experts) or len(set(active.tolist())) != len(active):
            raise ValueError("copies contain invalid or duplicate experts")
        if np.any(active // home == rank):
            raise ValueError("a replica cannot duplicate its fixed owner on the same rank")
        remote_slots = {int(expert): home + slot for slot, expert in enumerate(row) if expert >= 0}
        for expert in range(experts):
            rows = int(destination[expert, rank])
            if expert // home == rank:
                slot = expert % home
            else:
                if (rows > 0) != (expert in remote_slots):
                    raise ValueError("nonzero remote quota and declared replicas disagree")
                if not rows:
                    continue
                slot = remote_slots[expert]
            execution[rank, slot] = rows
            if rows:
                contributors[expert].append((rank, slot))

    frozen = tuple(_readonly(value) for value in (source, placement, quota, execution))
    digest = hashlib.sha256()
    digest.update(np.asarray([1, ep, experts, home, slots, capacity], dtype="<i8").tobytes())
    for value in frozen:
        digest.update(value.tobytes())
    return FixedOwnerPlan(
        home,
        slots,
        capacity,
        *frozen,
        tuple(tuple(values) for values in contributors),
        digest.hexdigest(),
    )


def identity_plan(source_counts, *, home_experts, replica_slots=0, max_recv_tokens):
    """Keep every route on its logical expert's owner, with optional free slots."""
    source, home = _counts(source_counts, home_experts)
    slots = _integer(replica_slots, "replica_slots", 0, 32)
    ep, experts = source.shape
    quota = np.zeros((ep, experts, ep), dtype=np.int64)
    for expert in range(experts):
        quota[:, expert, expert // home] = source[:, expert]
    return plan_from_quota(
        source,
        np.full((ep, slots), -1, dtype=np.int32),
        quota,
        home_experts=home,
        max_recv_tokens=max_recv_tokens,
    )


def _source_quota(source, destination):
    """Intersect source-major and destination-major expert ordinal intervals."""
    ep, experts = source.shape
    quota = np.zeros((ep, experts, ep), dtype=np.int64)
    for expert in range(experts):
        source_end = source[:, expert].cumsum()
        destination_end = destination[expert].cumsum()
        quota[:, expert, :] = np.maximum(
            0,
            np.minimum(source_end[:, None], destination_end[None, :])
            - np.maximum((source_end - source[:, expert])[:, None], (destination_end - destination[expert])[None, :]),
        )
    return quota


def _proportional_source_quota(source, destination):
    """Apportion destination rows among outstanding sources, breaking ties by rank."""
    source = np.asarray(source, dtype=np.int64)
    destination = np.asarray(destination, dtype=np.int64)
    ranks, experts = source.shape
    quota = np.zeros((ranks, experts, ranks), dtype=np.int64)
    for e in range(experts):
        remaining = source[:, e].copy()
        total = int(remaining.sum())
        for d in np.flatnonzero(destination[e]):
            demand = int(destination[e, d])
            if demand == total:
                quota[:, e, d] = remaining
                break
            take, residues = np.divmod(remaining * demand, total)
            extra = demand - int(take.sum())
            take[np.argsort(-residues, kind="stable")[:extra]] += 1
            quota[:, e, d] = take
            remaining -= take
            total -= demand
    return quota


def remap_physical_ids_fast(plan, source_rank, logical_ids):
    """Vectorized NumPy route materialization, bit-identical to remap_physical_ids."""
    if not isinstance(plan, FixedOwnerPlan):
        raise TypeError("expected FixedOwnerPlan")
    rank = _integer(source_rank, "source_rank", 0, plan.world_size - 1)
    ids = _array(logical_ids, "logical_ids")
    if ids.ndim != 2 or not 1 <= ids.shape[1] <= min(32, plan.num_experts):
        raise ValueError("logical_ids must have shape [tokens, TopK], with TopK in [1, min(32, E)]")
    if ids.size and np.any(ids >= plan.num_experts):
        raise ValueError("logical expert ID is out of range")
    flat = ids.ravel()
    n_experts = plan.num_experts
    actual = np.bincount(flat, minlength=n_experts)
    if not np.array_equal(actual, plan.source_counts[rank]):
        raise ValueError("local route histogram does not match the frozen plan")

    phys_map = np.full((n_experts, plan.world_size), -1, dtype=np.int32)
    p2l = plan.physical_to_logical
    for dst in range(plan.world_size):
        for slot in range(plan.physical_slots):
            ex = int(p2l[dst, slot])
            if ex >= 0:
                phys_map[ex, dst] = dst * plan.physical_slots + slot

    # Stable sort groups identical experts in exact token-major, TopK-major ordinal order.
    order = np.argsort(flat, kind="stable")
    result_sorted = np.empty(flat.shape, dtype=np.int32)
    ends = np.cumsum(actual, dtype=np.int64)
    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1]
    rank_quota = plan.source_quota[rank]
    for e in np.flatnonzero(actual):
        pos = int(starts[e])
        for dst in np.flatnonzero(rank_quota[e]):
            cnt = int(rank_quota[e, dst])
            result_sorted[pos : pos + cnt] = phys_map[e, dst]
            pos += cnt
    result = np.empty(flat.shape, dtype=np.int32)
    result[order] = result_sorted
    return result.reshape(ids.shape)


def _default_home_row_budget(ranks, home, target, capacity, max_home_rows=256):
    """Mirror MegaMoeBalance::HomeRowBudget for multi-node proportional planning."""
    if ranks <= 8 or (ranks % 8) != 0 or home <= 0 or home > 32 or capacity <= target or target < 2048:
        return 0
    return int(min(max_home_rows, capacity - target, target // 64))


def proportional_rank_plan(source_counts, *, home_experts, max_recv_tokens, home_row_budget=None):
    """CPU reference for online MoonEP placement and largest-remainder source quotas."""
    source, home = _counts(source_counts, home_experts)
    ranks, experts = source.shape
    loads = source.sum(axis=1)
    capacity = _integer(max_recv_tokens, "max_recv_tokens", 1)
    if not np.all(loads == loads[0]) or loads[0] > capacity or source.sum() > _I32_MAX:
        raise ValueError("online rank planning needs equal source totals within capacity and int32 indexing")
    target = int(loads[0])
    budget = (
        _default_home_row_budget(ranks, home, target, capacity)
        if home_row_budget is None
        else _integer(home_row_budget, "home_row_budget", 0, 256)
    )
    totals = source.sum(axis=0)
    allocation = np.zeros((experts, ranks), dtype=np.int64)
    allocation[np.arange(experts), np.arange(experts) // home] = totals
    surplus = totals.reshape(ranks, home).sum(axis=1) - target
    peak = int(surplus.max()) + target
    transfers = np.zeros((ranks, ranks), dtype=np.int64)
    if peak > capacity or peak * 100 > target * 115:
        while surplus.max() > 0:
            donor, receiver = int(surplus.argmax()), int(surplus.argmin())
            amount = -surplus[receiver]
            transfers[donor, receiver] = amount
            surplus[donor] -= amount
            surplus[receiver] = 0
        for owner, debt in enumerate(transfers):
            first = owner * home
            remaining = allocation[first : first + home, owner]
            retained = np.zeros(home, dtype=np.int64)
            left = budget
            while debt.max() > 0:
                dest, local = int(debt.argmax()), int(remaining.argmax())
                moved = int(min(debt[dest], remaining[local]))
                if moved <= 0:
                    raise ValueError("infeasible MoonEP transfer")
                if left > 0 and moved <= left and (owner // 8 != dest // 8):
                    retained[local] += moved
                    left -= moved
                else:
                    allocation[first + local, dest] += moved
                remaining[local] -= moved
                debt[dest] -= moved
            if left < budget:
                remaining += retained
    copies = np.full((ranks, home), -1, dtype=np.int32)
    for dest in range(ranks):
        remote = [e for e in range(experts) if e // home != dest and allocation[e, dest]]
        if len(remote) > home:
            raise ValueError("MoonEP placement exceeds the replica slot budget")
        copies[dest, : len(remote)] = sorted(remote, key=lambda e: (allocation[e, dest], e), reverse=True)
    return plan_from_quota(
        source, copies, _proportional_source_quota(source, allocation), home_experts=home, max_recv_tokens=capacity
    )


def plan_expert_balance(
    source_counts,
    *,
    home_experts,
    replica_slots,
    max_recv_tokens,
    tile_rows=256,
    min_transfer_rows=256,
    min_gain_rows=0,
):
    """Build a deterministic greedy row plan, subject to a hard receive limit.

    Busy owners donate their largest remaining experts to the least loaded
    eligible ranks. Whole ``tile_rows`` transfers are preferred; exact tails
    can complete an existing replica. A new replica receives at least
    ``min_transfer_rows``. Ties use rank/expert IDs, and final replica slots use
    ascending logical IDs. This heuristic does not claim optimal placement.

    If identity fits, adoption requires both a positive peak receive-count
    improvement of at least ``min_gain_rows`` and a strictly lower peak tile
    load. Each rank's tile load sums ``ceil(expert_rows / tile_rows)`` across
    its physical experts. This proxy rejects extra tail fragmentation; it does
    not predict end-to-end execution time, weight traffic, or overlap.

    Otherwise capacity repair takes priority over both gain thresholds.
    Unreachable capacity raises ``ValueError`` instead of returning a truncated
    or invalid plan. The caller can increase capacity or replica budget and
    retry explicitly.
    """
    source, home = _counts(source_counts, home_experts)
    slots = _integer(replica_slots, "replica_slots", 0, 32)
    capacity = _integer(max_recv_tokens, "max_recv_tokens", 1)
    tile = _integer(tile_rows, "tile_rows", 1)
    minimum = _integer(min_transfer_rows, "min_transfer_rows", 1)
    gain = _integer(min_gain_rows, "min_gain_rows")
    ep, experts = source.shape
    totals = source.sum(axis=0)
    destination = np.zeros((experts, ep), dtype=np.int64)
    for expert in range(experts):
        destination[expert, expert // home] = totals[expert]
    load = destination.sum(axis=0)
    initial_peak = int(load.max())
    initial_peak_tiles = int(((destination + tile - 1) // tile).sum(axis=0).max())
    total = int(load.sum())
    if total > ep * capacity:
        raise ValueError("receive capacity is smaller than the global route count")
    replicas = [set() for _ in range(ep)]

    def move_towards(target):
        for owner in sorted(range(ep), key=lambda rank: (-int(load[rank]), rank)):
            while load[owner] > target:
                moved = False
                expert_order = sorted(
                    range(owner * home, (owner + 1) * home),
                    key=lambda expert: (-int(destination[expert, owner]), expert),
                )
                for expert in expert_order:
                    available = int(destination[expert, owner])
                    if not available:
                        continue
                    for rank in sorted(range(ep), key=lambda r: (int(load[r]), r)):
                        if rank == owner or load[rank] >= target:
                            continue
                        existing = expert in replicas[rank]
                        if not existing and len(replicas[rank]) >= slots:
                            continue
                        needed = max(int(load[owner] - target), 1 if existing else minimum)
                        take = min(needed, available, int(target - load[rank]))
                        if take <= 0 or (not existing and take < minimum):
                            continue
                        rounded = take // tile * tile
                        if rounded >= (1 if existing else minimum):
                            take = rounded
                        destination[expert, owner] -= take
                        destination[expert, rank] += take
                        load[owner] -= take
                        load[rank] += take
                        replicas[rank].add(expert)
                        moved = True
                        break
                    if moved:
                        break
                if not moved:
                    break

    move_towards((total + ep - 1) // ep)
    if int(load.max()) > capacity:
        move_towards(capacity)
    if int(load.max()) > capacity:
        raise ValueError("greedy placement cannot meet receive capacity with this replica/minimum-row budget")
    improvement = initial_peak - int(load.max())
    peak_tiles = int(((destination + tile - 1) // tile).sum(axis=0).max())
    if initial_peak <= capacity and (improvement <= 0 or improvement < gain or peak_tiles >= initial_peak_tiles):
        return identity_plan(source, home_experts=home, replica_slots=slots, max_recv_tokens=capacity)
    copies = np.full((ep, slots), -1, dtype=np.int32)
    for rank, values in enumerate(replicas):
        ordered = sorted(values)
        copies[rank, : len(ordered)] = ordered
    return plan_from_quota(
        source, copies, _source_quota(source, destination), home_experts=home, max_recv_tokens=capacity
    )


def remap_physical_ids(plan, source_rank, logical_ids):
    """CPU oracle for local stable-ordinal route materialization.

    Route order is token-major then TopK slot. Input counts must match exactly
    the source histogram used to build the plan. Repeated experts within one
    token are rejected, matching the new MegaMoE public input contract.
    """
    if not isinstance(plan, FixedOwnerPlan):
        raise TypeError("expected FixedOwnerPlan")
    rank = _integer(source_rank, "source_rank", 0, plan.world_size - 1)
    ids = _array(logical_ids, "logical_ids")
    if ids.ndim != 2 or not 1 <= ids.shape[1] <= min(32, plan.num_experts):
        raise ValueError("logical_ids must have shape [tokens, TopK], with TopK in [1, min(32, E)]")
    if ids.size and np.any(ids >= plan.num_experts):
        raise ValueError("logical expert ID is out of range")
    ordered = np.sort(ids, axis=1)
    if np.any(ordered[:, 1:] == ordered[:, :-1]):
        raise ValueError("repeated logical experts within one token are unsupported")
    actual = np.bincount(ids.ravel(), minlength=plan.num_experts)
    if not np.array_equal(actual, plan.source_counts[rank]):
        raise ValueError("local route histogram does not match the frozen plan")
    ends = plan.source_quota[rank].cumsum(axis=1, dtype=np.int64)
    ordinals = np.zeros(plan.num_experts, dtype=np.int64)
    slot_for = {}
    for destination, row in enumerate(plan.physical_to_logical):
        for slot, expert in enumerate(row):
            if expert >= 0:
                slot_for[destination, int(expert)] = slot
    result = np.empty(ids.shape, dtype=np.int32)
    for index, expert in enumerate(ids.ravel()):
        expert = int(expert)
        destination = int(np.searchsorted(ends[expert], ordinals[expert], side="right"))
        ordinals[expert] += 1
        result.ravel()[index] = destination * plan.physical_slots + slot_for[destination, expert]
    return result
