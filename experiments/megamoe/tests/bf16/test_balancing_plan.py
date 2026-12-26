# Copyright (c) 2026, Wanhao Zhang

"""CPU-only fixed-owner planner tests; neither Torch nor an NPU is imported."""

from dataclasses import FrozenInstanceError, replace
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np


_SOURCE = (Path(__file__).resolve().parents[2] / "python" / "deep_ep_experimental"
           / "megamoe" / "balancing_plan.py")
_SPEC = importlib.util.spec_from_file_location("megamoe_balancing_plan_reference", _SOURCE)
planner = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = planner
_SPEC.loader.exec_module(planner)


class _PlanAssertions:
    def assert_conserved(self, plan):
        plan.validate()
        np.testing.assert_array_equal(plan.source_quota.sum(axis=2), plan.source_counts)
        self.assertEqual(int(plan.execution_counts.sum()), int(plan.source_counts.sum()))
        self.assertLessEqual(int(plan.receive_counts.max()), plan.max_recv_tokens)
        mapping = plan.physical_to_logical
        for expert, contributors in enumerate(plan.contributors):
            expected = tuple((rank, slot) for rank in range(plan.world_size)
                             for slot in range(plan.physical_slots)
                             if mapping[rank, slot] == expert and plan.execution_counts[rank, slot] > 0)
            self.assertEqual(contributors, expected)


class BalancingPlanContract(_PlanAssertions, unittest.TestCase):
    def test_proportional_quota(self):
        rng = np.random.default_rng(20260825)
        for rows in (0, 1, 13, 4096, 1000000000):
            source = rng.multinomial(rows, [0, .1, .2, 0, .4, .1, .1, .1], size=5).T
            dest = rng.multinomial(rows, [0, .15, .2, .05, .3, .1, .1, .1], size=5)
            quota = planner._proportional_source_quota(source, dest)
            np.testing.assert_array_equal(quota.sum(axis=2), source)
            np.testing.assert_array_equal(quota.sum(axis=0), dest)
            self.assertTrue((quota >= 0).all())
            if rows:
                ideal = source.T[:, :, None] * dest[:, None, :] / rows
                self.assertLessEqual(abs(quota.transpose(1, 0, 2) - ideal).max(), 2)
        source = np.full((8, 1), 4096)
        dest = np.full((1, 8), 4096)
        np.testing.assert_array_equal(planner._proportional_source_quota(source, dest),
                                      np.full((8, 1, 8), 512))

    def test_wide_device_snapshot_reaches_physical_slot_511(self):
        for ep in (2, 4):
            home = 256 // ep
            source = np.ones((ep, 256), dtype=np.int32)
            quota = np.zeros((ep, 256, ep), dtype=np.int32)
            copies = np.arange(256, dtype=np.int32).reshape(ep, home)
            copies = np.roll(copies, 1, axis=0)
            for dest in range(ep):
                quota[:, copies[dest], dest] = 1
            plan = planner.plan_from_quota(source, copies, quota, home_experts=home, max_recv_tokens=256)
            self.assert_conserved(plan)
            self.assertEqual(plan.physical_slots * ep - 1, 511)
            self.assertEqual(plan.physical_to_logical.flat[511], copies[-1, -1])
            self.assertEqual(plan.execution_counts.flat[511], ep)

    def test_identity_has_fixed_homes_and_free_replica_slots(self):
        source = np.array([[3, 4, 0, 1], [1, 0, 2, 5]], dtype=np.int32)
        plan = planner.identity_plan(source, home_experts=2, replica_slots=2, max_recv_tokens=8)
        self.assertTrue(plan.is_identity)
        self.assertEqual((plan.world_size, plan.num_experts, plan.physical_slots), (2, 4, 4))
        np.testing.assert_array_equal(plan.physical_to_logical, [[0, 1, -1, -1], [2, 3, -1, -1]])
        np.testing.assert_array_equal(plan.execution_counts, [[4, 4, 0, 0], [2, 6, 0, 0]])
        self.assert_conserved(plan)

    def test_explicit_zero_slot_placement_accepts_empty_lists(self):
        quota = np.zeros((2, 2, 2), dtype=np.int32)
        quota[0, 0, 0], quota[1, 1, 1] = 3, 2
        plan = planner.plan_from_quota([[3, 0], [0, 2]], [[], []], quota,
                                       home_experts=1, max_recv_tokens=3)
        self.assertEqual(plan.copies.shape, (2, 0))
        self.assertTrue(plan.is_identity)
        self.assert_conserved(plan)

    def test_empty_owner_is_not_a_gradient_contributor(self):
        source = np.array([[3, 0], [2, 0]], dtype=np.int32)
        quota = np.zeros((2, 2, 2), dtype=np.int32)
        quota[:, 0, 1] = [3, 2]
        plan = planner.plan_from_quota(source, [[-1], [0]], quota,
                                       home_experts=1, max_recv_tokens=5)
        self.assertEqual(plan.contributors, (((1, 1),), ()))
        np.testing.assert_array_equal(plan.execution_counts, [[0, 0], [0, 5]])
        np.testing.assert_array_equal(planner.remap_physical_ids(plan, 0, [[0], [0], [0]]), [[3], [3], [3]])
        self.assert_conserved(plan)

    def test_stable_source_ordinal_crosses_tail_boundaries_exactly(self):
        source = np.array([[3, 0, 0], [4, 0, 0], [5, 0, 0]], dtype=np.int32)
        quota = np.zeros((3, 3, 3), dtype=np.int32)
        quota[:, 0] = [[3, 0, 0], [1, 3, 0], [0, 2, 3]]
        plan = planner.plan_from_quota(source, [[-1], [0], [0]], quota,
                                       home_experts=1, max_recv_tokens=5)
        np.testing.assert_array_equal(planner.remap_physical_ids(plan, 1, [[0]] * 4).ravel(), [0, 3, 3, 3])
        np.testing.assert_array_equal(planner.remap_physical_ids(plan, 2, [[0]] * 5).ravel(), [3, 3, 5, 5, 5])
        self.assert_conserved(plan)

    def test_replica_slot_order_is_preserved_for_replay(self):
        source = np.array([[3, 5, 0, 0], [0, 0, 0, 0]], dtype=np.int32)
        quota = np.zeros((2, 4, 2), dtype=np.int32)
        quota[0, 0, 1], quota[0, 1, 1] = 3, 5
        plan = planner.plan_from_quota(source, [[-1, -1], [1, 0]], quota,
                                       home_experts=2, max_recv_tokens=8)
        self.assertEqual(plan.contributors[0], ((1, 3),))
        self.assertEqual(plan.contributors[1], ((1, 2),))
        physical = planner.remap_physical_ids(plan, 0, [[1], [0], [1], [0], [1], [0], [1], [1]])
        np.testing.assert_array_equal(physical.ravel(), [6, 7, 6, 7, 6, 7, 6, 6])
        reordered = planner.plan_from_quota(source, [[-1, -1], [0, 1]], quota,
                                            home_experts=2, max_recv_tokens=8)
        self.assertNotEqual(plan.digest, reordered.digest)

    def test_plan_arrays_are_immutable_and_do_not_alias_inputs(self):
        source = np.array([[7, 0], [0, 1]], dtype=np.int32)
        plan = planner.identity_plan(source, home_experts=1, replica_slots=1, max_recv_tokens=8)
        original_digest = plan.digest
        source[:] = 0
        self.assertEqual(int(plan.source_counts.sum()), 8)
        for array in (plan.source_counts, plan.copies, plan.source_quota,
                      plan.execution_counts, plan.physical_to_logical, plan.receive_counts):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        with self.assertRaises(FrozenInstanceError):
            plan.home_experts = 3
        self.assertEqual(plan.digest, original_digest)
        self.assert_conserved(plan)

    def test_validation_rejects_tampered_derived_metadata(self):
        plan = planner.identity_plan([[1, 0], [0, 1]], home_experts=1, max_recv_tokens=2)
        with self.assertRaisesRegex(ValueError, "metadata"):
            replace(plan, digest="bad digest").validate()
        with self.assertRaisesRegex(ValueError, "metadata"):
            replace(plan, contributors=((), ())).validate()

    def test_replace_freezes_arrays_and_nested_contributors(self):
        plan = planner.identity_plan([[1, 0], [0, 1]], home_experts=1, max_recv_tokens=2)
        source = plan.source_counts.copy()
        contributors = [[[0, 0]], [[1, 0]]]
        replaced = replace(plan, source_counts=source, contributors=contributors)
        replaced.validate()
        source[:] = 0
        contributors[0][0][0] = 1
        np.testing.assert_array_equal(replaced.source_counts, [[1, 0], [0, 1]])
        self.assertEqual(replaced.contributors, (((0, 0),), ((1, 0),)))
        for array in (replaced.source_counts, replaced.copies,
                      replaced.source_quota, replaced.execution_counts):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        with self.assertRaisesRegex(ValueError, "integers"):
            replace(plan, source_counts=plan.source_counts.astype(float))
        replaced.validate()

    def test_invalid_placements_quotas_and_counts_are_rejected(self):
        source = np.array([[2, 0], [0, 2]], dtype=np.int32)
        quota = np.zeros((2, 2, 2), dtype=np.int32)
        quota[0, 0, 0], quota[1, 1, 1] = 2, 2
        bad_conservation = quota.copy()
        bad_conservation[0, 0, 0] = 1
        for copies, bad_quota in (
            ([[1], [0]], quota),             # Declared but never produced.
            ([[0], [-1]], quota),            # Replica duplicates home.
            ([[1, 1], [-1, -1]], quota),      # Duplicate replica.
            ([[2], [-1]], quota),            # Out-of-range expert.
            ([[-2], [-1]], quota),           # Invalid empty-slot sentinel.
            ([[-1], [-1]], bad_conservation),
            ([[-1], [-1]], np.full((2, 2, 2), -1)),
            ([[-1], [-1]], np.zeros((2, 2, 1), dtype=np.int32)),
        ):
            with self.subTest(copies=copies), self.assertRaises(ValueError):
                planner.plan_from_quota(source, copies, bad_quota, home_experts=1, max_recv_tokens=8)
        remote = quota.copy()
        remote[0, 0] = [0, 2]
        with self.assertRaisesRegex(ValueError, "replicas"):
            planner.plan_from_quota(source, [[-1], [-1]], remote, home_experts=1, max_recv_tokens=8)
        for bad_source in (source.astype(float), source.astype(bool), [[-1, 0], [0, 1]],
                           [[2**31, 0], [0, 1]], [[1, 2, 3]]):
            with self.subTest(source=bad_source), self.assertRaises(ValueError):
                planner.identity_plan(bad_source, home_experts=1, max_recv_tokens=8)

    def test_replica_slot_budget_is_bounded(self):
        for slots in (-1, 33, 1.5, True):
            with self.subTest(slots=slots), self.assertRaises(ValueError):
                planner.identity_plan([[1, 0], [0, 1]], home_experts=1,
                                      replica_slots=slots, max_recv_tokens=2)
        with self.assertRaisesRegex(ValueError, "replica_slots"):
            planner.plan_from_quota([[0, 0], [0, 0]], np.full((2, 33), -1),
                                    np.zeros((2, 2, 2), dtype=np.int32),
                                    home_experts=1, max_recv_tokens=2)

    def test_route_remap_rejects_duplicate_topk_and_stale_counts(self):
        plan = planner.identity_plan([[2, 0], [0, 0]], home_experts=1, max_recv_tokens=2)
        with self.assertRaisesRegex(ValueError, "repeated"):
            planner.remap_physical_ids(plan, 0, [[0, 0]])
        for rank, ids in ((0, [[0]]), (0, [[2], [0]]), (0, [[-1], [0]]),
                          (-1, [[0], [0]]), (2, [[0], [0]]), (0, [0, 0]),
                          (0, [[0.0], [0.0]])):
            with self.subTest(rank=rank, ids=ids), self.assertRaises(ValueError):
                planner.remap_physical_ids(plan, rank, ids)


class GreedyBalancingPolicy(_PlanAssertions, unittest.TestCase):
    def test_uneven_tail_balances_without_dropping_rows(self):
        plan = planner.plan_expert_balance([[511, 0], [0, 0]], home_experts=1,
                                           replica_slots=1, max_recv_tokens=256)
        np.testing.assert_array_equal(plan.receive_counts, [255, 256])
        np.testing.assert_array_equal(plan.source_quota[0, 0], [255, 256])
        self.assert_conserved(plan)

    def test_capacity_repair_can_work_when_identity_and_average_target_fail(self):
        # A 256-row admission minimum cannot split 300 rows at the ideal 150.
        # Moving 256 rows still makes both ranks fit the hard 256-row capacity.
        with self.assertRaisesRegex(ValueError, "capacity"):
            planner.identity_plan([[300, 0], [0, 0]], home_experts=1,
                                  replica_slots=1, max_recv_tokens=256)
        plan = planner.plan_expert_balance([[300, 0], [0, 0]], home_experts=1,
                                           replica_slots=1, max_recv_tokens=256,
                                           min_gain_rows=999)
        np.testing.assert_array_equal(plan.receive_counts, [44, 256])
        self.assert_conserved(plan)

    def test_no_net_gain_or_insufficient_gain_uses_identity(self):
        balanced = [[512, 0], [0, 512]]
        plan = planner.plan_expert_balance(balanced, home_experts=1,
                                           replica_slots=1, max_recv_tokens=1024)
        self.assertTrue(plan.is_identity)
        source = [[1000, 0], [0, 0]]
        accepted = planner.plan_expert_balance(source, home_experts=1,
                                               replica_slots=1, max_recv_tokens=1024,
                                               min_gain_rows=500)
        rejected = planner.plan_expert_balance(source, home_experts=1,
                                               replica_slots=1, max_recv_tokens=1024,
                                               min_gain_rows=501)
        self.assertFalse(accepted.is_identity)
        self.assertTrue(rejected.is_identity)
        self.assert_conserved(accepted)
        self.assert_conserved(rejected)

    def test_row_improvement_must_also_reduce_peak_compute_tiles(self):
        # Splitting a hot expert onto many existing small experts reduces rows
        # while increasing the recipient's padded tile work from 32 to 44.
        source = np.zeros((2, 64), dtype=np.int32)
        source[0, 0], source[1, 32:] = 10000, 125
        plan = planner.plan_expert_balance(source, home_experts=32, replica_slots=1,
                                           max_recv_tokens=10000)
        self.assertTrue(plan.is_identity)
        np.testing.assert_array_equal(plan.receive_counts, [10000, 4000])
        # A raw row reduction with unchanged peak tile work is insufficient.
        equal_tiles = planner.plan_expert_balance([[256, 0], [0, 0]], home_experts=1,
                                                   replica_slots=1, max_recv_tokens=256,
                                                   min_transfer_rows=1)
        self.assertTrue(equal_tiles.is_identity)
        # Capacity remains a hard requirement even when its feasible repair
        # makes the tile proxy worse and cannot satisfy the requested gain.
        repaired = planner.plan_expert_balance(source, home_experts=32, replica_slots=1,
                                               max_recv_tokens=7000, min_gain_rows=10000)
        self.assertFalse(repaired.is_identity)
        np.testing.assert_array_equal(repaired.receive_counts, [7000, 7000])
        np.testing.assert_array_equal(((repaired.execution_counts + 255) // 256).sum(axis=1), [28, 44])
        self.assert_conserved(plan)
        self.assert_conserved(equal_tiles)
        self.assert_conserved(repaired)

    def test_zero_replica_budget_and_unreachable_capacity(self):
        plan = planner.plan_expert_balance([[1000, 0], [0, 0]], home_experts=1,
                                           replica_slots=0, max_recv_tokens=1000)
        self.assertTrue(plan.is_identity)
        for source, slots, cap in (([[1000, 0], [0, 0]], 0, 500),
                                    ([[511, 0], [0, 0]], 1, 255)):
            with self.subTest(slots=slots, cap=cap), self.assertRaisesRegex(ValueError, "capacity"):
                planner.plan_expert_balance(source, home_experts=1,
                                            replica_slots=slots, max_recv_tokens=cap)

    def test_minimum_transfer_does_not_create_tiny_replicas(self):
        plan = planner.plan_expert_balance([[300, 0], [0, 0]], home_experts=1,
                                           replica_slots=1, max_recv_tokens=300)
        self.assertTrue(plan.is_identity)
        for name, value in (("tile_rows", 0), ("min_transfer_rows", 0),
                             ("min_gain_rows", -1), ("max_recv_tokens", 0)):
            kwargs = dict(home_experts=1, replica_slots=1, max_recv_tokens=300)
            kwargs[name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                planner.plan_expert_balance([[300, 0], [0, 0]], **kwargs)

    def test_empty_route_set(self):
        source = np.zeros((4, 8), dtype=np.int32)
        plan = planner.plan_expert_balance(source, home_experts=2,
                                           replica_slots=2, max_recv_tokens=1)
        self.assertTrue(plan.is_identity)
        self.assertEqual(plan.contributors, ((),) * 8)
        self.assertEqual(planner.remap_physical_ids(plan, 0, np.empty((0, 1), np.int32)).shape, (0, 1))
        self.assert_conserved(plan)

    def test_random_routes_preserve_logical_identity_and_every_quota(self):
        rng = np.random.default_rng(73261)
        for case in range(120):
            ep = int(rng.choice([2, 4, 8]))
            home = int(rng.choice([1, 2, 4]))
            experts = ep * home
            topk = int(rng.integers(1, min(4, experts) + 1))
            slots = int(rng.integers(0, 4))
            routes = []
            for rank in range(ep):
                tokens = int(rng.integers(1, 49))
                # Uneven probabilities exercise hot and empty experts without
                # violating the new public API's unique experts per token.
                probability = rng.random(experts) ** 4
                probability /= probability.sum()
                routes.append(np.array([rng.choice(experts, topk, replace=False, p=probability)
                                        for _ in range(tokens)], dtype=np.int32))
            source = np.stack([np.bincount(ids.ravel(), minlength=experts) for ids in routes])
            kwargs = dict(home_experts=home, replica_slots=slots,
                          max_recv_tokens=max(1, int(source.sum())),
                          tile_rows=int(rng.choice([1, 4, 16])),
                          min_transfer_rows=int(rng.choice([1, 4, 8])))
            plan = planner.plan_expert_balance(source, **kwargs)
            again = planner.plan_expert_balance(source, **kwargs)
            with self.subTest(case=case, ep=ep, home=home, slots=slots):
                self.assertEqual(plan.digest, again.digest)
                self.assert_conserved(plan)
                identity = planner.identity_plan(source, home_experts=home,
                                                 max_recv_tokens=kwargs["max_recv_tokens"])
                self.assertLessEqual(int(plan.receive_counts.max()), int(identity.receive_counts.max()))
                executed = np.zeros(plan.world_size * plan.physical_slots, dtype=np.int64)
                for rank, ids in enumerate(routes):
                    physical = planner.remap_physical_ids(plan, rank, ids)
                    np.testing.assert_array_equal(plan.physical_to_logical.ravel()[physical], ids)
                    executed += np.bincount(physical.ravel(), minlength=executed.size)
                    actual_quota = np.zeros((experts, ep), dtype=np.int64)
                    np.add.at(actual_quota, (ids.ravel(), physical.ravel() // plan.physical_slots), 1)
                    np.testing.assert_array_equal(actual_quota, plan.source_quota[rank])
                np.testing.assert_array_equal(executed.reshape(plan.execution_counts.shape), plan.execution_counts)


class V4MinimaxBalancingPolicy(_PlanAssertions, unittest.TestCase):
    def test_locality_source_quota_maximizes_local_retention(self):
        rng = np.random.default_rng(20261210)
        for rows in (0, 1, 17, 4096):
            source = rng.multinomial(rows, [0.1, 0.2, 0.15, 0.05, 0.25, 0.1, 0.1, 0.05], size=6).T
            dest = rng.multinomial(rows, [0.15, 0.15, 0.1, 0.1, 0.2, 0.1, 0.1, 0.1], size=6)
            quota = planner._locality_source_quota(source, dest)
            np.testing.assert_array_equal(quota.sum(axis=2), source)
            np.testing.assert_array_equal(quota.sum(axis=0), dest)
            self.assertTrue((quota >= 0).all())
            for e in range(source.shape[1]):
                for r in range(source.shape[0]):
                    self.assertEqual(int(quota[r, e, r]), min(int(source[r, e]), int(dest[e, r])))

    def test_v4_minimax_auto_bypass_and_skewed_balance(self):
        # Small seq + mild skew (all experts fit within 2 M-tiles): v4 minimax auto-bypasses (0 replicas).
        ep, home = 8, 8
        experts = ep * home
        base = np.full((ep, experts), 56, dtype=np.int32)
        base[:, :home] = 64  # 1.14x on rank 0 (512 rows/expert = 2 M-tiles)
        base[:, -home:] = 48
        plan_small = planner.plan_v4_minimax(
            base, home_experts=home, replica_slots=home, max_recv_tokens=8192,
            hidden=7168, ffn=2560, topk=8, dw_dtype="fp32", quota_mode="locality",
        )
        self.assert_conserved(plan_small)
        self.assertTrue(plan_small.is_identity)

        # Large seq + heavy 2.17x skew: v4 minimax must balance and satisfy hard capacity.
        heavy = np.full((ep, experts), 512, dtype=np.int32)
        heavy[:, :home] = 1110
        heavy[:, home:2 * home] = 800
        heavy[:, -2 * home:] = 150
        cap = int(heavy.sum() // ep * 1.15)
        plan_heavy = planner.plan_v4_minimax(
            heavy, home_experts=home, replica_slots=home, max_recv_tokens=cap,
            hidden=7168, ffn=2560, topk=8, dw_dtype="fp32", quota_mode="locality",
        )
        self.assert_conserved(plan_heavy)
        self.assertFalse(plan_heavy.is_identity)
        self.assertLessEqual(int(plan_heavy.receive_counts.max()), cap)

    def test_remap_physical_ids_fast_matches_oracle(self):
        rng = np.random.default_rng(91827)
        ep, home = 4, 4
        experts = ep * home
        routes = []
        for _ in range(ep):
            p = rng.random(experts) ** 3
            p /= p.sum()
            routes.append(np.array([rng.choice(experts, 4, replace=False, p=p) for _ in range(64)], dtype=np.int32))
        source = np.stack([np.bincount(ids.ravel(), minlength=experts) for ids in routes])
        for mode in ("interval", "proportional", "locality"):
            plan = planner.plan_v4_minimax(
                source, home_experts=home, replica_slots=home, max_recv_tokens=int(source.sum()),
                hidden=7168, ffn=2560, topk=4, quota_mode=mode, tile_rows=16, min_new_replica_rows=32,
            )
            self.assert_conserved(plan)
            for rank, ids in enumerate(routes):
                expected = planner.remap_physical_ids(plan, rank, ids)
                actual = planner.remap_physical_ids_fast(plan, rank, ids)
                np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
