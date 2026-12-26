"""CPU-only tests for the two permutations in the EP small-op reference."""

import unittest

import numpy as np
import torch

import npu_small_ops as ops


class TestSmallOps(unittest.TestCase):
    def test_route_roundtrip(self):
        ids = [np.array([[3, 0], [2, 3], [0, 3]]), np.array([[3, 2], [0, 2]])]
        table = np.stack([np.bincount(x.ravel(), minlength=4) for x in ids])
        plans = [ops.plan_routes(x, table, rank) for rank, x in enumerate(ids)]
        shards = [np.split(x.ravel()[p.source_order], np.cumsum(p.send)[:-1]) for x, p in zip(ids, plans)]
        returned = []
        for rank, plan in enumerate(plans):
            incoming = np.concatenate([parts[rank] for parts in shards])
            ordered = incoming[plan.expert_order]
            np.testing.assert_array_equal(ordered, np.repeat(np.arange(2) + 2 * rank, plan.counts))
            returned.append(np.split(ordered[np.argsort(plan.expert_order)], np.cumsum(plan.receive)[:-1]))
        for rank, plan in enumerate(plans):
            result = np.concatenate([parts[rank] for parts in returned])
            np.testing.assert_array_equal(result[np.argsort(plan.source_order)], ids[rank].ravel())

    def test_reject_wrong_counts_and_mask(self):
        for ids in (np.array([[1]]), np.array([[-1]])):
            with self.assertRaises(ValueError):
                ops.plan_routes(ids, np.array([[1, 0]]), 0)

    def test_swiglu_single_rounding(self):
        x = torch.tensor([[0.75, -1.25, 4.25, 1.125]], dtype=torch.bfloat16)
        g, u = x.float().chunk(2, dim=1)
        torch.testing.assert_close(ops.swiglu(x), (g / (1 + torch.exp(-g)) * u).bfloat16(), rtol=0, atol=0)

    def test_reciprocal_square_root(self):
        v = torch.logspace(-5, 2, 4096)
        expected = v.double().rsqrt().float()
        torch.testing.assert_close(ops._refined_rsqrt(v), expected, rtol=0, atol=0)
