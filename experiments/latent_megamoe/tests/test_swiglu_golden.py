"""Small CPU tests for the split reference and its independent control."""

import unittest

import numpy as np

import swiglu_golden as sg


class TestSwiGLUGolden(unittest.TestCase):
    def test_second_layer_uses_device_activation(self):
        first = sg.pack(np.ones((2, 128), dtype=np.float32))
        weight = np.eye(64, dtype=np.float32)
        for a4 in (True, False):
            hidden = np.concatenate([np.ones((1, 64)), -np.ones((1, 64))], axis=0)
            stats = dict(elements=0, bf16_diff=0, decoded_diff=0)
            got, control = sg.second_layer(first, sg.pack(hidden), weight, a4, stats)
            np.testing.assert_array_equal(got, hidden)
            expected = sg.mx.bf16(np.ones((2, 64), np.float32) / (1 + np.exp(np.float32(-1))))
            expected = sg.mx.round_activation(expected, "fp4" if a4 else "fp8")
            np.testing.assert_array_equal(control, expected)
            self.assertEqual(stats["elements"], 128)
            self.assertEqual(stats["bf16_diff"], 128)
            self.assertGreater(stats["decoded_diff"], 0)

    def test_slot_order_and_shared_slices(self):
        ids = np.array([[1, 2], [2, 1], [2, 0]])
        prob = np.array([[0.5, 0.5], [0.25, 0.75], [0.75, 0.25]], dtype=np.float32)
        slots = np.zeros((2, 3, 1), dtype=np.uint16)
        seen = []
        for e, rows, indices, sl in sg.segments(ids):
            seen.extend(range(sl.start, sl.stop))
            if rows is None:
                self.assertEqual(sl.start, ids.size + e * len(ids))
            else:
                slots[indices, rows] = sg.pack(np.full((len(rows), 1), e + 1, dtype=np.float32))
        self.assertEqual(seen, list(range(12)))
        np.testing.assert_array_equal(sg.combine(slots, prob)[:, 0], ((ids + 1) * prob).sum(axis=1))
