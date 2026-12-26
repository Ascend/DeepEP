"""CPU regression tests for the isolated NPU quantization substitution."""

import unittest
from unittest.mock import patch

import numpy as np

import hybrid_golden as hg
from hybrid_golden import lg, mx


def quantize(x, kind):
    return (mx.quantize_input_fp4 if kind == "fp4" else mx.quantize_input)(x)


class TestHybrid(unittest.TestCase):
    def test_all_stages_and_restore(self):
        original = mx.round_activation
        for mode in ("w4a4", "w4a8"):
            spec = hg.ep8_spec(mode, 700, 0)
            spec.update(world=1, bs=4, capacity=4)
            spec["model"].update(
                hidden=64, latent_hidden=64, intermediate_hidden=64, num_experts=2, num_topk=2, shared_intermediate=64
            )
            cpu, counts, _ = lg.generate(spec, 0)
            with patch.object(hg, "device_quantize", quantize):
                result, actual_counts, stats = hg.generate(spec, 0)
            self.assertIs(mx.round_activation, original)
            np.testing.assert_array_equal(result, cpu)
            np.testing.assert_array_equal(actual_counts, counts)
            self.assertEqual(stats["routed_swiglu"]["codes"], 4 * 2 * 64)
            self.assertEqual(stats["shared_swiglu"]["codes"], 4 * 2 * 64)
            self.assertEqual(stats["up_input"]["kind"], "fp8")
            self.assertTrue(all(s["code_diff"] == s["scale_diff"] == 0 for s in stats.values()))
            with patch.object(hg, "device_quantize", side_effect=RuntimeError("device failed")):
                with self.assertRaisesRegex(RuntimeError, "device failed"):
                    hg.generate(spec, 0)
            self.assertIs(mx.round_activation, original)

    def test_device_codes_and_scales_drive_output(self):
        x = np.ones((1, 64), dtype=np.float32)
        for kind in ("fp4", "fp8"):
            audit = hg.QuantAudit(hg.ep8_spec("w4a4" if kind == "fp4" else "w4a8", 700, 0))
            with patch.object(hg, "device_quantize", quantize):
                audit(x, "fp8")
            q, sf = quantize(x, kind)
            q[0, 0] = 0
            sf[0, 1] += 1
            with patch.object(hg, "device_quantize", return_value=(q, sf)):
                decoded = audit(x, kind)
            self.assertEqual(decoded[0, 0], 0)
            self.assertEqual(decoded[0, 32], 2)
            self.assertEqual(audit.stats["dispatch"]["code_diff"], 2 if kind == "fp4" else 1)
            self.assertEqual(audit.stats["dispatch"]["scale_diff"], 1)
            with self.assertRaises(ValueError):
                audit.check()
