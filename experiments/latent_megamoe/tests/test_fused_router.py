"""Exercise the Python binding contract on CPU without loading the NPU extension."""

from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from deep_ep_experimental.latent_megamoe import api


class RouterContract(unittest.TestCase):
    def setUp(self):
        self.buf = b = api.LatentSymmBuffer.__new__(api.LatentSymmBuffer)
        b.__dict__.update(
            mma_type="fp4xfp4",
            activation="swiglu",
            num_experts=576,
            num_topk=16,
            num_max_tokens_per_rank=4,
            latent_hidden=2048,
            model_num_shared_experts=0,
            variable_token_counts=False,
            _lock=RLock(),
            _device=torch.device("cpu"),
            need_grad=False,
            topk_idx=torch.empty((4, 16), dtype=torch.int32),
            topk_weights=torch.empty((4, 16)),
            _runtime=SimpleNamespace(closed=True),
        )
        self.x = torch.empty((4, 4352), dtype=torch.bfloat16)
        self.gate = torch.empty((576, 4352), dtype=torch.bfloat16)
        self.bias = torch.empty(576)
        self.bound = []
        ext = SimpleNamespace(
            _Projection=lambda *args: object(),
            _bind_router=lambda *args: self.bound.append(args),
        )
        for ctx in (
            patch.dict("sys.modules", torch_npu=SimpleNamespace(get_npu_format=lambda t: 2)),
            patch.object(api, "_can_fuse", return_value=True),
            patch.object(api, "_extension", return_value=ext),
            patch.object(api._engine, "_run"),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def call(self, **kwargs):
        def pair(n, k):
            return torch.empty(n, k, dtype=torch.float8_e4m3fn), torch.empty(n, k // 64, 2, dtype=torch.float8_e8m0fnu)

        api.fp8_fp4_latent_mega_moe(
            torch.empty_like(self.x), None, None, self.buf, x=self.x,
            routed_expert_down_proj=pair(2048, 4352),
            routed_expert_up_proj=pair(4352, 2048),
            **kwargs,
        )

    def test_modes(self):
        self.call()
        self.assertEqual(self.bound, [])
        self.call(router_weight=self.gate, router_bias=self.bias)
        projection, gate, bias = self.bound.pop()
        self.assertIs(api._engine._run.call_args.kwargs["projection"], projection)
        self.assertIs(gate, self.gate)
        self.assertIs(bias, self.bias)

    def test_router_requires_updated_extension(self):
        with patch.object(api, "_extension", return_value=SimpleNamespace()):
            with self.assertRaisesRegex(RuntimeError, "Rebuild the LatentMegaMoE extension"):
                self.call(router_weight=self.gate, router_bias=self.bias)
        api._engine._run.assert_not_called()

    def test_reject_invalid_routes(self):
        for kwargs in (
            dict(router_bias=self.bias),
            dict(router_weight=self.gate),
            dict(router_weight=self.gate[:575], router_bias=self.bias),
            dict(router_weight=self.gate, router_bias=self.bias.bfloat16()),
        ):
            with self.assertRaises(ValueError):
                self.call(**kwargs)
        with patch.object(api, "_can_fuse", return_value=False), self.assertRaisesRegex(ValueError, "MTE"):
            self.call(router_weight=self.gate, router_bias=self.bias)
        self.buf.topk_weights = self.bias[:64].view(4, 16)
        with self.assertRaisesRegex(ValueError, "alias"):
            self.call(router_weight=self.gate, router_bias=self.bias)
        api._engine._run.assert_not_called()

    def test_fixed_shape_and_dtype_contract(self):
        for field, value in (
            ("num_experts", 575),
            ("variable_token_counts", True),
            ("mma_type", "fp8xfp4"),
        ):
            with self.subTest(field=field), patch.object(self.buf, field, value):
                with self.assertRaisesRegex(ValueError, "MTE A4W4"):
                    self.call(router_weight=self.gate, router_bias=self.bias)
        with self.assertRaisesRegex(ValueError, "router_weight"):
            self.call(router_weight=self.gate.requires_grad_(), router_bias=self.bias)
        api._engine._run.assert_not_called()

    def test_explicit_routes_are_not_overwritten(self):
        b = self.buf
        with self.assertRaisesRegex(ValueError, "explicit routes"):
            api.latent_mega_moe(self.x, b.topk_idx, b.topk_weights, None, None, b, router_weight=self.gate)


if __name__ == "__main__":
    unittest.main()
