"""A5 smoke test: torchrun --standalone --nproc-per-node=2 ll_fallback_smoke.py."""

import os

import numpy as np
import torch
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import StoreGroup, SymmBuffer, fp8_fp4_mega_moe, transform_weights_for_mega_moe
from deep_ep_experimental.megamoe.reference import make_weights, quantize_input


def main():
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    h, inner, local, k, capacity = 1024, 2048, 6, 6, 1024
    b = SymmBuffer(group, local * group.size(), capacity, k, h, inner, ranks_per_node=group.size())
    try:
        assert b.uses_ll
        raw = make_weights(local, h, inner, 172 + group.rank())
        projections = [
            (torch.from_numpy(w).npu(), torch.from_numpy(s).npu().view(torch.float8_e8m0fnu)) for w, s in raw
        ]
        tiled = transform_weights_for_mega_moe(*projections, layout="tiled", keep_planar=False)
        legacy = transform_weights_for_mega_moe(*projections, layout="legacy")
        x = np.random.default_rng(481 + group.rank()).normal(0, 0.2, (capacity, h)).astype(np.float32)
        data, scale = quantize_input(x)
        b.x.copy_(torch.from_numpy(data).npu().view(torch.float8_e4m3fn))
        b.x_sf.copy_(torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu))
        ids = (np.arange(capacity)[:, None] + np.arange(k)) % b.num_experts
        b.topk_idx.copy_(torch.from_numpy(ids.astype(np.int32)))
        b.topk_weights.fill_(1.0 / k)
        external = torch.from_numpy(x).to(device="npu", dtype=torch.bfloat16)
        workspaces = set()
        for bs in (32, 64, 256, 512, 1024, 32):
            y = torch.empty((bs, h), dtype=torch.bfloat16, device="npu")
            b.validate_inputs(bs, x=external[:bs])
            b.prepare(bs)
            fp8_fp4_mega_moe(y, *tiled, b, x=external[:bs])
            assert not b.last_launched_ll and b.last_launched_backend == "mte_optimized"
            assert torch.isfinite(y.cpu()).all()
            workspaces.add(b._plan.workspace_tensor.data_ptr())
        assert len(workspaces) == 1, workspaces

        # Valid zero weights give a reference for leading, trailing and
        # completely masked routes. Change the IDs without changing the plan.
        bs = 32
        b.topk_weights[:bs:3, 0] = 0
        b.topk_weights[1:bs:3, -1] = 0
        b.topk_weights[2:bs:3] = 0
        b.prepare(bs)
        y = torch.empty((bs, h), dtype=torch.bfloat16, device="npu")
        fp8_fp4_mega_moe(y, *legacy, b)
        assert b.last_launched_backend == "mte_legacy"
        expected = y.cpu()
        assert torch.isfinite(expected).all() and not expected[2::3].count_nonzero()
        b.topk_idx[:bs:3, 0] = -1
        b.topk_idx[1:bs:3, -1] = -1
        b.topk_idx[2:bs:3] = -1
        b.validate_inputs(bs)
        y.fill_(float("nan"))
        fp8_fp4_mega_moe(y, *legacy, b)
        torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
        print(f"rank={group.rank()} fallback workspaces={len(workspaces)} legacy masks passed", flush=True)
    finally:
        b.destroy()
        group.close()


if __name__ == "__main__":
    main()
