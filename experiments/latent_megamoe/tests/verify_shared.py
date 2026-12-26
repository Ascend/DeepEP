"""Isolate shared experts by zeroing routed GMM2 on both MTE operators."""

import os
import socket

import torch
import torch_npu  # noqa: F401

from deep_ep_experimental import latent_megamoe as lm
from deep_ep_experimental import megamoe as mm
from latent_golden import make_case, mx, routes
from projection_utils import projection_pair
from verify_ep import pack


def compare_shared(group, batch):
    rank, world = group.rank(), group.size()
    h, d, i, local, k, s = 2048, 1024, 256, 3, 4, 2
    e = local * world
    case = make_case(rank, batch, h, d)

    def device(key):
        return torch.from_numpy(case[key]).bfloat16().npu()

    x = device("x")
    ids, prob = routes(rank, batch, e, k)
    shared = {}
    for bits in (8, 4):
        raw = mx.make_weights(s, h, i, 9321, weight_bits=bits)
        shared[bits] = mm.transform_weights_for_mega_moe(*(pack(zip(*p), bits) for p in raw), shared=True)

    baseline = {}
    for latent in (False, True):
        width = d if latent else h
        first, second = mx.make_weights(local, width, i, 101 + rank)
        second[0].fill(0)
        weights = mm.transform_weights_for_mega_moe(*(pack(zip(*p), 4) for p in (first, second)))
        buffer_cls = lm.LatentSymmBuffer if latent else mm.SymmBuffer
        call = lm.fp8_fp4_latent_mega_moe if latent else mm.fp8_fp4_mega_moe
        opts = {}
        if latent:
            opts.update(
                routed_expert_down_proj=projection_pair(case["routed_expert_down_proj"]),
                routed_expert_up_proj=projection_pair(case["routed_expert_up_proj"]),
            )
        buf = buffer_cls(group, e, batch, k, width, i, num_shared_experts=s, mma_type="fp8xfp4", ranks_per_node=world)
        try:
            buf.topk_idx.copy_(torch.from_numpy(ids))
            buf.topk_weights.copy_(torch.from_numpy(prob))
            buf.validate_inputs(batch, x=x)
            buf.prepare(batch)
            for bits, (first, second) in shared.items():
                y = torch.empty_like(x)
                call(y, *weights, buf, x=x, shared_l1_weights=first, shared_l2_weights=second, **opts)
                result = y.cpu()
                assert torch.isfinite(result).all() and result.count_nonzero()
                if latent:
                    torch.testing.assert_close(result, baseline[bits], rtol=0, atol=0)
                    print(f"PASS shared parity {rank=} {batch=} {bits=}", flush=True)
                else:
                    baseline[bits] = result
        finally:
            buf.destroy()
        group.barrier(f"shared complete {batch=} {latent=}")


if __name__ == "__main__":
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = lm.StoreGroup.from_env(bf16=False)
    try:
        if "DEEPEP_SHMEM_ENDPOINT" not in os.environ:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            port = group.all_gather(port, "local SHMEM port")[0]
            os.environ["DEEPEP_SHMEM_ENDPOINT"] = f"tcp://127.0.0.1:{port}"
        with torch.no_grad():
            for batch in (17, 257):
                compare_shared(group, batch)
    finally:
        group.close()
