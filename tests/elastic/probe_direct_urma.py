"""Direct UDMA payload check independent of Mesh HT Notify, for the diagnostic PR only."""

import ctypes
from datetime import timedelta
import faulthandler
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

import deep_ep


def run():
    rank, world = dist.get_rank(), dist.get_world_size()
    aiv = ctypes.CDLL(str(Path.cwd() / "probe_aiv.so")).probe_aiv()
    print(f"URMA Direct rank={rank} ACL available AIV={aiv}", flush=True)
    warmup = torch.tensor([rank + 1], dtype=torch.int32, device="npu")
    dist.all_reduce(warmup)
    if warmup.item() != world * (world + 1) // 2:
        raise RuntimeError("Incomplete HCCL group")
    tokens, hidden, topk, experts = 32, 7168, 6, 256
    src, dst = (rank - 1) % world, (rank + 1) % world
    local_experts = experts // world
    slots = torch.arange(tokens * topk, dtype=torch.int64).reshape(tokens, topk) % local_experts
    route = (slots + dst * local_experts).npu()
    data = torch.arange(tokens).view(-1, 1) + torch.arange(hidden).remainder(16)
    for fp8 in (False, True):
        dtype = "fp8" if fp8 else "bf16"
        label = f"URMA Direct rank={rank} {dtype}"
        print(f"{label} init.begin", flush=True)
        buffer = deep_ep.ElasticBuffer(
            group=dist.group.WORLD,
            num_max_tokens_per_rank=tokens,
            hidden=hidden,
            num_topk=topk,
            use_fp8_dispatch=fp8,
            machine_type="global_clos",
            explicitly_destroy=True,
        )
        try:
            if buffer.transport != "udma" or buffer.machine_type != "global_clos":
                raise RuntimeError("Expected Direct UDMA")
            outgoing = (data + 32 * rank).bfloat16()
            expected = (data + 32 * src).bfloat16()
            if fp8:
                outgoing = outgoing.float().div(16).to(torch.float8_e4m3fn).view(torch.uint8)
                expected = expected.float().div(16).to(torch.float8_e4m3fn).view(torch.uint8)
                scales = torch.full((tokens, hidden // 128), rank + 1, dtype=torch.float32)
                payload = (outgoing.npu(), scales.npu())
            else:
                payload = outgoing.npu()
            print(f"{label} transport={buffer.transport} platform_AIV={buffer.num_device_aiv} send->{dst}", flush=True)
            received, indices, _, _, event = buffer.dispatch(
                payload,
                topk_idx=route,
                num_experts=experts,
                num_sms=32,
                do_expand=False,
                async_with_compute_stream=True,
            )
            event.current_stream_wait()
            if fp8:
                received, received_scales = received
                torch.testing.assert_close(received_scales.cpu(), torch.full_like(scales, src + 1), rtol=0, atol=0)
            torch.testing.assert_close(received.cpu(), expected, atol=0, rtol=0)
            torch.testing.assert_close(indices.cpu(), slots, atol=0, rtol=0)
            print(f"{label} {src}->{rank} verified {tokens}x{hidden} payload and indices, scales={fp8}", flush=True)
        finally:
            buffer.destroy()


if __name__ == "__main__":
    faulthandler.dump_traceback_later(60)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=90))
    try:
        run()
    finally:
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()
