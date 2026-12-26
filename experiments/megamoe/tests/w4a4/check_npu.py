"""Functional W4A4 cross-rank check. Run via torchrun on at least two Ascend950 devices."""

import argparse
import os

import torch
import torch_npu  # noqa: F401 - Registers the NPU backend.

from deep_ep_experimental.megamoe import (
    SymmBuffer,
    fp4_fp4_mega_moe,
)
from deep_ep_experimental.megamoe.validation import collective_check


def projection(experts, n, k, *, shared=False):
    width = k if shared else k // 2
    data = torch.zeros((experts, n, width), dtype=torch.float32 if shared else torch.uint8)
    scales = torch.full((experts, n, k // 64, 2), 127, dtype=torch.uint8)
    return data, scales


def prepare_weights(buf, h, intermediate, shared):
    count = 1 if shared else 2
    a, sa = projection(count, 2 * intermediate, h, shared=shared)
    b, sb = projection(count, h, intermediate, shared=shared)
    if shared:
        # An independent W8A8 term in a channel unused by routed experts.
        a[:, 0, 0], a[:, intermediate, 0], b[:, 3, 0] = 8, 1, 1
        a, b = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
    else:
        # FP4 E2M1 low nibble first. Gate = 4 * 2, Up selects different input lanes.
        a[:, [0, 1, 2, intermediate - 1], 0] = 0x06
        sa[:, :intermediate] = 128
        a[:, intermediate, 0] = 0x02
        a[:, intermediate + 1, 0] = 0x20
        a[:, intermediate + 2, :2] = torch.tensor([0x02, 0x01], dtype=torch.uint8)
        a[:, -1, -1] = 0x20
        b[:, 0, 0], b[:, 1, 0], b[:, 2, 1], b[:, -1, -1] = 0x02, 0x20, 0x02, 0x20
        sb[1] = 128
    return buf.transform_weights(
        (a.npu(), sa.npu().view(torch.float8_e8m0fnu)),
        (b.npu(), sb.npu().view(torch.float8_e8m0fnu)),
    )


def run(group, shared, bs, activation):
    oai = activation == "swiglu_oai"
    h, intermediate = 1088, 384  # exercise both H and I tails
    rank, world = group.rank(), group.size()
    buf = SymmBuffer(
        group, world * 2, bs, 2 if oai else 1, h, intermediate, mma_type="fp4xfp4", activation=activation,
        ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]), num_shared_experts=int(shared),
    )
    w1, w2 = prepare_weights(buf, h, intermediate, False)
    sw1, sw2 = prepare_weights(buf, h, intermediate, True) if shared else (None, None)
    x = torch.zeros((bs, h), dtype=torch.bfloat16)
    x[:, 0], x[:, 1], x[:, 2], x[:, -1] = 1, 0.25, 0.125, -1
    # Choose a remote peer for contiguous host-rank placement. Split rows into contiguous runs.
    peer = (rank + world // 2) % world
    expert = (torch.arange(bs) >= (bs + 1) // 2).int()
    ids = (2 * peer + expert)[:, None]
    if oai:
        # A hole in slot zero must not shift the second slot's probability.
        buf.topk_idx.copy_(torch.cat((torch.full_like(ids, -1), ids), dim=1))
        buf.topk_weights.copy_(torch.tensor([0., 0.375]).expand(bs, -1).contiguous())
    else:
        buf.topk_idx.copy_(ids)
        buf.topk_weights.fill_(1)
    packed = torch.zeros((bs, h // 2), dtype=torch.uint8)
    packed[:, 0], packed[:, 1], packed[:, -1] = 0x26, 0x01, 0xE0
    buf.x_A4.copy_(packed.view(torch.int8))
    buf.x_A4_sf.fill_(0x7D7D)  # 2**-2 per group of 32
    buf.x.copy_(x.float().to(torch.float8_e4m3fn))
    buf.x_sf.fill_(0x7F7F)
    buf.validate_inputs(bs)
    buf.prepare(bs)
    y = torch.empty_like(x, device="npu")
    stats = torch.zeros(2, dtype=torch.int32, device="npu")
    fp4_fp4_mega_moe(y, w1, w2, buf, sw1, sw2, cumulative_local_expert_recv_stats=stats)

    # The second MX quantization rounds SiLU(8) * 1.0625 to 8.
    expected = torch.zeros_like(x)
    if oai:
        # Gate clips to 7. Up + 1 gives [2, 1.25, 2.0625, 0].
        # E2M1 at scale 2 yields [12, 8, 12, 0] before 0.375 * 2.
        expected[:, 0], expected[:, 1], expected[:, 2] = 9, 6, 9
    else:
        expected[:, 0], expected[:, 1], expected[:, 2], expected[:, -1] = 8, 2, 8, -8
    expected *= 1 + expert[:, None]
    if shared:
        expected[:, 3] = 14 if oai else 8
    error = None
    try:
        torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(stats.cpu(), torch.tensor([(bs + 1) // 2, bs // 2], dtype=torch.int32))
    except AssertionError as failure:
        error = str(failure)
    collective_check(group, "W4A4 numerical result", error)
    buf.destroy()
    if rank == 0:
        print(f"W4A4 passed EP={world} BS={bs} shared={int(shared)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--bs", type=int, default=17)
    parser.add_argument("--activation", choices=("swiglu", "swiglu_oai"), default="swiglu")
    args = parser.parse_args()
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.distributed.init_process_group("hccl")
    try:
        run(torch.distributed.group.WORLD, args.shared, args.bs, args.activation)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
