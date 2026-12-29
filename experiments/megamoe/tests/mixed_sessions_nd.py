import os

import torch
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import (
    MegaMoESessions,
    StoreGroup,
    fp4_fp4_mega_moe,
    fp8_fp4_mega_moe,
)


def raw_weights(local_experts, hidden, intermediate, seed):
    torch.manual_seed(seed)
    result = []
    for n, k in ((2 * intermediate, hidden), (hidden, intermediate)):
        weight = torch.randint(0, 256, (local_experts, n, k // 2), dtype=torch.uint8, device="npu")
        scale = torch.full(
            (local_experts, n, k // 64, 2), 120, dtype=torch.uint8, device="npu"
        ).view(torch.float8_e8m0fnu)
        result.append((weight, scale))
    return tuple(result)


def route(buffer, bs):
    ids = torch.arange(bs, device="npu", dtype=torch.int32)[:, None]
    choices = torch.arange(buffer.num_topk, device="npu", dtype=torch.int32)
    buffer.topk_idx[:bs].copy_((ids + choices) % buffer.num_experts)
    buffer.topk_weights[:bs].fill_(1.0 / buffer.num_topk)


def main():
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    world = group.size()
    owner = MegaMoESessions(
        group,
        [
            dict(
                name="main",
                num_experts=world * 6,
                num_max_tokens_per_rank=32,
                num_topk=6,
                hidden=5120,
                intermediate_hidden=2304,
                mma_type="fp8xfp4",
            ),
            dict(
                name="draft",
                num_experts=world * 4,
                num_max_tokens_per_rank=64,
                num_topk=4,
                hidden=5120,
                intermediate_hidden=2304,
                mma_type="fp4xfp4",
            ),
        ],
    )
    try:
        main_buffer = owner["main"]
        draft_buffer = owner["draft"]
        main_bs, draft_bs = 16, 24
        main_buffer.prepare(main_bs)
        draft_buffer.prepare(draft_bs)
        route(main_buffer, main_bs)
        route(draft_buffer, draft_bs)
        main_buffer.x[:main_bs].copy_(torch.randint(0, 256, (main_bs, 5120), dtype=torch.uint8, device="npu").view(torch.float8_e4m3fn))
        main_buffer.x_sf[:main_bs].view(torch.uint8).fill_(127)
        draft_buffer.x_fp4[:draft_bs].random_(0, 256)
        draft_buffer.x_fp4_sf[:draft_bs].view(torch.uint8).fill_(127)
        # Weight tensors are local expert shards.  The first dimension must
        # match the buffer's experts-per-rank contract, rather than the global
        # expert count or an arbitrary multiple of the world size.
        main_w1, main_w2 = raw_weights(main_buffer.num_experts // world, 5120, 2304, 1000 + group.rank())
        draft_w1, draft_w2 = raw_weights(draft_buffer.num_experts // world, 5120, 2304, 2000 + group.rank())
        main_y = torch.empty((main_bs, 5120), dtype=torch.bfloat16, device="npu")
        draft_y = torch.empty((draft_bs, 5120), dtype=torch.bfloat16, device="npu")
        fp8_fp4_mega_moe(main_y, main_w1, main_w2, main_buffer)
        fp4_fp4_mega_moe(draft_y, draft_w1, draft_w2, draft_buffer)
        torch.npu.synchronize()
        if not bool(torch.isfinite(main_y).all().item() and torch.isfinite(draft_y).all().item()):
            raise RuntimeError("non-finite mixed-session output")
        print(
            f"rank={group.rank()} mixed ND sessions passed "
            f"main_ll={main_buffer.last_launched_ll} draft_ll={draft_buffer.last_launched_ll}",
            flush=True,
        )
    finally:
        owner.destroy()
        group.close()


if __name__ == "__main__":
    main()
