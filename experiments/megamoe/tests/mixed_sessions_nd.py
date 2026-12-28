import os
import torch
import torch_npu  # noqa: F401
from deep_ep_experimental.megamoe import StoreGroup, MegaMoESessions, fp8_fp4_mega_moe, fp4_fp4_mega_moe
from deep_ep_experimental.megamoe.validation import collective_check


def raw_weights(local_experts, hidden, intermediate, *, seed):
    torch.manual_seed(seed)
    pairs = []
    for n, k in ((2 * intermediate, hidden), (hidden, intermediate)):
        weight = torch.randint(0, 256, (local_experts, n, k // 2), dtype=torch.uint8, device="npu")
        scale = torch.full((local_experts, n, k // 64, 2), 120, dtype=torch.uint8, device="npu").view(torch.float8_e8m0fnu)
        pairs.append((weight, scale))
    return tuple(pairs)


def route(buffer, bs):
    ids = torch.arange(bs, device="npu", dtype=torch.int32)[:, None]
    buffer.topk_idx[:bs].copy_((ids + torch.arange(buffer.num_topk, device="npu", dtype=torch.int32)) % buffer.num_experts)
    buffer.topk_weights[:bs].fill_(1.0 / buffer.num_topk)


def main():
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    rank, world = group.rank(), group.size()
    owner = None
    try:
        hidden, intermediate = 1024, 256
        main_bs, draft_bs = 8, 12
        main_experts, draft_experts = world * 6, world * 4
        owner = MegaMoESessions(group, [
            dict(name="main", num_experts=main_experts, num_max_tokens_per_rank=32,
                 num_topk=6, hidden=hidden, intermediate_hidden=intermediate,
                 mma_type="fp8xfp4", ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"])),
            dict(name="draft", num_experts=draft_experts, num_max_tokens_per_rank=64,
                 num_topk=4, hidden=hidden, intermediate_hidden=intermediate,
                 mma_type="fp4xfp4", ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"])),
        ])
        main = owner["main"]
        draft = owner["draft"]
        main_w1, main_w2 = raw_weights(main_experts // world, hidden, intermediate, seed=20261228 + rank)
        draft_w1, draft_w2 = raw_weights(draft_experts // world, hidden, intermediate, seed=20261229 + rank)

        main.x[:main_bs].copy_(torch.randn((main_bs, hidden), device="npu").to(torch.float8_e4m3fn))
        main.x_sf[:main_bs].view(torch.uint8).fill_(127)
        route(main, main_bs)
        main.prepare(main_bs)
        main_y = torch.empty((main_bs, hidden), dtype=torch.bfloat16, device="npu")
        fp8_fp4_mega_moe(main_y, (main_w1[0], main_w1[1]), (main_w2[0], main_w2[1]), main)
        torch.npu.synchronize()

        draft.x_fp4[:draft_bs].copy_(torch.randint(0, 256, (draft_bs, hidden // 2), dtype=torch.uint8, device="npu"))
        draft.x_fp4_sf[:draft_bs].view(torch.uint8).fill_(127)
        route(draft, draft_bs)
        draft.prepare(draft_bs)
        draft_y = torch.empty((draft_bs, hidden), dtype=torch.bfloat16, device="npu")
        fp4_fp4_mega_moe(draft_y, (draft_w1[0], draft_w1[1]), (draft_w2[0], draft_w2[1]), draft)
        torch.npu.synchronize()

        finite = bool(torch.isfinite(main_y).all().item() and torch.isfinite(draft_y).all().item())
        collective_check(group, "mixed ND LL result", None if finite else "non-finite output")
        print(f"rank={rank} main_shape={tuple(main_y.shape)} draft_shape={tuple(draft_y.shape)} main_ll={main.last_launched_ll} draft_ll={draft.last_launched_ll} main_backend={main.last_launched_backend} draft_backend={draft.last_launched_backend}", flush=True)
    except BaseException as error:
        group.abort(f"mixed ND LL: {type(error).__name__}: {error}")
        raise
    finally:
        if owner is not None:
            owner.destroy()
        group.close()


if __name__ == "__main__":
    main()
