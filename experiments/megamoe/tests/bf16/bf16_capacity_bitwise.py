"""Two-rank glm_m8192 regression: padded TopK=8 versus physically compacted TopK=6."""

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

import test_mega_moe as runner
from perf_compare import fused_forward
from precision_metrics import compare_bits


def route_pair(ids, weights):
    # Balanced GLM routes alternate between two groups of eight experts.
    # Rotate a pair of holes to cover leading, interior, trailing and wraparound slots.
    tokens, topk = ids.shape
    assert topk == 8 and tokens % 16 == 0
    start = (torch.arange(tokens) // 2) % topk
    keep = (torch.arange(topk)[None, :] - start[:, None]) % topk >= 2
    padded = ids.masked_fill(~keep, -1), weights.masked_fill(~keep, 0)
    # Preserve expert order and the original probabilities without a second softmax.
    compact = ids[keep].reshape(tokens, 6), weights[keep].reshape(tokens, 6)
    assert (compact[0] >= 0).all() and (compact[1] > 0).all()
    assert torch.bincount(compact[0].flatten().long()).tolist() == [tokens * 6 // 16] * 16
    return padded, compact, keep


def evaluate(buffer_type, case, inputs, routes, device):
    ids, weights = routes
    tokens, topk = ids.shape
    # Both layouts have exactly six effective routes per token and balanced receives.
    capacity = tokens * 6
    op = buffer_type(
        dist.group.WORLD,
        case.expert_per_rank * dist.get_world_size(),
        tokens,
        topk,
        case.hidden,
        case.ffn,
        mma_type="bf16xbf16",
        need_grad=True,
        max_recv_tokens=capacity,
    )
    try:
        x, p, w1, w2 = [
            value.detach().to(device).requires_grad_() for value in (inputs["x"], weights, inputs["w1"], inputs["w2"])
        ]
        y, counts = fused_forward(
            op,
            x,
            ids.to(device),
            p,
            w1,
            w2,
            capacity,
            save_gmm1_output=case.save_gmm1_output,
            swiglu_limit=case.swiglu_limit,
            api="functional",
        )
        y.backward(inputs["dy"].to(device))
        result = dict(y=y.detach(), dx=x.grad, dp=p.grad, dw1=w1.grad, dw2=w2.grad, counts=counts)
        return {name: tensor.cpu() for name, tensor in result.items()}
    finally:
        op.destroy()


def compare(padded, compact, keep, rank, dtype):
    # Scatter only the reference dP. This also checks positive zero bits at every dropped slot.
    assert compact["dp"].shape == (keep.size(0), 6) and compact["dp"].dtype == dtype
    expected_dp = torch.zeros(keep.shape, dtype=dtype)
    expected_dp[keep] = compact["dp"].flatten()
    expected = {**compact, "dp": expected_dp}
    failures = []
    for name, ref in expected.items():
        actual = padded[name]
        stats = compare_bits(actual, ref)
        if not stats["passed"]:
            failures.append(f"{name}: {stats}")
        elif name == "counts":
            if ref.tolist() != [keep.size(0) * 6 // 8] * 8:
                failures.append(f"unexpected expert counts: {ref.tolist()}")
        elif not all(torch.isfinite(chunk).all() for chunk in ref.flatten().split(1 << 20)):
            failures.append(f"non-finite {name}")
    print(f"[BITWISE] rank={rank} dtype={dtype} K=8 vs K=6 Y/dX/dP/dW1/dW2/counts: {failures or 'PASS'}", flush=True)
    return failures


def main():
    import torch_npu  # noqa: F401

    runner.installed_root()
    from deep_ep_experimental.megamoe import SymmBuffer

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("gloo")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != 2:
            raise ValueError("glm_m8192 capacity bitwise test requires exactly two ranks")
        selection = SimpleNamespace(suite="priority", case_id=["glm_m8192"], skip_mxfp8=False)
        case = SimpleNamespace(**runner.suite_cases(selection)[0])
        assert (case.seq, case.topk, case.expert_per_rank, case.routing_mode) == (8192, 8, 8, "balanced")
        case.topk_weight_dtype = "fp32"
        case.topk_weight_values = "full-precision"
        inputs = runner.make_inputs(case, rank, world, global_tokens=False)
        failures = []
        for dtype in (torch.bfloat16, torch.float32):
            padded, compact, keep = route_pair(inputs["ids"], inputs["p"].to(dtype))
            reference = evaluate(SymmBuffer, case, inputs, compact, f"npu:{local_rank}")
            actual = evaluate(SymmBuffer, case, inputs, padded, f"npu:{local_rank}")
            failures.extend(compare(actual, reference, keep, rank, dtype))
            del actual, reference
        failed = torch.tensor(int(bool(failures)))
        dist.all_reduce(failed)
        if failed.item():
            raise AssertionError(f"Bitwise comparison failed on {failed.item()} rank(s)")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
