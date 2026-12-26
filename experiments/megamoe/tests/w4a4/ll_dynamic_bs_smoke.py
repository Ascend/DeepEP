"""A5 LL regression. Run with torchrun on one host or on full 8-device hosts."""

import os
import socket
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from deep_ep_experimental.megamoe import StoreGroup
from npu_cascade import forward, inputs, prepare_weights, quantize_deepgemm, raw_weights, routed_batch, standalone


# (rank 0, other ranks, routing). An odd period varies the cases at each
# bank reuse and generation wrap. The hot experts both live on rank 0.
CASES = (
    (63, 63, "balanced"),
    (65, 63, "balanced"),
    (64, 257, "partial"),
    (1, 1024, "skewed"),
    (1024, 1024, "skewed"),
    (257, 64, "empty"),
    (257, 64, "balanced"),
    (255, 256, "random"),
    (256, 65, "partial"),
    (65, 256, "empty"),
    (64, 63, "balanced"),
)


def make_batches(group, config):
    for first, other, kind in CASES:
        bs = first if group.rank() == 0 else other
        routing = "balanced" if kind in ("partial", "empty") else kind
        x, ids, weights = inputs(config, group.rank(), bs, routing, world=group.size())
        if kind == "empty":
            ids.fill(-1)
        elif kind == "partial" and group.rank() == group.size() - 1:
            ids[::4] = -1
            ids[-1, -1] = -1
        weights[ids < 0] = 0
        # Only the histogram's collective stage name uses a common size.
        # The tensors and the independent counts contain actual rows only.
        yield routed_batch(
            group,
            max(first, other),
            config["model"]["num_experts"],
            quantize_deepgemm(x),
            quantize_deepgemm(x, fp4=True),
            ids,
            weights,
        )


def reject_collective(*args, **kwargs):
    raise AssertionError(f"Host collective during variable LL forward: {args[1:]}")


def check(group, config, batches, mode, pre):
    config = dict(config, route_weight_before_quant=pre)
    weights = prepare_weights(raw_weights(config, group.rank(), mode, group.size()), mode)

    def run(view, batch, preflight):
        y, report = forward(view, mode, batch, weights, 10.0, preflight=preflight)
        assert report["passed"] and report["last_launched_ll"], report
        assert report["route_weight_before_quant"] == pre and report["variable_token_counts"], report
        assert report["schedule"]["local_bs"] == len(batch.ids) and report["schedule"]["protocol_bs"] == 1024
        return y.view(torch.int16)

    # The reference explicitly validates and prepares every shape. Use a
    # fresh buffer for replay so only the first local plan has been warmed.
    view = standalone(group, config, mode)
    try:
        assert view.uses_ll, "LL registration failed before reference generation"
        expected = [run(view, batch, True) for batch in batches]
    finally:
        view.destroy()
    view = standalone(group, config, mode)
    try:
        assert view.uses_ll, "LL registration failed before variable forwards"
        warmup = run(view, batches[0], True)
        assert torch.equal(warmup, expected[0])
        with patch.multiple(
            group, all_gather=reject_collective, barrier=reject_collective, reduce_sum=reject_collective
        ):
            for step in range(1, 133):
                i = step % len(batches)
                actual = run(view, batches[i], False)
                assert torch.equal(actual, expected[i]), (group.rank(), mode, pre, step, CASES[i])
    finally:
        view.destroy()
    print(f"rank={group.rank()} {mode} pre={pre} passed 132 variable LL forwards", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = StoreGroup.from_env()
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    remote = group.size() > local
    try:
        if remote:
            if local != 8 or group.size() % local or not os.environ.get("DEEPEP_SHMEM_ENDPOINT"):
                raise ValueError("Use full 8-device hosts and set DEEPEP_SHMEM_ENDPOINT to a shared TCP address")
            dist.init_process_group("hccl")
        elif not os.environ.get("DEEPEP_SHMEM_ENDPOINT"):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = group.all_gather(sock.getsockname()[1], "SHMEM port")[0]
            os.environ["DEEPEP_SHMEM_ENDPOINT"] = f"tcp://127.0.0.1:{port}"
        # Two or more local experts keep both hot routes on rank zero.
        experts = max(2, 16 // group.size()) * group.size()
        model = dict(num_experts=experts, hidden=1024, intermediate_hidden=512, num_topk=2, num_shared_experts=1)
        config = dict(model=model, seed=131, bs_values=[1024], variable_ll_capacity=1024)
        batches = list(make_batches(group, config))
        with torch.no_grad():
            for mode in ("a8w4", "a4w4"):
                for pre in (True, False):
                    check(group, config, batches, mode, pre)
    except BaseException as error:
        group.abort(error)
        raise
    finally:
        if remote and dist.is_initialized():
            dist.destroy_process_group()
    group.close()
