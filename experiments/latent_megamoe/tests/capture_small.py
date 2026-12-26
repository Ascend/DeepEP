"""Capture EP8 BF16 output and exact deltas for standalone CPU scoring."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 -- register the NPU backend

import latent_golden as lg
import npu_small_ops as small


def config(mode, batch, rank):
    parser = argparse.ArgumentParser()
    lg.add_arguments(parser)
    args = parser.parse_args(
        [
            "--mode",
            mode,
            "--kimi-widths",
            "--batch",
            str(batch),
            "--local-experts",
            "72",
            "--topk",
            "16",
            "--shared-experts",
            "2",
            "--shared-intermediate",
            "2048",
            "--shared-weight-bits",
            "8",
        ]
    )
    return lg.contract(args, 8, rank)


def capture(out_dir, mode, batch, rank, weights):
    spec = config(mode, batch, rank)
    case, ids, prob = lg.inputs(spec, rank)
    dist.all_reduce(torch.ones(1, device="npu"), async_op=True).wait()
    values, counts = small.forward(case, ids, prob, weights, mode == "w4a4")
    torch.npu.synchronize()
    key = out_dir / f"{mode}_{batch}_{rank}"
    data = {k: v.view(torch.uint16).cpu().numpy() for k, v in values.items()}
    base = data.pop("explicit")
    np.save(key.with_suffix(".npy"), base)
    np.savez_compressed(key.with_suffix(".npz"), **{name: x ^ base for name, x in data.items()})
    key.with_suffix(".json").write_text(json.dumps(dict(spec=spec, counts=counts.tolist(), rank=rank)))
    if rank == 0:
        print("captured", mode, batch, list(values), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    torch.set_grad_enabled(False)
    dist.init_process_group("hccl")
    assert dist.get_world_size() == 8 and dist.get_rank() == rank
    try:
        raw = [lg.routed_weights(i, 2048, 2048, 4) for i in range(rank * 72, (rank + 1) * 72)]
        weights = [small.routed_pair(pairs) for pairs in zip(*raw)]
        del raw
        for batch in (700, 8192):
            for mode in ("w4a8", "w4a4"):
                capture(output, mode, batch, rank, weights)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
