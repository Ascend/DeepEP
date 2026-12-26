"""EP8 mixed reference. Only activation MX quantization runs on the NPU.

Run one isolated process per rank. Never write this reference into the CPU cache.
"""

import argparse
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

import latent_golden as lg
from deep_ep_experimental.latent_megamoe import reference as mx


def ep8_spec(mode, batch, rank):
    parser = argparse.ArgumentParser()
    lg.add_arguments(parser)
    args = parser.parse_args(
        [
            "--mode",
            mode,
            "--batch",
            str(batch),
            "--kimi-widths",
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


def device_quantize(x, kind):
    import torch
    from npu_small_ops import quantize

    # The oracle hands every activation to the quantizer after BF16 rounding.
    bits = np.ascontiguousarray(x).view(np.uint32)
    if np.any(bits & 65535):
        raise ValueError("Quantizer input was not rounded to BF16")
    src = torch.from_numpy((bits >> 16).astype(np.uint16).view(np.int16)).view(torch.bfloat16)
    q, sf = quantize(src.npu(), a4=kind == "fp4")
    return q.view(torch.uint8).cpu().numpy(), sf.cpu().numpy().reshape(len(x), -1)


class QuantAudit:
    def __init__(self, spec):
        # Fixed unmasked TopK16 oracle order. Skip experts with no routes.
        self.kind = "fp4" if spec["mode"] == "w4a4" else "fp8"
        self.stats = {}
        self.calls = 0
        self.routed_rows = 0
        self.total = spec["bs"] * spec["model"]["num_topk"]

    def __call__(self, x, kind):
        if self.calls < 2:
            stage = ("down_input", "dispatch")[self.calls]
        elif self.routed_rows < self.total:
            stage = "routed_swiglu"
            self.routed_rows += len(x)
        elif "up_input" not in self.stats:
            stage = "up_input"
        elif "shared_input" not in self.stats:
            stage = "shared_input"
        else:
            stage = "shared_swiglu"
        expected = self.kind if stage in ("dispatch", "routed_swiglu") else "fp8"
        if kind != expected:
            raise ValueError(f"Unexpected dtype {kind} at {stage}")
        self.calls += 1
        q, sf = device_quantize(x, kind)
        # This CPU branch only audits the codes. It never feeds the next layer.
        a4 = kind == "fp4"
        cpu_q, cpu_sf = (mx.quantize_input_fp4 if a4 else mx.quantize_input)(x)
        if q.shape != cpu_q.shape or sf.shape != cpu_sf.shape:
            raise ValueError(f"Unexpected MX layout at {stage}: {q.shape}, {sf.shape}")
        xor = q ^ cpu_q
        changed = np.count_nonzero(xor)
        if a4:
            changed = np.count_nonzero(xor & 15) + np.count_nonzero(xor >> 4)
        row = self.stats.setdefault(stage, dict(kind=kind, calls=0, codes=0, scales=0, code_diff=0, scale_diff=0))
        row["calls"] += 1
        row["codes"] += x.size
        row["scales"] += sf.size
        row["code_diff"] += int(changed)
        row["scale_diff"] += int(np.count_nonzero(sf != cpu_sf))
        if stage == "routed_swiglu" and (self.calls - 2) % 100 == 0:
            print("routed", self.routed_rows, "/", self.total, flush=True)
        return mx.unpack_weight((q, sf), weight_bits=4 if a4 else 8)

    def check(self):
        if self.routed_rows != self.total or len(self.stats) != 6 or self.stats["shared_swiglu"]["calls"] != 2:
            raise ValueError(f"Incomplete EP8 activation coverage: {self.stats}")


def generate(spec, rank):
    audit = QuantAudit(spec)
    # Scope the substitution to one synchronous reference run in this process.
    # This covers both the A4 expert_forward and A8 fp8_ffn paths.
    with patch.object(mx, "round_activation", audit):
        ref, counts, selected = lg.generate(spec, rank)
    audit.check()
    if not np.array_equal(selected, np.arange(spec["bs"])) or not np.isfinite(ref).all():
        raise ValueError("Invalid reference output")
    return ref, counts, audit.stats


def main():
    import torch
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--rank", type=int, default=int(os.getenv("RANK", "0")), choices=range(8))
    parser.add_argument("--mode", choices=["w4a4", "w4a8"])
    parser.add_argument("--batch", type=int, choices=[700, 8192])
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    torch.npu.set_device(int(os.getenv("LOCAL_RANK", args.rank)))
    for batch in [args.batch] if args.batch else [700, 8192]:
        for mode in [args.mode] if args.mode else ["w4a8", "w4a4"]:
            key = f"{mode}_{batch}_{args.rank}"
            spec = ep8_spec(mode, batch, args.rank)
            start = time.monotonic()
            print(key, "start", flush=True)
            ref, counts, stats = generate(spec, args.rank)
            np.save(args.dest / (key + ".npy"), ref, allow_pickle=False)
            meta = dict(spec=spec, rank=args.rank, counts=counts.tolist(), quantization=stats)
            (args.dest / (key + ".json")).write_text(json.dumps(meta, indent=2))
            print(key, "done", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
