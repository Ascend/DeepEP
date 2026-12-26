"""CPU Golden with just the BF16 SwiGLU on NPU, fixed EP8 LatentMegaMoE cases.

The three phases let CPU matrix products run without reserving any NPU.
Intermediates are independent of the fused outputs and CPU cache.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import latent_golden as lg
import mx_dot
from hybrid_golden import ep8_spec
from deep_ep_experimental.latent_megamoe import reference as mx


def pack(x):
    return (mx.bf16(x).view(np.uint32) >> 16).astype(np.uint16)


def unpack(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def digest(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def segments(ids):
    """Stable expert-major rows, then shared experts 0 and 1."""
    start = 0
    for e in np.unique(ids):
        rows, slots = np.where(ids == e)
        yield int(e), rows, slots, slice(start, start + len(rows))
        start += len(rows)
    for e in range(2):
        yield e, None, None, slice(start, start + len(ids))
        start += len(ids)


def matrix(case, expert, shared, layer):
    if shared:
        pair = tuple(x[expert] for x in case[f"shared_l{layer}_weights"])
        return mx.unpack_weight(pair, weight_bits=8)
    pair = lg.routed_weights(expert, 2048, 2048, 4)[layer - 1]
    return mx.unpack_weight(pair, weight_bits=4)


def gemm(x, w, a4):
    return mx.bf16(x @ w.T if a4 else mx_dot.matmul(x, w))


def prepare(dest, spec, rank):
    case, ids, _ = lg.inputs(spec, rank)
    x = mx.bf16(case["x"])
    a4 = spec["mode"] == "w4a4"
    z = lg.project(x, case["routed_expert_down_proj"])
    routed = mx.round_activation(z, "fp4" if a4 else "fp8")
    shared = mx.round_activation(x, "fp8")
    first = np.lib.format.open_memmap(
        dest / "first.npy", mode="w+", dtype=np.uint16, shape=(ids.size + 2 * len(ids), 4096)
    )
    for e, rows, _, sl in segments(ids):
        w = matrix(case, e, rows is None, 1)
        inp = shared if rows is None else routed[rows]
        first[sl] = pack(gemm(inp, w, a4 and rows is not None))
        if rows is not None and e % 144 == 0:
            print(dest.name, e, flush=True)
    first.flush()
    meta = dict(spec=spec, rank=rank, first=digest(first), ids=digest(ids))
    (dest / "first.json").write_text(json.dumps(meta))


def load_stage(dest, spec, rank, stage, width):
    meta = json.loads((dest / f"{stage}.json").read_text())
    a = np.load(dest / f"{stage}.npy", mmap_mode="r", allow_pickle=False)
    if (
        meta["spec"] != spec
        or meta["rank"] != rank
        or a.dtype != np.uint16
        or a.shape != (spec["bs"] * 18, width)
        or digest(a) != meta[stage]
    ):
        raise ValueError(f"{dest}: mismatched {stage}")
    return a, meta


def activate(dest, spec, rank):
    import torch
    import torch_npu

    torch.npu.set_device(rank)
    first, meta = load_stage(dest, spec, rank, "first", 4096)
    y = np.lib.format.open_memmap(dest / "activated.npy", mode="w+", dtype=np.uint16, shape=(len(first), 2048))
    # Both routed and shared inputs are BF16 [gate | up]. Only the activation runs on device.
    for start in range(0, len(first), 4096):
        sl = slice(start, start + 4096)
        host = torch.from_numpy(first[sl].copy().view(np.int16)).view(torch.bfloat16)
        result = torch_npu.npu_swiglu(host.npu(), dim=-1)
        if result.dtype != torch.bfloat16 or result.shape != y[sl].shape:
            raise ValueError("Unexpected npu_swiglu output")
        y[sl] = result.view(torch.int16).cpu().numpy().view(np.uint16)
    y.flush()
    meta.update(activated=digest(y), operator="torch_npu.npu_swiglu")
    (dest / "activated.json").write_text(json.dumps(meta))


def second_layer(first, activated, weight, a4, stats):
    gate, up = np.split(unpack(first), 2, axis=1)
    cpu = mx.bf16(gate / (1 + np.exp(np.clip(-gate, -80, 80))) * up)
    device = unpack(activated)
    dtype = "fp4" if a4 else "fp8"
    q = mx.round_activation(device, dtype)
    result = gemm(q, weight, a4)
    # A separate pure CPU control can reuse GMM2 rows whose decoded input is identical.
    q_cpu = mx.round_activation(cpu, dtype)
    delta = q_cpu.view(np.uint32) != q.view(np.uint32)
    mask = delta.any(axis=1)
    control = result.copy()
    if mask.any():
        if a4:
            control = gemm(q_cpu, weight, True)
        else:
            control[mask] = gemm(q_cpu[mask], weight, False)
    stats["elements"] += activated.size
    stats["bf16_diff"] += int(np.count_nonzero(pack(cpu) != activated))
    stats["decoded_diff"] += int(delta.sum())
    return result, control


def combine(slots, prob):
    total = np.zeros(slots.shape[1:], dtype=np.float32)
    for i, packed in enumerate(slots):
        total += unpack(packed) * prob[:, i, None]
    return mx.bf16(total)


def finish(dest, spec, rank):
    first, meta = load_stage(dest, spec, rank, "first", 4096)
    act, trace = load_stage(dest, spec, rank, "activated", 2048)
    case, ids, prob = lg.inputs(spec, rank)
    if digest(ids) != meta["ids"] or trace["first"] != meta["first"] or trace["operator"] != "torch_npu.npu_swiglu":
        raise ValueError("Inputs or activation provenance changed")
    a4 = spec["mode"] == "w4a4"
    stats = {k: dict(elements=0, bf16_diff=0, decoded_diff=0) for k in ("routed", "shared")}
    slots = np.empty((2, ids.shape[1], len(ids), 2048), dtype=np.uint16)
    shared = np.zeros((2, len(ids), 4352), dtype=np.float32)
    for e, rows, indices, sl in segments(ids):
        w = matrix(case, e, rows is None, 2)
        branch = "shared" if rows is None else "routed"
        pair = second_layer(first[sl], act[sl], w, a4 and rows is not None, stats[branch])
        for i, values in enumerate(pair):
            if rows is None:
                shared[i] += values
            else:
                slots[i, indices, rows] = pack(values)
        if rows is not None and e % 144 == 0:
            print(dest.name, e, flush=True)
    gamma = mx.bf16(case["routed_expert_norm"])
    routed = [lg.project(lg.normalize(combine(v, prob), gamma), case["routed_expert_up_proj"]) for v in slots]
    shared = mx.bf16(shared)
    outputs = {}
    for name, r, s in [("hybrid", 0, 0), ("cpu", 1, 1), ("route_only", 0, 1), ("shared_only", 1, 0)]:
        y = pack(routed[r] + shared[s])
        np.save(dest / f"{name}.npy", y, allow_pickle=False)
        outputs[name] = digest(y)
    trace.update(stats=stats, outputs=outputs)
    (dest / "result.json").write_text(json.dumps(trace, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "activate", "finish"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--rank", type=int, required=True, choices=range(8))
    parser.add_argument("--mode", choices=("w4a8", "w4a4"))
    parser.add_argument("--batch", type=int, choices=(700, 8192))
    args = parser.parse_args()
    run = {"prepare": prepare, "activate": activate, "finish": finish}[args.phase]
    for batch in [args.batch] if args.batch else [700, 8192]:
        for mode in [args.mode] if args.mode else ["w4a8", "w4a4"]:
            spec = ep8_spec(mode, batch, args.rank)
            dest = args.root / f"{mode}_{batch}_{args.rank}"
            dest.mkdir(exist_ok=True, parents=True)
            print(dest, args.phase, flush=True)
            run(dest, spec, args.rank)
            print(dest, "done", flush=True)


if __name__ == "__main__":
    main()
