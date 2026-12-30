"""Training checks for an initialized BF16 fast buffer, outside timing windows."""

import time


def check_replay(buffer, x, ids, probabilities, dy, masters, shared, *, clamp=10.0, capture_dir=None, cost_report=None):
    """Match identical physical plans before/after overwriting slot 0; exercise both layouts."""
    from unittest.mock import patch
    import torch

    from deep_ep_experimental.megamoe import fast_bf16_mega_moe
    from deep_ep_experimental.megamoe.timer.bf16.capture import TimerCapture

    def cool():
        torch.npu.synchronize()
        time.sleep(0.0021)

    def pair(seq, transposed):
        return tuple(t.transpose(1, 2).contiguous() if transposed else t for t in seq)

    # Rotate entire expert owners so that a second forward cannot reuse the first plan.
    routes = (ids, (ids + buffer.home_experts) % buffer.num_experts)

    def invoke(slot, local, version, transposed, provider=None):
        z = (x.detach() * (1.0 if version == 1 else 0.5)).requires_grad_()
        p = probabilities.detach().requires_grad_()
        dst = tuple(torch.empty_like(w, requires_grad=False) for w in (*slot, *local))
        kwargs = {} if provider is None else dict(backward_weights_provider=provider, weight_version=version)
        cool()
        y = fast_bf16_mega_moe(
            z,
            routes[version - 1],
            p,
            *slot,
            buffer,
            activation_clamp=clamp,
            weight_grad_out=dst,
            shared_l1_weights=local[0],
            shared_l2_weights=local[1],
            weight_layout="megatron" if transposed else "canonical",
            **kwargs,
        )
        return y, z, p, dst, buffer.last_counts.detach().clone()

    def finish(graph, transposed):
        y, z, p, dst, counts = graph
        cool()
        dx, dp = torch.autograd.grad(y, (z, p), dy)
        assert all(w.dtype == torch.bfloat16 for w in dst)
        return tuple(t.detach().cpu() for t in (y, dx, dp, *pair(dst, transposed), counts))

    def matches(left, right, label):
        # Exchange errors before the next round's first rank collective.
        errors = []
        for name, a, b in zip(("y", "dx", "dp", "dw1", "dw2", "sdw1", "sdw2", "counts"), left, right):
            if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                errors.append(name)
        problems = buffer.group.all_gather(errors, label)
        if any(problems):
            raise AssertionError(f"{label} mismatched ranks: {problems}")

    # Stage a second version with different data, not just a different callback ID.
    weights = tuple(w.detach().to(x.device) for w in (*masters, *shared))

    def restore(slot, local, version, transposed):
        with torch.no_grad():
            for dst, src in zip((*slot, *local), weights):
                dst.copy_(src.transpose(1, 2) if transposed else src)
                if version == 2:
                    dst.neg_()

    baseline = []
    for transposed in (False, True):
        slot = buffer.allocate_symmetric_weights(megatron=transposed)
        local = tuple(torch.empty_like(t, requires_grad=True) for t in pair(shared, transposed))
        for version in (1, 2):
            restore(slot, local, version, transposed)
            actual = finish(invoke(slot, local, version, transposed), transposed)
            if transposed:
                matches(baseline[version - 1], actual, f"layout {version}")
            else:
                baseline.append(actual)
        pending, restored = [], []
        for version in (1, 2):
            restore(slot, local, version, transposed)

            def provider(v=version):
                restored.append(v)
                restore(slot, local, v, transposed)
                return slot, local, v

            pending.append(invoke(slot, local, version, transposed, provider))
        for version in (2, 1):
            matches(baseline[version - 1], finish(pending.pop(), transposed), f"provider {transposed} {version}")

        if restored != [2, 1]:
            raise AssertionError(f"unexpected provider order: {restored}")

    slot = buffer.allocate_symmetric_weights()
    local = tuple(torch.empty_like(t) for t in shared)
    restore(slot, local, 1, False)
    if capture_dir:
        op = buffer._buffer
        native = op._plan
        capture = TimerCapture(op)

        class Recorded:
            def forward(self, *args, **kwargs):
                result = native.forward(*args[:9], True, *args[10:], **kwargs)
                capture.forward = result.timer
                return result

            def backward(self, *args, **kwargs):
                result = native.backward(*args[:10], True, *args[11:], **kwargs)
                capture.backward = result.timer
                return result

        with patch.object(op, "_plan", Recorded()):
            recorded = finish(invoke(slot, local, 1, False), False)
        torch.npu.synchronize()
        matches(baseline[0], recorded, "timer on/off")
        rank = buffer.group.rank()
        print("TIMER_MATCH", rank, flush=True)
        # Finish both device reads before starting filesystem traffic.
        capture.forward = capture.forward.detach().cpu()
        capture.backward = capture.backward.detach().cpu()
        print("TIMER_D2H", rank, flush=True)
        buffer.group.barrier("timer reads complete")
        capture.export(capture_dir, parse=False)
        print("TIMER_EXPORTED", rank, flush=True)
    if cost_report:
        import json
        from pathlib import Path
        import statistics

        # Measure a single call, separating layout cost from explicit slot refill.
        # The framework prepares its master tensors in the selected layout outside timing.
        def sample(transposed, refill):
            src = pair(weights, transposed)
            slot = buffer.allocate_symmetric_weights(megatron=transposed)
            local = tuple(torch.empty_like(t) for t in src[2:])
            dst = tuple(torch.empty_like(t) for t in src)
            layout = "megatron" if transposed else "canonical"

            def provider():
                with torch.no_grad():
                    for out, master in zip((*slot, *local), src):
                        out.copy_(master)
                return slot, local, 1

            provider()
            options = dict(backward_weights_provider=provider, weight_version=1) if refill else {}
            z, p = x.detach().requires_grad_(), probabilities.detach().requires_grad_()
            times = []
            for step in range(7):
                events = [torch.npu.Event(enable_timing=True) for _ in range(4)]
                cool()
                buffer.group.barrier("cost start")
                if step == 2:
                    torch.npu.reset_peak_memory_stats()
                    allocated = torch.npu.memory_allocated()
                events[0].record()
                y = fast_bf16_mega_moe(
                    z,
                    routes[0],
                    p,
                    *slot,
                    buffer,
                    activation_clamp=clamp,
                    weight_grad_out=dst,
                    shared_l1_weights=local[0],
                    shared_l2_weights=local[1],
                    weight_layout=layout,
                    **options,
                )
                events[1].record()
                cool()
                events[2].record()
                dx, dp = torch.autograd.grad(y, (z, p), dy)
                events[3].record()
                torch.npu.synchronize()
                if step >= 2:
                    f = events[0].elapsed_time(events[1])
                    b = events[2].elapsed_time(events[3])
                    times.append((f, b, f + b))
                if step == 6:
                    peak = torch.npu.max_memory_allocated()
                    actual = (y, dx, dp, *pair(dst, transposed), buffer.last_counts)
                    matches(baseline[0], tuple(t.detach().cpu() for t in actual), f"cost {layout} {refill}")
                del y, dx, dp
            ranks = buffer.group.all_gather(dict(ms=times, live=allocated, peak=peak), "cost metrics")
            return dict(
                layout=layout,
                refill=refill,
                p50_ms=[statistics.median(max(r["ms"][i][j] for r in ranks) for i in range(5)) for j in range(3)],
                allocator_peak_bytes=max(r["peak"] for r in ranks),
                allocator_extra_bytes=max(r["peak"] - r["live"] for r in ranks),
                ranks=ranks,
            )

        samples = [sample(t, refill) for t, refill in ((False, False), (True, False), (True, True))]
        if buffer.group.rank() == 0:
            Path(cost_report).write_text(json.dumps(samples, indent=2), encoding="utf-8")
    return {"layouts": 2, "reverse_graphs": 4, "outputs_per_graph": 8, "timer": bool(capture_dir)}


def main():
    import argparse
    import os

    import numpy as np
    import torch
    import torch_npu  # noqa: F401
    from deep_ep_experimental.megamoe import BalancedBF16Buffer, StoreGroup

    parser = argparse.ArgumentParser(description="200B BF16 two-layer, one-slot replay")
    parser.add_argument("routes", help="int32/int64 [world, M, 8] NPY with logical expert IDs")
    parser.add_argument("--redispatch-x", action="store_true")
    parser.add_argument("--routed-save", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--shared-save", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--capture-dir", help="Empty directory shared by all ranks, Timer wheel only")
    parser.add_argument("--cost-report", help="Write a short Event and allocator comparison on rank 0")
    args = parser.parse_args()
    if args.capture_dir and args.cost_report:
        parser.error("collect costs separately with a Timer OFF build")
    routes = np.load(args.routes, allow_pickle=False)
    world = int(os.environ["WORLD_SIZE"])
    if (
        world not in (8, 16, 32, 64)
        or routes.ndim != 3
        or routes.shape[0] != world
        or routes.shape[2] != 8
        or routes.dtype.kind not in "iu"
        or not routes.shape[1]
    ):
        parser.error("expected integer [world, M, 8] routes, EP8/16/32/64")
    if routes.min() < 0 or routes.max() >= 256 or np.any(np.diff(np.sort(routes, axis=-1), axis=-1) == 0):
        parser.error("IDs must be in [0,256) with no repeated expert within a token")

    local = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local)
    device = torch.device(f"npu:{local}")
    group = StoreGroup.from_env(timeout=300, bf16=True)
    buffer = None
    try:
        m, h, f = routes.shape[1], 3584, 1792
        rng = torch.Generator().manual_seed(20261130 + group.rank())

        def tensor(*shape):
            return torch.randn(shape, generator=rng).to(device, torch.bfloat16)

        def pair(n):
            return tensor(n, 2 * f, h) / h**0.5, tensor(n, h, f) / f**0.5

        print("SLOT_START", group.rank(), flush=True)
        buffer = BalancedBF16Buffer.fast(
            group,
            256,
            m,
            8,
            h,
            f,
            max_recv_tokens=None,
            timeout=300,
            redispatch_x=args.redispatch_x,
            gmm1_save_type=args.routed_save,
            shared_gmm1_save_type=args.shared_save,
        )
        ids = torch.from_numpy(routes[group.rank()].astype(np.int32)).to(device)
        p = torch.rand(m, 8, generator=rng)
        stats = check_replay(
            buffer,
            tensor(m, h),
            ids,
            (p / p.sum(1, keepdim=True)).to(device),
            tensor(m, h),
            pair(256 // world),
            pair(1),
            capture_dir=args.capture_dir,
            cost_report=args.cost_report,
        )
        group.barrier("replay complete")
        if group.rank() == 0:
            print("PASS", stats, flush=True)
    except Exception as exc:
        group.abort(str(exc))
        raise
    finally:
        if buffer is not None:
            buffer.destroy()
        group.close()


if __name__ == "__main__":
    main()
