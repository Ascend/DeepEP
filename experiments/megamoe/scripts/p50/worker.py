# Reference and training entry points adapted from run_flexbal_training.py.
# Copyright (c) 2026, Lu Lu
"""Probe or run the static EP32-comparison protocol inside the locked image."""

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from protocol import (
    CAPACITY,
    EP,
    EXPERTS,
    KERNELS,
    OUTPUTS,
    EXTRA_BWD_FLAGS,
    FWD_FLAGS,
    SCOPES,
    workload,
    expected_masks,
    identity,
    expected_forward_flags,
    expected_transport_flags,
    json_bytes,
    phase_config,
    read_json,
    require,
    sha256,
    validate_proof,
)
from quality import accuracy


WORK = Path("/runbench")
OUT = Path("/out")
JOB = Path("/job")


def inputs(lock):
    import numpy as np

    for name, digest in lock["files"].items():
        require(sha256(WORK / name) == digest, f"Protocol file {name} differs from source lock")
    route, meta, peak = workload(lock)
    for name, key in ((route, "route_sha256"), (meta, "meta_sha256")):
        require(sha256(WORK / name) == lock[key], f"Frozen input {name} differs from source lock")
    routes = np.load(WORK / route, allow_pickle=False)
    require(
        routes.shape == (EP, 4096, 8) and routes.dtype == np.int32 and 0 <= routes.min() <= routes.max() < EXPERTS,
        "Frozen route shape, dtype or ID range is invalid",
    )
    require(np.all(np.diff(np.sort(routes, axis=-1), axis=-1) > 0), "Duplicate route within TopK")
    counts = np.stack([np.bincount(ids.ravel(), minlength=EXPERTS) for ids in routes])
    with np.load(WORK / meta, allow_pickle=False) as metadata:
        require(np.array_equal(counts, metadata["source_counts"].reshape(EP, EXPERTS)), "Source counts differ")
        total = counts.sum(0)
        require(np.array_equal(total, metadata["global_counts"].reshape(EXPERTS)), "Global counts differ")
        require(int(total.reshape(EP, 8).sum(1).max()) == peak, "Frozen native receive peak differs")
        allocation = metadata["allocation_cpu"].reshape(EXPERTS, EP)
        require(
            np.issubdtype(allocation.dtype, np.integer)
            and np.all(allocation >= 0)
            and np.array_equal(allocation.sum(1), total)
            and allocation.sum(0).max() <= lock.get("capacity", CAPACITY),
            "Invalid frozen CPU allocation",
        )
    return routes


def release_proof(kind, lock, verify_files):
    phase = read_json("/runbench-job.json")
    proof_file = JOB / "wheels" / kind / "native-proof.json"
    require(sha256(proof_file) == phase["proof_sha256"], "Unexpected proof file")
    proofs = [line for line in proof_file.read_text().splitlines() if line.startswith('{"commit"')]
    if not proofs:
        proofs = [proof_file.read_text()]
    import json

    (proof,) = map(json.loads, proofs)
    validate_proof(proof, lock)
    require(phase["kind"] == kind and phase["wheel_sha256"] == proof["wheel_sha256"], "Unexpected wheel in phase")
    if verify_files:
        (wheel,) = (JOB / "wheels" / kind).glob("*.whl")
        require(sha256(wheel) == proof["wheel_sha256"], "Wheel hash mismatch")
        for name, digest in proof["native_payload"].items():
            require(sha256(JOB / "installed" / kind / name) == digest, f"Native payload mismatch: {name}")
        import subprocess

        repo = JOB / f"source-{kind}"
        git = ["git", "-c", f"safe.directory={repo}", "-C", str(repo)]
        head, tree = subprocess.check_output(git + ["rev-parse", "HEAD", "HEAD^{tree}"], text=True).split()
        require((head, tree) == (lock["commit"], lock["tree"]), "Pinned source checkout differs")
        subprocess.run(git + ["diff", "--quiet", "HEAD", "--", "experiments/megamoe/tests"], check=True)
    return proof


def flexbal_extension():
    try:
        from deep_ep_experimental.megamoe._flexbal.api import _extension
    except ModuleNotFoundError as exc:
        # Original single-extension baselines have no _flexbal package.
        if exc.name != "deep_ep_experimental.megamoe._flexbal":
            raise
        from deep_ep_experimental.megamoe import _C

        return _C
    return _extension()


def runtime(kind, lock, *, launched=False):
    import ascend_deepep

    _C = flexbal_extension()

    require(ascend_deepep.__file__.startswith(f"/job/installed/{kind}/"), "DeepEP import escaped the locked wheel")
    require(_C.__file__.startswith(f"/job/installed/{kind}/"), "Native import escaped the locked wheel")
    require(
        _C.w8a8_balance_protocol == 5 and not hasattr(_C.BalancePlan, "publish_mx"), "Expected registered-weight ABI 5"
    )
    require(
        bool(_C.timer_enabled) == (kind == "timer")
        and bool(_C.timer_detail_enabled) == phase_config(lock, kind)["timer_detail"],
        "Wheel Timer/Detail mode mismatch",
    )
    require(callable(_C.flexbal_pipeline_masks), "Missing native pipeline evidence")
    require(
        callable(getattr(_C, "flexbal_backward_transport_flags", None)), "Missing native backward transport evidence"
    )
    require(callable(getattr(_C, "flexbal_forward_transport_flags", None)), "Missing native forward transport evidence")
    expected = expected_transport_flags(lock)
    if lock.get("train_policy"):
        require(_C.build_mode in ("w8a8_train", "full", "flexbal_train"), "Wrong wheel for FP32 replay")
        if not launched:
            require(
                not any(
                    k.startswith(("DEEPEP_MEGAMOE_FLEXBAL_FWD_", "DEEPEP_MEGAMOE_FLEXBAL_BWD_")) for k in os.environ
                ),
                "Train replay must use wheel defaults",
            )
            require(os.environ.get("DEEPEP_MEGAMOE_LAUNCH_BARRIER") == "0", "Unexpected launch barrier")
            return dict(abi=5)
    if not launched:
        for key in ("bwd_qp4", "bwd_w1_mte", *EXTRA_BWD_FLAGS, *FWD_FLAGS):
            if key not in lock:
                continue
            value = os.environ.get("DEEPEP_MEGAMOE_FLEXBAL_" + key.upper())
            require(
                not value if lock.get("automatic_transport") else value == str(int(lock[key])),
                f"Container setting differs from source lock: {key}",
            )
        return dict(abi=5)
    masks = list(_C.flexbal_pipeline_masks())
    require(masks == expected_masks(lock["pipeline"]), f"Unexpected native pipeline masks {masks}")
    flags = _C.flexbal_backward_transport_flags()
    require(
        type(flags) is int and flags == expected,
        f"Unexpected native backward transport flags {flags}, expected {expected}",
    )
    forward = _C.flexbal_forward_transport_flags()
    require(
        type(forward) is int and forward == expected_forward_flags(lock),
        f"Unexpected native forward transport flags {forward}",
    )
    return dict(
        forward_mask=masks[0],
        backward_mask=masks[1],
        backward_transport_flags=flags,
        forward_transport_flags=forward,
        abi=5,
    )


def window_sizes(config):
    """Evaluate the wheel's launch layout on CPU before admitting a device job."""
    _C = flexbal_extension()

    home = config["expert_per_rank"]
    hidden, ffn = config["hidden"], config["ffn"]
    args = (EP, 2 * home, config["seq"], config["topk"], hidden)
    forward = _C.w8a8_training_buffer_size(*args, False)
    backward = _C.w8a8_backward_buffer_size(*args, True)
    balance = _C.bf16_balance_buffer_size(EP, hidden, ffn, home, home)
    planner = _C.rank_planner_window_size(EP, home)
    align = 2 << 20
    balance_offset = (forward + backward + align - 1) // align * align
    capacity = (balance_offset + balance + planner + align - 1) // align * align
    return dict(forward=forward, backward=backward, balance=balance, planner=planner, symmetric_window_bytes=capacity)


def output_snapshot(values, digest):
    hashes = {name: digest(value) for name, value in values.items()}
    specs = {name: dict(dtype=str(value.dtype), shape=list(value.shape)) for name, value in values.items()}
    return hashes, specs


def shared_mx_activation(gate, up):
    """Unclipped shared MX oracle for both frozen source trees."""
    import torch

    class SharedMXSiLU(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate, up):
            denominator = 1.0 + torch.exp(-gate)
            ctx.save_for_backward(torch.cat((gate, up), dim=-1).float().contiguous())
            return (gate / denominator) * up

        @staticmethod
        def backward(ctx, dh):
            # Keep the independent HP expression above. Compute dZ via the
            # same CANN primitive used by torch_npu.npu_swiglu autograd.
            (gate_up,) = ctx.saved_tensors
            dz = torch.ops.npu.npu_swiglu_backward(dh.float().contiguous(), gate_up, -1)
            return dz.chunk(2, dim=-1)

    return SharedMXSiLU.apply(gate, up)


def numerical_reference(torch, state, values, plan, report, group):
    import numpy as np
    from experiments.megamoe.tests.bf16.accuracy import combine_baseline
    from experiments.megamoe.tests.w8a8.block_weights import block_quant
    from experiments.megamoe.tests.w8a8.dispatch_rebuild import digest
    from experiments.megamoe.tests.w8a8.flexbal_reference import (
        compare_home_gradients,
        owner_gradients,
        physical_inputs,
    )
    from experiments.megamoe.tests.w8a8 import training_reference as reference

    rank, args, x, dy, shared = state.rank, state.args, state.x, state.dy, state.shared
    snapshot = plan.snapshot
    observed = plan.physical_counts.detach().cpu().numpy()
    np.testing.assert_array_equal(observed, snapshot.execution_counts[rank, : len(observed)])
    ref_inputs = state.inputs
    expert_start = rank * args.expert_per_rank
    if not plan.is_identity:
        ref_inputs = physical_inputs(ref_inputs, snapshot, rank, group)
        expert_start = rank * snapshot.physical_slots

    def reference_quant(weight):
        return block_quant(weight)[:2]

    dw_dtype = torch.float32 if args.weight_grad_dtype == "fp32" else torch.bfloat16

    def routed(data, begin):
        return reference.run_reference(
            data,
            x.device,
            begin,
            args.save_gmm1_output,
            args.swiglu_limit,
            x_wire="mxfp8",
            weight_quant=reference_quant,
            weight_grad_dtype=dw_dtype,
        )

    partial = routed(ref_inputs, expert_start)
    if not plan.is_identity:
        owner_gradients(partial, snapshot, rank, group)
        np.testing.assert_array_equal(
            ref_inputs["ids"].reshape(EP, args.seq, args.topk)[rank].numpy(), plan.physical_ids.cpu().numpy()
        )
    expected = combine_baseline(partial, args, rank, EP, x.device, group=group)
    expected["counts"] = partial["counts"].int()

    # Frozen releases before PR #38 used plain SwiGluGrad without clipping.
    dual_axis = hasattr(reference, "_dual_axis_backward")
    legacy = not dual_axis and not args.swiglu_limit
    report["shared_gradient_reference"] = (
        "dual_axis" if dual_axis else "npu_swiglu_backward.fp32" if legacy else "clipped_swiglu"
    )
    sy, sdx, sdw1, sdw2 = reference.run_shared_mx_reference(
        x,
        *shared,
        dy,
        args.swiglu_limit,
        weight_quant=reference_quant,
        weight_grad_dtype=dw_dtype,
        save_mode="bf16",
        dx_mode="merged",
        backward_activation=shared_mx_activation if legacy else None,
    )
    expected["y"] = (expected["y"].float() + sy.detach().cpu().float()).bfloat16()
    expected["dx"] = (expected["dx"].float() + sdx.cpu().float()).bfloat16()
    expected["shared_dw1"], expected["shared_dw2"] = sdw1.cpu(), sdw2.cpu()
    hashes, specs = output_snapshot(values, digest)
    reference_hashes = {name: digest(expected[name]) for name in values}
    matches = {
        name: value.dtype == expected[name].dtype
        and value.shape == expected[name].shape
        and hashes[name] == reference_hashes[name]
        for name, value in values.items()
    }

    def relative_l2(name):
        error = reference = 0.0
        actual = values[name].detach().reshape(-1)
        target = expected[name].detach().reshape(-1)
        if actual.numel() != target.numel():
            return None
        for a, b in zip(actual.split(1 << 20), target.split(1 << 20), strict=True):
            b = b.cpu().double()
            reference += b.square().sum().item()
            error += (a.cpu().double() - b).square().sum().item()
        return (error / reference) ** 0.5 if reference > 0 else None

    def finite(value):
        return not value.is_floating_point() or all(
            torch.isfinite(chunk.cpu().float()).all().item() for chunk in value.detach().reshape(-1).split(1 << 20)
        )

    report.update(
        physical_slot_counts=observed.tolist(),
        flexbal_receive_counts=snapshot.receive_counts.tolist(),
        replica_copies=snapshot.copies.tolist(),
        plan_digest=snapshot.digest,
        identity_execution=plan.is_identity,
        output_sha256=hashes,
        output_tensor_specs=specs,
        outputs_finite=all(map(finite, values.values())),
        weight_grad_dtypes={name: str(values[name].dtype) for name in OUTPUTS if "dw" in name},
        reference_sha256=reference_hashes,
        bitwise_equal=matches,
        mismatch_relative_l2={name: relative_l2(name) for name in ("dx", "shared_dw1") if not matches[name]},
    )
    expected = partial = ref_inputs = None
    if not plan.is_identity:
        fixed = routed(state.inputs, rank * args.expert_per_rank)
        report["fixed_owner_dw"] = compare_home_gradients(values, fixed, rank * args.expert_per_rank)


def event_samples(torch, dist, args, forward, backward):
    for _ in range(args.warmup):
        backward(forward()[0])
        torch.npu.synchronize()
    dist.barrier()
    samples = {scope: [] for scope in SCOPES}
    for _ in range(args.loops):
        start, mid, end = (torch.npu.Event(enable_timing=True) for _ in range(3))
        start.record()
        y, _ = forward()
        mid.record()
        backward(y)
        end.record()
        end.synchronize()
        for scope, a, b in zip(SCOPES, (start, mid, start), (mid, end, end), strict=True):
            samples[scope].append(a.elapsed_time(b))
    return samples


def aligned_entry(torch, dist, group, gap_ms):
    torch.npu.synchronize()
    time.sleep(gap_ms / 1000.0)
    dist.barrier(group=group)


def aligned_profile(torch, dist, group, args, path, forward, backward):
    # Both wheels must run the same controller-owned cadence. A source checkout's
    # own finish_previous can already contain a sleep or no sleep at all.
    from torch_npu import profiler
    from experiments.megamoe.tests.training_kernel_benchmark import device_entry, extract_intervals

    activities = [profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU]
    with device_entry("device"), profiler.profile(activities=activities) as prof:
        for _ in range(args.warmup + args.loops):
            aligned_entry(torch, dist, group, args.kernel_gap_ms)
            output, _ = forward()
            aligned_entry(torch, dist, group, args.kernel_gap_ms)
            backward(output)
            del output
        torch.npu.synchronize()
    prof.export_chrome_trace(str(path))
    intervals = extract_intervals(read_json(path), KERNELS, args.warmup, args.loops, "device")
    path.with_suffix(".intervals.json").write_bytes(json_bytes(intervals))
    return {scope: [duration / 1000 for _, duration in intervals[scope]] for scope in KERNELS}


def benchmark(torch, dist, group, report_group, lock, proof, routes, kind):
    from deep_ep_experimental.megamoe import SymmBuffer, fp8_fp4_mega_moe, prepare_w8a8_weights
    from experiments.megamoe.tests.bf16.test_mega_moe import make_inputs
    from experiments.megamoe.tests.training_kernel_benchmark import device_entry, finish_previous, profile_calls
    from experiments.megamoe.tests.w8a8.dispatch_rebuild import digest

    config = phase_config(lock, kind)
    # The planner switch under test is native; the public API drives the base device planner.
    args = SimpleNamespace(**config, inference=False)
    rank = group.rank()
    data = make_inputs(args, rank, EP, global_tokens=True)
    data["ids"] = torch.from_numpy(routes).flatten(0, 1)
    data["all_counts"] = torch.bincount(data["ids"].long().flatten(), minlength=EXPERTS)
    data["source_to_destination_rows"] = torch.stack(
        [torch.bincount(frame.long().flatten() // 8, minlength=EP) for frame in data["ids"].view(EP, 4096, 8)]
    )
    local = slice(rank * args.seq, (rank + 1) * args.seq)
    x, ids, p, dy = (data[name][local].npu() for name in ("x", "ids", "p", "dy"))
    require(
        p.dtype == (torch.float32 if args.topk_weight_dtype == "fp32" else torch.bfloat16),
        "Input routing dtype differs from source lock",
    )
    w1, w2 = (data[name].to(device=x.device, dtype=torch.bfloat16) for name in ("w1", "w2"))
    generator = torch.Generator().manual_seed(args.seed + 758)
    shared = tuple(
        (torch.randn(shape, generator=generator) / (shape[-1] ** 0.5)).bfloat16().npu()
        for shape in ((1, 2 * args.ffn, args.hidden), (1, args.hidden, args.ffn))
    )
    weights = (w1, w2, *shared)
    for tensor in (x, p, *weights):
        tensor.requires_grad_()
    train = bool(lock.get("train_policy"))
    dw_dtype = torch.float32 if args.weight_grad_dtype == "fp32" else torch.bfloat16
    op = SymmBuffer(
        group,
        EXPERTS,
        args.seq,
        args.topk,
        args.hidden,
        args.ffn,
        mma_type="fp8xfp8",
        ranks_per_node=8,
        need_grad=True,
        num_shared_experts=1,
        shared_precision="mxfp8",
        shared_weight_quant="2d",
        symmetric_weight_layers=1,
        save_shared_gate_up=True,
        max_recv_tokens=None if train else CAPACITY,
        gmm1_save_type=args.save_gmm1_output,
        save_dispatched_x=False,
        dispatch_bf16=False,
        flexbal=True,
        flexbal_proportional=True,
        flexbal_planner="device",
        fuse_shared_and_redispatch=True,
        forward_dispatch="udma",
        forward_combine="udma",
        backward_redispatch="udma",
        backward_dispatch="udma",
        backward_combine="udma",
    )
    try:
        require(op.max_recv_tokens == args.max_recv_tokens, "Effective capacity differs from the replay")
        if hasattr(args, "shared_gmm1_save_type"):
            require(op.shared_gmm1_save_type == args.shared_gmm1_save_type, "Unexpected shared save mode")
        registered = {}

        def prepare(phase):
            snapshot = prepare_w8a8_weights(
                w1,
                w2,
                weight_quant="2d",
                sym_buffer=op,
                symmetric_layer=0,
                shared_weights=shared,
                **({"phase": phase} if train else {}),
            )
            if phase not in registered:
                planes = tuple(
                    t for weight in snapshot for t in (*(weight.forward_pair or ()), *(weight.dgrad_pair or ()))
                )
                registered[phase] = len(op._symmetric_weight_addresses(planes))
            return snapshot

        def provider():
            return prepare("backward"), None

        prepared = None if train else prepare("both")
        op.x, op.topk_idx, op.topk_weights = x, ids, p
        op.prepare(args.seq)
        slab = torch.empty(sum(weight.numel() for weight in weights), dtype=dw_dtype, device=x.device)
        views = tuple(
            dest.view(weight.shape)
            for dest, weight in zip(slab.split([weight.numel() for weight in weights]), weights, strict=True)
        )

        def forward(with_counts=False):
            y = torch.empty_like(x)
            counts = torch.zeros(8, dtype=torch.int32, device=x.device) if with_counts else None
            fp8_fp4_mega_moe(
                y,
                w1,
                w2,
                op,
                *shared,
                cumulative_local_expert_recv_stats=counts,
                activation_clamp=args.swiglu_limit,
                prepared_weights=prepare("forward") if train else prepared,
                weight_grad_dtype=dw_dtype,
                weight_grad_out=views,
                **({"backward_weights_provider": provider} if train else {}),
            )
            return y, counts

        def backward(y):
            return (*torch.autograd.grad(y, (x, p), dy), *views)

        report = dict(rank=rank, udma_stages=op._udma_stages, symmetric_window_bytes=op._runtime.native.capacity)
        y, counts = forward(True)
        plan = op.last_plan
        values = dict(zip(OUTPUTS, (y, counts, *backward(y)), strict=True))
        if train:
            require(registered == {"forward": 4, "backward": 4}, "Slot-0 provider registration failed")
            report["registered_weight_phases"] = dict(registered)
        report["registered_weight_planes"] = sum(registered.values())
        native = report["native"] = runtime(kind, lock, launched=True)
        state = SimpleNamespace(args=args, x=x, dy=dy, shared=shared, inputs=data, rank=rank)
        numerical_reference(torch, state, values, plan, report, report_group)
        del y, counts, plan, values, data, state

        reports = [None] * EP
        dist.all_gather_object(reports, report, group=report_group)
        if rank == 0:
            (OUT / "checks.json").write_bytes(json_bytes(reports))
        gate = accuracy(reports, WORK / workload(lock)[1], lock["planner"], config=config, routes=routes)
        require(all(item["native"] == native for item in reports), "Ranks disagree on native pipeline")
        del reports
        if rank == 0:
            (OUT / "accuracy_before_warmup.json").write_bytes(json_bytes(gate))
            print("EP32_ACCURACY_PASS_BEFORE_WARMUP", flush=True)

        # Read the last launch outside Event, profiler and Timer measurement windows.
        report["transport_samples"] = {}
        report["forward_samples"] = {}

        def check_launch(stage):
            observed = runtime(kind, lock, launched=True)
            require(observed == native, f"Native pipeline changed during {stage}")
            report["forward_samples"][stage] = observed["forward_transport_flags"]
            report["transport_samples"][stage] = observed["backward_transport_flags"]

        if kind == "perf":
            with device_entry("host"):
                report["event_ms"] = event_samples(torch, dist, args, forward, backward)
            check_launch("event")
            (OUT / f"rank_{rank}_events.json").write_bytes(json_bytes(report["event_ms"]))
        profile = OUT / f"rank_{rank}_profiler.json"
        if "kernel_gap_ms" in config:
            report["kernel_ms"] = aligned_profile(torch, dist, report_group, args, profile, forward, backward)
        else:
            report["kernel_ms"] = profile_calls(lambda: forward()[0], backward, KERNELS, args, profile, report_group)
        check_launch("kernel")
        report["kernel_ms"]["complete"] = [
            a + b for a, b in zip(report["kernel_ms"]["forward"], report["kernel_ms"]["backward"], strict=True)
        ]
        report["kernel_alignment"] = "device_barrier_before_native_launch"

        if kind == "timer":
            from deep_ep_experimental.megamoe.timer.bf16.capture import TimerCapture

            def before_kernel():
                if "kernel_gap_ms" in config:
                    aligned_entry(torch, dist, report_group, args.kernel_gap_ms)
                else:
                    finish_previous(report_group)

            def snapshot():
                before_kernel()
                out, recv = forward(True)
                before_kernel()
                return output_snapshot(dict(zip(OUTPUTS, (out, recv, *backward(out)), strict=True)), digest)

            with device_entry("host"):
                host = snapshot()
            with device_entry("device"):
                plain = snapshot()
                with TimerCapture(op) as capture:
                    timed = snapshot()
            check_launch("timer")
            manifest = capture.export(OUT / "timer", parse=False)
            for library in manifest["libraries"].values():
                path = Path(library["path"]).resolve().relative_to(JOB / "installed" / kind).as_posix()
                require(
                    proof["native_payload"].get(path) == library["sha256"],
                    "Timer used an unverified native payload: " + path,
                )
            report.update(
                entry_exact=plain == host,
                timer_exact=plain == timed,
                timer_output_sha256=timed[0],
                timer_output_tensor_specs=timed[1],
                timer_plan_digest=op.last_plan.snapshot.digest,
            )

        reports = [None] * EP
        dist.all_gather_object(reports, report, group=report_group)
        passed = kind != "timer" or all(item["entry_exact"] and item["timer_exact"] for item in reports)
        if rank == 0:
            (OUT / "report.json").write_bytes(
                json_bytes(
                    dict(
                        passed=passed,
                        ep=EP,
                        config=config,
                        ranks=reports,
                        guard=gate,
                        source=identity(lock),
                        wheel_sha256=proof["wheel_sha256"],
                    )
                )
            )
        require(passed, "Timer instrumentation changed results")
    finally:
        op.destroy()


def main(kind, action):
    lock = read_json(WORK / "source_lock.json")
    proof = release_proof(kind, lock, action == "probe")
    routes = inputs(lock)
    checkout = JOB / f"source-{kind}"
    sys.path.extend((str(checkout), str(checkout / "experiments/megamoe/tests/bf16")))
    import torch
    import torch_npu  # noqa: F401 - Registers the NPU backend, including in the no-device import probe.

    native = runtime(kind, lock)
    if action == "probe":
        # The BF16 reference imports its combine helper by its suite-local name.
        from npu_baseline import unpermute_routes
        from experiments.megamoe.tests.bf16.test_mega_moe import make_inputs
        from experiments.megamoe.tests.training_kernel_benchmark import device_entry, extract_intervals, profile_calls
        from experiments.megamoe.tests.w8a8.flexbal_reference import physical_inputs

        require(
            all(
                map(
                    callable,
                    (unpermute_routes, make_inputs, device_entry, extract_intervals, profile_calls, physical_inputs),
                )
            ),
            "Pinned reference helpers unavailable",
        )
        from experiments.megamoe.tests.w8a8 import training_reference as reference

        if phase_config(lock, kind)["swiglu_limit"] or hasattr(reference, "_dual_axis_backward"):
            import shutil
            from cann_ops_nn import clipped_swiglu, clipped_swiglu_grad

            require(
                callable(clipped_swiglu) and callable(clipped_swiglu_grad) and shutil.which("ninja"),
                "SwiGLU reference needs cann_ops_nn and ninja",
            )
        node = os.environ["P50_NODE"]
        require(node in lock["nodes"], "Invalid node in probe")
        sizes = window_sizes(phase_config(lock, kind))
        (OUT / f"probe-{node}.json").write_bytes(
            json_bytes(
                dict(
                    native=native,
                    source=identity(lock),
                    wheel_sha256=proof["wheel_sha256"],
                    window=sizes,
                )
            )
        )
        print("NATIVE_LOAD_OK", json_bytes(dict(native=native, window=sizes)).decode().strip(), flush=True)
        return
    import torch.distributed as dist

    require((os.environ["WORLD_SIZE"], os.environ["LOCAL_WORLD_SIZE"]) == (str(EP), "8"), "EP32 required")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        benchmark(torch, dist, dist.group.WORLD, dist.new_group(backend="gloo"), lock, proof, routes, kind)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    require(
        len(sys.argv) == 3 and sys.argv[1] in ("perf", "timer") and sys.argv[2] in ("probe", "run"),
        "usage: worker.py perf|timer probe|run",
    )
    main(*sys.argv[1:])
