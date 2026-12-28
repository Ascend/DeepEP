# Copyright (c) 2026, Lu Lu
# Modified by guofanfeng 2026

"""BF16 device accuracy against the small-operator and CPU FP64 references."""


def combine_baseline(partial, args, rank, world, device, *, group=None):
    """Move route values through Gloo, then apply the selected NPU combine."""
    import torch
    import torch.distributed as dist


    m, h = args.seq, args.hidden
    # A dense [M, TopK, 2H+1] FP32 tensor is several GiB at 8K. Reduce one
    # route slot and hidden-dimension chunk at a time. The route values remain
    # bitwise payloads under BOR, and the destination accumulates slots in the
    # same order as unpermute_routes.
    max_reduce_bytes = 128 * 1024 * 1024
    chunk_width = max(1, max_reduce_bytes // (m * 4))

    def reduce_slot(destination, slot, key):
        for begin in range(0, h, chunk_width):
            end = min(begin + chunk_width, h)
            buffer = torch.zeros((m, end - begin), dtype=torch.float32)
            for route in partial["routes"]:
                mask = (route["rows"] // m == destination) & (route["slots"] == slot)
                if bool(mask.any()):
                    rows = route["rows"][mask] % m
                    buffer[rows] = route[key][mask, begin:end].float()
            dist.reduce(buffer.view(torch.int32), dst=destination, op=dist.ReduceOp.BOR, group=group)
            yield begin, end, buffer

    def reduce_dp(destination, slot):
        buffer = torch.zeros((m, 1), dtype=torch.float32)
        for route in partial["routes"]:
            mask = (route["rows"] // m == destination) & (route["slots"] == slot)
            if bool(mask.any()):
                rows = route["rows"][mask] % m
                buffer[rows, 0] = route["dp"][mask].float()
        dist.reduce(buffer.view(torch.int32), dst=destination, op=dist.ReduceOp.BOR, group=group)
        return buffer

    if args.inference:
        for destination in range(world):
            y = None
            if destination == rank:
                weights = partial["weights"][rank * m : (rank + 1) * m].to(device=device, dtype=torch.float32)
                y = torch.empty((m, h), dtype=torch.float32, device=device)
            for slot in range(args.topk):
                for begin, end, buffer in reduce_slot(destination, slot, "y"):
                    if destination == rank:
                        term = buffer.to(device) * weights[:, slot : slot + 1]
                        if slot == 0:
                            y[:, begin:end] = term
                        else:
                            y[:, begin:end].add_(term)
            if destination == rank:
                result = {"y": y.bfloat16().cpu()}
        return result

    if partial["reference"] not in ("megamoe", "bigop", "w8a8"):
        raise ValueError(f"Unknown NPU reference: {partial['reference']}")
    if partial["topk_weight_dtype"] not in (torch.bfloat16, torch.float32):
        raise ValueError("Route-weight gradients require BF16 or FP32")

    for destination in range(world):
        y = dx = dtopk_weights = None
        if destination == rank:
            y = torch.zeros((m, h), dtype=torch.float32, device=device)
            dx = torch.zeros((m, h), dtype=torch.float32, device=device)
            dtopk_weights = torch.empty((m, args.topk), dtype=partial["topk_weight_dtype"])
        for slot in range(args.topk):
            for begin, end, buffer in reduce_slot(destination, slot, "y"):
                if destination == rank:
                    y[:, begin:end].add_(buffer.to(device))
            for begin, end, buffer in reduce_slot(destination, slot, "dx"):
                if destination == rank:
                    dx[:, begin:end].add_(buffer.to(device))
            buffer = reduce_dp(destination, slot)
            if destination == rank:
                dtopk_weights[:, slot] = buffer[:, 0].to(dtopk_weights.dtype)
        if destination == rank:
            result = {
                "dtopk_weights": dtopk_weights,
                "y": y.bfloat16().cpu(),
                "dx": dx.bfloat16().cpu(),
            }
    result.update(dw1=partial["dw1"], dw2=partial["dw2"])
    return result


def local_truth(inputs, args, rank):
    import torch.distributed as dist

    from cpu_reference import run_reference

    result = run_reference(
        inputs, rank * args.expert_per_rank, args.chunk_rows, args.swiglu_limit, forward_only=args.inference
    )
    sl = slice(rank * args.seq, (rank + 1) * args.seq)
    for name in ("y",) if args.inference else ("y", "dx", "dtopk_weights"):
        dist.all_reduce(result[name])
        result[name] = result[name][sl].clone()
    return result


def prepare_references(inputs, args, rank, world, device, mode, trace, phase):
    from npu_baseline import run_baseline

    with phase("cpu_fp64_reference"):
        truth = local_truth(inputs, args, rank)
    with phase("bigop_reference"):
        raw_baseline = combine_baseline(
            run_baseline(
                inputs,
                device,
                rank * args.expert_per_rank,
                "bf16",
                args.swiglu_limit,
                reference="bigop",
                inference=args.inference,
                trace=trace if mode == "bf16" else None,
            ),
            args,
            rank,
            world,
            device,
        )
    if args.inference or mode == "bf16":
        # Both checks use the same uncompressed small-op reference.
        mixed_baseline = raw_baseline
    else:
        with phase("megamoe_contract_reference"):
            mixed_baseline = combine_baseline(
                run_baseline(inputs, device, rank * args.expert_per_rank, mode, args.swiglu_limit, trace=trace),
                args,
                rank,
                world,
                device,
            )
    return truth, raw_baseline, mixed_baseline


def bitwise_bigop(actual, baseline):
    """Compare native bytes per element. Count an element once even if several bytes differ."""
    from precision_metrics import OUTPUTS, compare_bits

    checks = {}
    for name in OUTPUTS:
        a, b = actual[name], baseline[name]
        result = compare_bits(a, b)
        if "numel" in result:
            checks[name] = dict(
                passed=result["passed"],
                numel=result["numel"],
                mismatches=result["different_elements"],
                first_flat=result["first_flat_index"],
            )
        else:
            checks[name] = {"passed": False, "error": f"{a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"}
    return {"passed": all(check["passed"] for check in checks.values()), "outputs": checks}


def check_accuracy(values, mixed_baseline, raw_baseline, truth, expected, args, phase, output, rank):
    import torch
    from precision_metrics import evaluate, compare_bits

    with phase("precision_metrics"):
        actual = {name: value.detach().cpu().clone() for name, value in values.items()}
        result = evaluate(actual, mixed_baseline, expected, outputs=tuple(mixed_baseline))
        if args.bitwise:
            exact = {name: compare_bits(actual[name], ref) for name, ref in mixed_baseline.items()}
            exact["counts"] = compare_bits(actual["counts"], expected.to(torch.int32))
            result["bitwise"] = exact
            result["passed"] &= all(check["passed"] for check in exact.values())
        if args.bitwise_bigop:
            result["bitwise_bigop"] = bitwise_bigop(actual, raw_baseline)
            result["passed"] &= result["bitwise_bigop"]["passed"]
    if args.atk:
        with phase("atk_compare"):
            from atk_compare import DEFAULT_RATIOS, compare_with_atk

            result["atk"] = compare_with_atk(
                actual,
                raw_baseline,
                truth,
                output / f"atk_rank_{rank}",
                args.atk_ratios or DEFAULT_RATIOS,
                outputs=tuple(raw_baseline),
            )
        result["passed"] &= result["atk"]["passed"]
    return actual, result
