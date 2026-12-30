"""The V2.3 same-layout, proportional placement and unsplit-gradient checks."""

import math

from protocol import CAPACITY, DW_RTOL, EP, EXPERTS, OUTPUTS, require, sha_id


def validate_numeric(report, config=None):
    rank = report["rank"]
    bitwise = report["bitwise_equal"]
    require(
        set(bitwise) == set(OUTPUTS) and all(value is True for value in bitwise.values()),
        f"Rank {rank} failed same-physical-layout comparison",
    )
    require(report["outputs_finite"] is True, f"Rank {rank} produced a nonfinite output")
    hashes = report["output_sha256"]
    require(
        set(hashes) == set(OUTPUTS) and all(sha_id(value) for value in hashes.values()),
        f"Rank {rank} is missing output hashes",
    )
    require(set(report["output_tensor_specs"]) == set(OUTPUTS), f"Rank {rank} incomplete tensor specs")
    grad_type = "torch.float32" if config and config["weight_grad_dtype"] == "fp32" else "torch.bfloat16"
    names = ("dw1", "dw2", "shared_dw1", "shared_dw2")
    require(report["weight_grad_dtypes"] == dict.fromkeys(names, grad_type), f"Rank {rank} gradient dtypes")
    if config and config["topk_weight_dtype"] == "fp32":
        require(
            all(
                report["output_tensor_specs"][key].get("dtype") == "torch.float32" for key in ("dtopk_weights", *names)
            ),
            f"Rank {rank} needs FP32 dP and dW",
        )
    if config and config.get("weight_provider") == "slot0" and "kernel_gap_ms" in config:
        require(
            report.get("registered_weight_phases") == {"forward": 4, "backward": 4},
            f"Rank {rank} missing Slot-0 phase registration evidence",
        )
    require(
        report["udma_stages"] == 31 and report["registered_weight_planes"] == 8,
        f"Rank {rank} missing UDMA stages or registered weight planes",
    )
    gradients = report.get("fixed_owner_dw", {})
    # Both frozen P50 plans have guests. An identity fallback cannot
    # legitimately skip the 16 independent home-gradient checks per rank.
    require(gradients and report["identity_execution"] is False, f"Rank {rank} missing unsplit dW or placement")
    require(set(gradients) == {"dw1", "dw2"}, f"Rank {rank} incomplete unsplit dW coverage")
    values = []
    for name, entries in gradients.items():
        require(
            [entry["expert"] for entry in entries] == list(range(8 * rank, 8 * rank + 8)),
            f"Rank {rank} {name} expert IDs",
        )
        for entry in entries:
            relative, absolute = entry["relative_l2"], entry["max_abs"]
            require(
                entry["nonfinite"] == 0
                and math.isfinite(absolute)
                and absolute >= 0
                and math.isfinite(relative)
                and 0 <= relative <= DW_RTOL,
                f"Rank {rank} {name} expert {entry['expert']}: rel_l2={relative}, max_abs={absolute}, "
                f"nonfinite={entry['nonfinite']}, limit={DW_RTOL}",
            )
            values.append(relative)
    return values


def validate_placement(reports, meta_path, planner, *, config=None, routes=None):
    import numpy as np

    copies = np.asarray(reports[0]["replica_copies"])
    require(
        copies.ndim == 2 and copies.shape[0] == EP and np.issubdtype(copies.dtype, np.integer), "Malformed replica map"
    )
    require(sha_id(reports[0]["plan_digest"]), "Missing plan digest")
    allocation = np.zeros((EXPERTS, EP), dtype=np.int64)
    for report in reports:
        rank = report["rank"]
        require(
            np.array_equal(copies, report["replica_copies"]) and report["plan_digest"] == reports[0]["plan_digest"],
            "Ranks disagree on placement",
        )
        counts = np.asarray(report["physical_slot_counts"])
        require(
            counts.ndim == 1
            and 8 <= counts.size <= 8 + copies.shape[1]
            and np.issubdtype(counts.dtype, np.integer)
            and np.all(counts >= 0),
            f"Invalid physical counts on rank {rank}",
        )
        allocation[rank * 8 : (rank + 1) * 8, rank] = counts[:8]
        for slot, count in enumerate(counts[8:]):
            if count:
                expert = int(copies[rank, slot])
                require(
                    0 <= expert < EXPERTS and expert // 8 != rank and not allocation[expert, rank],
                    f"Invalid guest on rank {rank}, slot {slot}",
                )
                allocation[expert, rank] = count
    totals = allocation.sum(0)
    require(
        int(totals.max()) <= (config or {}).get("max_recv_tokens", CAPACITY)
        and all(np.array_equal(report["flexbal_receive_counts"], totals) for report in reports),
        "Receive counts differ from physical slots or exceed capacity",
    )
    if config is not None and (config["hidden"], config["ffn"]) == (7168, 2560):
        from placement import expected_placement

        require(routes is not None, "The 1T placement reference requires the frozen route")
        oracle = expected_placement(routes, config["hidden"], config["ffn"], config["max_recv_tokens"])
        require(np.array_equal(copies, oracle.copies), "1T replica slots differ from independent CPU model")
        for report in reports:
            require(
                np.array_equal(report["physical_slot_counts"], oracle.execution_counts[report["rank"]]),
                f"Rank {report['rank']} 1T physical slots differ from independent CPU model",
            )
        target = oracle.allocation
    else:
        with np.load(meta_path, allow_pickle=False) as metadata:
            target = metadata["allocation_cpu"].reshape(EXPERTS, EP).copy()
    if planner == "owner_cost":
        from owner_cost import owner_cost

        target = owner_cost(target)
    require(np.array_equal(allocation, target), "Device placement differs from independent CPU model")
    return dict(
        max_received=int(totals.max()), replicas=int((copies >= 0).sum()), plan_digest=reports[0]["plan_digest"]
    )


def accuracy(reports, meta_path, planner, *, config=None, routes=None):
    require([report["rank"] for report in reports] == list(range(EP)), "Expected 32 ordered ranks")
    errors = [value for report in reports for value in validate_numeric(report, config)]
    require(len(errors) == EXPERTS * 2, "Incomplete independent dW checks")
    return dict(
        passed=True,
        checks=EP * len(OUTPUTS),
        ranks=EP,
        frames=1,
        dw_rtol=DW_RTOL,
        unsplit_dw_count=len(errors),
        max_unsplit_dw_relative_l2=max(errors, default=None),
        device_plan_matches_cpu=True,
        **validate_placement(reports, meta_path, planner, config=config, routes=routes),
    )
