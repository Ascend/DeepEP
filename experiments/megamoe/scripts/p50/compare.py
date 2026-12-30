"""Apply the EP32 performance gate to completed A/A and A/B run pairs."""

import argparse
import math
from pathlib import Path
from statistics import median

from protocol import (
    CURRENT_BASELINE,
    CURRENT_REPLAY,
    EP,
    EXTRA_BWD_FLAGS,
    FWD_FLAGS,
    OUTPUTS,
    SCOPES,
    TRAIN_POLICIES,
    identity,
    json_bytes,
    phase_config,
    read_json,
    require,
)


METRICS = tuple(
    (scope, phase, quantile)
    for scope in ("event", "main_kernel")
    for phase in SCOPES
    for quantile in ("p50_ms", "p95_ms")
)


def load_run(root):
    summary = read_json(root / "summary.json")
    verified = read_json(root / "perf/verified.json")
    raw = read_json(root / "perf/raw/report.json")
    require(
        summary["status"] == "passed"
        and summary["performance_verified"] is True
        and summary["release"]["perf"] is True
        and verified["passed"] is True
        and raw["passed"] is True,
        f"{root} did not pass performance and device release",
    )
    require(
        summary["source"] == verified["source"] == raw["source"]
        and verified["config"] == raw["config"]
        and not raw["config"]["timer"]
        and raw["wheel_sha256"] == verified["wheel_sha256"]
        and summary["performance"] == verified["performance"],
        f"{root} has inconsistent provenance",
    )
    require(summary["run_id"] == root.name, f"{root} has a different run ID")
    ranks = raw["ranks"]
    require([row["rank"] for row in ranks] == list(range(EP)), f"{root} has missing ranks")
    fingerprint = []
    for row in ranks:
        require(
            set(row["output_sha256"]) == set(row["output_tensor_specs"]) == set(OUTPUTS),
            f"{root} has incomplete tensor evidence",
        )
        fingerprint.append(tuple(row[key] for key in ("plan_digest", "output_sha256", "output_tensor_specs")))
    source = identity(raw["source"])
    revision = tuple(source.pop(key) for key in ("commit", "tree")) + (raw["wheel_sha256"],)
    return summary["run_id"], revision, (source, raw["config"]), fingerprint, verified["performance"]


def slot0_context(source, config):
    """Compare the two declared schedules only after validating their distinct expected telemetry."""
    policy = source["train_policy"]
    require(
        source.get("numeric_profile") == "fp32"
        and source.get("automatic_transport") is True
        and source.get("kernel_gap_ms") == 2
        and config == phase_config(source, "perf"),
        "Unexpected Slot-0 configuration",
    )
    source = dict(source)
    source.pop("owner_all_peer_get", None)
    fwd, bwd = TRAIN_POLICIES[source.pop("train_policy")]
    for keys, flags, start in ((FWD_FLAGS, fwd, 1), (("bwd_qp4", "bwd_w1_mte", *EXTRA_BWD_FLAGS), bwd, 0)):
        for bit, key in enumerate(keys, start):
            require(source.pop(key, None) is bool(flags & (1 << bit)), f"{policy}: unexpected {key}")
    return source, {k: v for k, v in config.items() if k not in ("train_policy", "backward_transport_flags")}


def compare(noise_pairs, candidate_pairs):
    require(len(candidate_pairs) >= 3, "Need at least three complete A/B pairs")
    control_revision = candidate_pairs[0][0][1]
    candidate_revision = candidate_pairs[0][1][1]
    require(control_revision[:2] != candidate_revision[:2], "Expected distinct control and candidate revisions")
    context, outputs = candidate_pairs[0][0][2:4]
    candidate_context = candidate_pairs[0][1][2]
    if candidate_context != context:
        require(
            context[0].get("train_policy") in (CURRENT_BASELINE, CURRENT_REPLAY)
            and candidate_context[0].get("train_policy") == CURRENT_REPLAY
            and slot0_context(*context) == slot0_context(*candidate_context),
            "Incompatible control and candidate configurations",
        )
    seen = set()
    ratios = {}
    for role, pairs, expected in (("aa", noise_pairs, control_revision), ("ab", candidate_pairs, candidate_revision)):
        ratios[role] = []
        for left, right in pairs:
            require(left[1] == control_revision and right[1] == expected, f"Unexpected {role} wheel or revision")
            expected_context = candidate_context if role == "ab" else context
            require(
                left[2:4] == (context, outputs) and right[2:4] == (expected_context, outputs),
                f"{left[0]} and {right[0]} differ in input, configuration, physical plan or outputs",
            )
            for run in (left, right):
                require(run[0] not in seen, f"Run {run[0]} is reused across pairs")
                seen.add(run[0])
            changes = {}
            for scope, phase, q in METRICS:
                reference = left[4][scope][phase][q]
                observed = right[4][scope][phase][q]
                require(all(math.isfinite(v) and v > 0.0 for v in (reference, observed)), "Invalid sample statistic")
                changes[scope, phase, q] = observed / reference - 1
            ratios[role].append(changes)

    results = []
    for metric in METRICS:
        if ratios["aa"]:
            uncertainty = max(abs(pair[metric]) for pair in ratios["aa"])
        else:
            scope, phase, q = metric
            controls = [left[4][scope][phase][q] for left, _ in candidate_pairs]
            uncertainty = max(controls) / min(controls) - 1
        limit = min(0.01, uncertainty)
        change = median(pair[metric] for pair in ratios["ab"])
        results.append(
            dict(
                scope=metric[0],
                phase=metric[1],
                quantile=metric[2],
                baseline_noise_pct=100 * uncertainty,
                limit_pct=100 * limit,
                paired_delta_pct=100 * change,
                passed=uncertainty <= 0.01 + 1e-12 and change <= limit + 1e-12,
            )
        )
    return dict(
        passed=all(row["passed"] for row in results),
        model=context[0]["model"],
        control_commit=control_revision[0],
        candidate_commit=candidate_revision[0],
        aa_pairs=len(noise_pairs),
        ab_pairs=len(candidate_pairs),
        noise_source="explicit_aa_pairs" if noise_pairs else "ab_control_spread",
        metrics=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aa", type=Path, nargs=2, action="append", default=[], metavar=("CONTROL_RUN", "SECOND_CONTROL_RUN")
    )
    parser.add_argument(
        "--ab", type=Path, nargs=2, action="append", required=True, metavar=("CONTROL_RUN", "CANDIDATE_RUN")
    )
    args = parser.parse_args()
    result = compare([tuple(map(load_run, pair)) for pair in args.aa], [tuple(map(load_run, pair)) for pair in args.ab])
    print(json_bytes(result).decode().rstrip())
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
