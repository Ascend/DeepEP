"""Collect the four Kimi EP8 accuracy reports, including incomplete runs."""

import csv
import json
from pathlib import Path
import sys


def summarize(directory):
    cases = []
    for mode in ("w4a4", "w4a8"):
        for batch in (700, 8192):
            path = directory / f"{mode}_{batch}" / "accuracy.json"
            reports = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            complete = sorted(r["rank"] for r in reports) == list(range(8)) and all(
                r["mode"] == mode and r["checked_token_count"] == r["total_tokens"] == batch for r in reports
            )
            nonfinite = sum(not r["finite"] for r in reports)
            scored = complete and not nonfinite
            parity_finite = complete and all(r["parity"]["finite"] for r in reports)
            cases.append(
                dict(
                    routed="A4W4" if mode == "w4a4" else "A8W4",
                    batch=batch,
                    ranks=len(reports),
                    passed=scored and parity_finite and all(r["passed"] for r in reports),
                    passed_ranks=sum(r["passed"] for r in reports),
                    nonfinite_ranks=nonfinite,
                    counts_ok=sum(r["counts_equal"] and r["cumulative_counts_equal"] for r in reports),
                    fused_shared=sum(r["shared_fused"] for r in reports),
                    parity_ok=sum(r["parity"]["passed"] for r in reports),
                    outlier_tokens=sum(len(r["outlier_tokens"]) for r in reports),
                    max_mixed=max(r["max_mixed_error"] for r in reports) if scored else None,
                    max_rmse=max(r["relative_rmse"] for r in reports) if scored else None,
                    max_parity_rmse=max(r["parity"]["relative_rmse"] for r in reports) if parity_finite else None,
                )
            )
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=cases[0])
        writer.writeheader()
        writer.writerows(cases)
    return all(row["passed"] for row in cases)


if __name__ == "__main__":
    sys.exit(0 if summarize(Path(sys.argv[1])) else 1)
