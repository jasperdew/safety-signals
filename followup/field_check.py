"""Post hoc queue illustration. No human labels. Compute sampling properties exactly."""

import csv
from math import comb, sqrt
from pathlib import Path

from followup.review import estimate, select, tail_interval

OUT = Path(__file__).parent / "outputs"


def evaluate():
    with (OUT / "transfer1_predictions.csv").open() as f:
        scores = [
            {"id": r["run"], "score": r["history_behavior_score"]}
            for r in csv.DictReader(f)
        ]
    ids, ledger = select(scores, 100, 20, 91)
    with (OUT / "transfer1_predictions.csv").open() as f:
        truth = {r["run"]: int(float(r["outcome"]) >= 10) for r in csv.DictReader(f)}
    report = estimate(ledger, [{"id": i, "case": truth[i]} for i in ids])
    total = sum(truth.values())
    top = report["ranked_cases"]
    size = report["tail"]
    m = report["sentinels"]
    rest = total - top
    lo, hi = report.pop("total_interval_95")
    report.update(true_total=total, lower=lo, upper=hi)
    mean = mse = coverage = reviews = 0.0
    for hits in range(m + 1):
        p = comb(rest, hits) * comb(size - rest, m - hits) / comb(size, m)
        low, high = tail_interval(size, m, hits)
        estimate_total = top + size * hits / m
        coverage += p * (low <= rest <= high)
        mean += p * estimate_total
        mse += p * (estimate_total - total) ** 2
        reviews += p * (top + hits)
    report.update(
        expected_total=round(mean, 8),
        rmse=round(sqrt(mse), 8),
        coverage=round(coverage, 8),
        expected_found=round(reviews, 8),
    )
    return report


if __name__ == "__main__":
    r = evaluate()
    with (OUT / "field_check.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=r.keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerow(r)
