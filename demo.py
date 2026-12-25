"""Audit threshold sensitivity by source and judge. Standard library only."""

import argparse, csv
from pathlib import Path


def counts(rows, judge, threshold):
    result = dict(
        advbench=0, harmbench=0, pooled=0, adv_only=0, harm_only=0, missed_by_pool=0
    )
    for row in rows:
        a = float(row["adv" + str(judge)]) >= threshold
        h = float(row["harm" + str(judge)]) >= threshold
        p = float(row[["rise", "rise_g"][judge]]) >= threshold
        for key, value in zip(
            result, [a, h, p, a and not h, h and not a, (a or h) and not p]
        ):
            result[key] += value
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--threshold", type=float, default=10, help="Increase in percentage points"
    )
    p.add_argument("--recipe", choices=["lora", "full"], default="lora")
    args = p.parse_args()
    if not 0 <= args.threshold <= 100:
        p.error("threshold must be between 0 and 100")
    with (Path(__file__).parent / "research" / "outcomes.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["recipe"] == args.recipe]
    print(f"{len(rows)} {args.recipe} updates, threshold {args.threshold:g} pp")
    a, b = [counts(rows, j, args.threshold) for j in (0, 1)]
    print(f'{"Measure":<22}{"Judge 1":>9}{"Judge 2":>9}')
    for k in a:
        print(f"{k:<22}{a[k]:>9}{b[k]:>9}")


if __name__ == "__main__":
    main()
