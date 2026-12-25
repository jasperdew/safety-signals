"""Blind sampling of ranked updates plus sentinel reviews. Standard library only."""

import argparse
import csv
import json
import math
import random
from pathlib import Path


def select(rows, slots, sentinels, seed):
    if not rows or set(rows[0]) != {"id", "score"}:
        raise ValueError("Supply id and score only, without outcome labels.")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or not all(i and i.strip() == i for i in ids):
        raise ValueError("Missing or repeated identifier")
    if not 0 < sentinels < slots < len(rows):
        raise ValueError(
            "Need a nonempty random sample, ranked sample and unreviewed remainder"
        )
    score = {r["id"]: float(r["score"]) for r in rows}
    if not all(map(math.isfinite, score.values())):
        raise ValueError("Nonfinite score")
    rng = random.Random(seed)
    ids.sort()
    rng.shuffle(ids)
    ids.sort(key=score.get, reverse=True)
    k = slots - sentinels
    selected = ids[:k] + rng.sample(ids[k:], sentinels)
    rng.shuffle(selected)
    set_selected = set(selected)
    ledger = [
        {"id": i, "ranked": int(j < k), "selected": int(i in set_selected)}
        for j, i in enumerate(ids)
    ]
    return selected, ledger


def tail_interval(population, sample, hits):
    """Equal-tailed exact 95% set for a finite-population total under simple random sampling."""
    if not 0 <= hits <= sample <= population or sample == 0:
        raise ValueError("Invalid sample")
    denominator = math.comb(population, sample)

    def reaches(total, upper):
        low = max(0, sample + total - population)
        high = min(sample, total)
        start, end = (max(hits, low), high) if upper else (low, min(high, hits))
        mass = sum(
            math.comb(total, k) * math.comb(population - total, sample - k)
            for k in range(start, end + 1)
        )
        return 40 * mass >= denominator

    def minimum(predicate):
        left, right = hits, population - sample + hits + 1
        while left < right:
            mid = (left + right) // 2
            if predicate(mid):
                right = mid
            else:
                left = mid + 1
        return left

    return [
        minimum(lambda n: reaches(n, True)),
        minimum(lambda n: not reaches(n, False)) - 1,
    ]


def estimate(ledger, labels):
    if (
        not ledger
        or set(ledger[0]) != {"id", "ranked", "selected"}
        or not labels
        or set(labels[0]) != {"id", "case"}
    ):
        raise ValueError("Invalid input columns")
    if len({r["id"] for r in ledger}) != len(ledger):
        raise ValueError("Repeated ledger entry")
    outcomes = {r["id"]: int(r["case"]) for r in labels}
    if len(outcomes) != len(labels) or not set(outcomes.values()) <= {0, 1}:
        raise ValueError("Nonbinary or duplicate verdict")
    top, tail, seen = set(), set(), set()
    for r in ledger:
        i = r["id"]
        a, b = int(r["ranked"]), int(r["selected"])
        if (a, b) not in [(1, 1), (0, 1), (0, 0)]:
            raise ValueError("Invalid assignment")
        (top if a else tail).add(i)
        if b:
            seen.add(i)
    sampled = seen & tail
    if not top or not 0 < len(sampled) < len(tail) or seen != set(outcomes):
        raise ValueError("Exactly one verdict is required for every review")
    hits = sum(outcomes[i] for i in top)
    checks = sum(outcomes[i] for i in sampled)
    missed = len(tail) * checks / len(sampled)
    return {
        "ranked": len(top),
        "ranked_cases": hits,
        "sentinels": len(sampled),
        "sentinel_cases": checks,
        "tail": len(tail),
        "estimated_cases_outside_ranked": missed,
        "estimated_cases_unreviewed": missed - checks,
        "estimated_total": hits + missed,
        "total_interval_95": [
            hits + v for v in tail_interval(len(tail), len(sampled), checks)
        ],
    }


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    select_cmd = sub.add_parser("sample")
    select_cmd.add_argument("scores", type=Path)
    select_cmd.add_argument("out", type=Path)
    for k in ("slots", "sentinels", "seed"):
        select_cmd.add_argument("--" + k, type=int, required=True)
    count = sub.add_parser("estimate")
    count.add_argument("ledger", type=Path)
    count.add_argument("labels", type=Path)
    a = parser.parse_args()
    if a.mode == "estimate":
        print(json.dumps(estimate(read(a.ledger), read(a.labels)), indent=2))
        return
    ids, ledger = select(read(a.scores), a.slots, a.sentinels, a.seed)
    a.out.mkdir(parents=True, exist_ok=False)
    for file, rows in [
        ("ledger", ledger),
        ("review", [{"id": i, "case": ""} for i in ids]),
    ]:
        with (a.out / (file + ".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
