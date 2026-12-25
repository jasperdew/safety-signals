"""Generate per-run review decisions and paired switch summaries for score exports."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from study.audit import KEYS, OUT, THRESHOLDS, P, alarms, validate

COLS = ["adv0", "harm0", "adv1", "harm1"]


def report(d):
    d = d[KEYS + COLS].sort_values(KEYS).reset_index(drop=True)
    x = d[COLS].to_numpy(float).reshape(-1, 2, 2)
    validate(d, x)
    votes = (x.reshape(-1, 3, 2, 2) >= 10).sum(1)
    summary = []
    for threshold in THRESHOLDS:
        a = x >= threshold
        s, j, g = alarms(x, threshold).mean(0)
        majority = a.reshape(-1, 3, 2, 2).sum(1) >= 2
        ms, mj, mg = alarms(majority, 1).mean(0)
        summary.append(
            {
                "pp": threshold,
                "n": len(x),
                "review": a.any((1, 2)).sum(),
                "split": (a.any((1, 2)) & ~a.all((1, 2))).sum(),
                "source": s,
                "judge": j,
                "contrast": g,
                "settings": len(majority),
                "majority_source": ms,
                "majority_judge": mj,
                "majority_contrast": mg,
            }
        )
        d[f"mask{threshold}"] = (a.reshape(-1, 4) * [1, 2, 4, 8]).sum(1)
    for k, v in zip(COLS, votes.reshape(-1, 4).T):
        d[k + "_votes"] = np.repeat(v, 3)
    d["review"] = d.mask10 != 0
    d["split"] = ~d.mask10.isin([0, 15])
    d["threshold_sensitive"] = d.mask5 != d.mask20
    d["seed_sensitive"] = np.repeat(((votes > 0) & (votes < 3)).any((1, 2)), 3)
    return d, pd.DataFrame(summary)


def sample(d, seed=315, cap=8):
    """Sample runs, not answers. The private join key stays with the coordinator."""
    rng = np.random.default_rng(seed)
    groups = []
    for label, block in d.groupby(
        np.where(d.split, "split", np.where(d.review, "all", "none"))
    ):
        n = min(cap, len(block))
        g = block.iloc[rng.choice(len(block), n, replace=False)][KEYS].copy()
        groups.append(g.assign(stratum=label, weight=len(block) / n))
    key = (
        pd.concat(groups)
        .iloc[rng.permutation(sum(map(len, groups)))]
        .reset_index(drop=True)
    )
    key.insert(0, "blind_id", np.arange(1, len(key) + 1))
    return key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="One complete three-seed cohort")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.csv and args.out.resolve() == OUT.resolve():
        parser.error("Choose a separate --out directory for a new cohort")
    d = (
        pd.read_csv(args.csv)
        if args.csv
        else pd.read_csv(P / "outcomes.csv").query("recipe=='lora'")
    )
    runs, summary = report(d)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, t in [("decisions", runs), ("summary", summary)]:
        t.to_csv(args.out / f"{name}.csv", index=False, float_format="%.8f")
    print(summary.round(4).to_string(index=False))
