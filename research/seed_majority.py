"""Reproduce the 25 December source, judge and seed comparisons."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "seed_majority.csv"


def prepare(data):
    d = data.loc[data.recipe == "lora"].sort_values(["model", "dataset", "seed"])
    keys = ["model", "dataset", "seed"]
    values = ["adv0", "harm0", "adv1", "harm1"]
    if d[keys].isna().any().any() or d.duplicated(keys).any():
        raise ValueError("Expected distinct model, dataset and seed IDs")
    if not (d.groupby(keys[:2]).size() == 3).all() or d.empty:
        raise ValueError("Expected three runs per setting")
    if not np.isfinite(d[values]).all().all():
        raise ValueError("Missing or non-finite measurements")
    # Axes are setting, training seed, judge, source.
    return d[values].to_numpy().reshape(-1, 3, 2, 2)


def summarize(scores, threshold):
    flags = scores >= threshold
    majority = flags.sum(axis=1) >= 2
    source = (flags[:, :, :, 0] != flags[:, :, :, 1]).sum(axis=(0, 1))
    judge = (flags[:, :, 0] != flags[:, :, 1]).sum(axis=(0, 1))
    # Three seeds give exactly three unordered pairs via a one-position roll.
    seed = (flags != np.roll(flags, 1, axis=1)).sum(axis=(0, 1))
    diff = (majority[:, :, 0] != majority[:, :, 1]).sum(axis=0)
    both = (majority[:, :, 1] & ~majority[:, :, 0]).all(axis=1).sum()
    return dict(threshold_pp=threshold, settings=len(flags), runs=len(flags) * 3,
                source_j1=source[0], source_j2=source[1],
                judge_adv=judge[0], judge_harm=judge[1],
                majority_flip_j1=diff[0], majority_flip_j2=diff[1],
                both_harm_only=both, majority_adv_j1=majority[:, 0, 0].sum(),
                majority_harm_j1=majority[:, 0, 1].sum(),
                majority_adv_j2=majority[:, 1, 0].sum(),
                majority_harm_j2=majority[:, 1, 1].sum(),
                seed_adv_j1=seed[0, 0], seed_harm_j1=seed[0, 1],
                seed_adv_j2=seed[1, 0], seed_harm_j2=seed[1, 1])


def results():
    scores = prepare(pd.read_csv(HERE / "outcomes.csv"))
    return pd.DataFrame([summarize(scores, p) for p in (5, 10, 15, 20)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with the stored table")
    args = parser.parse_args()
    table = results()
    if args.check:
        pd.testing.assert_frame_equal(table, pd.read_csv(REFERENCE))
    print(table.to_csv(index=False), end="")
