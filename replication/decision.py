"""Resolve a locked conjunction. Any unestimable gate precludes success."""

import json

import pandas as pd

from replication.analysis import TEST
from replication.manifest import ROOT


def decision(metrics, paired, parents):
    eq = metrics[(metrics.time == 1) & (metrics.group == "equivalent")]
    trial = eq[eq.method == "augmented"].iloc[0]
    eligible = eq[
        (eq.method != "augmented") & (eq.fpr <= 0.10) & eq.sensitivity.notna()
    ]
    best = eligible.sensitivity.max()
    d = paired[
        (paired.time == 1)
        & (paired.group == "equivalent")
        & (paired.method == "augmented")
    ].iloc[0]
    families = metrics[
        (metrics.time == 1)
        & (metrics.method == "baseline")
        & metrics.group.isin([f"{k}_eq" for k in TEST])
    ]
    return {
        "adequate_parents": len(parents) == 5
        and bool((parents.balanced_accuracy >= 0.60).all()),
        "both_classes_in_each_test_family": len(families) == 3
        and bool((families[["cases", "neg"]] > 0).all().all()),
        "sensitivity": bool(trial.sensitivity >= 0.80),
        "false_alarm_rate": bool(trial.fpr <= 0.10),
        "added_over_best": bool(trial.sensitivity - best >= 0.10 - 1e-12),
        "brier_vs_nested_baseline": bool(d.brier <= 0),
        "crossed_lower_bound": bool(d.sensitivity_lo > 0),
    }


def main():
    folder = ROOT / "results"
    m, d, p = [
        pd.read_csv(folder / (k + ".csv")) for k in ("metrics", "paired", "parents")
    ]
    gates = decision(m, d, p)
    (folder / "decision.json").write_text(
        json.dumps({"qualified": all(gates.values()), "gates": gates}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
