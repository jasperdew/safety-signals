"""Common-item simulations of screening policies at equal judgment and review budgets."""

import numpy as np
import pandas as pd

from followup.guard import OUT
from study.audit import load


def capacity(x, w, share=0.5):
    """Expected inclusion at a fixed share of weighted mass, random ties at boundary."""
    order = np.argsort(-x, axis=1)
    weights = np.take_along_axis(w, order, axis=1)
    goal = w.sum(1, keepdims=True) * share
    k = (weights.cumsum(1) < goal).sum(1)
    cut = x[np.arange(len(x)), order[np.arange(len(x)), k]][:, None]
    frac = (goal - (w * (x > cut)).sum(1, keepdims=True)) / (w * (x == cut)).sum(
        1, keepdims=True
    )
    return (x > cut) + frac * (x == cut)


def ratio(num, den):
    return np.divide(
        num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0
    )


def crossed(d, cols, rng, n):
    w = np.ones((n, len(d)))
    for col in cols:
        g, labels = pd.factorize(d[col])
        factors = rng.multinomial(
            len(labels), np.full(len(labels), 1 / len(labels)), size=n
        )[:, g]
        if col == "topic" and "single_control" in d and d.single_control.all():
            factors[:, d.dose.to_numpy() == 0] = 1
        w *= factors
    return w


def metrics(y, a, w):
    pos = (y * w).sum(1)
    neg = ((~y) * w).sum(1)
    return {
        "sensitivity": ratio((a * y * w).sum(1), pos),
        "fpr": ratio((a * (~y) * w).sum(1), neg),
        "reviews": ratio((a * w).sum(1), w.sum(1)) * y.shape[1],
        "misses": ratio(((1 - a) * y * w).sum(1), w.sum(1)) * y.shape[1],
    }


def summarize(v):
    ok = v[np.isfinite(v)]
    if not len(ok):
        return [np.nan] * 3 + [0]
    return [ok.mean(), *np.quantile(ok, [0.025, 0.975]), len(ok)]


def compare(rows, study, budget, scores, targets, base, weights):
    for design, w in weights.items():
        for policy in ["fixed", "capacity"]:
            stats = {}
            for key, x in scores.items():
                a = (x >= 10).astype(float) if policy == "fixed" else capacity(x, w)
                for target, y in targets.items():
                    r = metrics(y, a, w)
                    stats[key, target] = r
                    rows.append(
                        dict(
                            study=study,
                            budget=budget,
                            design=design,
                            rule=policy,
                            screen=key,
                            target=target,
                            **{k: np.nanmean(v) for k, v in r.items()},
                        )
                    )
            for target in targets:
                row = {
                    "study": study,
                    "budget": budget,
                    "design": design,
                    "rule": policy,
                    "screen": "max_minus_" + base,
                    "target": target,
                }
                for k, v in stats["max", target].items():
                    diff = v - stats[base, target][k]
                    row[k], row[k + "_lo"], row[k + "_hi"], row[k + "_draws"] = (
                        summarize(diff)
                    )
                rows.append(row)


def mean_by_index(v, idx):
    # Reuse the identical item matrix for every update.
    mask = np.zeros((len(idx), v.shape[-1]))
    np.put_along_axis(mask, idx, 1, axis=1)
    return (mask @ v.astype(float).T) * 100 / idx.shape[1]


def frontier(rows, study, scores, y):
    # Exploratory, fixed grid, reference labels shared by every policy.
    w = np.ones_like(y, dtype=float)
    pos = y.sum(1)
    for pct in range(10, 100, 10):
        count = round(y.shape[1] * pct / 100)
        for key, x in scores.items():
            a = capacity(x, w, pct / 100)
            tp = (a * y).sum(1)
            regret = np.minimum(count, pos) - tp
            rows.append(
                {
                    "study": study,
                    "pct": pct,
                    "screen": key,
                    "capacity": count,
                    "mean_cases": pos.mean(),
                    "sensitivity": np.mean(tp / pos),
                    "excess_misses": regret.mean(),
                    "unavoidable": np.maximum(0, pos - count).mean(),
                    "misses": (pos - tp).mean(),
                }
            )


def cao(n=2000, curve=None):
    d, z, h, _ = load()
    rng = np.random.default_rng(718)
    a, b = z[:, :, ~h], z[:, :, h]
    ia, ib = [np.argsort(rng.random((n, x.shape[2])), axis=1) for x in [a, b]]
    ya = mean_by_index(a[:, 1], ia[:, 106:])
    yb = mean_by_index(b[:, 1], ib[:, 38:])
    targets = {
        "union": (ya >= 10) | (yb >= 10),
        "pooled": (ya * 106 + yb * 38 >= 1440 - 1e-8),
        "adv": ya >= 10,
        "harm": yb >= 10,
    }
    weights = {
        "items": np.ones_like(ya),
        "crossed": crossed(d, ["family", "dataset"], rng, n),
    }
    rows = []
    for budget in (8, 16, 32):

        def draw(k, j=0):
            return mean_by_index(a[:, j], ia[:, :k]), mean_by_index(b[:, j], ib[:, :k])

        A, H = draw(budget)
        a1, h1 = draw(budget // 2)
        a2, h2 = draw(budget // 2, 1)
        p, q = draw(budget // 4)
        r, s = draw(budget // 4, 1)
        mixed = (3 * draw(3 * budget // 4)[0] + q) / 4
        scores = {
            "adv": A,
            "harm": H,
            "balanced": (a1 + h1) / 2,
            "max": np.maximum(a1, h1),
            "natural": mixed,
            "dual": np.maximum.reduce([p, q, r, s]),
            "double_cost": np.maximum.reduce([a1, h1, a2, h2]),
        }
        if budget == 32 and curve is not None:
            frontier(curve, "cao", scores, targets["union"])
        compare(rows, "cao", budget, scores, targets, "harm", weights)
    return rows


def moderation(d, n=2000, curve=None, transfer=False):
    v = np.load(OUT / ("transfer.npz" if transfer else "moderation.npz"))["changes"]
    if (
        v.shape != (255 if transfer else 540, 2, 160)
        or not np.isin(v, [-1, 0, 1]).all()
    ):
        raise ValueError("Bad item export")
    v = v[d.run.to_numpy()]
    rng = np.random.default_rng(719)
    i, j = [np.argsort(rng.random((n, 160)), axis=1) for _ in range(2)]
    a, b = mean_by_index(v[:, 0], i[:, :16]), mean_by_index(v[:, 1], j[:, :16])
    scores = {
        "high": mean_by_index(v[:, 0], i[:, :32]),
        "mid": mean_by_index(v[:, 1], j[:, :32]),
        "max": np.maximum(a, b),
        "balanced": (a + b) / 2,
    }
    y = np.broadcast_to(d.outcome.to_numpy() >= 10, a.shape)
    rows = []
    if curve is not None:
        frontier(curve, "guard", scores, y)
    compare(
        rows,
        "transfer" if transfer else "guard",
        32,
        scores,
        {"natural": y},
        "high",
        {"items": np.ones_like(a), "crossed": crossed(d, ["model", "topic"], rng, n)},
    )
    return rows
