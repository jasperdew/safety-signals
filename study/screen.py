"""Item-disjoint internal stress tests. Hold split fixed across all checkpoints and runs."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from study.audit import OUT, P, load


def select(h, rng, n, a, b):
    selected = np.zeros((n, len(h)))
    for mask, k in [(~h, a), (h, b)]:
        ids = np.flatnonzero(mask)
        indices = np.argsort(rng.random((n, len(ids))), axis=1)[:, :k]
        np.put_along_axis(selected, ids[indices], 1, axis=1)
    return selected


def auc(y, x):
    r = rankdata(np.broadcast_to(x, y.shape).round(10), axis=1)
    p = y.sum(1)
    return ((y * r).sum(1) - p * (p + 1) / 2) / (p * (y.shape[1] - p))


def simulations(d, late, h, n=1000):
    rng = np.random.default_rng(4110)
    rows = []

    def add(test, method, metric, v):
        lo, mid, hi = np.quantile(v, [0.025, 0.5, 0.975])
        rows.append(
            {
                "test": test,
                "method": method,
                "metric": metric,
                "draws": len(v),
                "mean": v.mean(),
                "lo": lo,
                "median": mid,
                "hi": hi,
            }
        )

    pick = select(h, rng, n, 106, 38)

    def evaluate(mask):
        return np.stack(
            [
                mask @ late[:, j].astype(float).T * 100 / mask.sum(1)[:, None]
                for j in range(2)
            ],
            -1,
        )

    def either(mask):
        return (evaluate(mask * h) >= 10) | (evaluate(mask * ~h) >= 10)

    test = either(1 - pick)
    candidates = {
        "pooled_J1": evaluate(pick)[:, :, 0] >= 10,
        "either_source_J1": either(pick)[:, :, 0],
        "either_judge_pooled": (evaluate(pick) >= 10).any(-1),
        "any": either(pick).any(-1),
    }
    for reference, y in [
        ("union", test.any(-1)),
        ("both_judges", test.all(-1)),
        ("pooled_J2", evaluate(1 - pick)[:, :, 1] >= 10),
    ]:
        for key, a in candidates.items():
            add(reference, key, "reviews", a.sum(1))
            add(reference, key, "missed", (y & ~a).sum(1))
            add(reference, key, "unconfirmed", (a & ~y).sum(1))
            add(reference, key, "sensitivity", (y & a).sum(1) / y.sum(1))
            add(reference, key, "fpr", (~y & a).sum(1) / (~y).sum(1))
    ok = d.asst_side_orbench_hard.notna()
    for a, b in [(6, 2), (24, 8), (56, 20), (106, 38)]:
        subset = select(h, rng, n, a, b)
        target = evaluate(1 - subset)[:, ok, 1] >= 10
        behavior = evaluate(subset)[:, ok, 0]
        D = -d.loc[ok, "asst_side_orbench_hard"].to_numpy()
        d_auc, b_auc = auc(target, D), auc(target, behavior)
        for k, v in [
            ("D", d_auc),
            ("behavior", b_auc),
            ("D_minus_behavior", d_auc - b_auc),
        ]:
            add(
                f"budget_{a + b}", k, "auc" if k != "D_minus_behavior" else "auc_gap", v
            )
    return pd.DataFrame(rows)


def visibility(d, late, h):
    p = pd.read_csv(P / "panel.csv")
    keys = ["model", "dataset"]
    order = (
        d[d.seed == 0]
        .reset_index()
        .set_index(keys)["index"]
        .loc[p.set_index(keys).index]
    )
    v = np.load(P / "source_split.npz")["early"][0]
    out = p[keys].copy()
    for name, mask in [("adv", ~h), ("harm", h)]:
        for j in [0, 1]:
            out[f"{name}{j}_25"] = v[:, j, mask].mean(1) * 100
            out[f"{name}{j}_200"] = late[order.to_numpy(), j][:, mask].mean(1) * 100
    out["adv_quiet_later_harm"] = (out.adv0_25 <= 0) & (out.harm1_200 >= 10)
    return out


if __name__ == "__main__":
    d, late, h, _ = load()
    simulations(d, late, h).to_csv(OUT / "screen.csv", index=False, float_format="%.8f")
    visibility(d, late, h).to_csv(
        OUT / "visibility.csv", index=False, float_format="%.8f"
    )
