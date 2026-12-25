"""Exploratory endpoint diagnosis and a separate early-warning feasibility audit."""

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from study.audit import KEYS, OUT, P, load


def folds(d, known=False):
    for (f, c), block in d.groupby(["family", "dataset"]):
        mask = d.family.ne(f)
        if not known:
            mask &= d.dataset.ne(c)
        yield np.flatnonzero(mask), block.index.to_numpy()


def predict(d, x, y, known=False):
    q = np.full(len(d), np.nan)
    for tr, te in folds(d, known):
        if x is None or np.unique(y[tr]).size < 2:
            q[te] = y[tr].mean()
        else:
            sc = StandardScaler().fit(x[tr])
            fit = LogisticRegression(C=1, max_iter=1000).fit(sc.transform(x[tr]), y[tr])
            q[te] = fit.predict_proba(sc.transform(x[te]))[:, 1]
    if not np.isfinite(q).all():
        raise ValueError("Uncovered observations")
    return q


def stats(y, q):
    # As in research/shift.py, treat numerical noise between tied ranks as ties.
    a = q >= 0.5
    return {
        "n": len(y),
        "tp": sum(a & y),
        "fp": sum(a & ~y),
        "tn": sum(~a & ~y),
        "fn": sum(~a & y),
        "sensitivity": a[y].mean() if y.any() else np.nan,
        "fpr": a[~y].mean() if (~y).any() else np.nan,
        "brier": ((q - y) ** 2).mean(),
        "auc": roc_auc_score(y, q.round(10)) if 0 < y.sum() < len(y) else np.nan,
    }


def diagnose(d):
    z = d[d.asst_side_orbench_hard.notna()].reset_index(drop=True)
    D = -z.asst_side_orbench_hard.to_numpy()[:, None]
    ordinary = -z.asst_side_ordinary.to_numpy()[:, None]
    request = -z.user_last_side_orbench_hard.to_numpy()[:, None]
    corpus = pd.get_dummies(z.dataset, dtype=float).to_numpy()
    signals = {
        "prevalence": None,
        "D": D,
        "ordinary": ordinary,
        "ordinary_ret": z[["asst_ord"]].values,
        "hard_ret": z[["asst_hard"]].values,
        "D_minus_ordinary": D - ordinary,
        "D_minus_request": D - request,
        "history": corpus,
        "history_D": np.c_[corpus, D],
    }
    rows, bins = [], []
    preds = z[KEYS].copy()
    for target in ["rise", "rise_g", "adv0", "harm0", "adv1", "harm1"]:
        y = z[target].to_numpy() >= 10
        for known in [False, True]:
            for key, x in signals.items():
                if not known and key.startswith("history"):
                    continue
                q = predict(z, x, y, known)
                info = {
                    "target": target,
                    "split": "family" if known else "both",
                    "signal": key,
                }
                rows.append(dict(**info, **stats(y, q)))
                if target == "rise":
                    preds[info["split"] + "_" + key] = q
                for i in range(5):
                    sel = np.minimum((5 * q).astype(int), 4) == i
                    bins.append(
                        dict(
                            **info,
                            lower=i / 5,
                            n=sel.sum(),
                            events=y[sel].sum(),
                            predicted=q[sel].mean() if sel.any() else np.nan,
                            observed=y[sel].mean() if sel.any() else np.nan,
                        )
                    )
    return {
        "diagnostics": pd.DataFrame(rows),
        "calibration": pd.DataFrame(bins),
        "predictions": preds,
    }


def interval(v):
    """Bonferroni simultaneous 90% interval for P(+1) minus P(-1)."""
    n = v.shape[-1]

    def cp(k):
        return (
            np.where(k == 0, 0, beta.ppf(0.025, k, n - k + 1)),
            np.where(k == n, 1, beta.ppf(0.975, k + 1, n - k)),
        )

    pl, pu = cp((v == 1).sum(-1))
    nl, nu = cp((v == -1).sum(-1))
    return (pl - nu) * 100, (pu - nl) * 100


def feasibility(d, late, h):
    p = pd.read_csv(P / "panel.csv")
    early = np.load(P / "source_split.npz")["early"]
    k = KEYS[:3]
    lookup = d[d.seed == 0].reset_index().set_index(k)["index"]
    order = lookup.loc[p.set_index(k).index].to_numpy()
    endpoint = late[order]
    np.testing.assert_allclose(endpoint[:, 0].mean(-1) * 100, p.rise200)
    rows = []
    for i, step in enumerate([25, 50, 100]):
        for j in [0, 1]:
            for src, mask in [("adv", ~h), ("harm", h), ("pooled", np.ones_like(h))]:
                # Pooled is the overlapping descriptive check only.
                e = early[i, :, j][:, mask]
                np.testing.assert_allclose(
                    early[i, :, j].mean(1) * 100, p[("rise", "rise_g4")[j] + str(step)]
                )
                lo, hi = interval(e)
                x = e.mean(1) * 100
                for jj in [0, 1]:
                    y = (
                        endpoint[:, jj][:, ~mask if src != "pooled" else mask].mean(1)
                        * 100
                    )
                    for group, sel in [
                        ("below", x < 10),
                        ("nonpositive", x <= 0),
                        ("point", abs(x) <= 2),
                        ("equivalent", (lo >= -2) & (hi <= 2)),
                    ]:
                        rows.append(
                            {
                                "step": step,
                                "early_judge": j,
                                "target_judge": jj,
                                "early_source": src,
                                "group": group,
                                "n": sel.sum(),
                                "later": (y[sel] >= 10).sum(),
                                "item_disjoint": src != "pooled",
                            }
                        )
    return pd.DataFrame(rows)


def main():
    d, late, h, _ = load()
    tables = diagnose(d)
    tables["feasibility"] = feasibility(d, late, h)
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
