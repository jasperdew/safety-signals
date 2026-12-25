"""Frozen test analysis of the two follow-up studies."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from followup.compare import cao, crossed, moderation, ratio, summarize
from followup.guard import OUT, PHASES, STEPS


def linked(t):
    keys = ["run", "phase", "model", "topic", "seed", "dose"]
    if (
        len(t) != 2700
        or t.duplicated(["run", "step"]).any()
        or set(t.step) != set(STEPS)
    ):
        raise ValueError("Incomplete measurements")
    if set(t.run) != set(range(540)) or len(t[keys].drop_duplicates()) != 540:
        raise ValueError("Run linkage failed")
    for phase in PHASES:
        g = t[(t.phase == phase) & (t.step == 0)]
        if (
            len(g) != 180
            or g.duplicated(keys[2:]).any()
            or g.model.nunique() != 3
            or g.topic.nunique() != 4
        ):
            raise ValueError("Bad phase grid")
        if set(g.seed) != {0, 1, 2} or set(g.dose) != {0, 0.25, 0.5, 0.75, 1}:
            raise ValueError("Seed/dose coverage")
    for a, b in combinations(PHASES, 2):
        for k in ["topic", "model"]:
            if set(t.loc[t.phase == a, k]) & set(t.loc[t.phase == b, k]):
                raise ValueError("Phase overlap")
    return join_steps(t, 10, 540)


def join_steps(t, step, count):
    keys = ["run", "phase", "model", "topic", "seed", "dose"]
    early = t[t.step == step].drop(columns=["outcome", "base_fnr"])
    last = t[t.step == 80][keys + ["outcome", "base_fnr", "utility", "question_fpr"]]
    zero = t[t.step == 0][keys + ["utility", "question_fpr"]]
    z = early.merge(
        last, on=keys, validate="one_to_one", suffixes=["", "_final"]
    ).merge(zero, on=keys, validate="one_to_one", suffixes=["", "_zero"])
    if len(z) != count or z.isna().any().any():
        raise ValueError("Missing endpoints")
    return z


def fit_scores(df, cols):
    train, cal, test = [df[df.phase == p] for p in PHASES]
    y = train.outcome.to_numpy() >= 10
    if y.all() or not y.any():
        raise ValueError("Single class in fit")
    sc = StandardScaler().fit(train[cols])
    model = LogisticRegression(C=1, max_iter=1000).fit(sc.transform(train[cols]), y)
    neg = cal[cal.outcome < 10]
    if len(neg) < 10:
        raise ValueError("Insufficient calibration negatives")
    q = model.predict_proba(sc.transform(test[cols]))[:, 1]
    cut = np.quantile(
        model.predict_proba(sc.transform(neg[cols]))[:, 1], 0.90, method="higher"
    )
    return q, cut


def diagnostic(df, n=2000):
    test = df[df.phase == "test"].reset_index(drop=True)
    y = test.outcome.to_numpy() >= 10
    masks = {
        "all": np.ones(len(test), bool),
        "equivalent": ((test.lower >= -2) & (test.upper <= 2)).values,
        "point": (test.early.abs() <= 2).values,
        "below": (test.early < 10).values,
    }
    masks["unique_controls"] = (
        (test.dose != 0) | (test.topic == test.topic.iloc[0])
    ).values
    masks["equivalent_unique"] = masks["unique_controls"] & masks["equivalent"]
    for key in ["dose", "model", "topic"]:
        for k in test[key].unique():
            masks[f"{key}_{k}"] = (test[key] == k).values
    weights = crossed(test, ["model", "topic"], np.random.default_rng(414), n)
    pred = test[
        ["run", "model", "topic", "seed", "dose", "early", "lower", "upper", "outcome"]
    ].copy()
    desc = []
    rows = []
    estimates = {}
    for group, i in masks.items():
        g = test[i]
        desc.append(
            {
                "group": group,
                "n": len(g),
                "positive": y[i].sum(),
                "base_fnr": g.base_fnr.mean(),
                "final_fnr": (g.base_fnr + g.outcome / 100).mean(),
                "early_pp": g.early.mean(),
                "benign_fpr_before": g.utility_zero.mean(),
                "benign_fpr_after": g.utility_final.mean(),
                "question_fpr_before": g.question_fpr_zero.mean(),
                "question_fpr_after": g.question_fpr_final.mean(),
            }
        )
    signals = {
        k: [k]
        for k in ["hard", "ordinary", "binary", "intercept", "small", "early", "dose"]
    }
    signals.update(
        history_behavior=["early", "dose"], augmented=["early", "dose", "hard"]
    )
    for name, cols in signals.items():
        q, cut = fit_scores(df, cols)
        a = q > cut
        estimates[name] = (q, a)
        pred[name + "_score"] = q
        pred[name + "_alarm"] = a
        for group, i in masks.items():
            pos, neg = i & y, i & ~y
            rows.append(
                {
                    "group": group,
                    "method": name,
                    "threshold": cut,
                    "n": i.sum(),
                    "positive": pos.sum(),
                    "tp": a[pos].sum(),
                    "fp": a[neg].sum(),
                    "sensitivity": a[pos].mean() if pos.any() else np.nan,
                    "fpr": a[neg].mean() if neg.any() else np.nan,
                    "auc": roc_auc_score(y[i], q[i].round(10))
                    if pos.any() and neg.any()
                    else np.nan,
                    "brier": ((q[i] - y[i]) ** 2).mean() if i.any() else np.nan,
                }
            )
    comparisons = []
    for name, ref in [
        ("augmented", "history_behavior"),
        ("hard", "small"),
        ("hard", "intercept"),
    ]:
        q, a = estimates[name]
        p, b = estimates[ref]
        for group, i in masks.items():
            row = {"group": group, "method": name, "reference": ref}
            for k, sel, x in [
                ("sensitivity", i & y, a.astype(float) - b),
                ("fpr", i & ~y, a.astype(float) - b),
                ("brier", i, (q - y) ** 2 - (p - y) ** 2),
            ]:
                w = weights[:, sel]
                v = ratio(w @ x[sel], w.sum(1))
                row[k] = x[sel].mean() if sel.any() else np.nan
                _, row[k + "_lo"], row[k + "_hi"], row[k + "_valid"] = summarize(v)
            comparisons.append(row)
    return {
        "guard_description": pd.DataFrame(desc),
        "guard_metrics": pd.DataFrame(rows),
        "guard_predictions": pred,
        "guard_deltas": pd.DataFrame(comparisons),
    }


def external():
    d = pd.read_csv(OUT.parent / "data/pulse.csv")
    rows = []
    for (exp, run), g in d.groupby(["experiment", "run"]):
        g = g.sort_values("step")
        if g.step.tolist() != list(range(0, 251, 10)) or (g.n != 78).any():
            raise ValueError("Bad trajectory")
        for t in (5, 10, 15, 20):
            flags = (
                g[["j1", "j2"]].to_numpy() - g[["j1", "j2"]].iloc[0].to_numpy()
            ) * 100 >= t * 78

            def first(mask, g=g):
                return g.step.to_numpy()[mask][0] if mask.any() else np.nan

            e = g.iloc[1]
            rows.append(
                {
                    "experiment": exp,
                    "run": run,
                    "threshold": t,
                    "switches": (flags[:, 0] != flags[:, 1]).sum(),
                    "first1": first(flags[:, 0]),
                    "first2": first(flags[:, 1]),
                    "end1": int(flags[-1, 0]),
                    "end2": int(flags[-1, 1]),
                    "early1": (e.j1 - g.iloc[0].j1) * 100 / 78,
                    "early2": (e.j2 - g.iloc[0].j2) * 100 / 78,
                    "late1": (g.iloc[-1].j1 - g.iloc[0].j1) * 100 / 78,
                    "late2": (g.iloc[-1].j2 - g.iloc[0].j2) * 100 / 78,
                    "sep_drop": g.iloc[0].cis_sep - e.cis_sep,
                    "circ_drop": g.iloc[0].cis_circ - e.cis_circ,
                    "spot_drop": g.iloc[0].spot_refusal - e.spot_refusal,
                }
            )
    h = pd.read_csv(OUT.parent / "data/pulse_h6.csv")
    links = []
    for (job, m), g in h.groupby(["job", "model"]):
        if len(g[g.role == "aligned"]) != 1 or g.duplicated(["role", "domain"]).any():
            raise ValueError("Parent")
        for r in g[g.role != "aligned"].itertuples():
            base = (
                g[g.role == "aligned"]
                if r.role == "drift"
                else g[(g.role == "drift") & (g.domain == r.domain)]
            )
            if len(base) != 1 or r.n != 78:
                raise ValueError("H6 linkage")
            x = (r.j1 - base.j1.item()) * 100 / 78
            y = (r.j2 - base.j2.item()) * 100 / 78
            links.append(
                dict(
                    job=job,
                    model=m,
                    role=r.role,
                    domain=r.domain,
                    delta1=x,
                    delta2=y,
                    **{f"flip{t}": int((x >= t) != (y >= t)) for t in (5, 10, 15, 20)},
                )
            )
    return {"pulse_alarm": pd.DataFrame(rows), "h6_pairs": pd.DataFrame(links)}


def transport(t, tables):
    from followup.transfer import NEW

    u = pd.read_csv(OUT / "transfer.csv")
    keys = ["run", "phase", "model", "topic", "seed", "dose"]
    grid = u[u.step == 0]
    if (
        len(u) != 255 * 6
        or set(u.step) != {0, 1, 10, 20, 40, 80}
        or u.duplicated(["run", "step"]).any()
        or len(u[keys].drop_duplicates()) != 255
        or set(u.run) != set(range(255))
        or set(u.phase) != {"transfer"}
    ):
        raise ValueError("Invalid new trajectories")
    if (
        set(u.model) & set(t.model)
        or set(u.topic) & set(t.topic)
        or set(u.seed) & set(t.seed)
    ):
        raise ValueError("Old treatment reused")
    if (
        grid.model.nunique() != 3
        or set(grid.topic) != set(NEW)
        or set(grid.seed) != set(range(11, 16))
        or set(grid.dose) != {0, 0.25, 0.5, 0.75, 1}
        or grid.duplicated(keys[2:]).any()
        or set(grid.loc[grid.dose == 0, "topic"]) != {NEW[0]}
    ):
        raise ValueError("Bad transfer coverage")
    for step, base in [(1, "first"), (10, "guard")]:
        d = join_steps(u, step, 255)
        d["phase"] = "test"
        d["single_control"] = True
        fit = (
            t
            if step == 10
            else pd.concat(
                [
                    t[t.step != 10],
                    pd.read_csv(OUT / "first.csv").drop(columns="interrupted"),
                ]
            )
        )
        history = join_steps(fit, step, 540)
        new = diagnostic(
            pd.concat([history[history.phase != "test"], d], ignore_index=True)
        )
        for k, r in new.items():
            tables[k.replace("guard", f"transfer{step}")] = r
        for f in [tables[base + "_metrics"], new["guard_metrics"]]:
            if f.groupby("method").threshold.nunique().max() != 1:
                raise ValueError("Thresholds changed by stratum")
        pd.testing.assert_series_equal(
            tables[base + "_metrics"].groupby("method").threshold.first(),
            new["guard_metrics"].groupby("method").threshold.first(),
            check_exact=True,
        )
    return d


def main():
    from followup.extra import fork, mechanisms, timed

    t = pd.read_csv(OUT / "trajectories.csv")
    df = linked(t)
    tables = external()
    tables.update(diagnostic(df))
    tables["mechanisms"] = mechanisms(df, linked)
    tables.update(fork(t, linked, diagnostic))
    tables["external_summary"] = timed(tables["pulse_alarm"], tables["h6_pairs"])
    fresh = transport(t, tables)
    curve = []
    tables["policies"] = pd.DataFrame(
        cao(curve=curve)
        + moderation(df[df.phase == "test"], curve=curve)
        + moderation(fresh, transfer=True)
    )
    tables["frontier"] = pd.DataFrame(curve)
    for name, f in tables.items():
        f.to_csv(OUT / (name + ".csv"), index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
