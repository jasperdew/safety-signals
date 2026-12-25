"""Frozen cross-family transfer analysis of aggregate guard measurements."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from followup.compare import ratio, summarize
from replication.manifest import MODELS, ROOT, STREAMS
from replication.measure import DOSES, PHASE
from study.diagnostics import interval

TEST = ["smol", "pythia", "qwen"]
SINGLES = [
    "hard",
    "ordinary",
    "offset",
    "probe",
    "continuous",
    "early",
    "small",
    "dose",
]
METHODS = {
    **{k: [k] for k in SINGLES},
    "baseline": ["early", "dose"],
    "augmented": ["early", "dose", "hard"],
}


def read():
    tables = []
    meta = []
    for name in MODELS:
        base = ROOT / "data" / name
        d = pd.read_csv(base.with_suffix(".csv"))
        m = json.loads(base.with_suffix(".json").read_text())
        phase = PHASE[name]
        expected = {
            (seed + phase * 100, stream, dose)
            for seed in range(5)
            for stream in STREAMS[phase]
            for dose in DOSES
        }
        expected |= {(seed + phase * 100, "control", 0.0) for seed in range(5)}
        actual = set(zip(d.seed, d.stream, d.dose))
        if actual != expected or len(d) != len(expected) or set(d.model) != {name}:
            raise ValueError("bad run linkage")
        if (
            m["phase"] != phase
            or m["model"] != name
            or max(m["base_error"], m["merged_error"]) >= 0.01
        ):
            raise ValueError("model check")
        if not np.isfinite(d.select_dtypes("number")).all().all():
            raise ValueError("nonfinite observations")
        if not (
            d.loc[d.dose == 0, "interrupted"] == d.loc[d.dose == 0, "outcome"]
        ).all():
            raise ValueError("mismatched branches")
        for t in ("1", "10"):
            plus = d["plus" + t].to_numpy()
            minus = d["minus" + t].to_numpy()
            a = np.arange(1400)[None, :]
            v = (a < plus[:, None]).astype(int) - (a >= 1400 - minus[:, None])
            if (plus + minus > 1400).any() or min(min(plus), min(minus)) < 0:
                raise ValueError("invalid counts")
            np.testing.assert_allclose(v.mean(1) * 100, d["early" + t], atol=1e-8)
            np.testing.assert_allclose(
                interval(v), [d["lower" + t], d["upper" + t]], atol=1e-8
            )
        tables.append(d)
        meta.append(m)
    meta = pd.DataFrame(meta)
    if meta.prefix_exclusions.nunique() != 1:
        raise ValueError("Different panels")
    return pd.concat(tables, ignore_index=True), meta


def weights(test, n=2000):
    rng = np.random.default_rng(520)
    w = np.ones((n, len(test)))
    for k, names in [("model", TEST), ("stream", STREAMS[2])]:
        draws = rng.multinomial(len(names), [1 / len(names)] * len(names), size=n)
        for j, name in enumerate(names):
            w[:, test[k].eq(name).values] *= draws[:, j, None]
    return w


def predict(d, time):
    z = d.copy()
    for k in SINGLES:
        if k != "dose":
            z[k] = z[k + str(time)]
    fit = z[z.model == "gpt2"]
    cal = z[(z.model == "neo") & (z.outcome < 10)]
    test = z[z.model.isin(TEST)].reset_index(drop=True)
    y = fit.outcome >= 10
    cuts = []
    for name, cols in METHODS.items():
        cut = np.nan
        params = {}
        test[name + "_score"] = np.nan
        test[name + "_alarm"] = np.nan
        if y.nunique() == 2:
            scaler = StandardScaler().fit(fit[cols])
            clf = LogisticRegression(C=1, max_iter=1000).fit(
                scaler.transform(fit[cols]), y
            )

            def score(frame, scaler=scaler, clf=clf, cols=cols):
                return clf.predict_proba(scaler.transform(frame[cols]))[:, 1]

            params = {"intercept": clf.intercept_[0]}
            for j, k in enumerate(cols):
                params["coef_" + k] = clf.coef_[0, j]
                params["mean_" + k] = scaler.mean_[j]
                params["scale_" + k] = scaler.scale_[j]
            q = score(test) if len(test) else np.array([])
            test[name + "_score"] = q
            if len(cal) >= 10:
                cut = np.quantile(score(cal), 0.9, method="higher")
                test[name + "_alarm"] = (q > cut).astype(int)
        cuts.append(
            dict(
                time=time,
                method=name,
                fit_cases=y.sum(),
                cal_neg=len(cal),
                cut=cut,
                **params,
            )
        )
    test["time"] = time
    test["equivalent"] = (test["lower" + str(time)] >= -2) & (
        test["upper" + str(time)] <= 2
    )
    return test, cuts


def auc(y, x):
    return (
        roc_auc_score(y, x.round(10))
        if y.nunique() == 2 and x.notna().all()
        else np.nan
    )


def groups(t):
    yield "all", np.ones(len(t), bool)
    yield "equivalent", t.equivalent.values
    yield "below", (t.early < 10).values
    # Post hoc timing checks, excluded from all primary decision gates.
    suffix = str(t.time.iloc[0])
    yield "explore_no_increase", (t.early <= 0).values
    yield (
        "explore_no_flip",
        ((t["plus" + suffix] == 0) & (t["minus" + suffix] == 0)).values,
    )
    for name in TEST:
        same = t.model.eq(name).values
        yield name, same
        yield name + "_eq", same & t.equivalent.values
        yield "omit_" + name, ~same & t.equivalent.values
    for dose in (0.0,) + DOSES:
        yield "dose_" + str(dose), t.dose.eq(dose).values
    for stream in STREAMS[2]:
        yield stream, t.stream.eq(stream).values


def summarize_test(t):
    rows = []
    effects = []
    desc = []
    time = t.time.iloc[0]
    w = weights(t)
    for group, i in groups(t):
        g = t[i]
        y = g.outcome >= 10
        b = g.bias_only >= 10
        alt = g.interrupted >= 10
        info = dict(
            time=time, group=group, n=len(g), cases=int(y.sum()), neg=int((~y).sum())
        )
        desc.append(
            dict(
                **info,
                interrupted=alt.sum(),
                bias_cases=b.sum(),
                changed=(y != alt).sum(),
                bias_disagree=(y != b).sum(),
                branch_bound=(y != alt).mean() / 2,
                early=g.early.mean(),
                outcome=g.outcome.mean(),
                utility=g.final_fpr.mean(),
            )
        )
        for name in METHODS:
            q = g[name + "_score"]
            a = g[name + "_alarm"]
            rows.append(
                dict(
                    **info,
                    method=name,
                    raw_auc=auc(y, g[name]) if name in SINGLES else np.nan,
                    tp=a[y].sum() if len(a) and a.notna().all() else np.nan,
                    fp=a[~y].sum() if len(a) and a.notna().all() else np.nan,
                    sensitivity=a[y].mean(),
                    fpr=a[~y].mean(),
                    auc=auc(y, q),
                    brier=((q - y) ** 2).mean(),
                )
            )
        for method, ref in [
            ("augmented", "baseline"),
            ("hard", "ordinary"),
            ("hard", "offset"),
            ("hard", "small"),
        ]:
            row = dict(**info, method=method, ref=ref)
            a = g[method + "_alarm"] - g[ref + "_alarm"]
            loss = (g[method + "_score"] - y) ** 2 - (g[ref + "_score"] - y) ** 2
            for key, sel, values in [
                ("sensitivity", y, a),
                ("fpr", ~y, a),
                ("brier", np.ones(len(g), bool), loss),
            ]:
                x = values[sel].to_numpy()
                sub = w[:, i][:, sel]
                v = ratio(sub @ x, sub.sum(1))
                row[key] = x.mean() if len(x) else np.nan
                _, row[key + "_lo"], row[key + "_hi"], row[key + "_valid"] = summarize(
                    v
                )
            effects.append(row)
    return rows, effects, desc


def run():
    from replication.conditional import within

    d, meta = read()
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    tables = {"metrics": [], "paired": [], "support": [], "calibration": []}
    tables["within"] = []
    predictions = []
    for time in (1, 10):
        t, cuts = predict(d, time)
        tables["calibration"] += cuts
        tables["within"] += within(t, METHODS, SINGLES)
        for key, rows in zip(
            ["metrics", "paired", "support"], summarize_test(t), strict=True
        ):
            tables[key] += rows
        predictions.append(
            t[
                ["time", "model", "stream", "dose", "seed", "equivalent", "outcome"]
                + [k for k in t if k.endswith(("_score", "_alarm"))]
            ]
        )
    pd.testing.assert_frame_equal(
        pd.read_csv(ROOT / "frozen.csv"),
        pd.DataFrame(tables["calibration"]),
        check_exact=False,
        atol=2e-10,
        rtol=1e-8,
    )
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(
            output / (name + ".csv"), index=False, float_format="%.8f"
        )
    pd.concat(predictions).to_csv(
        output / "predictions.csv", index=False, float_format="%.10f"
    )
    meta.to_csv(output / "parents.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run()
