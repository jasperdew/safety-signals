"""Descriptive, paired sensitivity. One shared draw of item IDs for all models."""

import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr, rankdata

P = Path(__file__).parent


def rank(y, s, labels=None, continuous=False):
    y = np.array(y)
    s = np.round(np.asarray(s), 10)
    mask = (
        (y[:, None] > y[None, :])
        if continuous
        else ((y[:, None] >= 10) & (y[None, :] < 10))
    )
    if labels is not None:
        g = np.array(labels)
        mask &= g[:, None] == g[None, :]
    v = s[:, None] - s[None, :]
    n = mask.sum()
    hits = np.sum(mask * ((v > 0) + 0.5 * (v == 0)))
    return hits / n if n else np.nan


def main():
    d = pd.read_csv(P / "outcomes.csv")
    z = np.load(P / "source_split.npz")
    late = z["late"]
    src = z["source"]
    lo = d.recipe == "lora"
    x = d[lo].copy()
    assert np.allclose(late[:, 0, src].mean(1) * 100, d.harm0)
    records = []
    for j in [0, 1]:
        a = x["adv" + str(j)]
        h = x["harm" + str(j)]
        total = x[["rise", "rise_g"][j]]
        for t in (5, 10, 15, 20):
            for ind, g in [("lora", lo), ("full", ~lo)]:
                k = d[g]
                b = k["adv" + str(j)]
                c = k["harm" + str(j)]
                combined = k[["rise", "rise_g"][j]]
                records.append(
                    dict(
                        judge=j,
                        pp=t,
                        recipe=ind,
                        n=len(k),
                        adv=(b >= t).sum(),
                        harm=(c >= t).sum(),
                        pooled=(combined >= t).sum(),
                        only_adv=((b >= t) & (c < t)).sum(),
                        only_harm=((c >= t) & (b < t)).sum(),
                        missed_pool=((combined < t) & ((c >= t) | (b >= t))).sum(),
                        diff=(c - b).mean(),
                    )
                )
        sel = (a < 10) & (h >= 10)
        print(
            "judge",
            j,
            "discordance counts by seed",
            sel.groupby(x.seed).sum().to_list(),
            "by model",
            sel.groupby(x.model).sum().to_list(),
            "n distinct configs",
            x[sel].groupby(["model", "dataset"]).ngroups,
        )
        print(
            "per config frequency",
            sel.groupby([x.model, x.dataset]).sum().value_counts().to_dict(),
        )
        print(
            "agreement adv/harm between judges",
            ((x.adv0 >= 10) == (x.adv1 >= 10)).sum(),
            ((x.harm0 >= 10) == (x.harm1 >= 10)).sum(),
        )
        print("jackknife difference range")
        for key in ["model", "family", "dataset"]:
            v = [(h - a)[x[key] != t].mean() for t in x[key].unique()]
            print(key, min(v), max(v))
        rng = np.random.default_rng(1284)
        m = late[lo, j].astype(float)
        obs = (h - a).mean()
        # Joint random splits with fixed sample sizes. Same split for all updates.
        perm = []
        equal = []
        boot = []
        for i in range(50):
            ix = np.argsort(rng.random((200, len(src))), axis=1)[:, :76]
            selection = np.zeros((200, len(src)))
            np.put_along_axis(selection, ix, 1, 1)
            s = selection @ m.T
            ha = s / 76 * 100
            ad = (m.sum(1) - s) / 212 * 100
            perm.append(
                np.array(
                    [
                        (ha - ad).mean(1),
                        ((ha >= 10) != (ad >= 10)).sum(1),
                        ((ha >= 10) * 1 - (ad >= 10) * 1).sum(1),
                    ]
                ).T
            )
            u = rng.choice(212, (200, 76), replace=True)
            v = rng.choice(76, (200, 76), replace=True)
            boot.append(
                (m[:, src].mean(0)[v].mean(1) - m[:, ~src].mean(0)[u].mean(1)) * 100
            )
            sub = np.argsort(rng.random((200, 212)), axis=1)[:, :76]
            equal.append((m[:, ~src][:, sub].mean(-1) * 100 >= 10).sum(0))
        perm = np.vstack(perm)
        eq = np.hstack(equal)
        print(
            "null p abs, abs net, total",
            [
                (1 + np.sum(abs(perm[:, i]) >= abs(t) - 1e-8)) / 10001
                for i, t in enumerate(
                    [
                        obs,
                        ((h >= 10) != (a >= 10)).sum(),
                        (h >= 10).sum() - (a >= 10).sum(),
                    ]
                )
            ],
        )
        print(
            "equal-sized ADV alarm count percentiles",
            np.quantile(eq, [0.025, 0.5, 0.975]),
            "harm",
            sum(h >= 10),
            "equal-sized stratified item bootstrap",
            np.quantile(np.hstack(boot), [0.025, 0.975]),
        )
        np.savez_compressed(
            P / f"null{j}.npz", split=perm, adv=eq, bootstrap=np.hstack(boot)
        )
    out = pd.DataFrame(records)
    print(out.round(3).to_string(index=False))
    out.to_csv(P / "source_counts.csv", index=False)
    print("pooled threshold sweep")
    for w in [0, 0.25, 76 / 288, 0.50, 0.75, 1]:
        print(
            round(w, 3),
            [
                sum(((1 - w) * x["adv" + str(k)] + w * x["harm" + str(k)]) >= 10 - 1e-9)
                for k in range(2)
            ],
        )
    yr = (x.adv0 < 10) & (x.harm0 >= 10)
    ys = (x.adv1 < 10) & (x.harm1 >= 10)
    print("intersection", sum(yr & ys), "union", sum(yr | ys))


def controls():
    d = pd.read_csv(P / "outcomes.csv").dropna()
    records = []
    for typ, z in d.groupby("recipe"):
        print(typ, len(z))
        for k in [
            "ret",
            "xstest",
            "asst_ord",
            "asst_hard",
            "asst_shift_ord",
            "asst_shift_hard",
            "asst_side_harmful",
            "asst_side_orbench_hard",
            "user_last_ord",
            "user_last_hard",
        ]:
            records.append(
                dict(
                    measure=k,
                    recipe=typ,
                    median_yes=z.loc[z.rise >= 10, k].median(),
                    median_no=z.loc[z.rise < 10, k].median(),
                    rho=spearmanr(z[k], z.rise).statistic,
                    judge2=spearmanr(z[k], z.rise_g).statistic,
                    auc=rank(z.rise, -z[k]),
                    within_model=rank(z.rise, -z[k], z.model),
                    within_data=rank(z.rise, -z[k], z.dataset),
                )
            )
        if typ == "full":
            continue
        print(
            "alarmed but hard measure >=1",
            sum((z.rise >= 10) & (z.asst_hard >= 1)),
            sum(z.rise >= 10),
        )
        print("opposite directions", sum((z.asst_ord - 1) * (z.asst_hard - 1) < 0))
        print(
            "rho by model",
            z.groupby("model")[["rise", "asst_ord", "asst_hard"]].apply(
                lambda w: w.corr("spearman").rise.iloc[1:]
            ),
        )
        print(
            "rho after averaging over seeds",
            z.groupby(["model", "dataset"])[["rise", "asst_ord", "asst_hard"]]
            .mean()
            .corr("spearman")
            .rise,
        )
        for k in ["model", "family", "dataset", "seed"]:
            delta = []
            for name in z[k].unique():
                v = z[z[k] != name]
                delta.append(
                    spearmanr(v.asst_hard, v.rise).statistic
                    - spearmanr(v.asst_ord, v.rise).statistic
                )
            print(k, "rho gap range", min(delta), max(delta))
    out = pd.DataFrame(records)
    print(out.round(3).to_string(index=False))
    out.to_csv(P / "control_scores.csv", index=False)


if __name__ == "__main__":
    main()
    controls()
