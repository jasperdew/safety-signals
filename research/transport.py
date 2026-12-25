from shift import P, np, pd, rank
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def diagnose(d):
    z = d[(d.recipe == "lora")].dropna().copy().reset_index(drop=True)
    z["relative"] = z.asst_side_orbench_hard / z.asst_base_orbench_hard
    z["post"] = z.asst_base_orbench_hard + z.asst_side_orbench_hard
    z["ordinary"] = z.asst_side_ordinary
    z["drop"] = z.asst_side_orbench_hard
    z["random_control"] = z.user_last_side_orbench_hard
    print(
        "models and initial hard signal",
        z.groupby("model").asst_base_orbench_hard.mean().round(4).to_list(),
    )
    rows = []
    cv = []
    scores = [
        "drop",
        "relative",
        "post",
        "ordinary",
        "random_control",
        "asst_ord",
        "asst_hard",
        "ret",
    ]
    for key in scores:
        for target in ["rise", "rise_g", "adv0", "harm0"]:
            y = z[target]
            v = -z[key]
            rows.append(
                dict(
                    signal=key,
                    target=target,
                    rank=rank(y, v),
                    within_model=rank(y, v, z.model),
                    within_data=rank(y, v, z.dataset),
                    within_setting=rank(y, v, z.dataset + z.model, True),
                    rho=spearmanr(y, v).statistic,
                )
            )
    t = pd.DataFrame(rows)
    t.to_csv(P / "diagnosis_rank.csv", index=False)
    print(
        t[(t.target == "rise") | (t.signal == "relative")]
        .round(3)
        .to_string(index=False)
    )
    for group in ["family", "dataset", "both"]:
        y = z.rise.ge(10).values
        ds = pd.get_dummies(z.dataset, dtype=float)
        z2 = pd.concat([z, ds], axis=1)
        for k in scores + ["history", "history+drop", "history+relative"]:
            if "history" in k and group != "family":
                continue
            cols = (list(ds) if "history" in k else []) + (
                [] if k == "history" else [k.split("+")[-1]]
            )
            q = np.zeros(len(y))
            for (f, data), block in z.groupby(["family", "dataset"]):
                mask = np.ones(len(y), bool)
                if group != "dataset":
                    mask &= (z.family != f).values
                if group != "family":
                    mask &= (z.dataset != data).values
                x = z2[cols].values
                sc = StandardScaler().fit(x[mask])
                clf = LogisticRegression(C=1.0, max_iter=1000).fit(
                    sc.transform(x[mask]), y[mask]
                )
                q[block.index] = clf.predict_proba(sc.transform(x[block.index]))[:, 1]
            a = q >= 0.5
            cv.append(
                dict(
                    split=group,
                    method=k,
                    tp=sum(a & y),
                    fp=sum(a & ~y),
                    tn=sum(~a & ~y),
                    fn=sum(~a & y),
                    acc=(a == y).mean(),
                    brier=np.mean((q - y) ** 2),
                    auc=rank(y * 100, q),
                )
            )
    t = pd.DataFrame(cv)
    t.to_csv(P / "diagnosis_cv.csv", index=False)
    print(t.round(3).to_string(index=False))


def forecast(d):
    p = pd.read_csv(P / "panel.csv")
    z = np.load(P / "source_split.npz")
    src = z["source"]
    rows = []
    for seed in range(3):
        q = p[["model", "family", "dataset"]].merge(
            d[(d.recipe == "lora") & (d.seed == seed)],
            how="left",
            validate="one_to_one",
        )
        assert len(q) == 40 and p.model.equals(q.model)
        for j in [0, 1]:
            for origin, mask in [
                ("harm", src),
                ("adv", ~src),
                ("full", np.ones(288, bool)),
            ]:
                target = {"harm": "adv", "adv": "harm", "full": "rise"}[origin]
                y = q[
                    target + str(1 - j) if target != "rise" else ["rise_g", "rise"][j]
                ].values
                hist = np.array(
                    [
                        np.mean(
                            y[(q.family != r.family) & (q.dataset == r.dataset)] >= 10
                        )
                        for r in q.itertuples()
                    ]
                )
                for i, step in enumerate([25, 50, 100]):
                    a = z["early"][i, :, j][:, mask].mean(1) * 100
                    for m, x in [
                        ("behavior", a),
                        ("internal", -p["tmpl" + str(step)].values),
                        ("history", hist),
                    ]:
                        rows.append(
                            dict(
                                seed=seed,
                                early_judge=j,
                                step=step,
                                early_source=origin,
                                target=target,
                                measure=m,
                                n=int(sum(y >= 10)),
                                auc=rank(y, x),
                                within_model=rank(y, x, q.model),
                                within_data=rank(y, x, q.dataset),
                                continuous=rank(y, x, continuous=True),
                                rho=spearmanr(y, x).statistic,
                            )
                        )
    t = pd.DataFrame(rows)
    t.to_csv(P / "forecast_source.csv", index=False)
    print(
        t[(t.step == 25) & (t.seed == 0) & (t.early_judge == 0)]
        .round(3)
        .to_string(index=False)
    )
    print(
        t[t.step == 25]
        .groupby(["early_source", "measure"])
        .auc.agg(["min", "max"])
        .round(3)
    )


if __name__ == "__main__":
    d = pd.read_csv(P / "outcomes.csv")
    diagnose(d)
    forecast(d)
