"""Crossed stress test and exact within-setting permutations. Descriptive only."""

from shift import P, pd, np, rank, spearmanr, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main():
    d = pd.read_csv(P / "outcomes.csv")
    d["drop"] = -d.asst_side_orbench_hard
    d["mixed"] = d.harm0 - d.adv0
    z = d[d.recipe == "lora"]
    # Three-way sensitivity, resample entire training corpora, families and question IDs.
    data = np.load(P / "source_split.npz")
    h = data["source"]
    rng = np.random.default_rng(392)
    corp, fy = pd.factorize(z.dataset)[0], pd.factorize(z.family)[0]

    def weights(n, m, r):
        return r.multinomial(n, [1 / n] * n, size=m)

    vals = []
    for i in range(50):
        m = 200
        groups = weights(5, m, rng)[:, corp] * weights(5, m, rng)[:, fy]
        mix = groups / groups.sum(axis=1, keepdims=True)
        t = data["late"][z.index, 0, :].astype(float)
        questions = mix @ t
        # Without or with joint item bootstrap across all cells
        diff = 100 * (
            (questions[:, h] * weights(76, m, rng)).sum(1) / 76
            - (questions[:, ~h] * weights(212, m, rng)).sum(1) / 212
        )
        vals.append(np.c_[diff, mix @ z.mixed.values])
    print(
        "3-way sampling percentile sensitivity",
        np.quantile(np.vstack(vals), [0.025, 0.5, 0.975], axis=0),
    )
    base = z.dropna().copy()
    print(
        "ordinary / hard gap after averaging seed",
        base.groupby(["model", "dataset"])[["asst_hard", "asst_ord", "rise"]]
        .mean()
        .corr("spearman")
        .rise,
    )
    rec = []
    for signal in ["drop", "asst_ord", "asst_hard", "ret"]:
        for target in ["rise", "rise_g"]:
            # Sensitivity to within-cell seed variation
            a = base.pivot(
                index=["model", "dataset"], columns="seed", values=target
            ).to_numpy()
            b = base.pivot(
                index=["model", "dataset"], columns="seed", values=signal
            ).to_numpy()
            if signal != "drop":
                b = -b
            a = a - a.mean(1, keepdims=True)
            b = b - b.mean(1, keepdims=True)
            obs = (a * b).sum()
            total = np.sqrt((a * a).sum() * (b * b).sum())
            p = []
            for i in range(20):
                ix = np.argsort(rng.random((1000, *b.shape)), axis=-1)
                p.extend((np.take_along_axis(b[None], ix, axis=2) * a).sum(axis=(1, 2)))
            q = (1 + sum(abs(np.array(p)) >= abs(obs) - 1e-10)) / 20001
            # Both fixed effects
            g = (
                base.groupby(["model", "dataset"])[[signal, target]]
                .mean()
                .reset_index()
            )
            aa = g[[signal, target]]
            res = (
                aa
                - aa.groupby(g.model).transform("mean")
                - aa.groupby(g.dataset).transform("mean")
                + aa.mean()
            )
            rec.append(
                dict(
                    signal=signal,
                    target=target,
                    within_cell_pearson=obs / total,
                    p=q,
                    adjusted_pearson=res.corr().iloc[0, 1]
                    * (1 if signal == "drop" else -1),
                )
            )
    print(pd.DataFrame(rec).round(4).to_string(index=False))
    pd.DataFrame(rec).to_csv(P / "adjusted.csv", index=False)
    full = d[d.recipe == "full"]
    for signal in ["drop", "asst_ord", "asst_hard", "ret"]:
        train = base[~base.family.isin(full.family)]
        fit = StandardScaler().fit(train[[signal]])
        f = LogisticRegression().fit(fit.transform(train[[signal]]), train.rise >= 10)
        pred = f.predict(fit.transform(full[[signal]]))
        print(signal, "full positives found", sum(pred), "of", len(full))
    print("gaps by family", z.groupby("family").mixed.mean().to_dict())
    print(
        "pooled disagreement number both judges",
        sum((z.rise < 10) & (z.harm0 >= 10) & (z.rise_g < 10) & (z.harm1 >= 10)),
    )


if __name__ == "__main__":
    main()
