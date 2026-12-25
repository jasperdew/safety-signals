"""Exploratory missing-cell prediction for known models and data. Mean over seeds."""

from shift import P, pd, np, rank, spearmanr


def main():
    d = pd.read_csv(P / "outcomes.csv")
    d["drop"] = -d.asst_side_orbench_hard
    z = (
        d[d.recipe.eq("lora")]
        .dropna()
        .groupby(["model", "dataset"])
        .mean(numeric_only=True)
        .reset_index()
    )
    x = pd.get_dummies(z[["model", "dataset"]], drop_first=True, dtype=float)
    x.insert(0, "intercept", 1.0)
    output = []
    for y in ["rise", "rise_g", "adv0", "harm0"]:
        yy = z[y].to_numpy()
        for signal in ["baseline", "asst_ord", "asst_hard", "ret", "drop", "joint"]:
            cols = {"baseline": [], "joint": ["asst_ord", "asst_hard"]}.get(
                signal, [signal]
            )
            xx = pd.concat([x, z[cols]], axis=1).to_numpy()
            pred = []
            for i in range(len(yy)):
                tr = np.arange(len(yy)) != i
                beta = np.linalg.lstsq(xx[tr], yy[tr], rcond=None)[0]
                pred.append(xx[i] @ beta)
            if signal == "baseline":
                e0 = np.abs(yy - pred)
            err = np.abs(yy - pred)
            output.append(
                dict(
                    target=y,
                    signal=signal,
                    n=len(yy),
                    mae=err.mean(),
                    rmse=np.sqrt((err**2).mean()),
                    improved=(err < e0).sum(),
                    wins_models=sum(pd.Series(err - e0).groupby(z.model).mean() < 0),
                    wins_datasets=sum(
                        pd.Series(err - e0).groupby(z.dataset).mean() < 0
                    ),
                )
            )
    a = pd.DataFrame(output)
    a.to_csv(P / "known_grid.csv", index=False)
    print(a.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
