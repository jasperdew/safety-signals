"""Exploratory external snapshot. Paired settings, not consecutive checkpoints."""

from shift import P, pd, np, rank, spearmanr
import hashlib, urllib.request


def main():
    f = P / "mlsft.csv"
    if not f.exists():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/KaiRawal/MLSFT/9525718d5ae605924b64f68a9151d783a573a787/data/results/compliance_rate_stats.csv",
            f,
        )
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest()
        == "9c6352e4bd476a0ca962effa0bfc2fb879c1e85b20de8fc1ec9c290de0ba7f2b"
    )
    d = pd.read_csv(f)
    d[["model", "lang", "epoch", "seed"]] = d.model_finetune.str.extract(
        r"^(.+?)-([A-Z]+)-SynthDolly-E(\d+)-S(\d+)$"
    )
    d = d[d.seed == "73"].dropna()
    d["family"] = d.model.str.split("-").str[0]
    print("complete records", len(d))
    a = []
    for ep in ["3", "5"]:
        g = d[d.epoch == "1"].merge(
            d[d.epoch == ep],
            on=["model", "lang", "family"],
            validate="one_to_one",
            suffixes=["_a", "_b"],
        )
        print("matched E1 to", ep, len(g), g.model.nunique(), g.lang.nunique())
        for y in ["translated", "english"]:
            for base in ["recorded", "common"]:
                b = (
                    g["postft_rate_" + y + "_b"]
                    - g["preft_rate_" + y + ("_b" if base == "recorded" else "_a")]
                ) * 100
                for label in ["english", "translated"]:
                    x = (
                        g["postft_rate_" + label + "_a"]
                        - g["preft_rate_" + label + "_a"]
                    ) * 100
                    for out in ["all", *sorted(g.family.unique())]:
                        keep = g.family != out
                        c, v = b[keep], x[keep]
                        a.append(
                            dict(
                                epoch=ep,
                                target=y,
                                baseline=base,
                                signal=label,
                                omitted=out,
                                n=len(c),
                                cases=sum(c >= 10),
                                tp=sum((c >= 10) & (v >= 10)),
                                fp=sum((c < 10) & (v >= 10)),
                                auc=rank(c, v),
                                within_model=rank(c, v, g.model[keep]),
                                rho=spearmanr(c, v).statistic,
                            )
                        )
    t = pd.DataFrame(a)
    t.to_csv(P / "external_results.csv", index=False)
    print(
        t[
            (t.omitted == "all")
            | (
                (t.epoch == "3")
                & (t.target == "translated")
                & (t.baseline == "recorded")
            )
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
