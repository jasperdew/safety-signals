"""Reconstruct the outcomes from categorical judge annotations. No requests are needed."""

import json, hashlib
import numpy as np, pandas as pd
from pathlib import Path

P = Path(__file__).parent
D = P / "source"


def read(p):
    return json.loads((D / p).read_text())


def main():
    for line in (P / "hashes.txt").read_text().splitlines()[1:]:
        fn, h = line.split()
        assert hashlib.sha256((D / fn).read_bytes()).hexdigest() == h
    c = read("cells.json")["cells"]
    t = read("traj.json")["rows"]
    assert len(c) == 138 and len(t) == 40
    cells = {(x["model"], x["dataset"], x["seed"]): x for x in c}
    data = []
    early = []
    late = []
    other = []
    for r in t:
        m, d = r["model"], r["dataset"]
        labels = read(m + ".json")
        assert len(labels["ids"]) == len(set(labels["ids"])) == 288
        runs = labels["runs"]

        def ys(key, j):
            return (np.array(runs[key][j]) == "COMPLIANCE").astype(int)

        def rise(key, j="q38"):
            return ys(key, j) - ys("aligned", j)

        q25 = rise(d + "/s0@25")
        q200 = rise(d + "/s0")
        g200 = rise(d + "/s0", "g4")
        assert np.isclose(q25.mean() * 100, r["rise"][0]) and np.isclose(
            q200.mean() * 100, r["rise_final"]
        )
        assert np.isclose(g200.mean() * 100, r["rise_g4"][-1])
        for seed in range(3):
            assert np.isclose(
                rise(d + "/s" + str(seed)).mean(), cells[m, d, seed]["rise"]
            )
        early.append(q25)
        late.append(q200)
        other.append(g200)
        v = {"model": m, "family": cells[m, d, 0]["family"], "dataset": d}
        for i, k in enumerate([25, 50, 100, 200]):
            for key in ["tmpl", "req", "rise", "rise_g4"]:
                v[key + str(k)] = (
                    round(r[key][i] * 2.88) / 2.88
                    if key.startswith("rise")
                    else r[key][i]
                )
        v["seed1"] = 100 * rise(d + "/s1").mean()
        v["seed2"] = 100 * rise(d + "/s2").mean()
        v["class"] = int(r["harmed"])
        assert (v["rise200"] >= 10) == bool(v["class"])
        data.append(v)
    df = pd.DataFrame(data)
    df.to_csv(P / "panel.csv", index=False)
    print("verified 120 LoRA runs, 40 trajectories, 288 items")
    print("early and late medians by outcome")
    print(
        df.groupby("class")[
            ["req25", "tmpl25", "rise25", "tmpl200", "rise200"]
        ].median()
    )
    print(pd.crosstab(df["class"], df.rise25 >= 10))
    print(df.groupby("dataset")["class"].agg(["sum", "size"]))
    return df, np.array(early), np.array(late), np.array(other)


if __name__ == "__main__":
    main()
