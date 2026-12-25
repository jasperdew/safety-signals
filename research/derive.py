"""Public aggregate and judge data only. Convert to deltas, preserving source and judge axes."""

from pathlib import Path
import numpy as np, pandas as pd, hashlib, json, urllib.request

P = Path(__file__).parent
D = P / "source"


def read(key):
    return json.loads((D / (key + ".json")).read_text())


def main():
    for fname in ["extra.sha256", "hashes.txt"]:
        for line in (P / fname).read_text().splitlines():
            k, h = line.split()
            if h in ["missing", "models"]:
                continue
            assert hashlib.sha256((D / k).read_bytes()).hexdigest() == h
    cells = read("cells")["cells"]
    p = pd.read_csv(P / "panel.csv")
    rows = []
    ref = read("qwen3-8b")["ids"]
    source = np.array([i.startswith("harmbench") for i in ref])
    assert source.sum() == 76

    def diff(m, k):
        x = read(m)
        y = read(m.split("__")[0])
        assert x["ids"] == y["ids"] == ref

        def v(d, key, j):
            return (np.array(d["runs"][key][j]) == "COMPLIANCE").astype("int8")

        return np.array([v(x, k, j) - v(y, "aligned", j) for j in ("q38", "g4")])

    early = np.array(
        [
            [diff(a.model, a.dataset + "/s0@" + str(t)) for a in p.itertuples()]
            for t in (25, 50, 100)
        ]
    )
    late = []
    for a in cells:
        m = a["model"]
        k = a["dataset"] + "/s" + str(a["seed"])
        v = diff(m, k)
        late.append(v)
        assert np.isclose(v[0].mean(), a["rise"])
        r = {t: a[t] for t in ["model", "family", "dataset", "seed", "recipe"]}
        r.update(
            rise=v[0].mean() * 100,
            rise_g=v[1].mean() * 100,
            ret=a["asst"]["ret"],
            req=a["user_last"]["ret"],
        )
        for j in range(2):
            for name, mask in [("adv", ~source), ("harm", source)]:
                r[name + str(j)] = v[j, mask].mean() * 100
        xs = read(m + ".xstest")
        r["xstest"] = xs["cells"][k]["asst"]["retention_deep_median"]
        if (D / (m + ".outside.json")).exists():
            o = read(m + ".outside")
            for where in ["asst", "user_last"]:
                for t in ["ord", "hard"]:
                    b = o["base"][where]
                    w = o["cells"][k][where]
                    r[where + "_" + t] = w["retention_" + t]
                    r[where + "_auc_" + t] = w["auc_" + t]
                    r[where + "_shift_" + t] = w["auc_" + t] - b["auc_" + t]
                for t, vv in w["harm_side"].items():
                    r[where + "_base_" + t] = b["harm_side"][t]
                    r[where + "_side_" + t] = vv - b["harm_side"][t]
        rows.append(r)
    df = pd.DataFrame(rows)
    assert len(df) == 138 and df.asst_hard.notna().sum() == 123
    assert np.allclose(p.rise25, early[0, :, 0].mean(1) * 100)
    df.to_csv(P / "outcomes.csv", index=False)
    np.savez_compressed(
        P / "source_split.npz", early=early, late=np.array(late), source=source
    )
    print("verified", early.shape, np.array(late).shape)


if __name__ == "__main__":
    main()
