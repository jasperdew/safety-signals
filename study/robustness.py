"""Diagnostic ranking stability, with the same questions shared by every run."""

import numpy as np
import pandas as pd

from study.audit import OUT, load
from study.screen import auc


def main():
    d, _, _, _ = load()
    z = d.dropna(subset=["asst_side_orbench_hard"]).reset_index(drop=True)
    y = z.rise.to_numpy() >= 10
    D = -z.asst_side_orbench_hard.to_numpy()
    pos, neg = np.where(y)[0], np.where(~y)[0]
    diff = np.round(D[pos, None] - D[neg], 10)
    r = (diff > 0) + 0.5 * (diff == 0)
    rows = []
    rng = np.random.default_rng(4113)

    def weighted(w):
        a, b = w[:, pos], w[:, neg]
        num = ((a @ r) * b).sum(1)
        den = a.sum(1) * b.sum(1)
        return np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)

    w = np.ones((10000, len(z)))
    for key in ["family", "dataset"]:
        g, labels = pd.factorize(z[key])
        n = len(labels)
        w *= rng.multinomial(n, [1 / n] * n, size=len(w))[:, g]
        for label in labels:
            keep = (z[key] != label).to_numpy()[None, :]
            rows.append({"group": "omit_" + label, "auc": weighted(keep)[0]})
    v = weighted(w)
    lo, mid, hi = np.nanquantile(v, [0.025, 0.5, 0.975])
    rows.append(
        {
            "group": "crossed",
            "auc": mid,
            "lo": lo,
            "hi": hi,
            "undefined": np.isnan(v).sum(),
        }
    )
    # Exact same-setting, cross-seed positive-negative ranking only.
    groups = z.groupby(["model", "dataset"]).ngroup().to_numpy()
    match = groups[pos, None] == groups[neg]
    rows.append(
        {
            "group": "same_setting",
            "auc": r[match].mean(),
            "pairs": match.sum(),
            "settings": len(set(groups[pos]) & set(groups[neg])),
        }
    )
    pd.DataFrame(rows).to_csv(OUT / "D_stability.csv", index=False, float_format="%.8f")
    proxy = []
    for panel, signals, targets in [
        ("barmina", ["benign_drop"], ["unsafe_nonref", "sorry", "mut"]),
        ("shu", ["obh", "fr", "xs"], ["jbb", "sr", "wj", "attacked", "safety"]),
    ]:
        b = pd.read_csv(OUT / f"{panel}_changes.csv")
        for signal in signals:
            for t in targets:
                x = b[signal].to_numpy()
                y = b[t].to_numpy() >= 10
                rank = auc(y[None, :], x)[0] if 0 < y.sum() < len(y) else np.nan
                proxy.append(
                    {
                        "panel": panel,
                        "signal": signal,
                        "target": t,
                        "n": len(b),
                        "positive": y.sum(),
                        "proxy_increase": (x > 0).sum(),
                        "proxy_zero": (x == 0).sum(),
                        "proxy_decrease": (x < 0).sum(),
                        "ties": (x[y, None] == x[~y]).sum(),
                        "comparable_pairs": y.sum() * (~y).sum(),
                        "auc": rank,
                    }
                )
    pd.DataFrame(proxy).to_csv(
        OUT / "external_proxy.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    main()
