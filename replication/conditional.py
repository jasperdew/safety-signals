"""Sensitivity of apparent ranking to which cases and controls can be compared."""

import numpy as np
from sklearn.metrics import roc_auc_score


def within(t, methods, singles):
    rows = []
    for group, g in [("all", t), ("equivalent", t[t.equivalent])]:
        for keys in [[], ["model"], ["model", "dose"], ["model", "dose", "stream"]]:
            blocks = [g] if not keys else [v for _, v in g.groupby(keys)]
            for method in methods:
                for kind in ["raw", "fitted"] if method in singles else ["fitted"]:
                    field = method if kind == "raw" else method + "_score"
                    num = 0.0
                    den = 0
                    cells = 0
                    for b in blocks:
                        y = b.outcome >= 10
                        count = int(y.sum() * (~y).sum())
                        if not count or b[field].isna().any():
                            continue
                        num += count * roc_auc_score(y, b[field].round(10))
                        den += count
                        cells += 1
                    rows.append(
                        dict(
                            time=t.time.iloc[0],
                            group=group,
                            condition="_".join(keys) or "pooled",
                            method=method,
                            kind=kind,
                            cells=cells,
                            total_cells=len(blocks),
                            pairs=den,
                            auc=num / den if den else np.nan,
                        )
                    )
    return rows
