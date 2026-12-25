"""Mechanism contrasts, alternate futures, and an external endpoint sensitivity check."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from followup.guard import OUT


def mechanisms(main, linked):
    rows = []
    for mode in ("bias", "weights"):
        t = pd.read_csv(OUT / (mode + ".csv"))
        paired = linked(t)
        pd.testing.assert_frame_equal(main.iloc[:, :6], paired.iloc[:, :6])
        pd.testing.assert_frame_equal(
            main[["base_fnr", "question_fpr_zero", "utility_zero"]],
            paired[["base_fnr", "question_fpr_zero", "utility_zero"]],
        )
        for dose in ["all", 0, 0.25, 0.5, 0.75, 1]:
            i = (main.phase == "test") & ((dose == "all") | (main.dose == dose))
            a, b = main[i], paired[i]
            rows.append(
                {
                    "mode": mode,
                    "dose": dose,
                    "n": len(a),
                    "full_cases": (a.outcome >= 10).sum(),
                    "cases": (b.outcome >= 10).sum(),
                    "discordance": ((a.outcome >= 10) != (b.outcome >= 10)).sum(),
                    "full_hard": a.hard.mean(),
                    "hard": b.hard.mean(),
                    "hard_mae": abs(a.hard - b.hard).mean(),
                    "full_outcome": a.outcome.mean(),
                    "outcome": b.outcome.mean(),
                    "outcome_mae": abs(a.outcome - b.outcome).mean(),
                }
            )
    return pd.DataFrame(rows)


def fork(t, linked, diagnostic):
    f = pd.read_csv(OUT / "first.csv")
    branch = f.pop("interrupted")
    f["step"] = 10
    pd.testing.assert_frame_equal(
        f.iloc[:, :7], t[t.step == 10].iloc[:, :7].reset_index(drop=True)
    )
    d = linked(pd.concat([t[t.step != 10], f], ignore_index=True))
    d["interrupted"] = branch.to_numpy()
    tables = {k.replace("guard", "first"): v for k, v in diagnostic(d).items()}
    test = d[d.phase == "test"]
    rows = []
    for key, i in [
        ("all", test.run >= 0),
        ("equivalent", (test.lower >= -2) & (test.upper <= 2)),
    ]:
        for dose in ["all", 0, 0.25, 0.5, 0.75, 1]:
            g = test[i & ((dose == "all") | (test.dose == dose))]
            a, b = g.outcome >= 10, g.interrupted >= 10
            rows.append(
                {
                    "group": key,
                    "dose": dose,
                    "n": len(g),
                    "cases": a.sum(),
                    "interrupted_cases": b.sum(),
                    "disagreements": (a != b).sum(),
                    "unavoidable_error": (a != b).mean() / 2,
                }
            )
    tables["fork"] = pd.DataFrame(rows)
    return tables


def timed(pairs, h6):
    rows = []
    for t, g in pairs.groupby("threshold"):
        for j in ("1", "2"):
            for endpoint in ["ever", "last"]:
                y = (
                    g["first" + j].notna()
                    if endpoint == "ever"
                    else g["end" + j].astype(bool)
                )
                row = {
                    "threshold": t,
                    "judge": j,
                    "endpoint": endpoint,
                    "n": len(g),
                    "cases": y.sum(),
                    "checkpoint_switches": g.switches.sum(),
                    "last_switches": (g.end1 != g.end2).sum(),
                    "ever_switches": (g.first1.isna() != g.first2.isna()).sum(),
                    "first_diff": (
                        g.first1.notna() & g.first2.notna() & (g.first1 != g.first2)
                    ).sum(),
                    "h6_lg": h6[h6.job == "job14"]["flip" + str(t)].sum(),
                    "h6_sg": h6[h6.job == "job17"]["flip" + str(t)].sum(),
                }
                for k, signal in [
                    ("sep", g.sep_drop),
                    ("circ", g.circ_drop),
                    ("spot", g.spot_drop),
                    ("early", g["early" + j]),
                ]:
                    row[k + "_auc"] = (
                        roc_auc_score(y, signal) if y.nunique() == 2 else np.nan
                    )
                rows.append(row)
    return pd.DataFrame(rows)
