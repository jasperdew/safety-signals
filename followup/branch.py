"""Retain only the new first checkpoint and the branched endpoint."""

import pandas as pd

from followup.guard import OUT


def branch():
    d, p, s = [
        pd.read_csv(OUT / (k + ".csv")) for k in ("trajectories", "prefix", "stop")
    ]

    def check(a, b):
        pd.testing.assert_frame_equal(
            a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True
        )

    check(d, p[p.step != 1])
    check(p[p.step <= 1], s[s.step <= 1])
    check(p[p.dose == 0], s[s.dose == 0])
    f = p[p.step == 1].copy()
    f["interrupted"] = s.loc[s.step == 80, "outcome"].values
    if len(f) != 540 or f.interrupted.isna().any():
        raise ValueError("Bad branch")
    f.to_csv(OUT / "first.csv", index=False, float_format="%.10f")
    for k in ("prefix", "stop"):
        (OUT / (k + ".csv")).unlink()


if __name__ == "__main__":
    branch()
