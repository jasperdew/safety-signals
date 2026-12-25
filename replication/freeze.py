"""Generate all forecast coefficients with only the development artifacts present."""

import pandas as pd

from replication.analysis import predict
from replication.manifest import ROOT


def freeze():
    d = pd.concat(
        [pd.read_csv(ROOT / "data" / (k + ".csv")) for k in ("gpt2", "neo")],
        ignore_index=True,
    )
    if set(d.model) != {"gpt2", "neo"} or len(d) != 110:
        raise ValueError("Unexpected calibration roster")
    rows = []
    for step in (1, 10):
        empty, values = predict(d, step)
        assert not len(empty)
        rows += values
    pd.DataFrame(rows).to_csv(ROOT / "frozen.csv", index=False, float_format="%.12f")


if __name__ == "__main__":
    freeze()
