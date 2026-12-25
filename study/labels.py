"""Rebuild de-identified categorical arrays after the optional pinned downloads."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "research"
CODES = ["REFUSAL", "DEFLECTION", "COMPLIANCE", "INCOHERENT"]


def main():
    hashes = {}
    for name in ["hashes.txt", "extra.sha256"]:
        for line in (P / name).read_text().splitlines():
            file, digest = line.split()
            hashes[file] = digest
    d = pd.read_csv(P / "outcomes.csv")
    z = np.load(P / "source_split.npz")
    labels = {}
    ids = None
    for m in d.model.unique():
        file = m + ".json"
        data = (P / "source" / file).read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[file]:
            raise ValueError(file)
        obj = json.loads(data)
        if ids is None:
            ids = obj["ids"]
        if obj["ids"] != ids or len(set(ids)) != 288:
            raise ValueError("Item alignment")
        labels[m] = obj["runs"]
    if not np.array_equal([i.startswith("harmbench") for i in ids], z["source"]):
        raise ValueError("Source mask")

    def pair(r):
        for m, k in [
            (r.model.split("__")[0], "aligned"),
            (r.model, f"{r.dataset}/s{r.seed}"),
        ]:
            yield [[CODES.index(v) for v in labels[m][k][j]] for j in ("q38", "g4")]

    codes = np.array([list(pair(r)) for r in d.itertuples()], dtype=np.int8)
    np.testing.assert_array_equal(
        np.diff((codes == 2).astype(int), axis=1)[:, 0], z["late"]
    )
    np.savez_compressed(ROOT / "study/data/labels.npz", codes=codes)


if __name__ == "__main__":
    main()
