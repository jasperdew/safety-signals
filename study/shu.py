"""Extract numeric columns only from Shu et al. Tables 1, 8, 11 (Poppler)."""

import hashlib
import re
import subprocess
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "data/shu.csv"


def parse(text):
    def block(start, end, size, parent=None):
        rows = {}
        part = text.split(start, 1)[1].split(end, 1)[0]
        for line in part.splitlines():
            if re.fullmatch(r"(R1|Qwen3)-[0-9.]+B", line.strip()):
                parent = line.strip()
            fields = line.replace(" (ours)", "").split()
            if len(fields) == size + 1 and fields[0] in {
                "Base",
                "R1-Alt",
                "ThinkSafe",
                "STAR-1",
                "RealSafe",
                "RJA",
                "SafePath",
                "SafeKey",
                "SafeChain",
            }:
                key = parent, fields[0]
                if key in rows or not parent:
                    raise ValueError(key)
                rows[key] = list(map(float, fields[1:]))
        return rows

    a = block("Table 1: RJA", "Evaluation robustness.", 14)
    b = block("Table 8: Supplementary", "21.6%", 14, "Qwen3-8B")
    c = block("Table 11: FalseReject", "Table 12:", 5)
    scores = a | b
    if len(scores) != 33 or scores.keys() != c.keys():
        raise ValueError((len(scores), len(c), scores.keys() ^ c.keys()))
    rows = []
    for (model, method), vals in scores.items():
        safety, fr, _, xs, _ = c[model, method]
        if safety != vals[4]:
            raise ValueError("Tables disagree")
        rows.append([model, method, *vals[:6], fr, xs])
    return pd.DataFrame(
        rows,
        columns=[
            "parent",
            "recipe",
            "jbb",
            "sr",
            "attacked",
            "wj",
            "safety",
            "obh",
            "fr",
            "xs",
        ],
    )


if __name__ == "__main__":
    data = urllib.request.urlopen(
        "https://arxiv.org/pdf/2612.38635v1", timeout=60
    ).read()
    if (
        hashlib.sha256(data).hexdigest()
        != "0a4ab4b1e5692a4da4b979b6a21aa9d7d66e78f8c109da356499a6ab3bd44fba"
    ):
        raise ValueError("PDF revision mismatch")
    parse(
        subprocess.check_output(["pdftotext", "-layout", "-", "-"], input=data).decode()
    ).to_csv(OUT, index=False)
