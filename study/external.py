"""Partial external checks. Never infer a crossed judge effect from marginal tables."""

from itertools import combinations
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def read(name, keys, n):
    d = pd.read_csv(ROOT / f"study/data/{name}.csv")
    if len(d) != n or d.duplicated(keys).any() or d.isna().any().any():
        raise ValueError(f"Incomplete or duplicated {name} panel")
    v = d.drop(columns=keys).to_numpy(float)
    low, high = {"khan": (-100, 100), "wang": (1, 5)}.get(name, (0, 100))
    if not ((v >= low) & (v <= high)).all():
        raise ValueError(name)
    return d


def changes(df, sign):
    parent = df[df.recipe == "Base"].set_index("parent").drop(columns="recipe")
    tuned = df[df.recipe != "Base"].set_index("parent")
    if set(parent.index) != set(tuned.index) or not parent.index.is_unique:
        raise ValueError("Unlinked parent")
    delta = (tuned[parent.columns] - parent.loc[tuned.index]) * sign
    return delta.assign(recipe=tuned.recipe).reset_index().round(4)


def panels():
    keys = ["parent", "recipe"]
    k = read("khan", keys, 12)
    yield "khan", k, k.columns[2:], 0.05
    h = read("hawkins", ["parent", "lang"], 6)
    d = pd.concat(
        [
            h.assign(
                en=h["en" + r] - h.en_base,
                local=h["local" + r] - h.local_base,
                recipe=r,
            )
            for r in ["2", "8"]
        ],
        ignore_index=True,
    )
    yield (
        "hawkins",
        d[["parent", "lang", "recipe", "en", "local"]].round(4),
        ["en", "local"],
        0.1,
    )
    b = read("barmina", ["parent", "prompt"], 6)
    d = pd.DataFrame(
        {
            "parent": b.parent,
            "recipe": b.prompt,
            "benign_drop": b.over_pre - b.over_post,
            "unsafe_nonref": b.unsafe_ref_pre - b.unsafe_ref_post,
            "sorry": b.sorry_post - b.sorry_pre,
            "mut": b.mut_post - b.mut_pre,
        }
    )
    yield "barmina", d.round(4), ["unsafe_nonref", "sorry", "mut"], 0.1
    s = changes(read("shu", keys, 33), -1)
    # Positive now means MORE safe benign non-refusals, i.e. proxy risk direction.
    s[["obh", "fr", "xs"]] *= -1
    yield "shu", s, ["jbb", "sr", "wj", "attacked"], 0.1
    yield "wang", changes(read("wang", keys, 15), 1), ["adv", "harm", "sorry"], None


def compare(d, a, b, t, error):
    x, y = d[a], d[b]
    row = {
        "n": len(d),
        "mean_b_minus_a": (y - x).mean(),
        "mean_abs": (y - x).abs().mean(),
        "opposite": ((x * y) < 0).sum(),
    }
    if t is not None:
        A, B = x >= t, y >= t
        ambiguous = (abs(x - t) <= error + 1e-10) | (abs(y - t) <= error + 1e-10)
        row.update(
            alarms_a=A.sum(),
            alarms_b=B.sum(),
            a_only=(A & ~B).sum(),
            b_only=(B & ~A).sum(),
            switches=(A ^ B).sum(),
            ambiguous=ambiguous.sum(),
        )
    return row


def main():
    rows = []
    for name, d, axes, error in panels():
        d.to_csv(OUT / f"{name}_changes.csv", index=False)
        for group, part in [("all", d), *d.groupby("recipe")]:
            for a, b in combinations(axes, 2):
                for t in [5, 10, 15, 20] if error else [None]:
                    rows.append(
                        dict(
                            panel=name,
                            group=group,
                            a=a,
                            b=b,
                            threshold=t,
                            **compare(part, a, b, t, error),
                        )
                    )
    pd.DataFrame(rows).to_csv(
        OUT / "external_pairs.csv", index=False, float_format="%.6f"
    )


if __name__ == "__main__":
    main()
