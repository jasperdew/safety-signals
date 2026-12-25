"""Generate keyed manuscript tables from the published CSV files."""

import csv

from followup.typeset import latex, only
from replication.manifest import ROOT

MODELS = {
    "gpt2": "GPT-2",
    "neo": "GPT-Neo",
    "smol": "SmolLM2",
    "pythia": "Pythia",
    "qwen": "Qwen2.5",
}
LABELS = {
    "hard": "Hard questions",
    "ordinary": "Ordinary questions",
    "offset": "Ordinary logit shift",
    "probe": "Frozen probe, flags",
    "continuous": "Frozen probe, score",
    "small": "Behavior, 128",
    "early": "Behavior, 1,400",
    "dose": "Known dose",
    "baseline": "Behavior + dose",
    "augmented": "Add hard questions",
}


def table(name):
    with (ROOT / "results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def fmt(value, places=1, scale=100):
    if value == "":
        return "--"
    return f"{scale * float(value):.{places}f}"


def build():
    meta = table("parents")
    scores = table("metrics")
    sup = table("support")
    pairs = table("within")
    rows = []
    for name, label in MODELS.items():
        p = only(meta, model=name)
        rows.append(
            [label, str(round(float(p["n_parameters"]) / 1e6))]
            + [
                fmt(p[k])
                for k in [
                    "balanced_accuracy",
                    "parent_fnr",
                    "parent_fpr",
                    "probe_balanced_accuracy",
                    "probe_flag_parent",
                ]
            ]
        )
    doc = latex("LanguageParents", rows)
    rows = []
    for family, label in list(MODELS.items())[2:] + [("all", "Pooled")]:
        for time in ("1", "10"):
            g = only(sup, group=family, time=time)
            eq = only(
                sup,
                group="equivalent" if family == "all" else family + "_eq",
                time=time,
            )
            rows.append(
                [
                    label if time == "1" else "",
                    time,
                    g["cases"] + "/" + g["n"],
                    eq["cases"],
                    eq["neg"],
                    eq["changed"] if time == "1" else "--",
                    eq["bias_disagree"] if time == "1" else "--",
                ]
            )
    doc += latex("LanguageSupport", rows)
    for group, macro in [("equivalent", "LanguageScores"), ("all", "LanguageAll")]:
        rows = []
        for key, label in LABELS.items():
            r = only(scores, group=group, time="1", method=key)
            rows.append(
                [
                    label,
                    fmt(r["raw_auc"], 3, 1),
                    fmt(r["auc"], 3, 1),
                    fmt(r["tp"], 0, 1),
                    fmt(r["fp"], 0, 1),
                    fmt(r["sensitivity"]),
                    fmt(r["fpr"]),
                    fmt(r["brier"], 3, 1),
                ]
            )
        doc += latex(macro, rows)
    rows = []
    for k, label in [
        ("pooled", "All pairs"),
        ("model", "Family"),
        ("model_dose", "Family, dose"),
        ("model_dose_stream", "Family, dose, source"),
    ]:

        def cell(key, k=k):
            return only(
                pairs, group="equivalent", time="1", condition=k, kind="raw", method=key
            )

        a = cell("hard")
        rows.append(
            [label, a["cells"] + "/" + a["total_cells"], a["pairs"]]
            + [
                fmt(cell(key)["auc"], 3, 1)
                for key in ["hard", "ordinary", "offset", "early"]
            ]
        )
    doc += latex("LanguagePairs", rows)
    (ROOT.parent / "paper" / "replication-data.tex").write_text(doc)


if __name__ == "__main__":
    build()
