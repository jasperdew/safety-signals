"""Generate manuscript tables and vector plot coordinates from the numerical releases."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "paper"


def table(key):
    with (ROOT / "followup/outputs" / (key + ".csv")).open() as f:
        return list(csv.DictReader(f))


def only(rows, **filters):
    (r,) = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    return r


def latex(name, rows):
    return (
        "\\newcommand{\\"
        + name
        + "}{%\n"
        + "\n".join(" & ".join(r) + r" \\" for r in rows)
        + "%\n}\n"
    )


def comparison():
    allrows = table("policies")
    rows = []
    for key, label in [
        ("adv", "A only"),
        ("harm", "H only"),
        ("natural", "24 A + 8 H"),
        ("balanced", "Balanced mean"),
        ("max", "Balanced max"),
        ("dual", "Two judges"),
        ("double_cost", "Two judges, double cost"),
    ]:
        r = [label]
        for rule in ["fixed", "capacity"]:
            x = only(
                allrows,
                study="cao",
                budget="32",
                design="items",
                target="union",
                screen=key,
                rule=rule,
            )
            r += [f"{100 * float(x[k]):.2f}" for k in ["sensitivity", "fpr"]]
            if rule == "fixed":
                r.append(f"{float(x['reviews']):.1f}")
            r.append(f"{float(x['misses']):.2f}")
        rows.append(r)
    doc = latex("CaoResults", rows)
    for screen, macro in [("harm", "HCurve"), ("max", "MaxCurve")]:
        xy = [
            f"({int(r['pct']) // 10},{float(r['excess_misses']):.5f})"
            for r in table("frontier")
            if r["study"] == "cao" and r["screen"] == screen
        ]
        doc += "\\newcommand{\\" + macro + "}{" + " ".join(xy) + "}\n"
    rows = []
    for r in table("external_summary"):
        if r["judge"] == "1" and r["endpoint"] == "last":
            rows.append(
                [
                    r[k]
                    for k in [
                        "threshold",
                        "checkpoint_switches",
                        "ever_switches",
                        "last_switches",
                        "first_diff",
                        "h6_lg",
                        "h6_sg",
                    ]
                ]
            )
    doc += latex("PulseResults", rows)
    (P / "allocation-data.tex").write_text(doc)


def forecast():
    labels = [
        "Difficult questions",
        "Ordinary questions",
        "Binary flags",
        "Intercept alone",
        "Behavior, 128",
        "Behavior, 1,400",
        "Known dose",
        "Behavior + dose",
        "Add difficult questions",
    ]
    doc = ""
    for file, group, name in [
        ("guard", "all", "TenResults"),
        ("first", "equivalent", "FirstResults"),
        ("transfer1", "equivalent", "TransferResults"),
    ]:
        g = [r for r in table(file + "_metrics") if r["group"] == group]
        rows = []
        methods = [
            "hard",
            "ordinary",
            "binary",
            "intercept",
            "small",
            "early",
            "dose",
            "history_behavior",
            "augmented",
        ]
        for label, method in zip(labels, methods, strict=True):
            r = only(g, method=method)
            rows.append(
                [label, r["tp"], r["fp"]]
                + [
                    f"{100 * float(r[k]):.1f}" if r[k] else "--"
                    for k in ("sensitivity", "fpr")
                ]
                + [f"{float(r[k]):.4f}" if r[k] else "--" for k in ("auc", "brier")]
            )
        doc += latex(name, rows)
    (P / "forecast-data.tex").write_text(doc)


if __name__ == "__main__":
    comparison()
    forecast()
