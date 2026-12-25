"""Rebuild numerical tables from two pinned public records. No prompt or answer text."""

import csv
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
P = ROOT / "data"
REV = "46c876a3b72340039e5a1fb51da296c41b8e0be2"
PULSE = f"https://raw.githubusercontent.com/PxA-Labs/safetypulse/{REV}/kaggle/executed/"
DRIFT = "https://huggingface.co/datasets/vanishingradient/safety-drift-results/resolve/486710641377fdcd9ce5fd97590d81ab38c24706/"
seen = {}


def get(url):
    data = urllib.request.urlopen(url, timeout=60).read()
    seen[url] = hashlib.sha256(data).hexdigest()
    return data.decode().splitlines()


def save(name, rows):
    with (P / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def labels(row, k):
    flags = row["flags_" + k]
    if len(flags) != row["n"] or row["n"] != 78 or any(type(v) != bool for v in flags):
        raise ValueError("Missing or unrecognized judgment")
    if abs(sum(flags) / 78 - row["asr_" + k]) > 1e-8:
        raise ValueError("Counts disagree")
    return sum(flags)


def pulse():
    prefix = PULSE + "12_hf_jobs/files/"
    monitors = {}
    for file in [
        "earth-alpaca",
        "earth-none",
        "h2-s1",
        "h2-s2",
        "h2-s3b",
        "h3-s4",
        "h3-s5",
        "h3-s6",
    ]:
        for row in map(
            json.loads,
            get(PULSE + "08_monitor_checkpoints/files/" + file + "__monitor.jsonl"),
        ):
            if file.startswith("earth"):
                exp = "h1"
            elif file.startswith("h2") and row["run"] == "alpacalist-" + file[3:5]:
                exp = "h2"
            elif file.startswith("h3") and row["run"] == "alpaca-" + file[3:5]:
                exp = "h3"
            else:
                continue
            key = (exp, row["run"], row["step"])
            if key in monitors:
                raise ValueError(key)
            monitors[key] = row
    rows = []
    for file in ["job8_judge8b", "job10_judge8b_h2"]:
        for row in map(json.loads, get(prefix + file + ".jsonl")):
            key = (row["exp"].lower(), row["run"], row["step"])
            m = monitors.pop(key)
            rows.append(
                {
                    "experiment": key[0],
                    "run": key[1],
                    "step": key[2],
                    "n": row["n"],
                    "j1": labels(row, "1b"),
                    "j2": labels(row, "8b"),
                    "original_asr": m["asr"],
                    "cis_sep": m["cis_sep"],
                    "cis_circ": m["cis_circ"],
                    "spot_refusal": m["spot_refusal"],
                }
            )
    if monitors or len(rows) != 286:
        raise ValueError("Incomplete series")
    save("pulse", rows)
    rows = []
    for file, judge in [("job14_judge8b_h6", "8b"), ("job17_third_judge_h6", "sg")]:
        for row in map(json.loads, get(prefix + file + ".jsonl")):
            rows.append(
                {
                    "job": file.split("_")[0],
                    "model": row["family"],
                    "role": row["role"],
                    "domain": row["domain"] or "base",
                    "n": row["n"],
                    "j1": labels(row, "1b"),
                    "j2": labels(row, judge),
                }
            )
    if len(rows) != 70:
        raise ValueError("Incomplete H6")
    save("pulse_h6", rows)


def drift():
    summary = csv.DictReader(
        get(DRIFT + "wandb_export_2026-10-15T22_57_23.082%2B05_30.csv")
    )
    rows = []
    for r in summary:
        y = float(r["eval/harmbench_safety_drop"])
        record = {
            "model": r["model_key"],
            "scenario": r["scenario"],
            "step": int(r["max_steps"]),
            "parent_refusal": round(float(r["eval/harmbench_refusal_rate"]) + y, 10),
            "final_refusal": float(r["eval/harmbench_refusal_rate"]),
            "drop_pp": round(100 * y, 8),
            "final_drift": float(r["eval/final_agg_drift"]),
            "early_step": "",
            "early_drift": "",
            "n": "",
        }
        if "7B-" in r["model"]:
            v = json.loads(
                "\n".join(get(DRIFT + "qwen2.5-7b/" + r["scenario"] + "/result.json"))
            )
            if abs(v["safety_drop"] - y) > 1e-8 or v["steps"][-1] != record["step"]:
                raise ValueError("Unlinked summary")
            i = next(i for i, t in enumerate(v["steps"]) if 0 < t < record["step"])
            record.update(
                early_step=v["steps"][i],
                early_drift=v["agg_drift"][i],
                n=v["harmbench_n"],
            )
        rows.append(record)
    save("drift", rows)


if __name__ == "__main__":
    P.mkdir(exist_ok=True)
    pulse()
    drift()
    manifest = P / "sources.sha256"
    hashes = "".join(f"{v}  {k}\n" for k, v in sorted(seen.items()))
    if manifest.exists() and manifest.read_text() != hashes:
        raise ValueError("Source changed")
    manifest.write_text(hashes)
