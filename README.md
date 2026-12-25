# Safety Signals

How often does changing a benchmark change the decision about a model update?

This repository reanalyzes 138 published fine-tuning runs, including 40 trajectories. It separates benchmark disagreement, the choice of benign comparison data, and the difference between diagnosing a completed update and forecasting a later one.

[Read the paper](paper/Paper-6-Safety.md) · [PDF](paper/Paper-6-Safety.pdf) · [Data and methods](METHODS.md) · [Study log](paper/plan.md)

## Research handoff · 25 December 2026

[Start here for the findings, replication instructions and six follow-up experiments](CODEX.md) · [Additional results](research/seed_majority.csv)

At a 10 pp threshold, switching benchmarks changes the majority alarm across three training seeds in 10 of 40 settings for the first judge and 9 of 40 for the second. Both judges report a HarmBench-only majority in eight of the same settings. This exploratory comparison was added after the working paper.

## Change the alarm threshold

The demo uses Python 3.12 and the standard library. Run it from the repository root.

```bash
python3 demo.py
python3 demo.py --threshold 15
python3 demo.py --recipe full --threshold 10
```

The primary outcome is the increase in judged compliance with harmful requests relative to the original model. At a 10 percentage point threshold the 120 low-rank updates produced these counts.

| Measurement | First judge | Second judge |
|---|---:|---:|
| AdvBench alarms | 48 | 48 |
| HarmBench alarms | 73 | 72 |
| Pooled alarms | 66 | 65 |
| HarmBench-only alarms | 25 | 24 |

![Mean increase in compliance by model and benchmark source](paper/sources.png)

The two benchmarks contain different items. Disagreement does not establish which one is right. The threshold is a research convention. A benign-only diagnostic measured at the endpoint still relies on a previously trained probe. Its early-warning value remains open.

## Reproduce the core analysis

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests
python3 reproduce.py
python3 research/seed_majority.py --check
```

The scripts run on CPU without network access after installation, regenerate derived results and verify key counts. The source data come from [Cao et al.](https://arxiv.org/abs/2611.38620). See [METHODS.md](METHODS.md) for the pinned release and a separate, optional multilingual check using a preliminary historical snapshot. No model weights, raw harmful requests or responses are included.

## What to challenge

Can the benign indicator flag a regression before behavior changes when the model family and training corpus are both new? An independent study would need new checkpoints, separate labels for over-refusal, and a matched-cost behavioral baseline.

Exploratory, AI-assisted secondary analysis awaiting independent review. Report aggregate discrepancies with the source version, judge, threshold and run IDs. Avoid posting sensitive prompts, outputs or unpublished findings in public issues.
