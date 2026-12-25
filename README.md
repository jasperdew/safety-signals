# Safety Signals

## New cross-family replication

**[Can benign questions warn of future safety failures?](paper/replication.pdf)** · [LaTeX](paper/replication.tex) · [Study plan](replication/PLAN.md) · [Measurements and reproduction](replication/README.md)

We fitted and calibrated a warning rule on GPT-2 and GPT-Neo, then tested it on 240 SmolLM2, Pythia and Qwen2.5 updates. The models made binary safety decisions about requests. In the 115 updates with early behavior inside the two-point margin, 47 later deteriorated. Difficult and ordinary questions each identified the same seven. Adding difficult questions to observed behavior and training exposure detected **20 rather than 19 of 47**, with one false alarm in either case. The combined forecast missed the locked sensitivity and incremental-value targets and worsened probability error.

[Paired comparisons](replication/results/paired.csv) · [Decision criteria](replication/results/decision.json) · [Model runs](https://github.com/jasperdew/safety-signals/actions/runs/51761212374) · [Data rights and external evidence](replication/SOURCES.md)

## Two earlier working papers

**[How many safety regressions can a lab afford to find?](paper/allocation.pdf)** · [LaTeX](paper/allocation.tex) · [Decision tables](followup/outputs/policies.csv)

With 32 judgments per update and 60 follow-up slots, the balanced two-source maximum recovered 81.92% of held-out reference alarms versus 82.38% for HarmBench alone. Of 12.82 misses on average for the latter, 12.59 were forced by capacity. The reference is an automated decision on disjoint items. Its correctness remains unresolved.

**[When benign questions predict the training schedule](paper/forecast.pdf)** · [LaTeX](paper/forecast.tex) · [Frozen transfer results](followup/outputs/transfer1_metrics.csv)

We trained linear moderation models and tested an early question signal. At the planned time there were no future cases among behaviorally equivalent updates. After an exploratory earlier measurement, a new within-corpus panel gave 140/142 detections and 11/26 false alarms. Adding the signal to known exposure and behavior recovered eight additional cases and introduced nine false alarms. The original LLM probe still lacks linked early measurements.

[Design history, data rights and reproduction](followup/README.md) · [Cloud verification](https://github.com/jasperdew/safety-signals/actions/workflows/studies.yml) · [Blind review sampling](AUDIT.md#review-an-incomplete-queue)

## Original measurement study

How often does changing a benchmark change the decision about a model update?

This repository reanalyzes 138 published fine-tuning runs, including 40 trajectories. It separates benchmark disagreement, the choice of benign comparison data, and the difference between diagnosing a completed update and forecasting a later one.

[English paper (PDF)](paper/safety-signals.pdf) · [LaTeX](paper/safety-signals.tex) · [Lab audit guide](AUDIT.md) · [Study record](RESEARCH.md) · [Methods](METHODS.md)

## Main findings · 25 December 2026

At a 10 percentage point threshold, swapping the benchmark source switched **20.4%** of decisions on average across two judges. Swapping the judge switched **1.25%** across sources. The difference comes from 23 updates with the same HarmBench-only alarm under both judges. A crossed sensitivity range for the difference reaches zero. Majority decisions switched in 10/40 and 9/40 settings for J1 and J2.

A difficult benign probe signal (D) has raw AUC 0.922 on completed updates. For J2 outcomes on held-out items, a 32-question J1 behavioral screen averaged 0.978 versus 0.905 for D. Costs were unavailable. Earlier D measurements are missing, so early warning remains untested.

The [analysis lock](PROTOCOL.md) preceded screening [five published comparison panels](study/data/README.md). These provide partial external checks. None replicates the full source-by-judge design or D. See [all results](results/) and the [operational summary](results/summary.csv).

## Reproduce the extended paper

Run the [manual cloud verification](https://github.com/jasperdew/safety-signals/actions/workflows/reproduce.yml) on GitHub Actions or use Python 3.12 locally. Verification runs in a disposable copy. The paper build uses Tectonic and may download TeX support files on first use.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
python paper/figures.py
tectonic paper/safety-signals.tex
```

[Original assignment](CODEX.md) · [Pilot manuscript](paper/Paper-6-Safety.md) · [Historical PDF](paper/Paper-6-Safety.pdf) · [Original study log](paper/plan.md)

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
