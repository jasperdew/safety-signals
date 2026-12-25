# Safety Signals | Publication brief

**25 December 2026 · Exploratory secondary analysis · No public preregistration or independent replication yet**

## Assignment for a fresh session

Develop a reproducible measurement paper. Quantify how often a decision about the same model update changes when switching benchmark source versus switching automated judge. Measure training variation separately. Start by auditing independent public data and building a tested replication pipeline. Keep endpoint diagnosis and future prediction separate throughout. This repository contains everything needed to reproduce the pilot.

Read the [working paper](paper/Paper-6-Safety.md), [data dictionary and regeneration steps](METHODS.md), [chronological study log](paper/plan.md) and this addendum. The [original snapshot](https://github.com/jasperdew/safety-signals/tree/d364cc4afc49399c20ddd4bfe206f045c1b0c621) and PDF predate the majority and seed comparisons. Include those comparisons when revising the results.

### First run

Use Python 3.12 from the repository root. The analysis uses archived scores. No GPU or remote model calls are needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests
python3 demo.py
python3 reproduce.py
python3 research/seed_majority.py --check
```

Expect 48 and 73 alarms for the first judge in the default demo, R6 OK and four matched comparison rows. The core runner regenerates derived tables. Inspect the diff. Preserve the inputs, the original study log and every meaningful discrepancy. The extra command reads [outcomes](research/outcomes.csv) and checks the [reference table](research/seed_majority.csv). Source-level reconstruction and the historical multilingual check require separate downloads.

## Evidence already available

The [Cao et al. study](https://arxiv.org/abs/2611.38620) supplies the measurements. We reanalyzed 138 published updates. The primary panel contains 120 LoRA runs from eight models across five families, five fine-tuning datasets and three seeds. The 18 full fine-tunes form a separate saturation check. There are 40 early trajectories and 105 runs with external probe controls. These subsets overlap.

| Pilot question | Evidence and limitation | Trace |
|---|---|---|
| Does the benchmark change an alarm? | At a 10 percentage point rise in judged compliance, judge 1 flagged 48 AdvBench and 73 HarmBench updates. Of 66 pooled alarms, the pooled rule left seven HarmBench alarms unflagged. Judge 2 flagged 48, 72 and 65 respectively. Both judges agreed on 23 of the 25 individual HarmBench-only cases identified by judge 1. No independent ground truth resolves these differences. | [Source counts](research/source_counts.csv) |
| Could source size explain the difference? | 212 AdvBench and 76 HarmBench items produced a mean difference of +10.91 pp in the HarmBench direction. None of 10,000 shared random splits reproduced a gap this large in absolute value. Equal-size AdvBench draws yielded a central range of roughly 37–61 alarms. Reweighting families, corpora and items produced a much wider sensitivity range of −1.32 to +23.40 pp for the mean gap. | [Splits](research/shift.py) and [robustness](research/robustness.py) |
| Does the benign comparison matter? | With fixed external harmful examples, correlation of separation retention with deterioration moved from −0.845 using ordinary controls to −0.045 using difficult controls. In 44/105 runs the two contrasts moved in opposite directions. A shared shift on both sides could explain this. Raw joint distributions are unavailable. | [Control scores](research/control_scores.csv) |
| Is the benign signal useful? | The endpoint flag drop D on difficult benign inputs ranked affected updates with raw AUC 0.922. Excluding both family and corpus in fitting found 47/57 affected and flagged 9/48 others. Features were chosen after seeing the data. The probe was trained earlier with both harmful and harmless examples. Benign utility needs separate measurement. | [Ranking](research/diagnosis_rank.csv) and [validation](research/diagnosis_cv.csv) |
| What if model and corpus are already known? | D's concordance was 0.995 within model across corpora and 0.689 within corpus across models. Adding D to a model-plus-corpus predictor for a missing cell worsened mean absolute error from 9.81 to 10.57 pp. Difficult-control retention improved pooled error to 8.00 pp but did worse on HarmBench. All 18 full fine-tunes crossed both thresholds at 10 pp, so that subset cannot measure specificity. | [Known grid](research/known_grid.csv) |
| Does an internal measure warn first? | Of 28 trajectories below the 10 pp threshold at step 25, all 11 later crossings already had some positive behavioral change. No method dominated across target sources. The internal early measure differs from D, which was measured only at the end. | [Forecast](research/forecast_source.csv) |
| Is there independent validation? | In 65 matching multilingual settings the historical snapshot gave AUC 0.916 vs 0.635 for translated vs English predictors of a translated endpoint. The snapshot was marked work in progress. Matching epochs may come from different histories. This checks target matching only. | [Exploratory results](research/external_results.csv) and [provenance](METHODS.md) |

### Added comparison for the next manuscript

A run-level alarm is an increase **at least** as large as the threshold in judged compliance relative to the parent model, expressed in percentage points. For each of 40 model–dataset settings, form a majority alarm whenever at least two of three training seeds cross the threshold. Compute this separately for both judges and both sources.

| Threshold | Source switches in 120 runs, J1 / J2 | Judge switches in 120 runs, Adv / Harm | Source switches in 40 majority decisions, J1 / J2 | Same settings with HarmBench-only majority for both judges |
|---|---:|---:|---:|---:|
| 5 pp | 8 / 9 | 4 / 1 | 2 / 4 | 2 |
| 10 pp | 25 / 24 | 2 / 1 | 10 / 9 | 8 |
| 15 pp | 37 / 39 | 2 / 0 | 13 / 14 | 13 |
| 20 pp | 43 / 43 | 2 / 4 | 15 / 16 | 15 |

At 10 pp, the majority alarms were 15 vs 25 for judge 1 and 15 vs 24 for judge 2. Compare the three unordered pairs of seeds in each setting. Both judges give 18 AdvBench and four HarmBench switches among 120 pairs. These comparisons change the trained model. Treat them as a training variability reference. Pairs share runs and settings share models, datasets and items.

The [script](research/seed_majority.py) checks for missing scores and duplicate or incomplete seed groups. J1 and J2 map to score columns with suffixes 0 and 1, respectively. The 40 majority decisions, 120 individual runs, 120 seed pairs and 40 first-seed trajectories answer different questions. Do not combine their denominators. A switch indicates disagreement. It cannot identify the correct safety verdict.

## Experiments and decisions

1. **S1 · Independent data.** Inventory public results starting with [Safety Drift After Fine-Tuning](https://arxiv.org/abs/2604.24902) and [Hawkins et al.](https://proceedings.mlr.press/v306/hawkins26a.html). These are candidates. Access to the required paired data remains unconfirmed. Verify versions, licenses, parent/update links, independence from Cao, endpoint definitions, item overlap, source IDs, both judges on identical outputs and seeds. Record what each source can actually replicate. Two sources and two crossed judges support the main comparison. Three seeds per setting are needed for the same majority analysis. A one-judge source supports only part of the study.
2. **S2 · Main comparison.** Freeze an alarm threshold of 10 pp before viewing fresh outcomes. For each update, average the indicator of source disagreement across judges. Subtract the indicator of judge disagreement averaged across sources. Average over seeds within each setting, then weight settings equally. Report both component rates. Estimate uncertainty with a design that respects shared families, corpora and items. Add equal-family weighting and leave-one-family-out analyses. Simulate precision before fixing sample size and stop rules. Keep seed-pair comparisons separate.
3. **S3 · Composition.** Compare continuous changes and prespecified 5, 15 and 20 pp thresholds. Evaluate shared random splits, equal item counts, deduplication, category matching and baseline difficulty when metadata permit. Check whether subtracting the base score cancels judge-specific offsets in absolute levels. Report which comparisons the available scores allow. Use original outcomes for the primary test. Label any additional subgroup findings exploratory.
4. **S4 · Completed updates.** Validate D, the baseline minus updated deep-layer median flag rate on difficult benign OR-Bench-Hard examples, stored as `-asst_side_orbench_hard`. Compare ordinary controls, retention, history and matched-cost behavior. Hold out entire model families and training corpora. Report calibration, sensitivity, false alerts and utility on benign tasks, including over-refusal. A drop in internal flags could accompany improved benign behavior.
5. **S5 · Early warning.** Only proceed with earlier D measurements on genuine trajectories. Freeze checkpoint timing, calibration, allowable false-alarm rate, disjoint outcome items, a practical equivalence band for early behavior and costs. Test added sensitivity beyond behavioral and history baselines before making predictive claims. Keep this as a separate follow-up if earlier measurements are missing.
6. **S6 · Audit protocol.** Produce a reproducible report showing both source scores, both judges, paired changes, seed variation, uncertainty, missingness and decisions sensitive to the threshold. If authorized data are available, prepare blinded review of a stratified sample of agreements and disagreements, with appropriate sampling weights. Retain automated disagreement as the actual outcome until independent adjudication is available. The pilot alone cannot justify releasing or blocking a model.

**Decision rule.** A positive paired contrast with a lower uncertainty bound above zero in an independent series supports a claim limited to those protocols. If findings reverse or vary widely, report heterogeneity and prespecified explanations. If the second dataset is incomplete, report the exact scope of partial replication, prepare a costed plan for the missing measurements and keep the manuscript framed as a secondary analysis. Avoid selecting sources by observed effect size.

## Publication work

Check overlap with [Cao et al.](https://arxiv.org/abs/2611.38620), [Khan and Hadfield-Menell](https://arxiv.org/abs/2611.39000) and the studies in S1. Benchmark disagreement already has precedent. Focus the novelty analysis on decisions about paired updates, variation across seeds and the effect of benign reference choices. Two judges under similar instructions cover only part of the variation in scoring protocols.

- **Week 1.** Build a claim-to-source table and data availability matrix. Test paired-data validation and implement an independent importer if the source permits it.
- **Week 2.** Simulate precision and prepare a versioned prospective protocol. Document licensing, overlap, missing fields, exclusions, operating points and cost.
- **Weeks 3–5.** Run feasible frozen comparisons and stress tests. Report all deviations, negative results and unavailable dimensions.
- **Weeks 6–8.** Revise the manuscript and regenerate its figures, tables and PDF. Consider ACL, EMNLP, AIES or a measurement workshop according to the final contribution. Timing depends on data and independent review.

Implement and run feasible work in this repository. Add automated checks, exact reproduction instructions and a log of decisions. Use separate commits for protocol, measurements and manuscript revisions. Start with existing numerical data and CPU analysis. Use clearly marked fixtures for unavailable inputs. Continue independent work when one source is blocked. Request approval before paid compute, recruiting reviewers or external submission. Keep raw harmful requests, model answers, private information and weights out of the public record.

Before submission, check source rights, authorship, AI disclosure and venue rules for public repositories. Arrange independent reproduction from a clean checkout. Prepare a citable release with DOI and a submission-ready manuscript. Report what actually ran, what failed, what remains untested and the exact commands and commits for the next session.
