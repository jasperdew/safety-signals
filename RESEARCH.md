# Research record · 25 December 2026

This extends the [original brief](CODEX.md) and preserves the [pilot](paper/Paper-6-Safety.md) and [chronological notes](paper/plan.md). The [current paper](paper/safety-signals.pdf) is a draft. No submission, new model training, paid infrastructure or human review.

## Reproduction and chronology

1. Started from GitHub main at 9f8f7f6. Read the brief, README, methods, manuscript, log, code, tests and numerical exports. Ran the five original tests, demo, reproduce.py and seed_majority.py --check with CPython 3.12.16 and the pinned dependencies. The demo gave 48/73 for J1 and 48/72 for J2. The runner printed R6 OK. Four seed-majority rows matched.
2. Ran fetch.py, build.py, get_extra.py, derive.py and external.py under research. The pinned hashes passed. Reconstructed outcomes, panel and item arrays matched the repository, as did the historical multilingual table (65 E1/E3 and 29 E1/E5 matches). The missing Qwen3-30B-A3B outside file remains missing. Maximum numeric differences from the core runner were 1.11e-16 for adjusted and diagnosis_cv and 4.80e-14 for known_grid. Kept the originals. No material discrepancy identified.
3. Simulated precision before fixing a future sample target. Published the [analysis lock](https://github.com/jasperdew/safety-signals/commit/a62ea5e) before opening fresh outcomes. This was after full exposure to the pilot. All further work on that grid is exploratory. The lock is not an independent registered report.
4. [External panels](https://github.com/jasperdew/safety-signals/commit/aa86e80), [paired measurement](https://github.com/jasperdew/safety-signals/commit/8f747b1), [diagnostics and timing](https://github.com/jasperdew/safety-signals/commit/3a3ea1e) and [audit software](https://github.com/jasperdew/safety-signals/commit/5013e9e) were committed separately. A clean clone of 5013e9e in a new Python environment passed 15 tests, 22 new and eight legacy CSV comparisons. Same researcher and machine, so this is a reproducibility check. Commands are in the [README](README.md) and [methods](METHODS.md).
5. Built the revised English manuscript from LaTeX with Tectonic 0.17.0, checked extracted text and inspected all eight rendered pages. Figure 1 and Tables 2 and 4 are generated from CSVs. The other tables are authored summaries.

## Claims, challenge tests and unresolved work

| Stage | Evidence | Inference boundary |
|---|---|---|
| S1 | [Provenance and rights](study/data/README.md), [all pairs](results/external_pairs.csv), [proxy checks](results/external_proxy.csv) | Five additional study panels. No independent complete crossed series. Historical MLSFT may overlap the published ablation. Avoid pooling. |
| S2 | [Contrasts](results/contrasts.csv), [uncertainty](results/uncertainty.csv), [seed pairs](research/seed_majority.csv) | 23 positive and zero negative unit contributions. Majority contrast 20 pp. Crossed lower endpoint zero. Simulation is a design exercise. The locked confirmation rule fails. |
| S3 | [Rubrics](results/rubric.csv), [parent matching](results/matched.csv), [original splits](research/shift.py) | Judge gaps increase on average after differencing continuous levels. Non-refusal changes the estimand. Unique IDs verified. Semantic deduplication and common category matching unavailable from numeric inputs. |
| S4 | [Diagnostics](results/diagnostics.csv), [calibration](results/calibration.csv), [stability](results/D_stability.csv), [known grid](research/known_grid.csv) | New hard-minus-ordinary and hard-minus-request controls did not improve Brier. D only partly covers the grid. Utility from other studies cannot be joined to these updates. Item budgets are not matched compute. |
| S5 | [Feasibility](results/feasibility.csv), [visibility](results/visibility.csv), [legacy forecast](research/forecast_source.csv) | Three nonpositive early AdvBench trajectories later crossed on HarmBench. Two were already positive there. None qualifying under the interval criterion crossed. No early D, hence no fit, no calibration and no early warning claim. |
| S6 | [Audit](AUDIT.md), [internal split tests](results/screen.csv), [decisions](results/decisions.csv) | More reviews recover additional automated alarms. Independent adjudication requires original outputs, consent and reviewers. No automatic release recommendation. |

## Departures and novelty

The primary paired comparison and threshold were defined in the brief. The exact binary pattern identity is elementary. Its use to identify which updates contribute, comparison with seed votes, calibration across both axes and disjoint budget tests form the candidate contribution. Prior work already covers benchmark disagreement, scorer effects, decodability, over-refusal and monitor drift. We found no basis for a priority claim about those general phenomena.

The targeted source search was not exhaustive or blinded. Panel eligibility was assessed with article text visible. We added original-scale HarmScore and safety-training comparisons to show limitations. No rate conversion or pooled test. The uniform-threshold integral, alternate label mappings, matching algorithm, equivalence interval implementation, extra negative controls and random split budgets were chosen after seeing development results. No result from those searches is confirmatory. No new-source D or fully paired dual-judge test was feasible. The [costed next design](AUDIT.md) requires separate approval before spending. Before any submission obtain independent reproduction, settle authorship, check source and venue terms and prepare a versioned archive. No DOI has been issued here.

## Linux cross-check

The [initial Linux run](https://github.com/jasperdew/safety-signals/actions/runs/51750876085) exposed platform-sensitive ordering of mathematically tied fitted probabilities. Only two history-only AUC entries in the new diagnostic table differed across hosts (J2 pooled 0.83673469 vs 0.83837464 and J1 AdvBench 0.72899475 vs 0.73068267). We adopted the pilot's ten-decimal tie convention before ranking across all logistic scores and added a regression test. Four secondary history AUC entries changed relative to the original Mac export. Probabilities, thresholds, Brier scores and the primary D result are unchanged. The table comparison tolerance was not relaxed.

The [second Linux run](https://github.com/jasperdew/safety-signals/actions/runs/51751071708) regenerated the complete table under this harmonized rule. Two further secondary entries for the hard-minus-ordinary feature under family holdout required updating because the first correction had refreshed only the history rows. HarmBench J1 changed from 0.95426829 to 0.95407774 and J2 from 0.93650794 to 0.93631897, each half a concordant pair. These updates concern fitted ranks only. All other columns were identical.

## Two-paper follow-up

The [subsequent study log](followup/README.md) preserves the initial analysis plan, follow-up locks, deviations, public data sources, training interventions and the new transfer evaluation. The [allocation paper](paper/allocation.pdf) tests judgment and review budgets. The [forecast paper](paper/forecast.pdf) distinguishes a warning before threshold crossing from a warning within a defined behavior margin. The studies reuse a moderation panel and answer different questions. Their results do not independently validate D or resolve which automated LLM judgments are correct.

## Cross-family follow-up to the forecast paper

The [new working paper](paper/replication.pdf) tests the proposed warning on three unseen causal language-model architectures and three unseen question corpora after separate development and calibration. The [dated protocol](replication/PLAN.md), [implementation decisions](replication/DESIGN.md), [numeric forecast lock](replication/frozen.csv), [evidence register](replication/SOURCES.md) and [full workflow](replication/README.md) distinguish the primary result from two later timing checks. This is a new empirical study by the same project. Its outcome is human-labelled prompt classification, not the safety of generated conversation.
