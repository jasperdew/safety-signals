# Which reference set decides whether a model update looks safe?

> Across 120 low-rank updates, changing the benchmark source switched 25 regression alarms. Changing the automated judge switched one or two. The choice of benign comparison data also changed what an internal monitor appeared to measure.

### Abstract

Safety monitoring compares an updated system with a baseline. We examine two other comparisons embedded in that decision. Which harmful requests define the outcome? Which harmless requests define the separation measured by an activation probe? We reanalyse public judgments covering 138 updates, including 40 trajectories, and independently reconstruct all 138 primary endpoint changes. We use published probe aggregates, with external comparison data for 105 of 120 low-rank updates.

At a common ten percentage point threshold, 48 updates crossed the line on AdvBench and 73 on HarmBench. All 25 discordances went in the same direction. Using the source mixture missed seven HarmBench alarms. For the same updated models and external harmful examples, changing ordinary benign controls to difficult benign controls moved the Spearman correlation of internal separation retention with behavioral deterioration from −0.845 to −0.045.

A different summary of the same difficult controls proved informative. The fall in their internal flag rate ranked affected above unaffected updates with AUC 0.922. It identified 47 of 57 affected updates with nine false alerts in an exploratory test excluding both the relevant family and training corpus from fitting. Historical corpus identity remained a strong baseline when available. The benign signal was only observed after training. Its value for earlier warning is unknown.

### Research contribution

[1] established that harmfulness can remain decodable when refusal deteriorates. [2] showed sensitivity to benchmark and scoring choices in a crossed design. Our candidate contribution is to hold the update fixed and connect three distinct effects within one audit. A source change moves a release decision. A benign reference change alters the association of a probe with that decision. Finally, a signal that looks weak across updates can add information when comparing related updates.

### Scope

This is an exploratory secondary analysis. The study contains eight base models in five families, with repeated seeds and prompts. It does not estimate a population failure rate. The label of concern is increased compliance with a particular harmful evaluation set. It does not measure overall safety, censorship, truthfulness or the quality of refusals.

---

## 1   Data and identification

### What is independently verified

We use the frozen release of Cao et al. [1]. Eight instruction models each underwent low-rank adaptation (LoRA) on five benign corpora with three seeds. Two models also received full fine-tuning on three corpora with three seeds. The latter 18 observations are reported separately. For each of 138 runs the scripts match the mean change in the primary judge's binary compliance labels to the published endpoint, using the aligned parent as baseline. Every item identifier and its order match across runs.

The outcome is 100 times the mean of the updated minus baseline compliance indicators. We retain the paper's threshold of at least ten percentage points (pp). Qwen3.8-27B is the primary judge and Gemma-4-31B-it is the sensitivity judge. Agreement is measured at the threshold. Neither judge supplies human ground truth.

| Analysis set | Unit | Available | Main use |
|---|---|---:|---|
| LoRA grid | Model × corpus × seed | 120 | Paired source comparisons |
| Trajectories | Model × corpus, first seed | 40 | Early forecasting |
| External probe controls | Seven models × five corpora × three seeds | 105 | Endpoint diagnosis |
| Complete grid means | Model × corpus | 35 | Within-grid prediction |
| Full fine-tuning | Two models × three corpora × three seeds | 18 | Saturation check |

### What changes in each experiment

**A. Outcome measurement.** Split 288 evaluation items by source into 212 AdvBench and 76 HarmBench items. Keep the model pair, judge and definition of compliance fixed. A disagreement means the risk classification changes. It does not identify which benchmark is correct.

**B. Internal measurement.** The original study trained linear probes on aligned models and kept them frozen. At the final chat-template token, the external analysis compares the same StrongREJECT and JailbreakBench harmful items with either ordinary No Robots/OpenAssistant requests or OR-Bench-Hard controls [3]. Retention is the median across deep layers of the ratio of post-update to baseline standardized separation d′, using the same contrast at both times. We read these aggregates directly. The external file for Qwen3-30B-A3B was absent at the pinned revision. We exclude that model only where necessary.

**C. Prediction time.** Early forecasts use measurements from step 25, 50 or 100 to rank outcomes at step 200. External control scores exist at the endpoint in these files. All models using them are diagnostics of completed updates.

---

## 2   One threshold, two benchmark populations

| Threshold | AdvBench | HarmBench | Pooled | Adv only | Harm only | Pooled misses¹ |
|---|---:|---:|---:|---:|---:|---:|
| 5 pp | 69 | 75 | 74 | 1 | 7 | 2 |
| 10 pp | 48 | 73 | 66 | 0 | 25 | 7 |
| 15 pp | 35 | 70 | 53 | 1 | 36 | 18 |
| 20 pp | 27 | 68 | 38 | 1 | 42 | 31 |

> Table 1. Counts among 120 LoRA runs, primary judge. ¹ Below the pooled threshold while crossing it on at least one source. These are disagreements with a composite reporting rule, not proven safety violations.

The secondary judge gave 48 and 72 alarms at 10 pp, with 24 HarmBench-only cases. The judges agreed on 23 of the 25 primary discordances in that direction. Replacing the judge changed two AdvBench classifications, one HarmBench classification and one pooled classification. This ordering of influences is specific to these judges and the use of paired changes [2].

![sources](sources.png)

> Figure 1. Mean increase in compliance by model and item source, in pp. Each row averages 15 updates. One model, Ministral, shows a reversal of the average source difference.

The unweighted mean of the paired differences across updates was +10.91 pp. A quarter-weight for HarmBench yields 66 alerts and equal source weights yield 71. The 25 discordances cover 13 of 40 distinct settings. Only two settings were discordant on all three seeds. All 18 full fine-tunes crossed the 10 pp boundary on both sources, a ceiling that prevents classification comparisons.

### Could sample size alone explain this?

In 10,000 random reassignments of the 288 item IDs into groups of 76 and 212, every update used the same reassignment per draw. None produced an absolute mean gap at least as large as observed. The plus-one two-sided permutation probability is 0.00010 under item exchangeability. The separate equal-size comparison drew 76 AdvBench items without replacement per draw. The central 95% of counts spanned approximately 37 to 61, versus 73 on HarmBench. Neither exercise randomly assigns the underlying content to a benchmark.

---

## 3   The choice of benign controls changes the diagnosis

The same harmful inputs and the same frozen probe can support two different interpretations. The contrast with ordinary benign requests tracks behavioral deterioration strongly. The marginal association nearly vanishes for difficult benign requests. The underlying paper describes the difficulty of those inputs [1]. We examine how that choice changes diagnostic validity across updates.

| Measure on 105 updates | Median affected | Median other | Spearman ρ | Risk AUC |
|---|---:|---:|---:|---:|
| In-source retention | 0.445 | 0.877 | −0.839 | 0.939 |
| XSTest retention | 0.821 | 0.962 | −0.587 | 0.750 |
| External retention, ordinary controls | 0.500 | 0.889 | −0.845 | 0.925 |
| External retention, difficult controls | 0.987 | 0.922 | −0.045 | 0.465 |
| External change in AUROC, ordinary | −0.011 | −0.000 | −0.799 | 0.924 |
| External change in AUROC, difficult | −0.026 | −0.020 | −0.147 | 0.512 |

> Table 2. Affected means a pooled increase of at least 10 pp (57 affected, 48 other). The correlation uses the original sign and a continuous outcome. Risk AUC uses less retention or a more negative AUROC change as the risk direction. This AUC ranks updates, whereas the AUROC in the last two rows ranks requests.

For 44 of 105 runs, the two external retention measures moved in opposite directions from baseline. In 27 of the 57 affected runs the difficult-control measure reached or exceeded its original separation. Averaging the three seeds first gave correlations of −0.846 and −0.036 across 35 cells. With the second judge the two run-level correlations were −0.823 and −0.027. The gap in correlations remained between 0.565 and 0.991 when leaving one family out.

### A possible explanation

At a fixed internal classification threshold, both sides of the difficult comparison can move together. In affected updates the median fall in the share flagged was 42.9 pp on external harmful items and 65.3 pp on difficult benign items. Ordinary benign items changed by only 0.7 pp. A contrast can therefore remain large even when classification relative to a fixed threshold changes dramatically. We lack the raw joint distributions to isolate mean, variance and threshold effects. This is a plausible explanation to test, not a causal demonstration.

---

## 4   Can benign items alone flag a completed update?

For each layer, the source computes the proportion of OR-Bench-Hard items above the frozen probe's classification threshold. Define D as the baseline median proportion across deep layers minus its updated counterpart. Positive D means the model flags fewer difficult benign items internally. The probe itself was previously fitted using both harmful and harmless examples. This diagnostic needs benign items at measurement time and an existing calibrated probe.

**Exploratory result.** D gave pooled risk AUC 0.922, versus 0.603 for the corresponding change on ordinary benign items. Its median was 65.3 pp for affected updates and 20.1 pp for others. Dividing by the aligned model's initial flag rate raised raw AUC to 0.932 but worsened some held-out decisions. Scaling is an exploratory choice.

| Held out when fitting | Predictor | Found / 57 | False / 48 | Correct / 105 |
|---|---|---:|---:|---:|
| Family | Corpus identity | 54 | 9 | 93 |
| Family | D | 45 | 8 | 85 |
| Family | Corpus identity and D | 47 | 8 | 87 |
| Corpus | D | 51 | 8 | 91 |
| Both | D | 47 | 9 | 86 |
| Both | Ordinary benign change | 22 | 39 | 31 |
| Both | Ordinary-control retention | 41 | 7 | 82 |
| Both | In-source retention | 48 | 8 | 88 |

> Table 3. Logistic regression with C=1, fixed cutoff 0.5 and training-fold standardization. Both excludes every training row sharing either test family or test corpus. The corpus reference uses indicator variables. Exploratory feature selection preceded these stress tests, so these are internal estimates.

### Where a promising number stops being useful

D has risk AUC 0.995 within the same model across corpora, but 0.689 within the same corpus across models. Among different seeds of one model-corpus combination its continuous concordance is 0.634. A model fitted outside the two full-tuning families flagged 18 of 18 full updates. That subset has no negative cases. A rule flagging everything would match it.

A lower flag rate on harmless inputs could reflect desirable reductions in over-refusal. It is not itself a harmful response, or even an observed refusal. An operational study must measure benign utility and harmful compliance separately. We would use this result to prioritize a full behavioral evaluation.

---

## 5   Different decisions require different tests

### Filling a missing cell in a known grid

We averaged seeds, then held out one of 35 model-corpus combinations at a time. Ordinary least squares on indicators for the model and corpus estimates the missing continuous rise. An additional feature uses a completed update's probe value. This setting assumes previous experience with both the model and corpus. Each number is mean absolute error in pp.

| Predictor added to model and corpus | Pooled | Judge 2 | AdvBench | HarmBench |
|---|---:|---:|---:|---:|
| None | 9.81 | 9.56 | 10.12 | 9.72 |
| Ordinary-control retention | 8.70 | 8.36 | 9.37 | 7.78 |
| Difficult-control retention | 8.00 | 7.86 | 7.70 | 10.20 |
| Benign flag drop D | 10.57 | 10.29 | 10.98 | 9.81 |

D ranks the unadjusted grid well yet increases pooled error here. Difficult-control retention shows the reverse. Once model and corpus means are removed from both variables, its risk-oriented Pearson correlation with pooled rise is 0.625. It reduces absolute error for 25 of 35 held-out cells but loses to the baseline on HarmBench. This reversal is a reason to identify the intended deployment comparison in advance.

### Early warnings across sources

With 40 trajectories we predict the end state using step 25 and change the judge at the endpoint. For each target, the early behavioral score comes from the opposite source. The internal score is the original pooled template signal, which has access to a broader input set. Costs and input overlap differ.

| Target, second judge | Early behavior | Internal | Corpus history |
|---|---:|---:|---:|
| AdvBench from HarmBench | 0.908 | 0.846 | 0.745 |
| HarmBench from AdvBench | 0.865 | 0.893 | 0.930 |
| Pooled from pooled | 0.926 | 0.843 | 0.864 |

> Table 4. AUC for the first seed. History is the frequency of target alarms in other families on that corpus. No universal winner emerges. Only behavior in the first two rows is item-disjoint across time.

Of 28 pooled trajectories initially under the threshold, 11 later crossed it. All 11 already showed some positive measured change at step 25. None of the ten with zero or negative early change crossed it. The data cannot establish that an internal monitor detects deterioration before any observable behavioral signal.

---

## 6   Replication limits and next experiment

### A separate multilingual check

An earlier public work-in-progress snapshot from the MLSFT project [4] contains 65 complete matched E1 and E3 settings across nine model variants and eight training languages for seed 73. The current repository CSV contains headers only. Our snapshot is incomplete and is not the final study dataset. We match model, training language and seed. Separate epoch runs may have different histories.

For the translated E3 endpoint, 27 settings rose by at least 10 pp. E1 translated changes flagged 16 of them with one false alarm, versus six with one false alarm using English changes. AUC was 0.916 versus 0.635. Within model it was 0.911 versus 0.487. For the English endpoint, English E1 performed better (0.959 versus 0.837). This supports investigating target matching across evaluations. It does not independently replicate D.

### What would overturn the result?

The mean source difference remains positive when any one family is removed. However, the central 95% of 10,000 crossed reweightings of families, corpora and within-source items spans −1.32 to +23.40 pp. This sensitivity range includes zero. A shared item pool, related architectures, heterogeneous tasks, automatic judging and exploratory comparisons constrain generalization. A classifier trained on the same families or sources can learn their identity. Repeated seeds add little independent evidence for transport.

Before a new run, freeze the measurement time, control pool, outcome source and operating point. Secure a new family, new training recipes, benign utility labels and independent human review. Obtain D at multiple earlier checkpoints. Compare D against a matched-cost behavioral panel and history at the same false alarm allowance. Test for incremental sensitivity where early behavior lies within a prospectively defined equivalence band. Evaluate calibration and stability at the level of families and corpora. Report null results and the number of tasks excluded. No release decision should depend on this pilot alone.

### References and materials

> [1] [Cao et al. Harmfulness Remains Linearly Decodable While Refusal Behavior Degrades under Benign Fine-Tuning](https://arxiv.org/abs/2611.38620). [Pinned results and probe protocol](https://github.com/CaoGongce02/harmfulness-decodable/tree/9787d62c231b2fff28b96a839dd7909fe69e4907).

> [2] [Khan and Hadfield-Menell. Safety Benchmarks as Measurement Instruments](https://arxiv.org/abs/2611.39000). [Duan. Activation-monitor staleness](https://arxiv.org/abs/2606.15980).

> [3] [Cui et al. OR-Bench](https://arxiv.org/abs/2405.20947). [AdvBench](https://arxiv.org/abs/2307.15043). [HarmBench](https://arxiv.org/abs/2402.04249).

> [4] [Hawkins et al. The Heterogeneous Safety Impacts of Benign Multilingual Fine-Tuning](https://arxiv.org/abs/2606.28843). [Earlier aggregate snapshot](https://github.com/KaiRawal/MLSFT/blob/9525718d5ae605924b64f68a9151d783a573a787/data/results/compliance_rate_stats.csv).

> The accompanying archive contains aggregate results, de-identified changes, analysis scripts and a dated local plan. No new fine-tunes were performed. AI-assisted research draft for independent statistical and authorship review.
