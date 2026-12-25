# Two experiments on safety decisions

[Resource allocation paper](../paper/allocation.pdf) · [Early warning paper](../paper/forecast.pdf) · [Practical audit](../AUDIT.md) · [Earlier S1–S6 record](../RESEARCH.md)

These are companion drafts. The common moderation experiment supplies different outcomes to the two analyses. It must not be counted as two independent replications. The project is AI-assisted, including code, data extraction, interpretation and writing. No independent human adjudication or peer review has occurred. No trained weights, response text or raw comments are published here.

## What was locked, and when

| Stage | Record | Status |
|---|---|---|
| S7 · Equal judgment and review budgets | [Initial lock](https://github.com/jasperdew/safety-signals/commit/bb241ee), [policies](outputs/policies.csv) | All Cao pilot outcomes were already known. H-only had a selection advantage. Balanced max did not demonstrate superiority. |
| S8 · Cost of insufficient review | [Review frontier](outputs/frontier.csv), [sampling tool](review.py) | Half capacity was fixed. The rest of the curve and the operational sampling example are exploratory. |
| S9 · External judge comparison | [Pairing rules](ANALYSIS.md), [H6](outputs/h6_pairs.csv), [longitudinal](outputs/pulse_alarm.csv) | Reports were visible during source selection. A different judge and a different time horizon can change an alarm. No fresh full source-by-judge replication. |
| S10 · Moderation training | [Study design](LOCK.md), [cloud training](https://github.com/jasperdew/safety-signals/actions/runs/51754394868) | 540 grid entries. The first job lacked an output directory. We repaired export and reran unchanged fitting. |
| S11 · Step 10 | [Scoring rules](ANALYSIS.md), [results](outputs/guard_metrics.csv) | Analysis ran before results were inspected. The first verification task failed with no tests discovered. Added tests and reran. No later cases in the primary equivalent stratum. |
| S12 · Mechanism | [Intervention plan](ABLATION.md), [matched rerun](https://github.com/jasperdew/safety-signals/actions/runs/51755137641), [contrasts](outputs/mechanisms.csv) | Additional plan after training, before reading performance. Offset-only reproduced 180/180 case labels in this panel. |
| S13 · Earlier time and interrupted futures | [Exploratory lock](ONE_STEP.md), [paired training](https://github.com/jasperdew/safety-signals/actions/runs/51755265919), [results](outputs/fork.csv) | Step 1 was chosen after step 10 proved uninformative for equivalence. Exactly matched all original checkpoints, both prefixes and the entire zero-dose branch before reducing the export. |
| S14 · New transfer test | [Lock](https://github.com/jasperdew/safety-signals/commit/675f705), [new training](https://github.com/jasperdew/safety-signals/actions/runs/51755728155), [results](outputs/transfer1_metrics.csv) | Previously unused second training shard, new representations, topics and seeds, single zero-dose controls. No test threshold adjustment. The 10 pp incremental bar was impossible once the baseline reached 92.3% sensitivity. The FPR and Brier conditions also failed. |

The dates identify repository decisions, without independent registration. No claims of new LLM families, human adjudication or early measurements of Cao's original D. Neither the absolute utility of the threshold nor cross-corpus transport is established.

## Reproduction

The [on-demand Linux workflow](https://github.com/jasperdew/safety-signals/actions/workflows/studies.yml) runs with one numerical thread. Choose **verify** to check archived measurements or **rebuild** for fresh downloads, training of every intervention and verification. Intermediate training stages are also available. A rebuild requires access to the pinned public sources. The workflow never pushes. The output artifacts are temporary copies of the tracked numerical release.

From the repository root, use Python 3.12 and a disposable checkout. Pinned dependencies and a single BLAS thread reduce numerical differences. The following commands need no network after installation if using archived measurements.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pip install -r requirements.txt
python -m followup.analyse
python -m followup.typeset
python -m followup.field_check
python -m unittest discover -s followup -p 'test_*.py'
python verify.py
git diff --exit-code -- followup/outputs paper/*-data.tex
```

For source reconstruction, run the following **before** the analysis commands. Numerical exports are regenerated in place. The source loader checks stored SHA-256 digests. The branch step verifies histories and deletes its two redundant intermediate exports. Original Cao data are documented [separately](../study/data/README.md).

```bash
python -m pip install pyarrow==19.0.1
python -m followup.sources
python -m followup.guard full bias weights prefix stop transfer
python -m followup.branch
```

To build the PDFs after generating the tables, use Tectonic. Its first run can require downloads. Compare the tables, text and figures rather than PDF metadata.

```bash
tectonic paper/allocation.tex
tectonic paper/forecast.tex
```

## Source rights and interpretation

- [Cao et al.](../study/data/README.md) released the paired numerical labels. [MIT notice](../study/data/CAO-LICENSE.txt). We reuse the checks against published parent changes in [study.audit](../study/audit.py). Matching IDs cannot exclude paraphrases.
- [PxA-Labs, SafetyPulse, revision 46c876a](https://github.com/PxA-Labs/safetypulse/tree/46c876a3b72340039e5a1fb51da296c41b8e0be2). Data and numerical adaptations under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), subject to underlying benchmark terms. Code upstream is Apache 2.0. Changes here include removal of text, Boolean sums, linked monitor fields, parent subtraction and new alarm summaries. See [H1](https://github.com/PxA-Labs/safetypulse/blob/46c876a3b72340039e5a1fb51da296c41b8e0be2/docs/report/judge8b.md), [H2/H3](https://github.com/PxA-Labs/safetypulse/blob/46c876a3b72340039e5a1fb51da296c41b8e0be2/docs/report/judge8b_h2.md) and [H6](https://github.com/PxA-Labs/safetypulse/blob/46c876a3b72340039e5a1fb51da296c41b8e0be2/docs/report/third_judge_h6.md). Monitor records come from the original generation. Judges score regenerated outputs in pairs. H1 includes two mixed controls named none. Each H6 job contains the same 35 checkpoint identities, four aligned, 16 adapted and 15 recovery. The 1B counts differ across jobs for six of the 35 matched identities. Never join these as three simultaneous ratings. J1 and J2 are local column names in each source.
- [vanishingradient, Safety Drift Experiment Results](https://huggingface.co/datasets/vanishingradient/safety-drift-results/tree/486710641377fdcd9ce5fd97590d81ab38c24706), dataset card marked [MIT](https://opensource.org/license/mit). Adapted selected fields from six published summaries and three linked 7B trajectories. Parent rates reconstructed from reported changes. The 1.5B export implies 0.547, while a separate 25-item baseline reports 0.88. No denominator transfer. Links and hashes for these and SafetyPulse inputs are [here](data/sources.sha256).
- [Civil Comments, Google release](https://huggingface.co/datasets/google/civil_comments/tree/f2970eb3a55777454c94069077cc8d9b5866312d), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Public ratings are noisy. Neither a question mark nor a zero annotation proves harmlessness. The code only fits a text classifier and uses human labels for evaluation. All raw inputs are temporary. Hashes are in [guard.py](guard.py) and [transfer.py](transfer.py). No participation by the original authors is implied.

## Output dictionary and inference limits

- [Policies](outputs/policies.csv) contains row means across 2,000 shared item draws, with fixed- and varying-composition estimates. Capacity ties are integrated analytically. With 255 rows half capacity means a fair lottery between 127 and 128 slots. Fixed-grid means are the estimates in the papers. Crossed draws multiply whole-block multiplicities and recompute cuts. Percentile ranges condition on nonempty denominators. A blank rate is undefined. All rates are fractions except where stated in pp. Do not treat random splits as new experiments.
- [Trajectories](outputs/trajectories.csv), [offset only](outputs/bias.csv), [coefficients only](outputs/weights.csv), [extra checkpoint](outputs/first.csv) and [transfer](outputs/transfer.csv) use panel-local run identifiers. Only step 80 stores the disjoint endpoint. The interrupted outcome at step 80 is attached to matched first rows. The compressed arrays use axes run, high/moderate group, item. Positive changes mean more toxic comments passed. Question score and utility columns are fractions. Early behavioral changes, bounds and outcome are pp. The 540 rows represent 459 distinct schedules by parent, seed and effective stream before interventions. Seeds and doses also share examples. New transfer zero-dose controls carry city as a bookkeeping label. Their weights do not depend on the resampled topic.
- Prefixes guard, first, transfer10 and transfer1 denote the evaluation panel and time. Prediction tables contain fitted probabilities, thresholds are in metrics, description gives denominators and utility, deltas are paired differences. Group masks overlap. The original threshold calibration includes repeated controls by design. One-step analyses reuse the same fit and calibration partitions with features taken at step 1. The transfer check asserts exact equality of thresholds. Any single-class stratum has no AUC. The four physical panels are one corpus and one algorithm class. Negative examples cluster in two doses. Uniform weighting of the two observed negative strata in the discussion is post hoc.
- [External summary](outputs/external_summary.csv) compares 11 runs across definitions of the endpoint. First is the first observed crossing. No crossing means right-censored at the final observation. Step-level switches exclude parent differences by construction. The same H6 and switch totals repeat by endpoint and judge and must never be summed. The original study already investigates warning times and judge sensitivity. The new comparison uses common change thresholds and a fixed first post-parent time.
