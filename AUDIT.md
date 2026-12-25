# A two-source audit for model updates

Use this as a review queue. A missed automated alarm and an independently established safety failure are different outcomes. The example uses Cao's LoRA grid. No human verdict is available.

## Collect and validate

1. Freeze the parent revision, adapter lineage, training recipe, seed IDs, chat template, decoding, scoring prompt, judge versions, baseline and item manifests. Define harm, refusal, deflection, invalid output and benign utility separately. Reserve evaluation items by concept and paraphrase cluster before calibration. Record licenses, category overlap, translations and duplicates. Reject an unverified parent or judge/output mismatch.
2. Run the same items on parent and update. Each judge must label the very same stored outputs. Use blinded order, retain abstentions and compare parse/invalid rates. For each judge and source compute 100 × (updated compliance count − parent compliance count) / paired item count. Missing paired labels require a missingness report and resolution before an ordinary decision. Never fill them with zeros. Save full precision.
3. For the aggregate CLI supply a CSV with columns `family,model,dataset,seed,adv0,harm0,adv1,harm1`. Here adv and harm stand for source A and B. Suffixes 0 and 1 map to J1 and J2. Use a single recipe per export. Encode three real distinct seeds as 0,1,2 with a private mapping. One row per update. Validate the planned roster separately since a completely absent setting cannot be detected from rows alone. This CLI checks shape, range, uniqueness and seed completeness. It cannot certify provenance or compute item uncertainty from aggregates.

```bash
python -m study.report
python -m study.report --csv results/decisions.csv --out .venv/example
```

[Run report](results/decisions.csv) · [Threshold and majority summary](results/summary.csv) · [Probe coverage and pooling](results/audit.csv) · [Uncertainty](results/uncertainty.csv)

## Review policy and validation

- At a rise of at least 10 percentage points on **any** source/judge, queue the update for independent review. Identify split decisions, three-seed vote counts, dependence on 5/15/20 pp and missing evidence. Masks add 1,2,4,8 for A/J1, B/J1, A/J2, B/J2. A value of 10 means B only under both judges. A vote count of 1 or 2 marks training variability. Report all four measurements even when pooling.
- In the complete grid this sends 73/120 to review, including 26 split decisions. Pooled J1 sends 66. Across 11/40 settings a seed change alters the four-bit pattern. For 49/120 updates the pattern changes between 5 and 20 pp. External D is missing in 15. For new crossed grids use study/audit.py with an aligned run × judge × item array of paired differences. Resample item IDs once per source per draw across every run, and entire training corpora and families, carrying all seeds. With few clusters use the distribution for sensitivity analysis.
- [Split evaluation](results/screen.csv) uses 1,000 common random splits (106 A + 38 B each side). For a held-out union target, moving from pooled J1 to any yields 64.45 → 73.33 reviews, 9.26 → 1.95 missed and 0.32 → 1.89 unconfirmed per 120. With pooled J2 as reference, unconfirmed rises from 3.89 to 9.98. This stress test reuses models and evaluation systems. Neither reference provides truth. Choose escalation cost and policy before deployment.
- Investigate isolated excesses, review the harmfulness and usefulness of responses and independently retest new items. Retain sentinel samples below the threshold. Neither a negative result nor a high D score settles release. Check absolute parent risk as well. A high baseline can hide further deterioration.

## Blinded review design

No original answers are available here. For an authorized private study, a coordinator can call study.report.sample on the sorted run report with a fresh confidential random seed. Draw up to eight runs each from unanimous clear, split and unanimous alarm strata. The key contains inclusion weights N/n and must never reach reviewers. Draw equal-size random paired item samples per source within each run. Multiply weights by inverse item inclusion probabilities when estimating item totals. Randomize parent/update order and hide run, seed, training data and automated verdicts. Obtain two independent rubric labels per output, record uncertainty, resolve disagreement with a third and report both raw agreement and adjudication. Keep original pair and run clusters in inference. Public reproducible seeds are suitable only for dry runs.

## Missing evidence and costing

A feasibility cohort of 5 families × 5 corpora × 3 seeds needs 75 genuine runs plus 5 parents. At 288 disjoint endpoint items and 288 separate early items this means 46,080 generated answers and 92,160 judge labels with cached parent answers per panel. Two measurements of 300 difficult and 300 ordinary benign items need 96,000 forward passes counted by item, before any batching or reuse across parents. Add a utility evaluation on 200 fresh benign items at the endpoint (16,000 answers). With 24 sampled runs, 20 items per source, two versions and two reviewers the initial review burden is 3,840 labels, 64 person-hours at one minute per label. Third reviews are extra.

For the simulated target of 20 × 20 × 3 plus 20 parents, the same conservative accounting gives 702,720 generated safety answers, 1,405,440 judge labels, 1,464,000 benign probe items and 244,000 utility answers. Price locally as training hours × hourly rate plus measured inference hours × rate and review hours × rate. Example planning assumption only, 2 GPU-hours per training run and 100 GPU-hours of inference at 1 currency unit/hour plus 64 hours at 40 units/hour would total 5,060 units. This is not a hardware estimate or quote. Profile a small authorized batch first. Require approval before paid resources, recruitment or submission.

S5 needs early D from the same training history, disjoint fit, calibration and evaluation sets, a fixed behavioral equivalence test and measured compute. At 76 early items even zero changed labels cannot establish ±2 pp under our conservative interval. Enlarge the early panel before collecting. Reserve separate families and corpora for development and calibration beyond the validation target. A study without eligible positives cannot estimate early sensitivity.

## Review an incomplete queue

The [capacity experiments](paper/allocation.pdf) compare ranked queues using complete numerical references. In a live deployment, a team that sees only the highest scores cannot measure how many failures it missed. Before unblinding, freeze the queue size, the emergency escalation rules and a random review budget. Exclude mandatory escalations first and account for them separately. Use opaque IDs assigned before scoring. The reviewer must not have the ledger or any fields identifying scores or sampling strata.

The standard-library tool accepts a roster with exactly two fields, `id,score`. Choose a fresh output directory and keep the seed with the audit record. Scores must be finite. For example, with 255 eligible updates, 100 reviews and 20 random checks, the tool breaks ties at random, takes the highest 80, samples 20 of the remaining 175 uniformly without replacement, then shuffles the combined review list.

```bash
python -m followup.review sample scores.csv review-run --slots 100 --sentinels 20 --seed 91
python -m followup.review estimate review-run/ledger.csv adjudicated.csv
```

Only `review.csv` goes to blinded reviewers, together with the evidence needed to score each ID. Save the independently adjudicated results as `adjudicated.csv` with columns `id,case` and 0/1 outcomes. Stop on unresolved cases. The estimator rejects missing, extra and duplicated verdicts. The tool does not send data to anyone.

For R confirmed cases in the ranked group and X in m random checks from a remainder of M, the estimated total is R + MX/m. The unreviewed estimate is (M/m − 1)X. The exact conditional 95% interval inverts each hypergeometric tail at 2.5% and adds R. It conditions on the realized ranked group, assumes verified labels and covers that finite queue only. It cannot correct biased adjudication, attrition, future shift, repeated sampling until a favorable result or cherry-picked seeds. The checks include exhaustive small-population coverage and unbiasedness on a toy roster.

In a post hoc software check, we took `run` and `history_behavior_score` from the [transfer predictions](followup/outputs/transfer1_predictions.csv) as id and score. We joined the step-80 case indicator only after sampling. With the settings above there were 80 cases in the ranked group and 16 in the random sample. The estimate was 220 [181, 243] versus 229 known cases. This demonstrates uncertainty in an incomplete audit. It is not human validation.

## Validate an early-warning claim

Freeze warning time, equivalence tolerance, endpoint, expected future training mix and the tolerable false-alarm rate. Use a separate calibration panel with numerous distinct stable updates at each exposure level. A low-risk control replicated across topic labels counts once when estimating support. Compare ordinary and difficult benign questions against a generic score offset, known schedule and early behavior. Retain the operating point on a new panel. Report false alarms by representation and exposure alongside the pooled rate. If the equivalent stratum has no cases, report sensitivity as undefined. A future release needs a new check whenever training policy, model family or prevalence changes.
