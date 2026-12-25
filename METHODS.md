# Measurement dependence in safety regressions

- outcomes.csv contains 138 updates, columns rise and rise_g in percentage points, adv0 and harm0 for separate item sources, adv1 and harm1 for the other judge. asst denotes the last template token. ord and hard refer to separation retention using different benign controls. side fields contain updated minus baseline probe flag rates in fractions. Missing outside metrics for one model are intentionally empty. The indicator D = −asst_side_orbench_hard.
- panel.csv carries the original 40 temporal rows. source_split.npz holds per-item changes (−1, 0, 1). The early axes are time (25/50/100), panel row, judge, item. The late axes are outcomes row, judge, item. The source mask marks HarmBench, with its complement representing AdvBench. No unsafe request text or model output is bundled.
- shift.py computes source differences and 10,000 shared random splits per judge, equal-size draws and control comparisons. transport.py fits diagnostics and scores disjoint-source forecasts. The random_control column name in output denotes the same benign measure at the request token, not a random draw. robustness.py performs crossed reweighting, permutation of seed pairing and the full fine-tune check. cells.py leaves out entire model-corpus combinations. external.py performs the separate multilingual analysis.
- [Cao et al., fixed release](https://github.com/CaoGongce02/harmfulness-decodable/tree/9787d62c231b2fff28b96a839dd7909fe69e4907) supplies the frozen scores and automated labels. [Their external measurement implementation](https://github.com/CaoGongce02/harmfulness-decodable/blob/9787d62c231b2fff28b96a839dd7909fe69e4907/analysis/outside.py) defines the deep median and thresholds. The original weights, requests and model answers are unnecessary for this reanalysis.
- The optional script external.py downloads an [earlier public aggregate](https://github.com/KaiRawal/MLSFT/blob/9525718d5ae605924b64f68a9151d783a573a787/data/results/compliance_rate_stats.csv) from Hawkins et al., not the final paper dataset. The file is identified as work in progress in commit history and the current CSV only has a header. Results are exploratory and matched by configuration. No claim about the final released paper estimates is intended.

### Optional source-level reconstruction

The scripts download only score and judgment JSON files, check expected hashes and create intermediate numeric tables. The missing external analysis file at the fixed revision is recorded in extra.sha256. The script below requires network access. The earlier helper build.py is included solely to reconstruct the 40-row panel.

```bash
set -e
python3 research/fetch.py
python3 research/build.py
python3 research/get_extra.py
python3 research/derive.py
python3 reproduce.py
python3 research/external.py
```

The optional historical MLSFT comparison requires a separate download. Its raw input is omitted from this repository. The core results do not depend on it.

## S1–S6 extension · 25 December 2026

[Analysis lock](PROTOCOL.md) · [Source and license matrix](study/data/README.md) · [Operational protocol](AUDIT.md) · [Reproduction log](RESEARCH.md)

From the repository root in the pinned Python environment, `python verify.py` executes tests, legacy scripts, precision scenarios, five external imports, paired contrasts, diagnosis, split evaluation and the operational report in a temporary copy. It compares all 22 new CSVs and eight core legacy tables to within 1e-8 absolute tolerance. The optional historical CSV remains separate. After the optional source-level commands above, `python study/labels.py` rebuilds the de-identified categorical arrays. `python study/shu.py` optionally re-extracts published PDF columns using Poppler. See the matrix for the four manually entered tables.

To regenerate in place run each of the following modules with `python -m study.NAME` in order.

| Module | Output under results | Interpretation |
|---|---|---|
| precision | precision | 5,000 panels per scenario with shared independent standard Gaussian family, corpus and cell effects scaled by 0.35 or 0.8, plus a shared instrument shock of SD 0.15. Conditional probabilities of +1 and −1 are 0.9 logistic(−1.6 + effect) and 0.1 logistic(−1.5 − effect). |
| external | *_changes, external_pairs | Pairwise differences and flips on printed scales. No thresholds for Wang. Ambiguous counts conservatively include any comparison where either rounded margin touches the threshold. |
| audit | contrasts, matched, uncertainty, rubric, audit | Equal-setting, family, omission and stratum estimates. Exact pre-only matching uses the joint binary parent labels on each item and weights common strata by pooled frequency. Continuous absolute gaps use pp. Integrated rates divide distances between positive parts by 100. Rubric parent and updated rows use absolute levels. |
| diagnostics | diagnostics, predictions, calibration, feasibility | Training-only scaling per excluded block. Brier is mean squared probability error. Sensitivity and FPR use automated labels. Equivalence uses simultaneous Bonferroni Clopper–Pearson bounds for probabilities of positive and negative paired transitions, then subtraction. Item independence is an assumption. |
| screen | screen, visibility | Common item splits for every run. Compare raw endpoint D against J1 changes on 6+2, 24+8, 56+20 and 106+38 items using complementary J2 outcomes. Independent set of half-splits for audit policies. No matched compute claim. |
| robustness | D_stability, external_proxy | Crossed family/corpus weights on raw D AUC with items fixed. Omit undefined draws and count them. Single-class external endpoints have no estimable AUC. |
| report | decisions, summary | Aggregate-only CLI and dry-run stratified review sampler. |

The old forecast table's n is the **number of positives** among 40 trajectories. Nonzero target seeds compare separate runs. Only seed 0 is chronological. The older robustness script uses 20,000 Monte Carlo permutations, despite its original description as exact. For cross-fold AUC, different training prevalence can itself induce negative ranking across folds. No comparison should assume independent fold scores.
