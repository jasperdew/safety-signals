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
