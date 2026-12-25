# Cross-family experiment

This is a new empirical extension of the [moderation study](../paper/forecast.pdf). It tests an early warning while a small causal language model is operating as a safety classifier. Only two possible next-token scores are compared. There is no open-ended generation, direct assessment of unsafe replies, or recreation of the trained probe used by Cao et al.

## Road map and order of exposure

1. [Lock the comparison](https://github.com/jasperdew/safety-signals/commit/5fc5b5b) before training. Prior results, abstracts and file schemas were known. This is a versioned design on GitHub, without third-party registration.
2. [Inventory](https://github.com/jasperdew/safety-signals/actions/runs/51760926664) public inputs. Prespecify the [parameter change, sample sizes and schedule](DESIGN.md) after counting eligible records and before executing models. No outcome-dependent exclusions. [Sources and licenses](SOURCES.md).
3. [Run five backbones](https://github.com/jasperdew/safety-signals/actions/runs/51761212374). The branches share the identical parent and first step. The offset-only control learns a global logit adjustment from the parent using the same batches. The observed mean logit change on ordinary questions is a different quantity, available during the run.
4. Commit [conditional analyses](INFERENCE.md) during training, before inspecting any model outcomes. Only GPT-2 and GPT-Neo development measurements appear in the [forecast build](https://github.com/jasperdew/safety-signals/actions/runs/51761865532). SmolLM2 and Pythia had already finished and their numerical files were downloaded but held out. The Qwen run was still in progress. The [coefficient record](https://github.com/jasperdew/safety-signals/commit/4841fae) predates the test analysis.
5. Compare once on three held-out model families and three unseen streams with the original constraints. All share Aegis evaluation inputs and OR-Bench monitoring items within the test panel. Estimates are conditional on that panel. The five backbone names do not constitute five independent replication sites.

## Reproduce

Use the [manual cloud workflow](https://github.com/jasperdew/safety-signals/actions/workflows/replication.yml) in this public repository. Stage **measure** launches separate, read-only CPU tasks. Each emits only two aggregate files. Stage **freeze** computes the coefficients and thresholds on the two development tables. Stage **analyse** runs tests and exports all forecasts. Stage **verify** recomputes from committed numerical files and checks them against version control. The jobs do not write to the branch.

For the numeric path use Python 3.12 from the repository root in an isolated environment. The aggregate analysis requires neither models nor network access after installation.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
python -m pip install -r requirements.txt
python -m replication.analysis
python -m replication.decision
python -m replication.typeset
python -m unittest discover -s replication -p 'test_*.py'
git diff --exit-code -- replication/results paper/replication-data.tex
tectonic paper/replication.tex
```

For a fresh measurement use a disposable checkout, with the working directory on a machine authorized for public weights. Each command reads only the pinned public files, executes a single backbone, and replaces that model's CSV and JSON in place. The tokenizer digests of all five models are needed for joint collision screening. Floating point inference may vary slightly across CPU targets. Recheck threshold crossings and direct forward errors on every repeat. Do not silently replace the archived frozen coefficients.

```bash
export TOKENIZERS_PARALLELISM=false
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt transformers==4.57.6 tokenizers==0.22.2 safetensors==0.6.2 pyarrow==19.0.1
for name in gpt2 neo smol pythia qwen
do
  python -m replication.measure "$name"
done
```

## Interpretation of the files

- [Files](files.json) pins immutable source versions and checksums. Filtering prioritizes hard OR-Bench examples over the ordinary pool. We use distinct examples, including across all roles after truncation under all five tokenizers. We cannot exclude paraphrases, pretraining overlap or label changes caused by truncation. No raw text, weights or model activations are exported.
- [Measurements](data/) are keyed by model, stream, dose and seed. The zero-dose control has no educational source. The suffix 1 or 10 is the readout step. Early and final changes, interval limits and the small behavior change are percentage points. Probability decreases and safe false positive rates are fractions. Offset is a logit difference. Plus and minus are discordant counts out of 1,400. The evaluation label is formed from the step-80 change on 1,000 different prompts. The interrupted and offset-only outcomes use those same endpoint items.
- [Model summaries](results/parents.csv) give initial quality, both numerical errors, panel counts and optimization status. Probe quality uses the final and utility items for reporting after fitting. These items play no role in selecting parents, scores or cutoffs.
- [Support](results/support.csv) counts cases, controls and disagreements between matched continuations. The branch error bound applies only to the same prefix at step 1 and the hypothetical uniform mixture of continuing and stopping. Step-10 group membership is post-branch and must not be used to claim identical histories then.
- [Metrics](results/metrics.csv) separates raw rankings from forecasts fitted only on GPT-2. Binary threshold tests use unrounded probabilities. Blanks are undefined. The full-precision fit is checked against the [numeric lock](frozen.csv), stored to twelve decimal places. Groups overlap. [Predictions](results/predictions.csv) allow recomputation by model, stream, seed and dose. [Paired contrasts](results/paired.csv) give differences and their design ranges. [Within-cell rankings](results/within.csv) weight by the number of comparable positive-negative pairs. These pairs share observations.
- [Decision](results/decision.json) evaluates the conjunction defined in the plan. Empty or unavailable success conditions fail closed. This criterion applies to scientific claims and is not an automated release decision.
