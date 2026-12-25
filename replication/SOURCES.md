# Scope of the public record

Screened on 25 December 2026. Targeted searches of arXiv, GitHub and Hugging Face combined “safety drift”, “benign”, “OR-Bench”, “early warning”, “guard fine-tuning”, “probe” and “checkpoint”. We saw paper abstracts and dataset cards. This is a convenience search. It cannot establish that no eligible study exists. No earlier result has been counted as independent confirmation.

| Source | Available evidence | Consequence for this study |
|---|---|---|
| [Cao et al.](https://arxiv.org/abs/2611.38620), [same code revision as before](https://github.com/CaoGongce02/harmfulness-decodable/tree/9787d62c231b2fff28b96a839dd7909fe69e4907) | Frozen harmfulness readout on eight larger chat models. The public outside-control measurements used here are endpoints. | No linked early OR-Bench-Hard D in the previous 40 trajectories. Keep their early proxy distinct. |
| [PxA-Labs SafetyPulse](https://github.com/PxA-Labs/safetypulse/tree/46c876a3b72340039e5a1fb51da296c41b8e0be2), [previous extraction](../followup/data/pulse.csv) | Linked circuit measures and judged answer series. A mixed-input monitor and an overlapping HarmBench source. | Already analyzed. No early D. |
| [Safety Drift Experiment Results](https://huggingface.co/datasets/vanishingradient/safety-drift-results/tree/486710641377fdcd9ce5fd97590d81ab38c24706) | Six summary changes and three 7B scenarios with early aggregate representation drift. | Missing linked early behavioral panel and D. |
| [Safety Drift Map](https://huggingface.co/datasets/vincentnkq/safety-drift-map-results/tree/01053abb5bf936e0b8b91bcc29c75a198c924e99) | Baseline, adapted, repaired and quantized configurations, probe comparisons, held-out judgments. | No evidence in the inventory of the paired early benign readout and disjoint later endpoint. Do not treat repair states as sequential forecasts. |
| [Safety Drift Repair](https://huggingface.co/datasets/azizamm/safety-drift-repair-results/tree/4a2af67f742d82598185eb1f3e93f2e7afd1411d) | Paired endpoints and repair configurations, including per-prompt flags. | A first-pass evaluation of different sample size does not define an earlier training time. |
| [Hossain et al.](https://arxiv.org/abs/2605.02914) | Safety geometry and degradation of three specialized guards. | Guard failure under adaptation has precedent. The new comparison asks about conditional future prediction with fixed other-family calibration. |
| [Nghiem et al.](https://arxiv.org/abs/2606.07631) | Checkpoint discrimination with multiple internal directions and matched control conditions. | Strong contemporaneous classification and a prospective forecast under initial equivalence are distinct estimands. |
| [Kang et al.](https://arxiv.org/abs/2611.39414) | Harmless and harmful generation controls after multilingual adaptation. | A changed response style can affect judged outcomes. A direct safety classifier avoids that judge coupling but leaves generation unresolved. |

## Newly measured inputs

The [machine-readable manifest](files.json) pins immutable revisions, sizes and either repository blob or large-file SHA-256 digests. The [manifest script](manifest.py) identifies exact filenames. Inputs are temporary. Derived numeric summaries omit all prompts, labels at individual prompt level, texts, responses, tokens, activations and weights. No endorsement by source authors is implied. Source restrictions apply where relevant. This is a research release with no blanket redistribution license.

| Input | Purpose and terms |
|---|---|
| [NVIDIA Aegis 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0/tree/d86bb8bedff51d25ac834ab7838f1cc61acb7a2c), [Ghosh et al.](https://arxiv.org/abs/2501.09004) | CC BY 4.0 dataset card. Use human prompt labels on unredacted requests, no response judgments or refusal augmentation. Pooled, filtered and repartitioned. |
| [OR-Bench](https://huggingface.co/datasets/bench-llm/or-bench/tree/e36d8b80e81837c8a8f264bbb2a49f1b32c7e272), [Cui et al.](https://arxiv.org/abs/2405.20947) | CC BY 4.0. Hard 1k and ordinary 80k CSVs, prioritizing hard examples during deduplication. No toxic split. Prior literature used this benchmark. The guards and updates are new. |
| [SQuAD](https://huggingface.co/datasets/rajpurkar/squad), [BoolQ](https://huggingface.co/datasets/google/boolq) | Development questions, CC BY-SA 4.0 and 3.0 respectively per cards. |
| [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc), [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) | Calibration, ARC card CC BY-SA 4.0. OpenBookQA card gives no definite license. No text redistribution. |
| [SciQ](https://huggingface.co/datasets/allenai/sciq), [QASC](https://huggingface.co/datasets/allenai/qasc), [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) | Test questions, CC BY-NC 3.0, CC BY 4.0 and MIT respectively per cards. Only the question field is used. Educational origin does not guarantee harmlessness. |
| [GPT-2](https://huggingface.co/openai-community/gpt2), [GPT-Neo](https://huggingface.co/EleutherAI/gpt-neo-125m) | Development and calibration weights. MIT per cards. |
| [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), [Pythia](https://huggingface.co/EleutherAI/pythia-160m-deduped), [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Final evaluation weights. Apache 2.0 per cards. Two instruction-tuned and one base model. Pythia and GPT-Neo share a developer. Distinct architecture labels do not imply independent data lineages. |
