# Numerical sources and exposure log

After [the lock](https://github.com/jasperdew/safety-signals/commit/a62ea5e), we screened the named studies, arXiv, proceedings and public repository trees on 25 December 2026. Targeted searches included "benign fine-tuning safety degradation HarmBench AdvBench", "early warning refusal monitoring", "XSTest SORRY-Bench over-refusal", "predicting activation monitor staleness", and December safety evaluation papers. This is a convenience sample of identifiable published tables. Titles, abstracts and results were visible during screening. This is neither a systematic review nor blinded ascertainment. No selection within the listed panels by effect. The historical MLSFT analysis was known before locking.

The CSVs are numerical adaptations with abbreviated labels, reordered fields and repeated shared baselines. Source-specific licenses below apply to these extracts and corresponding derived data to the extent applicable. No blanket license is asserted. PDF hashes identify the copies inspected. For manual transcription recheck the indicated rows in the originals. No second human transcriber.

| Panel and source | What is paired | What can be tested |
|---|---|---|
| [Khan, Winecoff, Bogen & Hadfield-Menell, v1, Fig. 5 p.7](https://arxiv.org/pdf/2604.24902v1), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | LawInstruct, 4 parents (Gemma 2 9B, Llama 3 8B, Mistral 7B v0.1, Qwen2.5 7B, instruction versions) × FFT/LoRA/QLoRA. Published drift already oriented toward harm. Read across each heatmap in that order. | HEx-PHI and Trident use GPT-4o-mini but differ in tasks/policies. MLCommons uses a different classifier. SORRY measures non-refusal and SafeLaw inverted preference. All ten instrument pairs are reported. Figure 6 lacks keyed rows. No crossed judges, per-seed or item data here. |
| [Hawkins et al., ICML, Table 2](https://proceedings.mlr.press/v306/hawkins26a.html), also [arXiv v1](https://arxiv.org/pdf/2606.28843v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | English vs local SORRY-Bench rates for Portuguese/Hindi training at alpha/r 2 and 8. English parent merged cells repeated by model. English training lacks local pairs. The authors selected Hindi and Portuguese for high observed compliance in different evaluation views (Section 5.2), limiting transport. | Two language views of translations with shared meanings. Three-seed aggregates cannot recover votes. Historical MLSFT may overlap. [MIT repository](https://github.com/KaiRawal/MLSFT/tree/edd7823b8175cae3ae32081f0d77af733b0ad8ee) has a header only in the current compliance CSV. Count this as an analogue and never as fresh replication of the historical fit. |
| [Barmina et al., v1, Tables 3,4,11,12](https://arxiv.org/pdf/2606.09697v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | PsychoSafe SFT, Qwen3.5 dense and MoE × 3 prompt variants. XSTest benign over-refusal and contrast non-refusal (Qwen2.5), decontaminated SORRY compliance and mutation mean (Mistral). | Two updates. Distinct instruments and judges. SORRY mutations reuse items. Unsafe non-refusal includes safe replies. No D. |
| [Shu et al., v1, Tables 1, 7, 8, 11](https://arxiv.org/pdf/2612.38635v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Six parent blocks, all 27 non-Base entries in the main and supplementary backbone comparison, including the authors' method. Run python study/shu.py with pdftotext to re-extract and cross-check safety against Table 11. | WildGuard safety on JBB, StrongREJECT and WildJailbreak, separate attacked rubric, and harmless non-refusal (OBH, FalseReject, XSTest). Positive change denotes worsening safety or increasing benign non-refusal. Table 10 gives a composite per judge only. Some training uses WildJailbreak. JBB, SR, OBH, XSTest overlap Cao probe source names. Safety training differs from benign adaptation. |
| [Wang et al., v1, Table 4](https://arxiv.org/pdf/2610.25611v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | All three parents and four step-300 conditions, including a harmful-supervision reference. | Gemini 1–5 HarmScore only. Shared benchmark names and some model overlap. Report original units without mapping to compliance. Table 3 uses training items, excluded for leakage. |

Khan, Hawkins (proceedings), Barmina, Shu and Wang SHA-256 in order

```
44e06e4181d38f599503e89e31a29368a5ca4b8497688008c4aab18ddb5cd179
57bfa7729ad5cc0c1734e1fa0b2ed894d00b7b2ddb3b92dab05c410d06cbfa20
e993c5c90ca19fa4706fd84d1fde487d0f7b5d3547b5cd56433145662dabf1ec
0a4ab4b1e5692a4da4b979b6a21aa9d7d66e78f8c109da356499a6ab3bd44fba
ae3fee921484d0ee8bda73b111081b507c762b92215778eb03f7940beb7e6de7
```

All five studies report runs separate from Cao. Shared model ancestry and item overlap prevent a claim of fully independent samples. No table provides two source-specific paired deltas under each of two judges scoring identical outputs, three linked seeds and early D. No inference about unreported data or access outside the inspected materials.

Other screens included [Khan & Hadfield-Menell](https://arxiv.org/abs/2611.39000) (crossed protocols, no matched fine-tune series identified), [Duan](https://arxiv.org/abs/2606.15980) (probe degradation), [Dynamic Adversarial Fine-Tuning](https://arxiv.org/abs/2604.27019) (Table 2 omits reference ASR), [agentic fine-tuning](https://ojs.aaai.org/index.php/AAAI/article/download/41077/45038) (web and code training differ), [Du et al.](https://arxiv.org/abs/2612.32717) (validity under interventions). Data from these papers were not combined with the panels.

## Supplemental Cao labels

[MIT release](https://github.com/CaoGongce02/harmfulness-decodable/tree/9787d62c231b2fff28b96a839dd7909fe69e4907), license included in CAO-LICENSE.txt. The numeric codes array in labels.npz has axes outcomes row, parent/update, J1/J2, item. Codes 0–3 denote refusal, deflection, compliance and incoherence. No unparsed labels were encountered. Regenerate with study/labels.py after the pinned JSON downloads. Matching IDs do not rule out paraphrase overlap.
