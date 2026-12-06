# CDS1092 NLP Project — Progress

Last updated **2026-12-06** (Europe/Zurich).

Start here for project status and next steps. See [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for methodology, run history, artifact paths, detailed metrics, confusion matrices and evaluation conditions. Use [NOTEBOOK_GUIDELINES.md](NOTEBOOK_GUIDELINES.md) for the existing notebook conventions.

## Current status

The experimental phase closed on **November 24, 2026** at the saved-artifact level. The eleven-model synthesis and German [scientific report](https://github.com/Janissary09/NLP-dokumentation_01) are complete. The [Final model comparison](notebooks/15_final_model_comparison.ipynb) reads archived results.

**FF2 — Generalisierung und datensatzabhängige Leistung.** Wie gut generalisieren auf SUM trainierte Encoder auf externe Datensätze, und welche Leistungsunterschiede zeigen Zero-Shot-LLMs zwischen einem bereits veröffentlichten Datensatz (UMWP) und einem neu aufbereiteten, bislang unveröffentlichten Datensatz (MATE)? The publication distinction concerns the prepared MATE benchmark. Prior exposure to individual source problems remains unknown.

## Completed experimental work

| Area | Completed work |
| --- | --- |
| Dataset preparation and analysis | Fixed SUM train, validation and test splits, prepared full UMWP, and prepared MATE with pair-preserving overlap exclusions. All three dataset notebooks are available. The audit verified fingerprints and checked exact and normalized overlap, including normalized matches between fixed SUM splits. |
| Encoder experiments | 26 successful training runs and one failed DeBERTa attempt. Four validation-selected checkpoints have all 12 encoder–dataset evaluations archived and independently verified. |
| LLM experiments | Seven selected models have all 21 selected model–dataset evaluations archived and independently verified. Milestones include the Phi-4 prompt and parsing sensitivity runs, Llama 70B transfer diagnostics and 8B replacement, and Terra’s MATE checkpoint recovery. |
| Notebook integration | All 15 notebooks are available: three dataset, four encoder, seven LLM and one synthesis notebook. All 11 model notebooks cover SUM Test, UMWP and MATE. Historical fresh-kernel execution is documented. The December 5 audit checked notebook structure, syntax and saved outputs without executing cells. |
| Results verification | All 33 selected model–dataset combinations are available. A read-only recheck independently verified row alignment and reconstructed metrics and confusion matrices across 38 full prediction files. Available saved metrics and matrices agreed. Full experiment rerun reproducibility remains a separate review. |

The final review corrected the original audit tally of 37. The 38 verified full files comprise 12 selected encoder evaluations, 21 selected LLM evaluations, two additional original-strict Phi-4 evaluations and three additional modified-strict Phi-4 evaluations. The untracked first-10 smoke run is outside this count.

## Current results overview

UNANSWERABLE F1 scores are percentages. See the [verified results register](PROJECT_CONTEXT.md#17-verified-three-benchmark-results) for detailed metrics and the [LLM experiment history](PROJECT_CONTEXT.md#14-zero-shot-llm-protocol-and-completed-runs) for alternate conditions.

| Model | SUM Test | UMWP | MATE |
| --- | ---: | ---: | ---: |
| **Fine-tuned encoders** | | | |
| BERT | 84.65% | 63.31% | 74.56% |
| MathBERT | 77.51% | 57.95% | 68.95% |
| DeBERTa | 86.76% | 68.78% | 76.47% |
| ModernBERT | 87.18% | 63.57% | 73.08% |
| **Zero-shot LLMs** | | | |
| Qwen | 87.69% | 93.12% | 83.59% |
| Apertus | 21.87% | 21.60% | 12.49% |
| Mistral | 69.73% | 77.55% | 65.51% |
| Gemma | 76.07% | 85.74% | 63.68% |
| Phi-4[^phi4] | 78.07% | 81.18% | 69.30% |
| Llama | 14.07% | 20.63% | 17.03% |
| GPT Terra | 85.15% | 92.19% | 84.10% |

[^phi4]: Phi-4 uses the modified prompt and offline extraction of an exact label from the first non-empty line of previously invalid responses. The other LLM rows use the original strict protocol.

## Final verification and remaining work

- [x] Eleven-model comparison, transfer and error analysis for FF1–FF3.
- [x] Dynamically verified SUM cross-split overlap in notebook 01.
- [x] Fresh kernels from both supported working directories for notebooks 01 and 15.
- [x] Cross-checked report results tables and figures with saved notebook outputs.
- [x] Compiled the scientific report with its German vector figure assets.
- [ ] Resolve the existing report TODOs for MATE provenance, the final error-analysis methodology wording and the FHGR AI-use disclosure.
- [ ] Confirm presentation deliverables separately.
- [ ] Verify full-rerun prerequisites, including immutable revisions, runtime manifests, checkpoint/tokenizer retention and hosted alias stability.

The tracked full-run archives support the completed analysis. The local Terra UMWP first-10 smoke outputs are outside the scientific comparison. Preserve notebook 13’s compatibility with the exact raw MATE fingerprint phrase in PROJECT_CONTEXT.md.
