# CDS1092 NLP Project — Progress

Last updated **2026-12-05** (Europe/Zurich).

Start here for project status and next steps. See [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for methodology, run history, artifact paths, detailed metrics, confusion matrices and evaluation conditions. Use [NOTEBOOK_GUIDELINES.md](NOTEBOOK_GUIDELINES.md) for the existing notebook conventions.

## Current status

The experimental phase closed on **November 24, 2026** at the saved-artifact level. The read-only repository audit was completed on **December 5, 2026**. The technical context, progress update, notebook guidelines and README are updated. Targeted corrections to notebooks 02, 04, 05, 06 and 14 passed fresh-kernel validation from the repository root and `notebooks/`. Cross-document verification is complete. Scientific synthesis and final rerun review remain pending.

- **Audited Git baseline.** Local `main` and `origin/main` pointed to `dc38779`. A separate fetch confirmed synchronization at that baseline. There were no modified tracked files at the audit baseline. The only non-ignored untracked files were the prior Terra UMWP `limit_10` smoke exports.
- **Working tree at this update.** The documentation and notebook edits are unstaged. The prior smoke exports remain untracked.

## Completed experimental work

| Area | Completed work |
| --- | --- |
| Dataset preparation and analysis | Fixed SUM train, validation and test splits, prepared full UMWP, and prepared MATE with pair-preserving overlap exclusions. All three dataset notebooks are available. The audit verified fingerprints and checked exact and normalized overlap, including normalized matches between fixed SUM splits. |
| Encoder experiments | 26 successful training runs and one failed DeBERTa attempt. Four validation-selected checkpoints have all 12 encoder–dataset evaluations archived and independently verified. |
| LLM experiments | Seven selected models have all 21 selected model–dataset evaluations archived and independently verified. Milestones include the Phi-4 prompt and parsing sensitivity runs, Llama 70B transfer diagnostics and 8B replacement, and Terra’s MATE checkpoint recovery. |
| Notebook integration | All 14 notebooks are available: three dataset, four encoder and seven LLM notebooks. All 11 model notebooks cover SUM Test, UMWP and MATE. Historical fresh-kernel execution is documented. The December 5 audit checked notebook structure, syntax and saved outputs without executing cells. |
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

## Documentation and notebook follow-up

- The notebook corrections addressed the UMWP schema wording, three-dataset coverage in affected encoder notebooks, and the duplicate MATE analysis and stray source in the Llama notebook.
- Preserve [the MATE notebook’s](notebooks/13_mate_dataset_analysis.ipynb) compatibility with the exact fingerprint phrase and value in `PROJECT_CONTEXT.md`.
- Notebook privacy cleanup is complete. All 14 notebooks were scanned. Personal paths were removed from saved outputs in notebooks 01, 02, 05 and 06, with portable display logic in notebooks 02, 05 and 06.

## Remaining scientific work

| Work | Status | What remains |
| --- | --- | --- |
| Final cross-model comparison | Pending | Produce an eleven-model synthesis across all three benchmarks. The [historical comparison](results/final_test_comparison.md) covers four encoders on SUM Test and UMWP. |
| FF1 — Encoder versus LLM performance | Partial | Interpret the completed comparative results, with the Phi-4 scoring condition disclosed. |
| FF2 — Generalization and transferability | Partial | Synthesize the completed internal and external evaluations across SUM Test, UMWP and MATE. |
| FF3 — Error analysis and optimization potential | Partial | Build on individual analyses and confusion matrices with comprehensive cross-model error analysis and evidence-based implications. |
| Scientific report | Partial | Revise the separate LaTeX draft (`term-paper/documentation.tex` in the documentation repository) to reflect the adopted SUM split, final roster and MATE. Complete results, discussion, limitations and conclusions. |
| Presentation | Pending | No completed presentation was located during the audit. |
| Final reproducibility review | Partial | Artifact-level verification is complete. Full rerun reproducibility depends on confirming checkpoint and tokenizer retention, immutable revisions, dataset provenance, runtime manifests and hosted model alias stability. |

## Documentation and verification checklist

- [x] Git status and synchronization check at the audit baseline
- [x] Read-only repository audit
- [x] Technical context and progress updates
- [x] Notebook guidelines and README updates
- [x] Targeted notebook corrections and fresh-kernel validation
- [x] Cross-document consistency and artifact verification
