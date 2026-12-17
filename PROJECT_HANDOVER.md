# CDS1092 NLP Project — Session Handover

Updated **December 17, 2026** (Europe/Zurich).

## Start here

1. Consult [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) for status and open checks.
2. Use [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for methods and evidence, [README.md](README.md) for navigation and [NOTEBOOK_GUIDELINES.md](NOTEBOOK_GUIDELINES.md) for notebook work.
3. Verify the current branch and artifact paths before relying on a dated snapshot.

## Project and research questions

**CDS1092 NLP Project**, FH Graubünden. The [GitHub repository](https://github.com/Janissary09/CDS1092_NLP_Project) uses `main`. The study compares SUM-fine-tuned encoders with zero-shot LLMs on mathematical word problem answerability. Models classify question text alone. The output is an answerability label, with **ANSWERABLE = 0**, **UNANSWERABLE = 1**, and **UNANSWERABLE** as the positive class.

The experimental phase closed on **November 24, 2026** at the saved-artifact level. The scientific analysis, report preparation, final presentation and FHGR AI-use documentation are complete. Moodle submission is a separate administrative step and is not confirmed here.

The research questions follow the [scientific report](https://github.com/Janissary09/NLP-dokumentation_01).

- **FF1 — Modellvergleich.** Wie gut unterscheiden feinabgestimmte Encoder-Modelle und Zero-Shot-LLMs zwischen beantwortbaren und unbeantwortbaren Textaufgaben auf SUM, UMWP und MATE?
- **FF2 — Generalisierung und datensatzabhängige Leistung.** Wie gut generalisieren auf SUM trainierte Encoder auf externe Datensätze, und welche Leistungsunterschiede zeigen Zero-Shot-LLMs zwischen einem bereits veröffentlichten Datensatz (UMWP) und einem neu aufbereiteten, bislang unveröffentlichten Datensatz (MATE)?
- **FF3 — Fehler und Verbesserungen.** Welche Fehlermuster treten auf und welche Empfehlungen für Trainingsdaten, Fine-Tuning und Prompting ergeben sich daraus?

The two project authors manually created and revised MATE’s unanswerable variants without LLMs. A script supported organization, pairing and category assignment. MATE was not publicly available at evaluation time. The source collections were already available, so the LLMs may have encountered individual source problems or similar examples during pretraining.

## Project knowledge map

| Document | Use it for |
| --- | --- |
| [README.md](README.md) | Architecture, requirements, setup and finding files. |
| [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) | Scientific and technical methods, decisions, evidence and detailed results. Consult before interpreting experiments. |
| [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) | Completed deliverables, verification history and reproducibility limits. |
| [NOTEBOOK_GUIDELINES.md](NOTEBOOK_GUIDELINES.md) | Notebook structure, analyses, visualization and reproducibility. Read before notebook changes. |
| [PROJECT_HANDOVER.md](PROJECT_HANDOVER.md) | New-session initialization, essential decisions and working conventions. |
| [OPENAI_EVALUATION.md](OPENAI_EVALUATION.md) | Hosted API setup, usage and checkpoint recovery. Read before authorized API work. |
| [slurm/README_training.md](slurm/README_training.md) | Mercury encoder training and Slurm workflow. Read before authorized cluster work. |

Saved repository artifacts are the primary evidence for numerical results. When documents and artifacts disagree, check the dataset, run, condition and metric definition. Investigate and report the discrepancy before changing documentation.

## Fixed datasets

| Dataset | Role | Rows | Rows per class | Prepared file |
| --- | --- | ---: | ---: | --- |
| SUM train | Encoder training | 51,072 | 25,536 | [train.csv](data/processed/sum/train.csv) |
| SUM validation | Encoder development and checkpoint selection | 10,944 | 5,472 | [validation.csv](data/processed/sum/validation.csv) |
| SUM Test | Held-out internal evaluation | 10,944 | 5,472 | [test.csv](data/processed/sum/test.csv) |
| UMWP | External evaluation | 5,200 | 2,600 | [test.csv](data/processed/umwp/test.csv) |
| MATE | External evaluation | 9,586 | 4,793 | [test.csv](data/processed/mate/test.csv) |

- **SUM.** The adopted 70/15/15 split comes from the main upstream Parquet, with transitive exact-text grouping, whole-pair assignment and seed 42. The publisher’s separate test Parquet is outside the adopted split. Cross-split exact-text and pair-ID overlap are zero. NFKC normalization, case folding and whitespace collapse yielded 10 shared keys for train–test, nine for train–validation and three for validation–test. These are pairwise text-key counts. Within-split repeated texts and conflicting labels remain in train and validation.
- **UMWP.** All official rows and question texts are retained. Ten duplicate exact-text groups include five conflicting-label groups. Zero exact or normalized matches to any SUM split were found. Source and category are metadata, and raw label-revealing answer and related-ID fields stay outside model input.
- **MATE.** Raw MATE had 10,000 rows in 5,000 pairs. The UMWP check found 179 exact and 28 additional normalized-only matches. Removing all 207 affected pairs excluded 414 rows and preserved pair integrity and class balance. Prepared MATE has zero exact or normalized matches with SUM or UMWP and no duplicate or conflicting-label texts under those rules. See the [exclusion ledger](data/processed/mate/excluded_pairs.csv).

Preserve the fixed datasets when interpreting results. String checks leave semantic, template and pretraining overlap unresolved. See the [technical context](PROJECT_CONTEXT.md#3-sum-dataset) for preparation details, distributions and fingerprints.

## Experimental pipelines

### Fine-tuned encoders

The archive has 26 successful training runs and one failed DeBERTa attempt. Use SUM train and validation for development. The highest saved **UNANSWERABLE validation F1** selects the checkpoint within each family. The same frozen selection is evaluated on SUM Test, UMWP and MATE. Test scores were outside checkpoint selection.

| Encoder | Exact model ID | Selected run | Learning rate | Best epoch | Validation F1 |
| --- | --- | --- | ---: | ---: | ---: |
| BERT | `bert-base-uncased` | `run_02` | 3e-5 | 7 | 85.17% |
| MathBERT | `tbs17/MathBERT-custom` | `run_04` | 4e-5 | 5 | 78.16% |
| DeBERTa | `microsoft/deberta-v3-base` | `run_05` | 5e-5 | 7 | 87.24% |
| ModernBERT | `answerdotai/ModernBERT-base` | `run_06` | 5e-5 | 7 | 87.94% |

BERT and MathBERT used `best_model/` exports. DeBERTa and ModernBERT used their selected `checkpoint-11172/` directories. Keep original validation events and restored-checkpoint reevaluation distinct, particularly for BERT Run 06. [Encoder run register](PROJECT_CONTEXT.md#16-encoder-run-register)

### Zero-shot LLMs

| Model | Exact model ID | Documented size | Interface |
| --- | --- | ---: | --- |
| Qwen | `Qwen/Qwen3.6-27B` | 27B | Native tokenizer chat template, thinking disabled |
| Apertus | `swiss-ai/Apertus-v1.5-8B` | 8B | Native tokenizer chat template, default thinking-off |
| Mistral | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | 24B | Native Tekken serialization |
| Gemma | `google/gemma-3-27b-it` | 27B | Native processor chat template |
| Phi-4 | `microsoft/phi-4` | 14B | Native ChatML |
| Llama | `meta-llama/Llama-3.1-8B-Instruct` | 8B | Native tokenizer chat template |
| GPT Terra | `gpt-6.1-terra` | Not publicly disclosed | Hosted OpenAI Chat Completions |

The six local LLMs used unquantized BF16 on an A100 80 GB PCIe, native chat serialization, greedy one-beam decoding and at most 16 new tokens. Hosted Terra requested temperature zero, reasoning effort `none` and `max_completion_tokens=16`. Original frozen prompt:

```text
Determine whether the following math problem can be answered using the information provided.

Respond with exactly one label:
ANSWERABLE or UNANSWERABLE.

Do not solve the problem or provide an explanation.

Math problem:
{question}

Label:
```

Strict parsing trims surrounding whitespace and accepts only exact uppercase `ANSWERABLE` or `UNANSWERABLE`. Other responses are INVALID. They count as incorrect for accuracy and as missed positives for UNANSWERABLE recall and F1 on true UNANSWERABLE rows. Precision uses all predicted UNANSWERABLE rows. The confusion matrix keeps INVALID as its own prediction column.

## Verified selected results

**UNANSWERABLE F1** is shown as a percentage. See the [technical results register](PROJECT_CONTEXT.md#17-verified-three-benchmark-results) for full metrics, matrices, artifact paths and conditions.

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

[^phi4]: The overview uses the modified Phi-4 prompt and offline extraction of an exact label from the first non-empty line of previously invalid responses. The other selected LLM rows use the original strict condition.

## Decisions that affect interpretation

- **Phi-4.** Preserve original strict, modified strict and offline cleaned conditions. Modification removes the period after `UNANSWERABLE` in the label instruction. Cleaning preserves strict-valid predictions and recovers labels only from previously invalid responses. The final cleaned condition gives a consistent three-benchmark Phi-4 overview with the protocol difference disclosed. Original strict SUM is unavailable. Verbatim generations are in `results/llm/phi-4/{umwp,mate}/run_01/predictions.csv` for original strict and each dataset’s `run_02/predictions.csv` for modified strict. The historical cleaned SUM and UMWP CSVs rewrite rescued `raw_response` fields. Cleaned MATE preserves original responses and includes scored artifacts.
- **Llama.** Diagnostic job 1894 passed CPU-to-GPU checks but found silent GPU-to-GPU transfer corruption in both directions for the 70B setup. The root cause is unconfirmed. Llama 3.1-8B replaced Llama 3.3-70B and retained unquantized BF16 and the original evaluation protocol on one GPU. The 8B smoke test loaded and produced valid labels but misclassified the UNANSWERABLE probe. That classification error triggered the explicit override recorded in all three benchmark manifests.
- **GPT Terra.** MATE resumed after an interrupted request at zero-based row 8825 (MATE ID 8826). The retry completed coverage. The ledger has 9,587 attempts, 9,586 completed responses and one retained uncertain attempt. The MATE archived usage estimate was USD 1.178265. Actual billing is unverified and may include the uncertain attempt. [API history and usage](PROJECT_CONTEXT.md#gpt-61-terra-api)

## Final findings and limitations

- Qwen leads by observed UNANSWERABLE F1 on SUM Test and UMWP. GPT Terra leads on MATE. ModernBERT leads the encoders on SUM Test, and DeBERTa leads them on both external benchmarks.
- Mean F1 across the three datasets favored encoders in the full comparison (73.56% vs. 61.92%). In the post-hoc comparison of models above their respective group means, LLMs led (79.51% vs. 75.37%). The selected encoders had fewer false negatives, while the selected LLMs had fewer false positives.
- All four encoders score higher on SUM Test than on either external dataset and higher on MATE than on UMWP. All seven LLMs in the selected overview score lower on MATE than on UMWP. Apertus and Llama frequently predict ANSWERABLE and combine high positive precision with very low positive recall.
- Size may be associated with performance among the selected local LLMs. Model family, pretraining, instruction tuning and templates differ alongside size. Phi-4 shows substantial sensitivity to prompt punctuation and output parsing.

The [Final model comparison](notebooks/15_final_model_comparison.ipynb) integrates these findings and documents the post-hoc three-encoder/five-LLM subset. Limits include a single encoder training seed, unequal hyperparameter search budgets, differing task-specific training access and tokenizers, Phi-4’s separate scoring condition, normalized SUM matches, unknown semantic and template overlap and pretraining exposure, and a project-reviewed category correspondence without an independently verified MATE codebook. Statistical significance, contamination and causal effects remain unestablished.

Full rerun reproducibility remains open. Gaps include immutable model and dataset revisions, complete runtime manifests, Mercury checkpoint and tokenizer retention, and hosted alias stability. Historical BERT evaluation metadata lacks dataset hashes, while its prediction rows were independently aligned to the fixed benchmarks.

## Artifact and notebook navigation

| Evidence | Where to look |
| --- | --- |
| Data preparation | [data/](data/), [SUM preparation](src/03_prepare_sum.py), [UMWP preparation](src/08_prepare_umwp.py), MATE notebook 13 |
| Encoder configs and histories | [configs/](configs/) and `results/<family>/run_<NN>/{config.json,training_history.csv,validation_metrics.json}`. BERT Run 01 embeds its config in the report. |
| Selected encoder evaluations | `results/{bert/run_02,mathbert/run_04,deberta/run_05,modernbert/run_06}/{sum_test,umwp,mate}/` |
| Local LLM evaluations | [results/llm/](results/llm/) by model, dataset and condition |
| Hosted Terra evaluations | [results/api/openai/gpt-6.1-terra/](results/api/openai/gpt-6.1-terra/) by dataset and run, with full-run metadata |
| Historical comparisons | [DeBERTa and ModernBERT training](results/encoder_training_comparison.md) and [four encoders on SUM Test and UMWP](results/final_test_comparison.md) |
| Operational workflows | [src/](src/), [slurm/](slurm/) and [tests/](tests/). Model weights and checkpoints are external to Git. |

| Group | Notebook | Purpose |
| --- | --- | --- |
| Dataset | [01 SUM](notebooks/01_sum_dataset_analysis.ipynb) | Split, exact and normalized overlap, length and tokenization checks |
| Dataset | [02 UMWP](notebooks/02_umwp_dataset_analysis.ipynb) | Raw analysis and prepared schema |
| Dataset | [13 MATE](notebooks/13_mate_dataset_analysis.ipynb) | Pair exclusions, validation and writable exports |
| Encoder | [03 BERT](notebooks/03_bert_training_analysis.ipynb) | Training, validation selection and frozen tests |
| Encoder | [04 MathBERT](notebooks/04_mathbert_training_analysis.ipynb) | Training, validation selection and frozen tests |
| Encoder | [05 DeBERTa](notebooks/05_deberta_training_analysis.ipynb) | Training, failed attempt, selection and frozen tests |
| Encoder | [06 ModernBERT](notebooks/06_modernbert_training_analysis.ipynb) | Training, validation selection and frozen tests |
| LLM | [07 Qwen](notebooks/07_qwen_evaluation_analysis.ipynb) | Strict evaluation and dataset comparison |
| LLM | [08 Apertus](notebooks/08_apertus_evaluation_analysis.ipynb) | Strict evaluation and invalid responses |
| LLM | [09 Mistral](notebooks/09_mistral_evaluation_analysis.ipynb) | Strict evaluation and example errors |
| LLM | [10 Gemma](notebooks/10_gemma_evaluation_analysis.ipynb) | Strict evaluation and example errors |
| LLM | [11 Phi-4](notebooks/11_phi4_evaluation_analysis.ipynb) | Prompt and parser sensitivity |
| LLM | [12 GPT Terra](notebooks/12_gpt_terra_evaluation_analysis.ipynb) | Hosted evaluations, usage and estimated costs |
| LLM | [14 Llama](notebooks/14_llama_evaluation_analysis.ipynb) | Single-GPU evaluation and smoke override |
| Synthesis | [Final model comparison](notebooks/15_final_model_comparison.ipynb) | Eleven-model rankings, group summaries, transfer and error analysis |

The [scientific report](https://github.com/Janissary09/NLP-dokumentation_01) is maintained in an independent LaTeX repository.

## Reproduction and limitations

- Run the final comparison from the repository root or the notebooks directory using the existing analysis environment. It reads fixed datasets and archived results. Keep the frozen evaluations and the Phi-4 alternate conditions intact.
- Notebook 01 uses cached tokenizer assets for its length analysis. Notebook 13 writes prepared exports when its export cells are executed and depends on the exact raw MATE fingerprint phrase in PROJECT_CONTEXT.md.
- Checkpoint retention, immutable upstream revisions and full experimental rerun reproducibility remain open. See [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) for the verification record.
