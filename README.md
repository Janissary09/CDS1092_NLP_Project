# CDS1092 NLP Project — Detecting Unanswerable Mathematical Word Problems

This FH Graubünden (FHGR) NLP research project classifies mathematical word problems as ANSWERABLE or UNANSWERABLE from question text alone. It compares encoders fine-tuned on SUM with zero-shot large language models (LLMs) on held-out SUM Test and the external UMWP and MATE benchmarks.

Start with [notebook 15](notebooks/15_final_model_comparison.ipynb) for the complete comparison or read the [scientific report](https://github.com/Janissary09/NLP-dokumentation_01). The archived results cover all 11 models on the same 25,730 test questions each.

## Method and findings

The four encoders were fine-tuned on SUM. Each model’s best checkpoint by validation F1 was evaluated unchanged on all three benchmarks. The seven LLMs received a zero-shot prompt requesting one label. Strict scoring accepted only an exact label after trimming whitespace. For Phi-4, the team changed the prompt punctuation and recovered an exact label from the first non-empty line of otherwise invalid outputs. [Notebook 11](notebooks/11_phi4_evaluation_analysis.ipynb) compares the scoring conditions.

Each dataset contributes equally to a model’s mean F1 for UNANSWERABLE. Each model contributes equally to its group mean.

| Comparison | Encoders | Zero-shot LLMs |
| --- | ---: | ---: |
| All models | 73.56% (4) | 61.92% (7) |
| Post-hoc subset above each original group mean | 75.37% (3) | 79.51% (5) |

- **Model comparison (FF1).** Qwen led overall (88.13%) and DeBERTa led the encoders (77.34%). Excluding MathBERT, Apertus and Llama from the supplementary analysis reversed the group ranking. Selection used the same test results, so this reversal cannot establish general superiority.
- **Transfer (FF2).** Every encoder scored lower on both external datasets than on SUM Test. Every LLM scored higher on UMWP than on MATE. The selected groups differed by 1.47 percentage points on MATE. Neither pretraining exposure nor statistical equivalence was established.
- **Errors (FF3).** Across pooled questions, the selected encoders rejected more answerable problems and the selected LLMs missed more unanswerable ones. On the 7,393 unanswerable external problems, encoders had fewer errors only for ambiguous key information. This category accounted for nearly half the problems, bringing pooled error rates close together despite LLM advantages in four categories. Proposed training, prompt and hybrid improvements remain untested.

## Repository layout

```text
configs/           Encoder training manifests
data/
  raw/             Tracked UMWP JSONL and MATE CSV
  processed/       Fixed SUM splits, UMWP and MATE test sets, MATE exclusion ledger
models/            Ignored weights, checkpoints and tokenizer exports when available
notebooks/         Dataset, encoder, LLM and synthesis notebooks
results/           Tracked compact experiment artifacts and comparison reports
slurm/             Mercury training, evaluation and diagnostic wrappers
src/               Dataset preparation, training, evaluation and diagnostics
tests/             Offline workflow and evaluator tests
```

SUM’s raw Parquet is an upstream input. Model weights and checkpoints are excluded from GitHub. Historical model files and checkpoints were stored on Mercury, and their current retention remains unverified. Local environments, credentials and API checkpoint databases are also ignored.

## Datasets and models

| Dataset | Purpose | Examples | Fixed data |
| --- | --- | ---: | --- |
| SUM | Encoder training and validation, internal held-out test | 51,072 train, 10,944 validation, 10,944 test | [data/processed/sum/](data/processed/sum/) |
| UMWP | Previously published external benchmark | 5,200 | [data/processed/umwp/](data/processed/umwp/) |
| MATE | Newly prepared external benchmark with pair-preserving overlap exclusions | 9,586 | [data/processed/mate/](data/processed/mate/) |

SUM pairs and groups linked by identical texts stayed in the same split (70/15/15, seed 42). Neither external dataset influenced checkpoint selection.

The two project authors manually created and revised MATE’s unanswerable variants without LLMs. A script supported organization, pairing and category assignment. MATE was not publicly available at evaluation time. The source collections were already available, so the LLMs may have encountered individual source problems or similar examples during pretraining.

After deduplication, GSM8K, SVAMP, MultiArith, ASDiv, DMath and AQuA-RAT supplied a pool of 103,857 problems. Of 5,000 MATE pairs, 207 contained a text matching UMWP exactly or after normalization. Removing both members of each affected pair left 4,793 pairs for evaluation.

**Fine-tuned encoders:** BERT, MathBERT-custom, DeBERTa-v3-base and ModernBERT-base.

**Zero-shot LLMs:** Qwen3.6-27B, Apertus v1.5-8B, Mistral Small 3.2 24B Instruct, Gemma 3 27B IT, standard Phi-4 14B, Llama 3.1-8B-Instruct and GPT-6.1 Terra.

See the [technical context](PROJECT_CONTEXT.md) for model identifiers, evaluation conditions and methodology.

## Setup and usage

### Offline analysis

Start with the tracked notebooks and saved results. Inspecting them requires no model weights, Mercury access or API requests. To rerun saved-result analysis locally, use a Python environment with Jupyter, IPython, pandas and matplotlib. The SUM token-length analysis additionally uses Transformers and BERT tokenizer assets. The MATE preparation notebook has export cells that write the processed CSVs.

Clone the repository and open its root.

```bash
git clone https://github.com/Janissary09/CDS1092_NLP_Project.git
cd CDS1092_NLP_Project
```

Activate an existing notebook environment or create a separate environment with `python -m venv venv` and activate it for your shell. In that environment, install the analysis packages if needed and launch Jupyter from the repository root.

```bash
python -m pip install notebook ipython pandas numpy matplotlib ipykernel jinja2
python -m notebook
```

Open and run [notebook 15](notebooks/15_final_model_comparison.ipynb) to reproduce the comparison from [saved results](results/) without training or inference. The setup is a lightweight analysis environment. [requirements.txt](requirements.txt) lists broader project dependencies, and the project’s dependency files do not pin a complete reproducible environment.

### Mercury training and local inference

The documented workflow uses the `cds1092` Conda environment and Slurm on Mercury. The shared encoder batch requests one A100, and the selected local LLM runs used an A100 80 GB. Encoder training requires [requirements.txt](requirements.txt), `accelerate` and a CUDA-compatible PyTorch build. Local inference uses the selected model weights, tokenizer or processor, and the runtime required by its evaluator. Frozen encoder evaluation requires the selected checkpoint or saved export and matching tokenizer. See the [Mercury training guide](slurm/README_training.md), [Slurm wrappers](slurm/) and [evaluation entry points](PROJECT_CONTEXT.md#evaluation-entry-points).

### Hosted API evaluation

Use a separate Python environment with [requirements-api.txt](requirements-api.txt) and a project with model access and billing enabled. Supply `OPENAI_API_KEY` through the environment or a Git-ignored root `.env` file. Keep credentials out of source files and shell history. The [API evaluation guide](OPENAI_EVALUATION.md) covers setup, cost and checkpoint recovery.

## Notebook navigation

| Group | Notebook | Purpose |
| --- | --- | --- |
| Dataset | [01_sum_dataset_analysis.ipynb](notebooks/01_sum_dataset_analysis.ipynb) | SUM splits, exact and normalized overlap, text lengths and tokenization |
| Dataset | [02_umwp_dataset_analysis.ipynb](notebooks/02_umwp_dataset_analysis.ipynb) | UMWP schema, categories and data quality |
| Dataset | [13_mate_dataset_analysis.ipynb](notebooks/13_mate_dataset_analysis.ipynb) | MATE overlap exclusions, validation and CSV exports |
| Encoder | [03_bert_training_analysis.ipynb](notebooks/03_bert_training_analysis.ipynb) | BERT training, checkpoint selection and saved tests |
| Encoder | [04_mathbert_training_analysis.ipynb](notebooks/04_mathbert_training_analysis.ipynb) | MathBERT training, checkpoint selection and saved tests |
| Encoder | [05_deberta_training_analysis.ipynb](notebooks/05_deberta_training_analysis.ipynb) | DeBERTa training, checkpoint selection and saved tests |
| Encoder | [06_modernbert_training_analysis.ipynb](notebooks/06_modernbert_training_analysis.ipynb) | ModernBERT training, checkpoint selection and saved tests |
| LLM | [07_qwen_evaluation_analysis.ipynb](notebooks/07_qwen_evaluation_analysis.ipynb) | Qwen zero-shot evaluation |
| LLM | [08_apertus_evaluation_analysis.ipynb](notebooks/08_apertus_evaluation_analysis.ipynb) | Apertus zero-shot evaluation and invalid responses |
| LLM | [09_mistral_evaluation_analysis.ipynb](notebooks/09_mistral_evaluation_analysis.ipynb) | Mistral zero-shot evaluation |
| LLM | [10_gemma_evaluation_analysis.ipynb](notebooks/10_gemma_evaluation_analysis.ipynb) | Gemma zero-shot evaluation |
| LLM | [11_phi4_evaluation_analysis.ipynb](notebooks/11_phi4_evaluation_analysis.ipynb) | Phi-4 prompt and parser sensitivity |
| LLM | [12_gpt_terra_evaluation_analysis.ipynb](notebooks/12_gpt_terra_evaluation_analysis.ipynb) | Terra results, token usage and estimated cost |
| LLM | [14_llama_evaluation_analysis.ipynb](notebooks/14_llama_evaluation_analysis.ipynb) | Llama 8B results and smoke-test override |
| Synthesis | [Final model comparison](notebooks/15_final_model_comparison.ipynb) | Eleven-model rankings, group summaries, transfer and error analysis |

## Results navigation

| Workflow | Directory pattern |
| --- | --- |
| Encoder training | `results/<family>/run_<NN>/` |
| Selected encoder evaluation | `results/<family>/run_<NN>/{sum_test,umwp,mate}/` |
| Local LLM evaluation | `results/llm/<model>/{sum,umwp,mate}/<run>/` |
| Hosted API evaluation | `results/api/openai/<model>/{sum,umwp,mate}/<run>/` |

Result contents vary by run. `predictions.csv` holds row-level predictions and evaluation fields. `metrics.json` summarizes scores, `confusion_matrix.csv` gives class counts, and separate `run_metadata.json` files record settings and usage where available. Encoder training histories describe logged events, and validation reports record checkpoint selection and validation scores. The historical cleaned Phi-4 SUM and UMWP metrics are derived from saved predictions. The [technical context](PROJECT_CONTEXT.md#17-verified-three-benchmark-results) and model notebooks explain the conditions and results.

## Documentation map

| Document | Purpose |
| --- | --- |
| [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) | Technical and scientific context, methods and results |
| [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) | Submission preparation and verification history |
| [PROJECT_HANDOVER.md](PROJECT_HANDOVER.md) | Handover and reproducibility limits |
| [NOTEBOOK_GUIDELINES.md](NOTEBOOK_GUIDELINES.md) | Notebook development and verification standards |
| [OPENAI_EVALUATION.md](OPENAI_EVALUATION.md) | Hosted API workflow |
| [slurm/README_training.md](slurm/README_training.md) | Mercury encoder training workflow |
| [Encoder training comparison](results/encoder_training_comparison.md) | DeBERTa and ModernBERT training and validation comparison |
| [Historical encoder test comparison](results/final_test_comparison.md) | Four selected encoders on SUM Test and UMWP |

## Team

Murat Arikan and Sinan Özdere. Supervisor Prof. Corsin Capol.
