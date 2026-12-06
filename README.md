# CDS1092 NLP Project — Detecting Unanswerable Mathematical Word Problems

This FH Graubünden (FHGR) NLP research project classifies mathematical word problems as ANSWERABLE or UNANSWERABLE from question text alone. It compares encoders fine-tuned on SUM with zero-shot large language models (LLMs) on held-out SUM Test and the external UMWP and MATE benchmarks.

## Experimental workflow

```mermaid
flowchart TD
    SUM["SUM upstream Parquet"] --> PS["Validate pairs and prepare fixed SUM splits"]
    UMWP["Raw UMWP JSONL"] --> PU["Validate and prepare UMWP"]
    MATE["Raw MATE CSV"] --> PM["Validate MATE and exclude overlapping pairs"]
    PU --> U["UMWP"]
    U -->|Overlap check| PM
    PS --> ST["SUM train"]
    PS --> SV["SUM validation"]
    PS --> S["SUM Test"]
    PM --> M["MATE"]
    ST --> TRAIN["Fine-tune encoders"]
    TRAIN --> SELECT["Select checkpoint by validation F1"]
    SV --> SELECT
    S --> TEST["Fixed evaluation benchmarks"]
    U --> TEST
    M --> TEST
    SELECT --> ENC["Frozen encoder evaluation"]
    TEST --> ENC
    TEST --> LOCAL["Local zero-shot LLM evaluation"]
    TEST --> API["Hosted zero-shot API evaluation"]
    ENC --> ART["Saved predictions, metrics and confusion matrices"]
    LOCAL --> ART
    API --> ART
    ART --> NB["Jupyter notebook analysis"]
    NB -.-> SYN["Final cross-model synthesis and scientific report"]
```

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

**Fine-tuned encoders:** BERT, MathBERT-custom, DeBERTa-v3-base and ModernBERT-base.

**Zero-shot LLMs:** Qwen3.6-27B, Apertus v1.5-8B, Mistral Small 3.2 24B Instruct, Gemma 3 27B IT, standard Phi-4 14B, Llama 3.1-8B-Instruct and GPT-6.1 Terra.

See the [technical context](PROJECT_CONTEXT.md) for model identifiers, evaluation conditions and methodology.

## Final research synthesis

- **FF1 — Modellvergleich.** Compare the four SUM-fine-tuned encoders and seven zero-shot LLMs. Qwen led in mean UNANSWERABLE F1 (88.13%), and DeBERTa led among encoders (77.34%).
- **FF2 — Generalisierung und datensatzabhängige Leistung.** Wie gut generalisieren auf SUM trainierte Encoder auf externe Datensätze, und welche Leistungsunterschiede zeigen Zero-Shot-LLMs zwischen einem bereits veröffentlichten Datensatz (UMWP) und einem neu aufbereiteten, bislang unveröffentlichten Datensatz (MATE)? All four encoders scored lower on both external benchmarks than on SUM Test. All seven LLMs scored higher on UMWP than on MATE.
- **FF3 — Fehler und Verbesserungen.** Examine the distribution of errors, differences across problem types, and opportunities for improvement. The post-hoc comparison of three encoders and five LLMs is reported alongside the full-model analysis.

MATE was newly prepared for this study. No prior standalone publication of the prepared benchmark is documented. The datasets are tracked in the project repository, and prior exposure to individual source problems remains unknown.

The [Final model comparison](notebooks/15_final_model_comparison.ipynb) uses saved predictions and metrics, including the disclosed cleaned Phi-4 condition. The completed [scientific report](https://github.com/Janissary09/NLP-dokumentation_01) is maintained in a separate repository.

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
python -m pip install notebook ipython pandas matplotlib ipykernel
python -m notebook
```

Open a notebook from the navigation below or browse the archived outputs in [results/](results/). The setup is a lightweight analysis environment. [requirements.txt](requirements.txt) lists broader project dependencies, and the project’s dependency files do not pin a complete reproducible environment.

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
| [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) | Completed and remaining work |
| [PROJECT_HANDOVER.md](PROJECT_HANDOVER.md) | Handover and reproducibility limits |
| [NOTEBOOK_GUIDELINES.md](NOTEBOOK_GUIDELINES.md) | Notebook development and verification standards |
| [OPENAI_EVALUATION.md](OPENAI_EVALUATION.md) | Hosted API workflow |
| [slurm/README_training.md](slurm/README_training.md) | Mercury encoder training workflow |
| [Encoder training comparison](results/encoder_training_comparison.md) | DeBERTa and ModernBERT training and validation comparison |
| [Historical encoder test comparison](results/final_test_comparison.md) | Four selected encoders on SUM Test and UMWP |

## Team

Murat Arikan and Sinan Özdere. Supervisor Prof. Corsin Capol.
