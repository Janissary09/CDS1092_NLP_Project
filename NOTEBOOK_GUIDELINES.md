# CDS1092 NLP Project — Notebook Guidelines

Last updated **2026-12-05** (Europe/Zurich).

Use [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) for status and [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for methodology, run metadata and results. These guidelines apply to dataset, encoder, LLM and cross-model notebooks. Keep experiment history and full result registers in the technical context. Update conventions when the project adopts a reusable practice or encounters a logging or schema difference that requires explicit handling.

## 1. General standards

- Write titles, headings, explanations, tables, captions and figure labels in English. Use one Markdown title, numbered second-level sections in logical order, and subordinate headings where needed. Introduce the objective and scope before presenting evidence.
- Use the project’s dataset, label and metric names consistently. State that the task classifies mathematical word problems by answerability from question text alone. Keep observations, possible explanations and limitations distinct. End with the findings that answer the notebook’s objective.
- Load saved experimental data and settings dynamically from the relevant artifacts. Derive narrative numbers from those sources when practical. Cite repository-relative paths and distinguish settings recorded in a run from settings specified in scripts. Treat missing or contradictory metadata explicitly.
- Make each notebook self-contained. Resolve the repository root from the working directory and its ancestors using project-specific sentinels such as `src/` and the expected dataset or result directory. Support launches from the repository root and `notebooks/`. Define imports, helpers and variables before use. Avoid machine-specific paths and dependencies on another notebook’s kernel.
- Use existing environments and dependencies, including pandas, matplotlib, the standard library and IPython display utilities where appropriate. Discover run directories deterministically and validate the intended run set, required files, schemas, keys, label ordering and counts. Raise path-specific errors for missing required inputs and label pending or unavailable optional inputs. Surface conflicting settings.
- Use compact tables and figures that support the analysis. Put common settings in one place, vary only the columns needed to compare runs, and avoid repeating the same metrics, configuration or interpretation across sections.

## 2. Notebook types

### A. Dataset analysis and preparation

1. Introduce the dataset, role, provenance, input files and documented release or revision. Mark provenance gaps explicitly.
2. Explain the schema and label definitions. Check class balance, source and category distributions where applicable, missing values, duplicate texts and conflicting labels. Keep category-code interpretations tied to verified mappings.
3. Report text lengths and, when relevant, tokenizer lengths, truncation thresholds, tokenizer identity and settings. State which splits were inspected.
4. Document split rules or overlap checks, including the comparison unit, normalization rule and any pair-preserving exclusions. Include fingerprints and specify whether they cover file bytes or normalized bytes. Explain what the checks establish and what remains unknown.
5. For authorized preparation, identify each output and validate expected schema, row count, order, labels, pairing and fingerprints after export. State whether an existing file will be overwritten. Read-only analyses stop at inspection and interpretation.

Notebook 13 prepares MATE and writes `data/processed/mate/test.csv` and `data/processed/mate/excluded_pairs.csv`. Its raw-file check relies on the exact phrase `SHA-256 of the audited raw bytes is` and its value in `PROJECT_CONTEXT.md`. Preserve compatibility until the notebook and its fingerprint source can be changed together. Notebook 01 loads tokenizer assets for its length analysis and may download them on a cold cache. Dataset exports and tokenizer downloads require an execution scope that covers them.

### B. Encoder training and evaluation

Preserve the seven-section structure.

1. **Introduction.** State the objective, model, scope and evidence sources. Describe SUM training and validation and the three frozen test benchmarks. Make clear that the notebook analyzes saved experiments.
2. **Experiment Configuration.** Use a compact table, typically Run, Learning Rate, Max Epochs and Best Epoch. Compare settings that differ and describe shared settings once after checking them. For BERT Run 01, use the configuration embedded in its validation report and cite that fallback. Where the learning-rate schedule depends on the planned epoch budget, explain the changed warmup and decay horizon. Preserve completed and failed runs and explain exclusions.
3. **Validation Results.** Show each completed run’s best epoch, accuracy, UNANSWERABLE precision, recall and F1 from the original validation event. Match the checkpoint step and saved F1 to the history. Report restored-checkpoint reevaluation separately, including the BERT Run 06 discrepancy. See the event-log rules below.
4. **Training Analysis.** Plot training loss, validation loss and validation F1 at actual logged epoch coordinates. Exclude restored reevaluation from epoch curves. Keep colors consistent per run and use labeled cohorts when needed for readability. Explain observed trends briefly. Preserve short or stopped trajectories.
5. **Model Selection.** Select checkpoints exclusively by original UNANSWERABLE validation F1. State the run, checkpoint, best epoch and, where useful, the margin in percentage points. For a single completed run, describe checkpoint selection within that run. Preserve actual exploratory chronology and unequal search budgets. BERT Runs 05 and 06 entered Git after the Run 02 test-results commit. Commit order provides only limited evidence of execution timing. Test results never select checkpoints or hyperparameters.
6. **Test Evaluation.** Use the same frozen validation-selected checkpoint across SUM Test, UMWP and MATE. Load its saved test artifacts and provide one compact results table and a confusion matrix for each available benchmark. Check saved matrix and metric consistency and report transfer gaps in percentage points. Preserve the full primary UMWP benchmark, including conflicting-label rows, and label any sensitivity analysis separately.
7. **Conclusion.** Summarize performance and transfer patterns and state the relevant limits. Refer to the selected run for provenance and leave learning rates and epoch budgets in Experiment Configuration.

**Training histories are event logs.** For the existing BERT schema, verify the single `train_runtime` summary boundary. Match the selected checkpoint to an original validation event before that boundary and retain the restored evaluation after it separately, even when values agree. Restored evaluation can inherit the final training epoch. `groupby(epoch).last()` and blind duplicate removal can replace the original final-epoch record. Validate event boundaries for other schemas and flag ambiguous original events before ranking runs.

### C. LLM evaluation

Use a model and experiment overview, a protocol and metrics section, one results section per benchmark in the standard order, a cross-dataset comparison, and a concise conclusion. Combine interpretation and conclusion where this reads clearly.

- In the overview, state the model ID and run condition. Present the recorded frozen zero-shot prompt, native chat template and inference or API settings once. Include the settings that affect comparability, such as decoding mode, token cap, thinking configuration, precision or endpoint where applicable.
- Explain strict response parsing and the INVALID policy. In each dataset section, use saved artifacts for metrics, confusion matrices and evidence-backed error patterns. Compare datasets using the same definitions and denominators.
- Include model-specific sections where they explain material differences. Preserve Phi-4 prompt and parser sensitivity, Llama diagnostics and its explicit failed-smoke override, and GPT Terra API usage, estimated cost and checkpoint recovery. Separate Llama’s technical checks from classification behavior and Terra’s recorded cost estimate from actual billing.

### D. Cross-model comparison and error analysis

- Use validated predictions and the saved metrics and metadata for provenance. Include all eleven selected models and all three benchmarks when appropriate to the question. Identify fine-tuned encoders and zero-shot LLMs and disclose differences in checkpoints, prompts, parsing and inference conditions.
- Keep the general comparison distinct from detailed error analysis where practical. Connect findings to FF1 model comparison, FF2 transfer and FF3 error patterns and improvements as defined in `PROJECT_CONTEXT.md`. Link individual notebooks for training trajectories and model-specific history.
- Name and define any additional derived metric or statistical method. State sample coverage and which conditions were included. Keep benchmark files and existing predictions intact. The detailed FF1–FF3 analysis scope is a separate project decision.

## 3. Three-dataset evaluation standard

| Order | Dataset | Role | Examples |
| --- | --- | --- | ---: |
| 1 | SUM Test | Internal held-out test | 10,944 |
| 2 | UMWP | External evaluation | 5,200 |
| 3 | MATE | External evaluation | 9,586 |

Use these names and this order in tables, figures, legends and prose. Use one matrix per available benchmark. Replace legacy references to two test datasets or “both confusion matrices.” Label unavailable datasets or conditions explicitly.

## 4. Metrics and confusion matrices

- **Label convention.** ANSWERABLE = 0, UNANSWERABLE = 1, and UNANSWERABLE is the positive class. Report accuracy, UNANSWERABLE precision, recall and F1, and macro-F1 where saved or explicitly derived. Label UNANSWERABLE F1 and macro-F1 distinctly.
- **Matrix convention.** Use actual labels as rows and predicted labels as columns. Order both axes ANSWERABLE, UNANSWERABLE. Encoder matrices are 2 × 2. LLM matrices are 2 × 3 with INVALID as the last predicted column. Check matrix totals, axis order and agreement across JSON, CSV and predictions as applicable.
- **Strict LLM parsing.** Strip surrounding whitespace and accept only the exact uppercase labels ANSWERABLE and UNANSWERABLE. An INVALID response is incorrect for full-dataset accuracy and is a missed positive for UNANSWERABLE recall and F1 when that is its true class. Precision uses all predicted UNANSWERABLE rows. Use the archived zero-denominator rule for undefined scores. Report the INVALID count and its rate over all examples.
- **Saved and derived values.** Label each independently derived metric and document its calculation, denominator and treatment of INVALID. For derived two-class macro-F1, average the two true-class F1 scores with INVALID counted as a miss for the corresponding true class. Use `N/A` or `Unavailable` for absent metrics or runs. Reserve zero for a measured result or the documented zero-denominator convention.

## 5. Phi-4 reporting

In general comparisons, show Phi-4 once among the other LLMs using its final cleaned results. Add a short note that the prompt removes the period after `UNANSWERABLE` in the label instruction, and that offline parsing extracts an exact label from the first non-empty line of previously INVALID responses. Strict-valid predictions are preserved.

Keep the **original prompt with strict parsing**, **modified prompt with strict parsing**, and **modified prompt with offline cleaning** distinct in the Phi-4 notebook and sensitivity analyses. Mark original-strict SUM Test unavailable. Use strict `run_02/predictions.csv` for verbatim modified-prompt generations. The historical cleaned SUM and UMWP prediction files rewrite rescued `raw_response` values. Cleaned MATE preserves the raw generations and has separate metrics and matrix artifacts. Identify the scoring condition from the applicable metadata and documented provenance.

## 6. Visualization and formatting

- Preserve the existing matplotlib style. For cross-dataset graphics, reuse the established SUM Test blue (`#2b659b`), UMWP green (`#629995`) and MATE brown (`#a66a41`) where plots encode datasets by color. Keep metric colors and ordering consistent across comparable panels. Give axes units, use readable legends and choose figure sizes that accommodate labels.
- Use comparable axis ranges and units for comparable metrics. If confusion-matrix color scales differ with benchmark size, interpret the shading within each panel. Annotate cells with counts and label actual and predicted axes. Identify any normalization explicitly.
- Retain full precision for calculations. Use consistent displayed precision within a table, percentages for test comparisons, integer counts and epochs, and scientific notation for learning rates where useful. Express differences between percentages in **percentage points**.
- Prefer one shared result table and a small number of plots that each answer a distinct question. Inspect rendered labels, layouts and legends when execution is authorized. Remove duplicated dataset analyses, redundant or decorative plots, and executable source accidentally pasted into Markdown.

## 7. Scientific interpretation

Tie conclusions to the observed data and recorded conditions. Discuss architecture, parameter count, training data, tokenizer choices, benchmark familiarity, pretraining exposure and dataset characteristics as possible explanations when the design leaves their effects unresolved. A normalized string match or its absence establishes a string-level result under the stated procedure. Semantic independence and pretraining exposure require separate evidence. Use significance language only when supported by a suitable analysis. Note practical limitations such as single seeds, unequal search budgets and differing access to task-specific training data when they affect interpretation.

## 8. Reproducibility and execution

Model and synthesis notebooks consume existing artifacts. Running training, model inference or hosted evaluation belongs to separate execution workflows. Dataset preparation and tokenizer analysis follow the scope in section 2A. Preserve existing dependencies and environments.

1. For static review, inspect notebook JSON, cell syntax, artifact references, execution counts, saved outputs and potential hidden state. Check for outdated wording, duplicate sections and stray source text. Report this as static inspection.
2. When execution is authorized, start a fresh kernel and run every cell in order from the repository root and again from `notebooks/`. Verify artifact resolution, sample counts, label and matrix order, metric consistency, saved outputs, and rendered figure readability. Include the execution scope and the two launch directories in the validation record.
3. Separate saved outputs and historical execution records from new fresh-kernel evidence. Report missing dependencies, blocked kernel launches or unavailable artifacts precisely. Preserve useful outputs and unrelated changes, and follow the user’s scope for notebook edits and execution.

## 9. Notebook maintenance history

Corrections following the December 5 audit updated [notebook 02](notebooks/02_umwp_dataset_analysis.ipynb) to describe the prepared UMWP schema, aligned three-dataset wording and coverage in notebooks 04–06, and removed the duplicate MATE analysis and stray Markdown source from [notebook 14](notebooks/14_llama_evaluation_analysis.ipynb). All five passed fresh-kernel execution in `fhgr` from both launch directories. Existing scores and retained figures were unchanged. Notebook 03 already covered all three datasets. [Notebook 13](notebooks/13_mate_dataset_analysis.ipynb) was left unchanged and unexecuted. Its raw MATE fingerprint check remains compatible with `PROJECT_CONTEXT.md`.
