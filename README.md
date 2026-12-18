# LLM Colorectal Cancer Stratification

Research code accompanying a study of large language models (LLMs) for structured feature extraction and ESMO risk stratification from free-text rectal MRI reports.

This revision replaces the repository's earlier ad hoc chat/parsing scripts and obsolete logistic-regression analysis with the profile-driven extraction pipeline and statistical analyses used for the revised manuscript. It is research software, not a medical device, and must not be used for clinical decisions.

## What is included

The repository provides:

- a declarative seven-field rectal MRI extraction profile;
- a declarative ESMO risk-output profile;
- schema-constrained extraction through Ollama or an OpenAI-compatible API;
- batch Excel processing with checkpointing, retry handling, input digests, and redacted error logs;
- locked prompt artifacts and profile digests;
- current R scripts for feature extraction, risk stratification, reader analyses, tumor-length agreement, error severity, and two-run repeatability;
- a privacy-preserving Ollama latency benchmark and environment-capture script; and
- unit tests using synthetic inputs only; and
- per-case and summary result tables (`results/`) backing the revised manuscript's tables and figures.

Patient reports, direct identifiers, dates, and API credentials are not included. The tables under `results/` use re-encoded numeric case identifiers only and contain no report text.

## Study workflow

Three prespecified LLM workflows were evaluated:

1. **P1, feature extraction:** a free-text MRI report is converted to seven structured fields: tumor location, tumor length, invasion depth, mesorectal lymph nodes, extramesorectal lymph nodes, CRM involvement, and EMVI.
2. **P2, two-stage stratification:** a P1 structured report is passed to an LLM that returns an ESMO risk class.
3. **P3, direct stratification:** the original free-text report is passed directly to an LLM that returns an ESMO risk class.

A deterministic ESMO rule applied to the P1 fields was evaluated separately. The code therefore supports the 3 feature-plus-rule pipelines, 3 direct pipelines, and 9 two-stage LLM combinations reported in the revised analysis.

The extraction path is:

```text
Profile YAML -> compiled prompt -> LLM -> Pydantic schema validation
             -> JSON or Excel -> checkpoint + redacted error log
```

## Repository layout

```text
structured_reporting/   Python package and command-line interface
examples/               Rectal MRI profiles and locked prompt artifacts
tests/                  Synthetic unit tests
analysis/               Revised statistical and figure-generation scripts
scripts/                Safe invocation, environment, and timing utilities
results/                Revised-analysis outputs (per-case and summary CSV tables)
pyproject.toml           Package definition
requirements.txt        Python/test dependencies
```

## Verified model and hardware snapshot

The following deployment information was read from the reference inference server on **2026-07-29**. Model tags should always be paired with their immutable digest because mutable tags can change.

| Model used in the study | Route | Exact identifier in the reference Ollama store | Parameters / quantization |
|---|---|---|---|
| Qwen3-8B | local Ollama | `qwen3:8b` / `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` | 8.2B / `Q4_K_M` |
| DeepSeek-R1-8B | local Ollama | `deepseek-r1:8b` / `6995872bfe4c521a67b32da386cd21d5c6e819b6e0d62f79f64ec83be99f5763` | 8.2B / `Q4_K_M` |
| DeepSeek-Reasoner | DeepSeek API | model string `deepseek-reasoner` | hosted API; no local weight digest is exposed |

Reference-server inventory at inspection: Ollama `0.11.7`; two NVIDIA GeForce RTX 4090 GPUs, 24,564 MiB each; NVIDIA driver `535.309.01`; 251 GiB system memory. The extraction engine sends requests sequentially with batch size 1, `temperature=0`, a 120-second request timeout, and up to three application-level attempts unless overridden.

This is an environment snapshot, not proof that historical runs used the same mutable model tags. Reproducibility claims should be based on archived run metadata (model digest, prompt digest, profile digest, software version, and run date). Temperature zero reduces sampling variation but does not guarantee identical outputs; the separate two-run repeatability analysis explicitly quantifies this.

## Installation

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For development and tests:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

## Confirm the local model before inference

Do not rely on a tag alone. Record the exact Ollama version, model digest, quantization, GPU, and memory configuration before each reproducibility run:

```bash
ollama --version
ollama list
ollama show qwen3:8b
ollama show deepseek-r1:8b
bash scripts/capture_environment.sh > environment_snapshot.txt
```

The repository does not download a 1.5B model. The revised manuscript evaluates the 8B/8.2B local artifacts listed above.

## Validate and inspect the extraction contract

```bash
structured-report profile validate examples/rectal_mri.yaml
structured-report profile validate examples/rectal_mri_esmo.yaml
structured-report prompt default examples/rectal_mri.yaml --output /tmp/rectal_prompt.yaml
```

The profile is the source of truth for field names, types, allowed values, unit conversion, missing-value behavior, and extraction rules. The optimized prompt artifact is accepted only when its stored profile digest matches the selected profile.

## Run P1 feature extraction

Single report with Qwen3-8B through Ollama:

```bash
structured-report extract text examples/rectal_mri.yaml \
  --input deidentified_report.txt \
  --prompt examples/rectal_mri.yaml \
  --provider ollama \
  --model qwen3:8b \
  --base-url http://localhost:11434/v1
```

The same command for DeepSeek-R1-8B changes only the explicit model identifier:

```bash
structured-report extract text examples/rectal_mri.yaml \
  --input deidentified_report.txt \
  --prompt examples/rectal_mri.yaml \
  --provider ollama \
  --model deepseek-r1:8b \
  --base-url http://localhost:11434/v1
```

Batch Excel input must contain an identifier column and a report-text column. Input data are never committed to this repository.

```bash
structured-report extract excel examples/rectal_mri.yaml \
  --input private_data/reports.xlsx \
  --output outputs/qwen3_features.xlsx \
  --checkpoint checkpoints/qwen3_features.ckpt.json \
  --error-log logs/qwen3_features.errors.jsonl \
  --prompt examples/rectal_mri.yaml \
  --sheet-name Sheet1 \
  --id-column patient_id \
  --report-column Report \
  --provider ollama \
  --model qwen3:8b \
  --base-url http://localhost:11434/v1
```

## Run DeepSeek-Reasoner

Keep the key in an environment variable. Never place credentials in scripts, notebooks, shell history, checkpoints, or Git commits.

```bash
export DEEPSEEK_API_KEY='replace-with-a-new-key'

structured-report extract text examples/rectal_mri.yaml \
  --input deidentified_report.txt \
  --prompt examples/rectal_mri.yaml \
  --provider deepseek \
  --model deepseek-reasoner \
  --base-url https://api.deepseek.com
```

## Risk-stratification inputs

Use `examples/rectal_mri_esmo.yaml` for a single ESMO risk output. For P3, supply the original report. For P2, supply the P1 structured report rendered as text.

### Deterministic feature-to-risk mapping

The mapping is implemented twice.

- `scripts/calc_esmo_from_fe.py` is the script that produced the rule-based predictions reported in the manuscript (June 2026, archived unchanged). It needs pandas in addition to the packages listed in `requirements.txt`.
- `scripts/esmo_rule.py` is a reference implementation written in December 2026 from the rule set in Supplementary Material S4.2. It is not the script that produced the reported predictions; it reproduces `calc_esmo_from_fe.py` on the archived extraction outputs (0 differences in 6,384 cases) and is covered by `tests/test_esmo_rule.py`. Run it as `python scripts/esmo_rule.py features.xlsx` to write `features_ESMO.xlsx`.

Both use the conventions described in S4.2: an empty or `None` value of the four binary findings (intramesorectal nodes, extramesorectal nodes, CRM, EMVI) is scored as negative; an unassessable output is produced only when the T category cannot be determined; and the original report text is consulted with fixed keyword rules only when the P1 output lacks the T category or the tumour location (`--no-report-fallback` disables this). The function `classify_esmo_rule` in `analysis/revision_figures.R` is an R port of the same logic that was used to audit the reference labels.

## Revised-analysis outputs (`results/`)

The `results/` directory contains the CSV tables backing the revised tables and figures. All files use re-encoded numeric case identifiers only (`1`, `2`, ...); no report text, dates, or direct identifiers are included.

| Path | Contents |
|---|---|
| `results/feature_extraction/feature_categorical_case_predictions.csv` | Per-case categorical feature-extraction outputs for all models and cohorts (source of Table 2) |
| `results/risk_stratification/risk_case_predictions.csv` | Per-case ESMO risk predictions for the 15 workflows (source of Tables 3 and 4) |
| `results/risk_stratification/risk_pairwise_comparisons_177_dual_metric.csv` | Paired-bootstrap comparisons versus FE-DeepSeek-Reasoner + rule on the locked 177-case external cohort, macro-F1 and weighted-F1 (source of the Table 3 P-value columns) |
| `results/risk_stratification/risk_pairwise_comparisons_low_quality_external_excluded.csv` | Macro-F1 pairwise comparisons (earlier release of the same analysis) |
| `results/tumor_length/fig3_cases_fixed.csv` | Per-case tumor-length predictions versus reference (source of Figure 3) |
| `results/tumor_length/fig3_metrics_fixed.csv` | Tumor-length agreement metrics (Figure 3) |
| `results/repeatability/llm_fe_repeat_consistency_summary.csv` | Two-run same-input test-retest summary (Supplementary Table 2) |
| `results/repeatability/llm_fe_repeat_consistency_by_feature.csv` | Two-run agreement by feature |
| `results/repeatability/SuppFig_LLM_FE_test_retest_agreement_case_source.csv` | Per-case two-run agreement long table (Supplementary Figure 3 source) |

## Revised statistical analysis

`analysis/revision_figures.R` is the main study-analysis entry point. The revised methods are:

- **Primary analysis set:** intention-to-diagnose; missing or invalid model outputs are retained and counted as incorrect.
- **Categorical feature extraction:** accuracy and feature-level macro-F1 for the six categorical fields; failure rates are reported separately.
- **Tumor length:** availability, MAE, median absolute error, RMSE, concordance correlation coefficient, Bland-Altman limits, and clinically defined absolute-error thresholds.
- **Risk stratification:** accuracy, macro-F1, weighted F1, class-specific precision/recall/F1, and failure rate across all 15 pipelines.
- **Uncertainty:** patient-level nonparametric bootstrap with 2,000 resamples and seed `20260621`; percentile 95% confidence intervals.
- **Paired comparisons:** paired bootstrap macro-F1 differences and exact McNemar tests for correctness; multiplicity is controlled with Holm adjustment within cohort.
- **Ordinal agreement:** quadratic weighted kappa; the dedicated severity analysis treats invalid/missing outputs as maximum disagreement where stated.
- **Error severity:** adjacent one-level error, two-level error, and invalid/missing output.
- **Repeatability:** first- and second-run outputs are paired by patient identifier; identical input text is audited separately; exact agreement is reported per field, across all feature-level outputs, and for complete seven-field cases.
- **Reader study:** paired timing and diagnostic comparisons using the prespecified reader-study files; reader time is not used as a substitute for LLM inference latency.

`analysis/statistical_methods.R` contains dependency-free reference implementations of the main estimands and tests. `analysis/test_statistical_methods.R` exercises them on synthetic data.

See `analysis/README.md` for expected private input files and script-to-output mapping. Because patient-level data cannot be publicly released, the full study scripts will stop when the required private inputs are absent.

## Runtime benchmark

Inference latency was not reconstructed from reader-study timing. To measure the deployed pipeline directly, place de-identified reports as one `.txt` file per case and run:

```bash
python scripts/benchmark_ollama.py \
  --input-dir private_data/benchmark_reports \
  --profile examples/rectal_mri.yaml \
  --prompt examples/rectal_mri.yaml \
  --model qwen3:8b \
  --warmup 3 \
  --output outputs/qwen3_latency.csv
```

The CSV contains only a sequence number, SHA-256 report digest, latency, success flag, and error type. If this is run after the original experiment, describe it as a **post hoc runtime benchmark**, report the benchmark date and environment snapshot, and summarize latency with median and interquartile range.

## Data governance

- Use only de-identified reports on systems approved by the relevant institution.
- Do not commit source reports, patient identifiers, model outputs derived from protected health information, credentials, checkpoints, or logs.
- Error messages redact report text and strings matching common API-key formats, but this is not a substitute for institutional security review.
- Local inference reduces external data transfer; it does not by itself prove privacy or security.

## Legacy code

The former repository version contained ad hoc chat/parsing scripts and an exploratory logistic-regression/200-seed analysis. Those files are intentionally absent from the current tree because they do not represent the revised manuscript. They remain available in Git history for audit purposes.

## License and citation

Model weights and hosted APIs remain subject to their providers' licenses and terms. Cite the associated manuscript and this repository commit when reusing the code. No clinical-performance claim should be generalized beyond the study cohorts without independent validation.
