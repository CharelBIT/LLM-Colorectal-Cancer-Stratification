# LLM Colorectal Cancer Stratification

Research code accompanying a study of large language models (LLMs) for structured feature extraction and ESMO risk stratification from free-text rectal MRI reports.

It is research software, not a medical device, and must not be used for clinical decisions.

## What is included

The repository provides:

- a profile-driven extraction pipeline with schema-constrained output through Ollama or an OpenAI-compatible API, batch Excel processing with checkpointing, retry handling, input digests, and redacted error logs;
- the two final prompt files used in the study;
- the deterministic feature-to-risk scripts;
- R scripts for feature extraction, risk stratification, reader analyses, tumor-length agreement, error severity, and two-run agreement.

The repository contains **no data**: no patient reports, no model outputs, no per-case or summary result tables. De-identified, tabular derivatives supporting the findings are available from the corresponding author upon reasonable request.

## Study workflow

Three prespecified LLM workflows were evaluated:

1. **P1, feature extraction:** a free-text MRI report is converted to seven structured fields: tumor location, tumor length, invasion depth, mesorectal lymph nodes, extramesorectal lymph nodes, CRM involvement, and EMVI.
2. **P2, two-stage stratification:** a P1 structured report is passed to an LLM that returns an ESMO risk class.
3. **P3, direct stratification:** the original free-text report is passed directly to an LLM that returns an ESMO risk class.

A deterministic ESMO rule applied to the P1 fields was evaluated separately. The code therefore supports the 3 feature-plus-rule pipelines, 3 direct pipelines, and 9 two-stage LLM combinations reported in the analysis.

The extraction path is:

```text
Profile YAML -> prompt -> LLM -> Pydantic schema validation
             -> JSON or Excel -> checkpoint + redacted error log
```

## Repository layout

```text
structured_reporting/   Python package and command-line interface
examples/               Final prompt files used in the study
analysis/               Statistical and figure-generation scripts
scripts/                Feature-to-risk scripts and environment capture
pyproject.toml           Package definition
requirements.txt        Python dependencies
```

## Prompts

Two prompt files are kept, and they are the final versions used for the reported runs:

| File | Used for |
|---|---|
| `examples/rectal_mri.optimized.prompt.yaml` | P1 feature extraction (created 2026-06-29) |
| `examples/rectal_mri_esmo.optimized.prompt.yaml` | P2 and P3 risk stratification (created 2026-06-16) |

Each file stores the system prompt, the user prompt, and the provider, model, creation time, and profile digest recorded when it was generated. Earlier prompt versions are reproduced verbatim in Supplementary Material S2 of the manuscript and are not part of this repository.

A prompt file is accepted by the extraction engine only together with the profile it was written for: the engine compares the stored profile digest with the digest of the profile given on the command line and refuses to run if they differ. The field profiles used in the study are not distributed, so the two prompt files are provided as reference texts. To run the pipeline on new data, write a profile for your own fields and pass it with a prompt written for that profile.

## Verified model and hardware snapshot

The following deployment information was read from the reference inference server on **2026-07-29**. Model tags should always be paired with their immutable digest because mutable tags can change.

| Model used in the study | Route | Exact identifier in the reference Ollama store | Parameters / quantization |
|---|---|---|---|
| Qwen3-8B | local Ollama | `qwen3:8b` / `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` | 8.2B / `Q4_K_M` |
| DeepSeek-R1-8B | local Ollama | `deepseek-r1:8b` / `6995872bfe4c521a67b32da386cd21d5c6e819b6e0d62f79f64ec83be99f5763` | 8.2B / `Q4_K_M` |
| DeepSeek-Reasoner | DeepSeek API | model string `deepseek-reasoner` | hosted API; no local weight digest is exposed |

Reference-server inventory at inspection: Ollama `0.11.7`; two NVIDIA GeForce RTX 4090 GPUs, 24,564 MiB each; NVIDIA driver `535.309.01`; 251 GiB system memory. The extraction engine sends requests sequentially with batch size 1, `temperature=0`, a 120-second request timeout, and up to three application-level attempts unless overridden.

This is an environment snapshot, not proof that historical runs used the same mutable model tags. Reproducibility claims should be based on archived run metadata (model digest, prompt digest, profile digest, software version, and run date). Temperature zero reduces sampling variation but does not guarantee identical outputs; the separate two-run agreement analysis explicitly quantifies this.

## Installation

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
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

The repository does not download any model.

## Using the extraction pipeline

A profile is a YAML file that declares the output fields (identifier, label, type, allowed values, unit conversion, missing-value behavior, and extraction rule for each field). It is the source of truth for the output schema. With a profile and a prompt written for it:

```bash
structured-report profile validate <profile.yaml>

structured-report extract text <profile.yaml> \
  --input deidentified_report.txt \
  --prompt <prompt_for_this_profile.yaml> \
  --provider ollama \
  --model qwen3:8b \
  --base-url http://localhost:11434/v1

structured-report extract excel <profile.yaml> \
  --input private_data/reports.xlsx \
  --output outputs/features.xlsx \
  --checkpoint checkpoints/features.ckpt.json \
  --error-log logs/features.errors.jsonl \
  --prompt <prompt_for_this_profile.yaml> \
  --sheet-name Sheet1 \
  --id-column patient_id \
  --report-column Report \
  --provider ollama \
  --model qwen3:8b \
  --base-url http://localhost:11434/v1
```

If `--prompt` is omitted, a default prompt is compiled from the profile with `structured-report prompt default`. For the DeepSeek API use `--provider deepseek --model deepseek-reasoner --base-url https://api.deepseek.com` and keep the key in an environment variable. Never place credentials in scripts, notebooks, shell history, checkpoints, or Git commits. Input data are never committed to this repository.

### Deterministic feature-to-risk mapping

The mapping is implemented twice.

- `scripts/calc_esmo_from_fe.py` is the script that produced the rule-based predictions reported in the manuscript (June 2026, archived unchanged). It needs pandas in addition to the packages listed in `requirements.txt`.
- `scripts/esmo_rule.py` is a reference implementation written in December 2026 from the rule set in Supplementary Material S4.2. It is not the script that produced the reported predictions; it reproduces `calc_esmo_from_fe.py` on the archived extraction outputs (0 differences in 6,384 cases). Run it as `python scripts/esmo_rule.py features.xlsx` to write `features_ESMO.xlsx`.

Both use the conventions described in S4.2: an empty or `None` value of the four binary findings (intramesorectal nodes, extramesorectal nodes, CRM, EMVI) is scored as negative; an unassessable output is produced only when the T category cannot be determined; and the original report text is consulted with fixed keyword rules only when the P1 output lacks the T category or the tumour location (`--no-report-fallback` disables this). The function `classify_esmo_rule` in `analysis/revision_figures.R` is an R port of the same logic that was used to audit the reference labels.

## Statistical analysis

`analysis/revision_figures.R` is the main study-analysis entry point. The methods are:

- **Primary analysis set:** intention-to-diagnose; missing or invalid model outputs are retained and counted as incorrect.
- **Categorical feature extraction:** accuracy and feature-level macro-F1 for the six categorical fields; failure rates are reported separately.
- **Tumor length:** availability, MAE, median absolute error, RMSE, concordance correlation coefficient, Bland-Altman limits, and clinically defined absolute-error thresholds.
- **Risk stratification:** accuracy, macro-F1, weighted F1, class-specific precision/recall/F1, and failure rate across all 15 pipelines.
- **Uncertainty:** patient-level nonparametric bootstrap with 2,000 resamples and seed `20260621`; percentile 95% confidence intervals.
- **Paired comparisons:** paired bootstrap macro-F1 differences and exact McNemar tests for correctness; multiplicity is controlled with Holm adjustment within cohort.
- **Ordinal agreement:** quadratic weighted kappa; the dedicated severity analysis treats invalid/missing outputs as maximum disagreement where stated.
- **Error severity:** adjacent one-level error, two-level error, and invalid/missing output.
- **Agreement between runs:** first- and second-run outputs are paired by patient identifier; identical input text is audited separately; exact agreement is reported per field, across all feature-level outputs, and for complete seven-field cases.
- **Reader study:** paired timing and diagnostic comparisons using the prespecified reader-study files; reader time is not used as a substitute for LLM inference latency.

`analysis/statistical_methods.R` contains dependency-free reference implementations of the main estimands and tests.

See `analysis/README.md` for expected private input files and script-to-output mapping. Because patient-level data cannot be publicly released, the full study scripts will stop when the required private inputs are absent.

## Data governance

- No patient reports, model outputs, per-case prediction files, or result tables are stored in this repository. De-identified, tabular derivatives are available from the corresponding author upon reasonable request.
- Use only de-identified reports on systems approved by the relevant institution.
- Do not commit source reports, patient identifiers, model outputs derived from protected health information, credentials, checkpoints, or logs.
- Error messages redact report text and strings matching common API-key formats, but this is not a substitute for institutional security review.
- Local inference reduces external data transfer; it does not by itself prove privacy or security.

## Earlier versions

The former repository version contained ad hoc chat/parsing scripts and an exploratory logistic-regression/200-seed analysis, and release v1.0.0 additionally contained per-case result tables. Those files are intentionally absent from the current tree. They remain in Git history for audit purposes.

## License and citation

Model weights and hosted APIs remain subject to their providers' licenses and terms. Cite the associated manuscript and this repository commit when reusing the code. No clinical-performance claim should be generalized beyond the study cohorts without independent validation.
