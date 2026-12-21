# LLM Colorectal Cancer Stratification

Research code for LLM-based structured feature extraction and ESMO risk stratification from free-text rectal MRI reports. Research software only; not for clinical use.

No data are stored in this repository (no reports, model outputs, or result tables). De-identified tabular derivatives are available from the corresponding author upon reasonable request.

## Layout

```text
structured_reporting/   Python package and CLI (extraction pipeline)
examples/               Prompt files (texts follow Supplementary Material S2)
analysis/               R analysis scripts
scripts/                Rule-based risk mapping and environment capture
```

## Prompts

- `examples/prompt_P1.yaml` — P1 feature extraction from the original report (S2, 提示词1)
- `examples/prompt_P2.yaml` — P2 risk stratification from the structured report (S2, 提示词2)
- `examples/prompt_P3.yaml` — P3 risk stratification from the original report (S2, 提示词3)

Each file contains a system prompt and a user prompt; the input text is inserted at `{report}`.

## Models

| Model | Route | Identifier |
|---|---|---|
| Qwen3-8B | Ollama | `qwen3:8b` / `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41` (8.2B, Q4_K_M) |
| DeepSeek-R1-8B | Ollama | `deepseek-r1:8b` / `6995872bfe4c521a67b32da386cd21d5c6e819b6e0d62f79f64ec83be99f5763` (8.2B, Q4_K_M) |
| DeepSeek-Reasoner | DeepSeek API | model string `deepseek-reasoner` |

## Install and run

```bash
python3 -m pip install -e .        # Python >= 3.10

structured-report extract excel <profile.yaml> \
  --input reports.xlsx --output features.xlsx \
  --prompt examples/prompt_P1.yaml \
  --provider ollama --model qwen3:8b --base-url http://localhost:11434/v1 \
  --id-column patient_id --report-column Report
```

A profile YAML (field definitions) is required and is not distributed; a prompt file is accepted only with a profile covering the same fields.

## Risk mapping from extracted features

- `scripts/calc_esmo_from_fe.py` — produced the rule-based predictions reported in the manuscript (archived unchanged).
- `scripts/esmo_rule.py` — reference implementation of the same rule set (Supplementary Material S4.2).

```bash
bash scripts/capture_environment.sh   # record model digests, GPU, driver
```
