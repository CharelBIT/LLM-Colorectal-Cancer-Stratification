#!/usr/bin/env bash
set -euo pipefail

model="${MODEL_TAG:-qwen3:8b}"
base_url="${OLLAMA_BASE_URL:-http://localhost:11434/v1}"
input_file="${1:-deidentified_report.txt}"

structured-report extract text examples/rectal_mri.yaml \
  --input "${input_file}" \
  --prompt examples/rectal_mri.optimized.prompt.yaml \
  --provider ollama \
  --model "${model}" \
  --base-url "${base_url}"
