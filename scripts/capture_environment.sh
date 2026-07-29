#!/usr/bin/env bash
set -euo pipefail

echo "captured_at_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "python=$(python3 --version 2>&1)"
echo "ollama=$(ollama --version 2>&1)"
echo "qwen3_model"
ollama show qwen3:8b
echo "deepseek_r1_model"
ollama show deepseek-r1:8b
echo "gpu"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "memory"
free -h
