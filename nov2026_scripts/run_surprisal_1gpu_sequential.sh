#!/usr/bin/env bash
# Base-model surprisal for the nine 1-GPU BF16 base models, one after another on a single
# 80 GB A100 (smallest first):
#   deepseek-llm-7b-base, Olmo-3-1025-7B, Meta-Llama-3.1-8B, Qwen3-8B-Base, Ministral-3-8B-Base-2512,
#   gemma-4-12B, gemma-3-12b-pt, Ministral-3-14B-Base-2512, gemma-3-27b-pt
# See run_surprisal_sequential.sh (failures are skipped and reported; reruns skip finished jobs).
#
# Usage (from anywhere; works as a Kubernetes job command, with 1 GPU requested):
#   bash nov2026_scripts/run_surprisal_1gpu_sequential.sh
#   bash nov2026_scripts/run_surprisal_1gpu_sequential.sh olmo3_7b gemma3_27b   # a subset
# Log: data/output/surprisal_1gpu_sequential.log (plus each model's own run.log).
set -euo pipefail
MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
    MODELS=(deepseek_llm_7b_base olmo3_7b llama31_8b qwen3_8b_base ministral3_8b_base
            gemma4_12b gemma3_12b ministral3_14b_base gemma3_27b)
fi
GROUP=1gpu exec bash "$(dirname "$0")/run_surprisal_sequential.sh" "${MODELS[@]}"
