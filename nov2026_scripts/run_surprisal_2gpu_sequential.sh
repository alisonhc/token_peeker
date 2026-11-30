#!/usr/bin/env bash
# Base-model surprisal for the four 2-GPU BF16 base models, one after another on 2 x 80 GB A100s
# (each model's script sets TP=2):
#   Qwen3-30B-A3B-Base, gemma-4-31B, Olmo-3-1125-32B, deepseek-llm-67b-base
# deepseek-llm-67b-base is last: it only just fits (see its script), and if vLLM finds too little
# memory it fails at startup, after the others have finished.
# Meta-Llama-3.1-70B needs 4 GPUs: run nov2026_scripts/run_surprisal_llama31_70b.sh on its own.
# See run_surprisal_sequential.sh (failures are skipped and reported; reruns skip finished jobs).
#
# Usage (from anywhere; works as a Kubernetes job command, with 2 GPUs requested):
#   bash nov2026_scripts/run_surprisal_2gpu_sequential.sh
#   bash nov2026_scripts/run_surprisal_2gpu_sequential.sh olmo3_32b   # a subset
# Log: data/output/surprisal_2gpu_sequential.log (plus each model's own run.log).
set -euo pipefail
MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
    MODELS=(qwen3_30b_a3b_base gemma4_31b olmo3_32b deepseek_llm_67b_base)
fi
GROUP=2gpu exec bash "$(dirname "$0")/run_surprisal_sequential.sh" "${MODELS[@]}"
