#!/usr/bin/env bash
# Forced choice for the five 1-GPU BF16 instruct models, one after another on a single A100:
#   Llama-3.1-8B-Instruct, Olmo-3-7B-Instruct, deepseek-llm-7b-chat, gemma-3-12b-it, gemma-4-12B-it
# See run_forced_choice_sequential.sh (failures are skipped and reported; reruns skip finished files).
#
# Usage (from anywhere; works as a Kubernetes job command):
#   bash nov2026_scripts/run_forced_choice_a100_sequential.sh
#   bash nov2026_scripts/run_forced_choice_a100_sequential.sh gemma4_12b_it olmo3_7b_instruct   # a subset
# Log: data/output/forced_choice_a100_sequential.log (plus each model's own run.log).
set -euo pipefail
MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
    MODELS=(llama31_8b_instruct olmo3_7b_instruct deepseek_llm_7b_chat gemma3_12b_it gemma4_12b_it)
fi
GROUP=a100 exec bash "$(dirname "$0")/run_forced_choice_sequential.sh" "${MODELS[@]}"
