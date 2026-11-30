#!/usr/bin/env bash
# Forced choice for the five 1-GPU FP8 instruct models, one after another on a single H100
# (FP8 weights need Hopper or newer, so these do not run on an A100):
#   Qwen3-8B-FP8, Ministral-3-8B-Instruct-2512, Ministral-3-14B-Instruct-2512, Qwen3-30B-A3B-FP8,
#   Qwen3.6-35B-A3B-FP8
# Same models and order as llm-structured-inference's run_sequential.sh H100 group. The weights
# must already be in /models (see each run_forced_choice_<model>.sh for the download command).
# See run_forced_choice_sequential.sh (failures are skipped and reported; reruns skip finished files).
#
# Usage (from anywhere; works as a Kubernetes job command):
#   bash nov2026_scripts/run_forced_choice_h100_sequential.sh
#   bash nov2026_scripts/run_forced_choice_h100_sequential.sh qwen3_8b_fp8 ministral3_8b   # a subset
# Log: data/output/forced_choice_h100_sequential.log (plus each model's own run.log).
set -euo pipefail
MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
    MODELS=(qwen3_8b_fp8 ministral3_8b ministral3_14b qwen3_30b_a3b_fp8 qwen36_35b_a3b)
fi
GROUP=h100 exec bash "$(dirname "$0")/run_forced_choice_sequential.sh" "${MODELS[@]}"
