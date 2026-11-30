#!/usr/bin/env bash
# Llama-3.1-8B-Instruct (BF16, ~16 GB, 1 GPU). No reasoning mode: its chat template has no thinking block.
#
# Forced choice on every instruct input file, then postprocessing; see forced_choice_model.sh.
# Output: data/output/forced_choice_Llama-3.1-8B-Instruct/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_forced_choice_llama31_8b_instruct.sh
#   bash nov2026_scripts/run_forced_choice_llama31_8b_instruct.sh --files normexp_input_likely   # one file
set -euo pipefail
export MODEL=${MODEL:-/public/hf/models/meta-llama/Meta-Llama-3.1-8B-Instruct}
export NAME=${NAME:-Llama-3.1-8B-Instruct}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-""}
exec bash "$(dirname "$0")/forced_choice_model.sh" "$@"
