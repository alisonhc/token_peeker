#!/usr/bin/env bash
# gemma-3-12b-it (BF16, ~24 GB, 1 GPU). No reasoning mode. --language-model-only: the checkpoint
# includes a vision encoder; only text is sent.
#
# Forced choice on every instruct input file, then postprocessing; see forced_choice_model.sh.
# Output: data/output/forced_choice_gemma-3-12b-it/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_forced_choice_gemma3_12b_it.sh
#   bash nov2026_scripts/run_forced_choice_gemma3_12b_it.sh --files normexp_input_likely   # one file
set -euo pipefail
export MODEL=${MODEL:-/public/hf/models/google/gemma-3-12b-it}
export NAME=${NAME:-gemma-3-12b-it}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-"--language-model-only"}
exec bash "$(dirname "$0")/forced_choice_model.sh" "$@"
