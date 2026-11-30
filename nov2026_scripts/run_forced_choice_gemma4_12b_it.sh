#!/usr/bin/env bash
# gemma-4-12B-it (BF16, ~24 GB, 1 GPU). Thinking is off by default in Gemma 4's chat template; with
# enable_thinking=False (what the script passes) the prompt ends with an empty thought block,
# "<|channel>thought\n<channel|>", so the answer choices are scored as the model's direct answer.
# The run stops if the rendered prompt leaves that block open. --language-model-only: the
# checkpoint includes vision and audio encoders; only text is sent.
#
# Forced choice on every instruct input file, then postprocessing; see forced_choice_model.sh.
# Output: data/output/forced_choice_gemma-4-12B-it/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_forced_choice_gemma4_12b_it.sh
#   bash nov2026_scripts/run_forced_choice_gemma4_12b_it.sh --files normexp_input_likely   # one file
set -euo pipefail
export MODEL=${MODEL:-/models/gemma-4-12B-it}
export NAME=${NAME:-gemma-4-12B-it}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-"--language-model-only"}
exec bash "$(dirname "$0")/forced_choice_model.sh" "$@"
