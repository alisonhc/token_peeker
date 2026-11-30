#!/usr/bin/env bash
# Qwen3-30B-A3B-FP8 (MoE, FP8, ~32 GB, 1 H100; FP8 needs Hopper or newer).
# Thinking: hybrid model, thinking on by default. Its chat template turns it off when
# enable_thinking=False (what the script passes) by ending the prompt with an empty
# "<think>\n\n</think>\n\n", so the answer choices are scored as the model's direct answer.
# The run stops if the rendered prompt leaves the thinking block open.
# Download: hf download Qwen/Qwen3-30B-A3B-FP8 --local-dir /models/Qwen3-30B-A3B-FP8
#
# Forced choice on every instruct input file, then postprocessing; see forced_choice_model.sh.
# Output: data/output/forced_choice_Qwen3-30B-A3B-FP8/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_forced_choice_qwen3_30b_a3b_fp8.sh
#   bash nov2026_scripts/run_forced_choice_qwen3_30b_a3b_fp8.sh --files normexp_input_likely   # one file
set -euo pipefail
export MODEL=${MODEL:-/models/Qwen3-30B-A3B-FP8}
export NAME=${NAME:-Qwen3-30B-A3B-FP8}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-""}
exec bash "$(dirname "$0")/forced_choice_model.sh" "$@"
