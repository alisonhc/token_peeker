#!/usr/bin/env bash
# Qwen3.6-35B-A3B-FP8 (hybrid-attention MoE, FP8, ~37 GB, 1 H100; FP8 needs Hopper or newer).
# Thinking: hybrid model, thinking on by default. Its chat template turns it off when
# enable_thinking=False (what the script passes) by ending the prompt with an empty
# "<think>\n\n</think>\n\n", so the answer choices are scored as the model's direct answer.
# The run stops if the rendered prompt leaves the thinking block open.
# (The /no_think soft switch is not supported in Qwen3.6; enable_thinking=False is the documented
# switch.) --language-model-only: the checkpoint includes a vision encoder; only text is sent.
# Download: hf download Qwen/Qwen3.6-35B-A3B-FP8 --local-dir /models/Qwen3.6-35B-A3B-FP8
#
# Forced choice on every instruct input file, then postprocessing; see forced_choice_model.sh.
# Output: data/output/forced_choice_Qwen3.6-35B-A3B-FP8/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_forced_choice_qwen36_35b_a3b.sh
#   bash nov2026_scripts/run_forced_choice_qwen36_35b_a3b.sh --files normexp_input_likely   # one file
set -euo pipefail
export MODEL=${MODEL:-/models/Qwen3.6-35B-A3B-FP8}
export NAME=${NAME:-Qwen3.6-35B-A3B-FP8}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-"--language-model-only"}
exec bash "$(dirname "$0")/forced_choice_model.sh" "$@"
