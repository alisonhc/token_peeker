#!/usr/bin/env bash
# deepseek-llm-7b-chat (BF16, ~14 GB, 1 GPU). A 2023 chat model with no reasoning mode; its chat
# template is plain "User: ...\n\nAssistant:". Its context window is 4096 tokens, which is the
# default --max-model-len here.
# CHOICE_JOINER=" ": the prompt ends with "Assistant:" and no whitespace, so each answer choice is
# scored with a leading space (" Very Rarely"), as the model would naturally reply. The other
# templates end with a newline and use no joiner.
#
# Forced choice on every instruct input file, then postprocessing; see forced_choice_model.sh.
# Output: data/output/forced_choice_deepseek-llm-7b-chat/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_forced_choice_deepseek_llm_7b_chat.sh
#   bash nov2026_scripts/run_forced_choice_deepseek_llm_7b_chat.sh --files normexp_input_likely   # one file
set -euo pipefail
export MODEL=${MODEL:-/models/deepseek-llm-7b-chat}
export NAME=${NAME:-deepseek-llm-7b-chat}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-""}
export CHOICE_JOINER=${CHOICE_JOINER:-" "}
exec bash "$(dirname "$0")/forced_choice_model.sh" "$@"
