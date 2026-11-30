#!/usr/bin/env bash
# Ministral-3-14B-Instruct-2512 (FP8, ~16 GB, 1 H100; FP8 needs Hopper or newer).
# No reasoning mode: no [THINK] tokens in its template, so there is nothing to disable.
# vLLM loads the Mistral-format weights (consolidated-*.safetensors); the prompts are built and
# tokenized with the folder's Hugging Face tokenizer.json and chat_template.jinja (same vocabulary)
# and sent to vLLM as token ids. The script always sends a system message, so the template's
# built-in default system message is not used. The prompt ends with "[/INST]" and Mistral's
# replies follow it directly, so no choice joiner. --language-model-only: the checkpoint
# includes a vision encoder; only text is sent (same as --limit-mm-per-prompt '{"image": 0}').
# Download (skips the unused HF-format copy of the weights, keeps the tokenizer and template):
#   hf download mistralai/Ministral-3-14B-Instruct-2512 --local-dir /models/Ministral-3-14B-Instruct-2512 \
#       --exclude "model-*.safetensors" "model.safetensors.index.json"
#
# Forced choice on every instruct input file, then postprocessing; see forced_choice_model.sh.
# Output: data/output/forced_choice_Ministral-3-14B-Instruct-2512/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_forced_choice_ministral3_14b.sh
#   bash nov2026_scripts/run_forced_choice_ministral3_14b.sh --files normexp_input_likely   # one file
set -euo pipefail
export MODEL=${MODEL:-/models/Ministral-3-14B-Instruct-2512}
export NAME=${NAME:-Ministral-3-14B-Instruct-2512}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-"--language-model-only"}
exec bash "$(dirname "$0")/forced_choice_model.sh" "$@"
