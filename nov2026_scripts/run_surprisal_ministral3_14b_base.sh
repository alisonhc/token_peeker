#!/usr/bin/env bash
# Ministral-3-14B-Base-2512 (BF16, ~26 GB, 1 GPU; unlike the FP8 Instruct, runs on an A100). vLLM loads
# the Mistral-format weights (consolidated.safetensors); text is tokenized with the folder's
# tokenizer.json (same ids as tekken.json, BOS added). --language-model-only: skip the vision encoder.
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh.
# Output: data/output/surprisal_Ministral-3-14B-Base-2512/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_ministral3_14b_base.sh
#   bash nov2026_scripts/run_surprisal_ministral3_14b_base.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/models/Ministral-3-14B-Base-2512}
export NAME=${NAME:-Ministral-3-14B-Base-2512}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-"--language-model-only"}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
