#!/usr/bin/env bash
# deepseek-llm-7b-base (BF16, ~14 GB, 1 GPU). Its default tokenizer drops spaces under transformers 5,
# so tools/model_of_language.py reloads tokenizer.json, adding the BOS token as tokenizer_config.json
# asks (check the Example line in run.log starts with <｜begin▁of▁sentence｜>).
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh.
# Output: data/output/surprisal_deepseek-llm-7b-base/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_deepseek_llm_7b_base.sh
#   bash nov2026_scripts/run_surprisal_deepseek_llm_7b_base.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/models/deepseek-llm-7b-base}
export NAME=${NAME:-deepseek-llm-7b-base}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-""}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
