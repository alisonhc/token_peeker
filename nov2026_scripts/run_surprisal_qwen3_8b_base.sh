#!/usr/bin/env bash
# Qwen3-8B-Base (BF16, ~16 GB, 1 GPU). Its tokenizer adds no BOS token, by design.
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh.
# Output: data/output/surprisal_Qwen3-8B-Base/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_qwen3_8b_base.sh
#   bash nov2026_scripts/run_surprisal_qwen3_8b_base.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/models/Qwen3-8B-Base}
export NAME=${NAME:-Qwen3-8B-Base}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-""}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
