#!/usr/bin/env bash
# Meta-Llama-3.1-70B (BF16, ~141 GB, 4 x 80 GB GPUs: two leave only ~3 GB beside the weights).
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh.
# Output: data/output/surprisal_Meta-Llama-3.1-70B/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_llama31_70b.sh
#   bash nov2026_scripts/run_surprisal_llama31_70b.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/public/hf/models/meta-llama/Meta-Llama-3.1-70B}
export NAME=${NAME:-Meta-Llama-3.1-70B}
export TP=${TP:-4}
export MODEL_ARGS=${MODEL_ARGS:-""}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
