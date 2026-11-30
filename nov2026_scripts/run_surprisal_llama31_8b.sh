#!/usr/bin/env bash
# Meta-Llama-3.1-8B (BF16, ~16 GB, 1 GPU).
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh.
# Output: data/output/surprisal_Meta-Llama-3.1-8B/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_llama31_8b.sh
#   bash nov2026_scripts/run_surprisal_llama31_8b.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/public/hf/models/meta-llama/Meta-Llama-3.1-8B}
export NAME=${NAME:-Meta-Llama-3.1-8B}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-""}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
