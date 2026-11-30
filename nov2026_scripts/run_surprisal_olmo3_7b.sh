#!/usr/bin/env bash
# Olmo-3-1025-7B (BF16, ~15 GB, 1 GPU). Its tokenizer adds no BOS token, by design.
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh.
# Output: data/output/surprisal_Olmo-3-1025-7B/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_olmo3_7b.sh
#   bash nov2026_scripts/run_surprisal_olmo3_7b.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/models/Olmo-3-1025-7B}
export NAME=${NAME:-Olmo-3-1025-7B}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-""}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
