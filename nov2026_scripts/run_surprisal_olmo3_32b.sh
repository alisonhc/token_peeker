#!/usr/bin/env bash
# Olmo-3-1125-32B (BF16, ~65 GB, 2 GPUs). Its tokenizer adds no BOS token, by design.
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh.
# Output: data/output/surprisal_Olmo-3-1125-32B/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_olmo3_32b.sh
#   bash nov2026_scripts/run_surprisal_olmo3_32b.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/models/Olmo-3-1125-32B}
export NAME=${NAME:-Olmo-3-1125-32B}
export TP=${TP:-2}
export MODEL_ARGS=${MODEL_ARGS:-""}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
