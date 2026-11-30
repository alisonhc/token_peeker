#!/usr/bin/env bash
# gemma-4-12B (BF16, ~24 GB, 1 GPU). --language-model-only: skip the vision and audio encoders.
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh.
# Output: data/output/surprisal_gemma-4-12B/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_gemma4_12b.sh
#   bash nov2026_scripts/run_surprisal_gemma4_12b.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/models/gemma-4-12B}
export NAME=${NAME:-gemma-4-12B}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-"--language-model-only"}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
