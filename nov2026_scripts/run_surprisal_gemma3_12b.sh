#!/usr/bin/env bash
# gemma-3-12b-pt (BF16, ~24 GB, 1 GPU). --language-model-only: skip the vision encoder.
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh.
# Output: data/output/surprisal_gemma-3-12b-pt/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_gemma3_12b.sh
#   bash nov2026_scripts/run_surprisal_gemma3_12b.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/public/hf/models/google/gemma-3-12b-pt}
export NAME=${NAME:-gemma-3-12b-pt}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-"--language-model-only"}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
