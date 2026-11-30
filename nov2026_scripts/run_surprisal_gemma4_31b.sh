#!/usr/bin/env bash
# gemma-4-31B (BF16, ~63 GB, 2 GPUs). --language-model-only: skip the vision encoder.
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh.
# Output: data/output/surprisal_gemma-4-31B/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_gemma4_31b.sh
#   bash nov2026_scripts/run_surprisal_gemma4_31b.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/models/gemma-4-31B}
export NAME=${NAME:-gemma-4-31B}
export TP=${TP:-2}
export MODEL_ARGS=${MODEL_ARGS:-"--language-model-only"}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
