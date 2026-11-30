#!/usr/bin/env bash
# gemma-3-27b-pt (BF16, ~55 GB, 1 x 80 GB GPU; TP=2 also works). --language-model-only: skip the
# vision encoder. vLLM scores the prompt tokens in chunks of 1024, so the 262k vocabulary costs ~1 GB
# beyond its memory profile, which the default --gpu-memory-utilization 0.9 leaves free.
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh.
# Output: data/output/surprisal_gemma-3-27b-pt/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_gemma3_27b.sh
#   bash nov2026_scripts/run_surprisal_gemma3_27b.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/public/hf/models/google/gemma-3-27b-pt}
export NAME=${NAME:-gemma-3-27b-pt}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-"--language-model-only"}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
