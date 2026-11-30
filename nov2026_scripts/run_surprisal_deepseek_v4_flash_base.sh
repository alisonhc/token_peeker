#!/usr/bin/env bash
# DeepSeek-V4-Flash-Base (FP8, ~175+ GB). Needs Hopper (H100/H200) or Blackwell GPUs: vLLM's
# DeepSeek-V4 kernels do not run on A100. 4 x 80 GB GPUs (TP=4) is the minimum; TP=8 to use 8.
# Base model: plain text, no chat template.
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh. Stops at once if the download is unfinished.
# Output: data/output/surprisal_DeepSeek-V4-Flash-Base/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_deepseek_v4_flash_base.sh
#   bash nov2026_scripts/run_surprisal_deepseek_v4_flash_base.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/models/DeepSeek-V4-Flash-Base}
export NAME=${NAME:-DeepSeek-V4-Flash-Base}
export TP=${TP:-4}
export MODEL_ARGS=${MODEL_ARGS:-""}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
