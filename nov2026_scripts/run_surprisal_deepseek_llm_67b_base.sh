#!/usr/bin/env bash
# deepseek-llm-67b-base (BF16, ~135 GB in pytorch .bin shards), 2 x 80 GB A100s, with little room:
# two GPUs give 144 GB at vLLM's default --gpu-memory-utilization 0.9, ~4.5 GB per GPU beside
# the weights. So this raises it to 0.95 (~8.5 GB per GPU) and lowers --max-model-len to 2048
# (inputs are ~100 tokens; 95 layers make the KV cache ~0.2 MB per token per GPU at TP=2).
# If vLLM still reports too little memory at startup, use 4 GPUs (64 heads / 8 KV heads divide by 4):
#   TP=4 bash nov2026_scripts/run_surprisal_deepseek_llm_67b_base.sh
# Its default tokenizer drops spaces under transformers 5, so tools/model_of_language.py reloads
# tokenizer.json, adding the BOS token as tokenizer_config.json asks (check the Example line in
# run.log starts with <｜begin▁of▁sentence｜>).
#
# Surprisal on mainexp and normexp (*_forbasemodels inputs) x likely/probable/typical/often, then
# postprocessing; see surprisal_model.sh.
# Output: data/output/surprisal_deepseek-llm-67b-base/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_surprisal_deepseek_llm_67b_base.sh
#   bash nov2026_scripts/run_surprisal_deepseek_llm_67b_base.sh --experiments mainexp --scales likely   # one job
set -euo pipefail
export MODEL=${MODEL:-/models/deepseek-llm-67b-base}
export NAME=${NAME:-deepseek-llm-67b-base}
export TP=${TP:-2}
export MODEL_ARGS=${MODEL_ARGS:-"--gpu-memory-utilization 0.95 --max-model-len 2048"}
exec bash "$(dirname "$0")/surprisal_model.sh" "$@"
