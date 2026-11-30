#!/usr/bin/env bash
# Shared runner behind the per-model forced-choice scripts in this folder (not usually run directly).
# Runs forced choice with vLLM on every instruct input file in data/input/for_llm_inference
# (all *.jsonl except *_forbasemodels*), then postprocesses each output.
#
# Set by the per-model script (each can be overridden from the environment):
#   MODEL       local model directory
#   NAME        output folder name: data/output/forced_choice_<NAME>
#   TP          number of GPUs (tensor parallel size)
#   BATCH_SIZE  prompts per vLLM call (default 500)
#   MODEL_ARGS  extra arguments for this model, e.g. --language-model-only
#   CHOICE_JOINER  text between the prompt and each answer choice (default: empty); " " for a
#               template whose prompt ends without whitespace (deepseek-llm-7b-chat's "Assistant:")
#   ENV_DIR     the vLLM conda env (default /workspace/miniforge3/envs/nov2026vllm)
# Arguments after the script name are passed on to nov2026_scripts/run_forced_choice.py,
# e.g. --files normexp_input_likely.
#
# Output: data/output/forced_choice_<NAME>/{raw,processed}/<input name>.jsonl, plus
# run_config.json and run.log. Rerunning skips files whose raw output is complete.
set -euo pipefail

: "${MODEL:?MODEL must be set}"
: "${NAME:?NAME must be set}"
TP=${TP:-1}
BATCH_SIZE=${BATCH_SIZE:-500}
MODEL_ARGS=${MODEL_ARGS:-}
CHOICE_JOINER=${CHOICE_JOINER:-}

cd "$(dirname "$0")/.."

# No `conda activate` (it needs conda's shell hook, which a non-interactive job shell does not
# have). The env has no activation hooks, so activating would only put its bin/ first on PATH:
# do that directly (vLLM/FlashInfer run `ninja` from PATH) and call its python explicitly.
ENV_DIR=${ENV_DIR:-/workspace/miniforge3/envs/nov2026vllm}
if [ ! -x "$ENV_DIR/bin/python" ]; then
    echo "No python at $ENV_DIR/bin/python (set ENV_DIR to the vLLM conda env)" >&2
    exit 1
fi
export PATH="$ENV_DIR/bin:$PATH"
PYTHON=${PYTHON:-$ENV_DIR/bin/python}

if [ ! -d "$MODEL" ]; then
    echo "Model directory not found: $MODEL (set MODEL)" >&2
    exit 1
fi

OUT_DIR=${OUT_DIR:-data/output/forced_choice_$NAME}
mkdir -p "$OUT_DIR"
echo "=== $(date -Is) $NAME ($MODEL) TP=$TP $MODEL_ARGS choice_joiner='$CHOICE_JOINER' -> $OUT_DIR" | tee -a "$OUT_DIR/run.log"

# shellcheck disable=SC2086  # MODEL_ARGS is a list of flags
"$PYTHON" -m nov2026_scripts.run_forced_choice \
    --model-name "$MODEL" \
    --backend vllm \
    --tensor-parallel-size "$TP" \
    --batch-size "$BATCH_SIZE" \
    --out-dir "$OUT_DIR" \
    --choice-joiner "$CHOICE_JOINER" \
    $MODEL_ARGS \
    "$@" 2>&1 | tee -a "$OUT_DIR/run.log"
