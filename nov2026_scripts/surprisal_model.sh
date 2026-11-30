#!/usr/bin/env bash
# Shared runner behind the per-model base-model surprisal scripts in this folder (not usually run
# directly). Runs surprisal_script.py with vLLM on every *_forbasemodels input file in
# data/input/for_llm_inference, once per scale (likely, probable, typical, often; "often" reads the
# *_forbasemodels_often.jsonl sibling), then postprocesses each output.
#
# Set by the per-model script (each can be overridden from the environment):
#   MODEL       local model directory
#   NAME        output folder name: data/output/surprisal_<NAME>
#   TP          number of GPUs (tensor parallel size)
#   BATCH_SIZE  input lines per vLLM call (default 500; each line is 5 sequences)
#   MODEL_ARGS  extra arguments for this model
#   ENV_DIR     the vLLM conda env (default /workspace/miniforge3/envs/nov2026vllm)
# Arguments after the script name are passed on to nov2026_scripts/run_surprisal.py,
# e.g. --experiments mainexp --scales likely.
#
# Output: data/output/surprisal_<NAME>/{raw,processed}/<exp>_<scale>.jsonl, plus
# run_config.json and run.log. Rerunning skips jobs whose raw output is complete.
set -euo pipefail

: "${MODEL:?MODEL must be set}"
: "${NAME:?NAME must be set}"
TP=${TP:-1}
BATCH_SIZE=${BATCH_SIZE:-500}
MODEL_ARGS=${MODEL_ARGS:-}

cd "$(dirname "$0")/.."

# No `conda activate`: see forced_choice_model.sh.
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
# Stop before loading anything if the download is unfinished: every shard named in the index,
# plus a tokenizer, must be there.
"$PYTHON" - "$MODEL" <<'EOF'
import json, os, sys
d = sys.argv[1]
problems = []
# sharded checkpoints list their shards in an index (safetensors, or pytorch .bin for older models)
indexes = [os.path.join(d, i) for i in ("model.safetensors.index.json", "pytorch_model.bin.index.json")
           if os.path.exists(os.path.join(d, i))]
for index in indexes:
    shards = sorted(set(json.load(open(index))["weight_map"].values()))
    missing = [s for s in shards if not os.path.exists(os.path.join(d, s))]
    if missing:
        problems.append(f"{len(missing)} of {len(shards)} weight shards missing, e.g. {missing[0]}")
if not indexes and not any(f.endswith((".safetensors", ".bin")) for f in os.listdir(d)):
    problems.append("no weights index and no *.safetensors / *.bin")
if not any(os.path.exists(os.path.join(d, f)) for f in ("tokenizer.json", "tokenizer.model")):
    problems.append("no tokenizer.json / tokenizer.model")
if os.path.isdir(os.path.join(d, ".cache", "huggingface", "download")):
    partial = [f for r, _, fs in os.walk(os.path.join(d, ".cache", "huggingface", "download"))
               for f in fs if f.endswith(".incomplete")]
    if partial:
        problems.append(f"{len(partial)} downloads still in progress (*.incomplete in .cache)")
if problems:
    sys.exit(f"{d} is not ready: " + "; ".join(problems))
EOF

OUT_DIR=${OUT_DIR:-data/output/surprisal_$NAME}
mkdir -p "$OUT_DIR"
echo "=== $(date -Is) $NAME ($MODEL) TP=$TP $MODEL_ARGS -> $OUT_DIR" | tee -a "$OUT_DIR/run.log"

# shellcheck disable=SC2086  # MODEL_ARGS is a list of flags
"$PYTHON" -m nov2026_scripts.run_surprisal \
    --model-name "$MODEL" \
    --backend vllm \
    --tensor-parallel-size "$TP" \
    --batch-size "$BATCH_SIZE" \
    --out-dir "$OUT_DIR" \
    $MODEL_ARGS \
    "$@" 2>&1 | tee -a "$OUT_DIR/run.log"
