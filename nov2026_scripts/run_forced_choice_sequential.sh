#!/usr/bin/env bash
# Run several per-model forced-choice scripts in this folder one after another on the same GPU(s).
# Each model runs every instruct input file and is postprocessed (see forced_choice_model.sh);
# outputs go to data/output/forced_choice_<model>/. Each model is a separate process, so its GPU
# memory is freed before the next one loads.
#
# A model that fails is reported and skipped; the others still run, and the script exits non-zero
# at the end if any failed. Rerunning is safe: finished files are skipped, so a rerun only redoes
# what is missing.
#
# Usually called through a group script:
#   bash nov2026_scripts/run_forced_choice_a100_sequential.sh   # the five 1-GPU BF16 models
#   bash nov2026_scripts/run_forced_choice_h100_sequential.sh   # the five 1-GPU FP8 models
# or directly, with the models to run (the part of run_forced_choice_<model>.sh after the prefix):
#   GROUP=mine bash nov2026_scripts/run_forced_choice_sequential.sh gemma4_12b_it qwen3_8b_fp8
# Log: data/output/forced_choice_<GROUP>_sequential.log (plus each model's own run.log).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GROUP=${GROUP:-custom}
LOG="$SCRIPT_DIR/../data/output/forced_choice_${GROUP}_sequential.log"
mkdir -p "$(dirname "$LOG")"

MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
    echo "Usage: $0 <model> [<model> ...], e.g. $0 gemma4_12b_it qwen3_8b_fp8" >&2
    exit 2
fi

log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

failed=()
for m in "${MODELS[@]}"; do
    script="$SCRIPT_DIR/run_forced_choice_$m.sh"
    if [ ! -f "$script" ]; then
        log "SKIP $m: no script $script"
        failed+=("$m")
        continue
    fi
    log "START $m"
    start=$(date +%s)
    if bash "$script"; then
        log "DONE $m ($(( ($(date +%s) - start) / 60 )) min)"
    else
        log "FAILED $m (exit $?), see data/output/forced_choice_*/run.log; continuing"
        failed+=("$m")
    fi
done

if [ ${#failed[@]} -gt 0 ]; then
    log "Finished with failures: ${failed[*]}"
    exit 1
fi
log "All done: ${MODELS[*]}"
