#!/usr/bin/env bash
# Run several per-model base-model surprisal scripts in this folder one after another on the same
# GPU(s). Each model runs mainexp and normexp x every scale and is postprocessed (see
# surprisal_model.sh); outputs go to data/output/surprisal_<model>/. Each model is a separate
# process, so its GPU memory is freed before the next one loads.
#
# A model that fails is reported and skipped; the others still run, and the script exits non-zero
# at the end if any failed. Rerunning is safe: finished jobs are skipped, so a rerun only redoes
# what is missing.
#
# Usually called through a group script:
#   bash nov2026_scripts/run_surprisal_1gpu_sequential.sh   # the nine 1-GPU BF16 base models
#   bash nov2026_scripts/run_surprisal_2gpu_sequential.sh   # the four 2-GPU BF16 base models
# or directly, with the models to run (the part of run_surprisal_<model>.sh after the prefix):
#   GROUP=mine bash nov2026_scripts/run_surprisal_sequential.sh olmo3_7b qwen3_8b_base
# Log: data/output/surprisal_<GROUP>_sequential.log (plus each model's own run.log).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GROUP=${GROUP:-custom}
LOG="$SCRIPT_DIR/../data/output/surprisal_${GROUP}_sequential.log"
mkdir -p "$(dirname "$LOG")"

MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then
    echo "Usage: $0 <model> [<model> ...], e.g. $0 olmo3_7b qwen3_8b_base" >&2
    exit 2
fi

log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

# Check every name before running anything, so a typo fails now rather than hours in.
for m in "${MODELS[@]}"; do
    if [ ! -f "$SCRIPT_DIR/run_surprisal_$m.sh" ]; then
        log "No script $SCRIPT_DIR/run_surprisal_$m.sh; available: $(cd "$SCRIPT_DIR" && ls run_surprisal_*.sh | sed 's/run_surprisal_//; s/\.sh$//' | grep -v sequential | tr '\n' ' ')"
        exit 2
    fi
done

failed=()
for m in "${MODELS[@]}"; do
    log "START $m"
    start=$(date +%s)
    if bash "$SCRIPT_DIR/run_surprisal_$m.sh"; then
        log "DONE $m ($(( ($(date +%s) - start) / 60 )) min)"
    else
        log "FAILED $m (exit $?), see data/output/surprisal_*/run.log; continuing"
        failed+=("$m")
    fi
done

if [ ${#failed[@]} -gt 0 ]; then
    log "Finished with failures: ${failed[*]}"
    exit 1
fi
log "All done: ${MODELS[*]}"
