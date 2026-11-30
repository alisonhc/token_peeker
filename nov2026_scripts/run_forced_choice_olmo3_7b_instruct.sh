#!/usr/bin/env bash
# Olmo-3-7B-Instruct (BF16, ~15 GB, 1 GPU). The Instruct variant has no reasoning mode (Ai2 releases
# separate -Think models), so its chat template has no thinking block.
#
# Forced choice on every instruct input file, then postprocessing; see forced_choice_model.sh.
# Output: data/output/forced_choice_Olmo-3-7B-Instruct/
#
# Usage (from anywhere):
#   bash nov2026_scripts/run_forced_choice_olmo3_7b_instruct.sh
#   bash nov2026_scripts/run_forced_choice_olmo3_7b_instruct.sh --files normexp_input_likely   # one file
set -euo pipefail
export MODEL=${MODEL:-/models/Olmo-3-7B-Instruct}
export NAME=${NAME:-Olmo-3-7B-Instruct}
export TP=${TP:-1}
export MODEL_ARGS=${MODEL_ARGS:-""}
exec bash "$(dirname "$0")/forced_choice_model.sh" "$@"
