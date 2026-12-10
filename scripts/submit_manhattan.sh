#!/usr/bin/env bash
# Run from the NYU Burst shell. Defaults to the first matched pair.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SCRATCH:?Run on the NYU Burst cluster}"
command -v sbatch >/dev/null
export MANHATTAN_ROOT=$PWD
export MANHATTAN_RUN_DIR="$SCRATCH/nextlat-manhattan-v1"
export MANHATTAN_IMAGE=${MANHATTAN_IMAGE:-/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif}
export MANHATTAN_OVERLAY=${MANHATTAN_OVERLAY:-$SCRATCH/nextlat-containers/nextlat.ext3}
test -f "$MANHATTAN_IMAGE"
test -f "$MANHATTAN_OVERLAY"
git submodule status upstream
mkdir -p "$MANHATTAN_RUN_DIR/logs"
seed=${1:-1234}
mode=${2:-train}
if [[ "$mode" == diagnostics ]]; then
    receipt="$MANHATTAN_RUN_DIR/logs/seed-$seed-diagnostics-submission.txt"
    for arm in gpt nextlat; do
        test -s "$MANHATTAN_RUN_DIR/seed-$seed/$arm/results.json"
    done
elif [[ "$mode" == train ]]; then
    receipt="$MANHATTAN_RUN_DIR/logs/seed-$seed-submission.txt"
else
    echo "Usage: $0 [seed] [train|diagnostics]" >&2
    exit 2
fi
if [[ -e "$receipt" ]]; then
    cat "$receipt"
    echo 'This seed already has a submission receipt. Use sacct to check it before a retry.'
    exit 1
fi
job=$(sbatch --parsable --output="$MANHATTAN_RUN_DIR/logs/%x-%j.out" \
     --error="$MANHATTAN_RUN_DIR/logs/%x-%j.err" scripts/manhattan.sbatch "$seed" "$mode")
printf '%s\n' "$job" | tee "$receipt"
