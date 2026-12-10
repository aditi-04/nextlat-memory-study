#!/usr/bin/env bash
#SBATCH --job-name=nextlat-manhattan-retrain
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
# Run from the study checkout with its pinned upstream submodule initialized.
# export RETRAIN_ROOT=/path/to/output MANHATTAN_PYTHON=/path/to/python
# "$MANHATTAN_PYTHON" -m manhattan.data --cache "$RETRAIN_ROOT/cache" --out "$RETRAIN_ROOT/data"
# "$MANHATTAN_PYTHON" -m manhattan.endpoint_eval --root "$RETRAIN_ROOT"
# mkdir -p "$RETRAIN_ROOT/logs"
# sbatch --array=0-2 --output="$RETRAIN_ROOT/logs/slurm-%A-%a.out" scripts/manhattan_retrain.sbatch
set -euo pipefail
: "${RETRAIN_ROOT:?Set the retraining run root}"
seed=$((1234 + SLURM_ARRAY_TASK_ID))
repo=${MANHATTAN_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
python=${MANHATTAN_PYTHON:-python}
export OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PYTHONPATH="$repo"
export MPLCONFIGDIR="$RETRAIN_ROOT/matplotlib-$seed"
cd "$repo"
test -s "$RETRAIN_ROOT/heldout-pairs.json"
mkdir -p "$RETRAIN_ROOT/logs"
exec 9>"$RETRAIN_ROOT/logs/seed-$seed.lock"
flock -n 9 || { echo "Seed $seed already has an active launcher." >&2; exit 75; }
status="$RETRAIN_ROOT/logs/seed-$seed-status.tsv"
failed=0
for arm in gpt nextlat; do
    out="$RETRAIN_ROOT/seed-$seed/$arm"
    mkdir -p "$out"
    printf '%s\t%s\tTRAIN_START\n' "$(date -u +%FT%TZ)" "$arm" | tee -a "$status"
    if test -s "$out/results.json" || "$python" -m manhattan.train \
        --algorithm "$arm" --seed "$seed" --data "$RETRAIN_ROOT/data" \
        --cache "$RETRAIN_ROOT/cache" --out "$out" --layers 8 --width 384 --heads 8 \
        --horizon 8 --batch 32 --microbatch 4 --max-steps 5645 --suffix-samples 0 \
        > "$out/training.log" 2>&1; then
        printf '%s\t%s\tTRAIN_OK\n' "$(date -u +%FT%TZ)" "$arm" | tee -a "$status"
    else
        code=$?
        printf '%s\t%s\tTRAIN_FAILED:%s\n' "$(date -u +%FT%TZ)" "$arm" "$code" | tee -a "$status"
        failed=1
        continue
    fi
    if test -s "$out/endpoint-generalization.json" || "$python" -m manhattan.endpoint_eval \
        --root "$RETRAIN_ROOT" --run "$out" --seed "$seed" --arm "$arm" \
        > "$out/evaluation.log" 2>&1; then
        printf '%s\t%s\tEVAL_OK\n' "$(date -u +%FT%TZ)" "$arm" | tee -a "$status"
    else
        code=$?
        printf '%s\t%s\tEVAL_FAILED:%s\n' "$(date -u +%FT%TZ)" "$arm" "$code" | tee -a "$status"
        failed=1
    fi
done
exit "$failed"
