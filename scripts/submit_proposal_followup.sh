#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SCRATCH:?Run on NYU Burst}"
run_dir="$SCRATCH/nextlat-manhattan-v1"
logs="$run_dir/logs"
mkdir -p "$logs"
test -s "$run_dir/data/train.npy"
test -s "$run_dir/matched-continuations-and-probe/inputs.json"
test -s "$run_dir/matched-turn-probe/fit_cases.json"
for seed in 1234 1235 1236; do
    for arm in gpt nextlat; do
        test -s "$run_dir/seed-$seed/$arm/results.json"
    done
done

(
    flock -x 9
    for study in manhattan_objective_study synthetic_capacity; do
        script="scripts/$study.sbatch"
        receipt="$logs/$study-submission.txt"
        bash -n "$script"
        if [[ ! -s "$receipt" ]]; then
            job=$(sbatch --parsable --output="$logs/%x-%A_%a.out" \
                --error="$logs/%x-%A_%a.err" "$script")
            printf '%s\n' "$job" > "$receipt"
        fi
        printf '%s %s\n' "$study" "$(cat "$receipt")"
    done
) 9>"$logs/proposal-followup-submission.lock"
