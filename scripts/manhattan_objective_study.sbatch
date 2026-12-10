#!/usr/bin/env bash
#SBATCH --job-name=nextlat-objectives
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-20%2
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Manhattan workspace}"
: "${SCRATCH:?Run on NYU Burst}"
run_dir="$SCRATCH/nextlat-manhattan-v1"
conditions=(gpt full smooth-l1 kl half-weight double-weight mtp)
extra_args=()
case ${1:-} in
    low-weights)
        conditions=(weight-005 weight-010 weight-025)
        extra_args=(--route-generalization)
        ;;
    '') ;;
    *) printf 'Unknown Manhattan objective study: %s\n' "$1" >&2; exit 2 ;;
esac
index=${SLURM_ARRAY_TASK_ID:?Launch this script as a Slurm array}
if (( index < 0 || index >= 3 * ${#conditions[@]} )); then
    printf 'Unexpected task index for this study: %s\n' "$index" >&2
    exit 2
fi
seed=$((1234 + index / ${#conditions[@]}))
condition=${conditions[index % ${#conditions[@]}]}
image=${MANHATTAN_IMAGE:-/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif}
overlay=${MANHATTAN_OVERLAY:-$SCRATCH/nextlat-containers/nextlat.ext3}
export PYTHONPATH="$run_dir/deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$run_dir/matplotlib"
singularity exec --nv --overlay "$overlay:ro" "$image" /ext3/nextlat/venv/bin/python \
    -m manhattan.objective_study --root "$run_dir" --condition "$condition" --seed "$seed" \
    "${extra_args[@]}"
